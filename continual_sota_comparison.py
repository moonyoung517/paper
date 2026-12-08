"""
continual_sota_comparison.py
────────────────────────────────────────────────────────────────────────────────
TranAD / USAD를 2-domain 연속 설정에서 평가.

스트림: SMD(T1, 0%) → MSL(T2, 14%) → SMD(T3, 12%)
  — main paper two-domain 실험과 동일한 스트림 구성

각 방법을 두 모드로 실행:
  A. Static (frozen)  : SMD 학습 → 그대로 MSL·SMD 평가
  B. Naive fine-tune  : SMD 학습 → MSL 버퍼로 재학습(CID-unsafe) → SMD 재평가

비교 기준 (기존 결과):
  On-autoPilot Ours  : T2=0.612, T3=0.914, T3_below_random=0
  SDA (ContAdapt)    : T2=0.632, T3=0.263, T3_below_random=3
  Static LSTM-AE     : T2=0.530, T3=0.938, T3_below_random=1

Seeds: 42, 123, 456
"""
from __future__ import annotations
import copy, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score
from datetime import datetime

DEVICE = (torch.device("mps") if torch.backends.mps.is_available()
          else torch.device("cuda") if torch.cuda.is_available()
          else torch.device("cpu"))
print(f"[Device] {DEVICE}")

SEQ_LEN      = 100
STRIDE_TR    = 50
STRIDE_TE    = 10
EPOCHS_INIT  = 10
EPOCHS_FT    = 30        # aggressive: catastrophic forgetting 유도
BATCH        = 256
LR           = 1e-3
ADAPT_BUFFER = 500       # 전체 T2 버퍼 (≈첫 50000ts / stride10 = 950 windows)
SEGMENT_PTS  = -1   # -1 = use len(smd_te)//3 (≈9493), matching original stream
SEEDS        = [42, 123, 456]
RESULTS_DIR  = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Data ────────────────────────────────────────────────────────────────────

# --strict_channels: 0분산 채널도 zero-pad 도 없이 두 도메인을 같은 차원으로 맞춘다.
# 기본 경로는 std+1e-8 로 정규화하므로 학습 상수 채널이 테스트에서 1e8 규모로
# 폭발하고, SMD 38채널을 MSL 55채널에 맞춰 0으로 패딩한다.
STRICT = "--strict_channels" in sys.argv
STRICT_DIM = 30          # SMD 비상수 30, MSL 비상수 33 → 30


def _strict_select(tr, te, k=STRICT_DIM):
    keep = np.where(tr.astype(np.float64).std(0) > 1e-6)[0]
    top = np.sort(keep[np.argsort(tr[:, keep].astype(np.float64).var(0))[::-1][:k]])
    return tr[:, top], te[:, top]


def load_smd():
    base = "./data/smd"
    tr = np.load(f"{base}/train.npy").astype(np.float32)
    te = np.load(f"{base}/test.npy").astype(np.float32)
    lb = np.load(f"{base}/labels.npy").astype(int)
    if STRICT:
        tr, te = _strict_select(tr, te)
    mu, sig = tr.mean(0, keepdims=True), tr.std(0, keepdims=True) + 1e-8
    return (tr-mu)/sig, (te-mu)/sig, lb

def load_msl():
    base = "./data/msl"
    tr = np.load(f"{base}/train.npy").astype(np.float32)
    te = np.load(f"{base}/test.npy").astype(np.float32)
    lb = np.load(f"{base}/labels.npy").astype(int)
    if STRICT:
        tr, te = _strict_select(tr, te)
    mu, sig = tr.mean(0, keepdims=True), tr.std(0, keepdims=True) + 1e-8
    return (tr-mu)/sig, (te-mu)/sig, lb

def pad_to(x, d):
    if x.shape[1] == d: return x
    out = np.zeros((x.shape[0], d), np.float32)
    out[:, :x.shape[1]] = x
    return out

def make_windows(data, stride):
    T = data.shape[0]
    idx = list(range(0, T - SEQ_LEN + 1, stride))
    return np.stack([data[i:i+SEQ_LEN] for i in idx])

# ─── Eval ────────────────────────────────────────────────────────────────────

def _point_adjust(preds, labels):
    adj = preds.copy(); in_a = False; s = 0
    for i, l in enumerate(labels):
        if l == 1 and not in_a: in_a = True; s = i
        elif l == 0 and in_a:
            if adj[s:i].any(): adj[s:i] = 1
            in_a = False
    if in_a and adj[s:].any(): adj[s:] = 1
    return adj

def best_f1_score(scores, labels):
    if labels.sum() == 0: return 0., float(scores.max())
    thrs = np.percentile(scores, np.linspace(80, 99.9, 200))
    best, bt = 0., thrs[0]
    for t in thrs:
        p = _point_adjust((scores >= t).astype(int), labels)
        v = f1_score(labels, p, zero_division=0)
        if v > best: best, bt = v, t
    return best, bt

def evaluate(model, te_raw, labels, score_fn):
    Xw = make_windows(te_raw, STRIDE_TE)
    T  = len(labels)
    model.eval()
    scores_w = []
    with torch.no_grad():
        for i in range(0, len(Xw), 256):
            xb = torch.from_numpy(Xw[i:i+256]).to(DEVICE)
            scores_w.append(score_fn(xb))
    scores_w = np.concatenate(scores_w)

    ts = np.full(T, scores_w[0])
    for i, start in enumerate(range(0, T - SEQ_LEN + 1, STRIDE_TE)):
        if i >= len(scores_w): break
        ts[start:min(start+SEQ_LEN,T)] = np.maximum(
            ts[start:min(start+SEQ_LEN,T)], scores_w[i])

    if labels.sum() == 0:
        return {"auroc": None, "f1": None, "below_random": None}

    auroc = roc_auc_score(labels, ts)
    f1, _ = best_f1_score(ts, labels)
    below = sum(
        1 for t in range(0, T - 1000 + 1, 1000)
        if labels[t:t+1000].sum() > 0 and
           roc_auc_score(labels[t:t+1000], ts[t:t+1000]) < 0.5
    )
    return {"auroc": float(auroc), "f1": float(f1), "below_random": int(below)}

# ─── USAD ────────────────────────────────────────────────────────────────────

class _AE(nn.Module):
    def __init__(self, inp, hid, lat):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(inp,hid),nn.ReLU(),
                                 nn.Linear(hid,hid//2),nn.ReLU(),
                                 nn.Linear(hid//2,lat))
        self.dec = nn.Sequential(nn.Linear(lat,hid//2),nn.ReLU(),
                                 nn.Linear(hid//2,hid),nn.ReLU(),
                                 nn.Linear(hid,inp))
    def forward(self,x): return self.dec(self.enc(x))
    def encode(self,x):  return self.enc(x)

class USAD(nn.Module):
    def __init__(self, d, seq_len, hid=128, lat=32):
        super().__init__()
        inp = d*seq_len
        self.ae1 = _AE(inp,hid,lat); self.ae2 = _AE(inp,hid,lat)
        self.inp = inp

    def score(self, x):
        b=x.shape[0]; xf=x.reshape(b,-1)
        with torch.no_grad():
            r1=self.ae1(xf); r12=self.ae2(r1)
        return (0.5*((xf-r1)**2).mean(1)+0.5*((xf-r12)**2).mean(1)).cpu().numpy()

def train_usad(model, Xw, epochs, lr=LR):
    dl = DataLoader(TensorDataset(torch.from_numpy(Xw)),
                    batch_size=BATCH, shuffle=True, drop_last=False)
    o1 = torch.optim.Adam(list(model.ae1.parameters()), lr=lr)
    o2 = torch.optim.Adam(list(model.ae2.parameters()), lr=lr)
    model.to(DEVICE).train()
    for ep in range(1, epochs+1):
        n = max(ep,1)
        for (xb,) in dl:
            xb=xb.to(DEVICE); b=xb.shape[0]; xf=xb.view(b,-1)
            z1=model.ae1.encode(xf); r1=model.ae1.dec(z1)
            with torch.no_grad():
                r12d=model.ae2.dec(model.ae1.encode(r1.detach()))
            l1=(1/n)*((xf-r1)**2).mean()+(1-1/n)*((xf-r12d)**2).mean()
            o1.zero_grad(); l1.backward(); o1.step()
            r2=model.ae2(xf)
            with torch.no_grad(): r1s=model.ae1(xf)
            r12=model.ae2(r1s.detach())
            l2=(1/n)*((xf-r2)**2).mean()+(1-1/n)*((xf-r12)**2).mean()
            o2.zero_grad(); l2.backward(); o2.step()
        if ep%5==0 or ep==epochs: print(f"      USAD ep{ep}/{epochs}")

# ─── TranAD ──────────────────────────────────────────────────────────────────

class TranAD(nn.Module):
    def __init__(self, d, seq_len, d_model=32, nhead=4, num_layers=1):
        super().__init__()
        while d_model%nhead!=0: d_model+=1
        self.inp_proj=nn.Linear(d,d_model)
        self.pos_emb=nn.Embedding(seq_len,d_model)
        el=nn.TransformerEncoderLayer(d_model,nhead,d_model*2,dropout=0.1,batch_first=True)
        self.encoder=nn.TransformerEncoder(el,num_layers)
        dl1=nn.TransformerDecoderLayer(d_model,nhead,d_model*2,dropout=0.1,batch_first=True)
        dl2=nn.TransformerDecoderLayer(d_model,nhead,d_model*2,dropout=0.1,batch_first=True)
        self.decoder1=nn.TransformerDecoder(dl1,num_layers)
        self.decoder2=nn.TransformerDecoder(dl2,num_layers)
        self.out1=nn.Linear(d_model,d); self.out2=nn.Linear(d_model,d)
        self.seq_len=seq_len

    def _embed(self,x):
        pos=torch.arange(x.shape[1],device=x.device).unsqueeze(0)
        return self.inp_proj(x)+self.pos_emb(pos)

    def forward(self,x,phase=1):
        e=self._embed(x); mem=self.encoder(e)
        if phase==1:
            out=self.out1(self.decoder1(e,mem)); return F.mse_loss(out,x),out
        else:
            with torch.no_grad(): out1=self.out1(self.decoder1(e,mem))
            out2=self.out2(self.decoder2(self._embed(out1),mem))
            return F.mse_loss(out1,x)+F.mse_loss(out2,x),out1,out2

    def score(self,x):
        with torch.no_grad():
            e=self._embed(x); mem=self.encoder(e)
            o1=self.out1(self.decoder1(e,mem))
            o2=self.out2(self.decoder2(self._embed(o1),mem))
        return ((((x-o1)**2).mean(dim=(1,2))+((x-o2)**2).mean(dim=(1,2)))/2).cpu().numpy()

def train_tranad(model, Xw, epochs, lr=LR):
    dl = DataLoader(TensorDataset(torch.from_numpy(Xw)),
                    batch_size=BATCH, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(DEVICE).train()
    for ep in range(1, epochs+1):
        phase=1 if ep<=epochs//2 else 2
        for (xb,) in dl:
            xb=xb.to(DEVICE)
            loss,*_=model(xb,phase=phase)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep%5==0 or ep==epochs: print(f"      TranAD ep{ep}/{epochs} ph={phase}")

# ─── Run ─────────────────────────────────────────────────────────────────────

METHODS = {
    "TranAD": (TranAD, train_tranad),
    "USAD":   (USAD,   train_usad),
}

def run_seed(seed, smd_tr, smd_te, smd_lb, msl_te, msl_lb, D=55):
    torch.manual_seed(seed); np.random.seed(seed)
    seg = len(smd_te) // 3   # ≈9493, matches original continual experiments
    t1_te=pad_to(smd_te[:seg],D);     t1_lb=smd_lb[:seg]
    t2_te=pad_to(msl_te[:seg],D);     t2_lb=msl_lb[:seg]
    t3_te=pad_to(smd_te[2*seg:],D);   t3_lb=smd_lb[2*seg:]
    print(f"  Segments: T1={len(t1_te)} T2={len(t2_te)} T3={len(t3_te)}")
    print(f"  Anom: T1={t1_lb.mean():.3f} T2={t2_lb.mean():.3f} T3={t3_lb.mean():.3f}")
    Xw_smd=make_windows(pad_to(smd_tr,D), STRIDE_TR)
    Xw_msl_buf=make_windows(t2_te, STRIDE_TE)[:ADAPT_BUFFER]

    out={}
    for name,(cls,train_fn) in METHODS.items():
        print(f"\n  [{name}] seed={seed}")

        # A. Static
        print("    Training on SMD T1...")
        m_static=cls(D,SEQ_LEN).to(DEVICE)
        train_fn(m_static, Xw_smd, EPOCHS_INIT)
        r_t2_s=evaluate(m_static,t2_te,t2_lb,m_static.score)
        r_t3_s=evaluate(m_static,t3_te,t3_lb,m_static.score)
        print(f"    Static:   T2={r_t2_s['auroc']:.4f}  T3={r_t3_s['auroc']:.4f}  T3_br={r_t3_s['below_random']}")

        # B. Naive fine-tune
        m_ft=copy.deepcopy(m_static)
        print(f"    Fine-tuning on MSL buffer ({len(Xw_msl_buf)} windows, lr={LR})...")
        train_fn(m_ft, Xw_msl_buf, EPOCHS_FT, lr=LR)
        r_t2_ft=evaluate(m_ft,t2_te,t2_lb,m_ft.score)
        r_t3_ft=evaluate(m_ft,t3_te,t3_lb,m_ft.score)
        print(f"    Naive-FT: T2={r_t2_ft['auroc']:.4f}  T3={r_t3_ft['auroc']:.4f}  T3_br={r_t3_ft['below_random']}")

        out[name]={"static":{"T2":r_t2_s,"T3":r_t3_s},
                   "naive_ft":{"T2":r_t2_ft,"T3":r_t3_ft}}
    return out

def main():
    print("Loading data...")
    smd_tr,smd_te,smd_lb=load_smd()
    _,msl_te,msl_lb=load_msl()

    all_seeds={}
    for seed in SEEDS:
        print(f"\n{'='*60}\nSeed = {seed}\n{'='*60}")
        all_seeds[seed]=run_seed(seed,smd_tr,smd_te,smd_lb,msl_te,msl_lb,
                                 D=(STRICT_DIM if STRICT else 55))

    # Aggregate
    print(f"\n{'='*60}\n결과 요약 (3-seed mean±std)\n{'='*60}")
    agg={}
    for name in METHODS:
        for mode in ["static","naive_ft"]:
            t2s=[all_seeds[s][name][mode]["T2"]["auroc"] for s in SEEDS]
            t3s=[all_seeds[s][name][mode]["T3"]["auroc"] for s in SEEDS]
            brs=[all_seeds[s][name][mode]["T3"]["below_random"] for s in SEEDS]
            key=f"{name}/{mode}"
            agg[key]={"T2_mean":float(np.mean(t2s)),"T2_std":float(np.std(t2s)),
                      "T3_mean":float(np.mean(t3s)),"T3_std":float(np.std(t3s)),
                      "T3_below_random_mean":float(np.mean(brs))}
            print(f"  {key:30s}  T2={np.mean(t2s):.3f}±{np.std(t2s):.3f}  "
                  f"T3={np.mean(t3s):.3f}±{np.std(t3s):.3f}  T3_br={np.mean(brs):.1f}")

    print(f"\n  {'On-autoPilot (Ours)':30s}  T2=0.612       T3=0.914       T3_br=0.0")
    print(f"  {'SDA (ContAdapt)':30s}  T2=0.632       T3=0.263       T3_br=3.0")

    result={
        "experiment":"tranad_usad_continual_2domain_aggressiveFT",
        "stream":"SMD(T1,0%)→MSL(T2,14%)→SMD(T3,12%)",
        "seeds":SEEDS,"segment_pts":SEGMENT_PTS,
        "adapt_buffer":ADAPT_BUFFER,
        "timestamp":datetime.now().isoformat(),
        "per_seed":{str(s):v for s,v in all_seeds.items()},
        "aggregate":agg,
    }
    path=os.path.join(RESULTS_DIR,"tranad_usad_continual_2domain_strict.json" if STRICT
                      else "tranad_usad_continual_2domain_v2.json")
    with open(path,"w") as f: json.dump(result,f,indent=2)
    print(f"\nSaved → {path}")

if __name__=="__main__":
    main()

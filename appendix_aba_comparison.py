"""
appendix_aba_comparison.py
──────────────────────────────────────────────────────────────────────────────
부록용: 제품이 A → B → A 로 바뀌는 스트림에서 **외부 공개 모델**과 제안 방법을
하나의 실행 안에서 비교한다.

기존 continual_sota_comparison.py 의 다섯 가지 결함을 고친 판이다.

 (1) 제안 방법이 실행에 없었다. 비교 수치가 docstring 에 하드코딩돼 있었고
     그 스크립트는 on_autopilot 을 import 조차 하지 않았다. 여기서는 Ours,
     ContAdapt, Freeze 를 **같은 실행·같은 시드·같은 스트림**에서 돌린다.
 (2) naive_ft 가 적응하지 않았다(static 과 소수 넷째 자리까지 동일). 미세조정
     전후의 ‖Δθ‖ 와 점수 변화를 계측해, 움직이지 않았으면 결과에 무효로 남긴다.
 (3) F1 이 point-adjust + 임계값 전수 탐색이라 12회가 비트 단위로 같았다.
     오라클 지표이므로 보고하지 않는다.
 (4) 무작위 이하 창 정의가 본문과 달랐다(step 1000 비중첩). 표 5.3 과 동일한
     compare_baselines.rolling_stats (window 1000, step 100, 임계 0.55)를 쓴다.
 (5) 채널 조건이 결과에 기록되지 않았다. compare_baselines.select_channels 로
     30채널을 고르고(= 표 5.3 의 twodomain_nopad30 과 같은 경로) 설정을 남긴다.

스트림은 continual_sota_comparison 쪽을 따른다. compare_baselines 의
build_stream 은 두 SMD 구간에 d.test[:n] 을 **그대로 두 번** 넣어 복귀 구간이
첫 구간과 동일하고 이상이 0개라, 복귀를 측정할 수 없기 때문이다. 여기서는

    T1 = SMD test 앞 1/3   (A)
    T2 = MSL  test 앞 1/3   (B)
    T3 = SMD test 뒤 1/3   (A 복귀, T1 과 다른 구간이고 이상이 있다)

비교하는 팔:

  TranAD-static    공개 모델, 적응 없음
  TranAD-naiveFT   T2 버퍼로 미세조정 (CID 무방비)
  USAD-static      공개 모델, 적응 없음
  USAD-naiveFT     T2 버퍼로 미세조정 (CID 무방비)
  Freeze           제안 프레임워크, 첫 영역만 등록하고 갱신 없음
  ContAdapt (sda)  제안 프레임워크, 오염 스트림으로 온라인 갱신
  Ours             제안 프레임워크, 3단계 (확인된 정상 데이터로만 갱신)

주의: TranAD·USAD 는 자체 인코더(Transformer / AE)를 쓴다. INR 이 아니고 용량도
맞추지 않았으므로 이는 프로토콜만 분리한 통제 비교가 아니라 **구조가 다른 모델
간 비교**이다. 부록 본문에 반드시 명시할 것.

실행:
    python3 appendix_aba_comparison.py --seeds 42
    python3 appendix_aba_comparison.py --seeds 42 123 456
출력: results/appendix_aba_comparison.json
"""
from __future__ import annotations

import argparse, copy, json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

os.environ.setdefault("HF_MODEL_PATH", "./gpt2_model")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# 제안 프레임워크 쪽은 전부 compare_baselines 의 구현을 그대로 쓴다.
# 팔의 의미(Ours / ContAdapt / Freeze)가 표 5.3 과 어긋나지 않게 하기 위해서다.
from compare_baselines import (            # noqa: E402
    DomainData, load_domain, select_channels, pad,
    build_model, offline_fit, run_freeze, run_sda, run_adaptive,
    rolling_stats,
)
# 외부 공개 모델은 기존 구현을 재사용한다.
import continual_sota_comparison as _ext    # noqa: E402
from continual_sota_comparison import (     # noqa: E402
    USAD, TranAD, train_usad, train_tranad,
)

SEQ_LEN        = 100
STRIDE         = 10
COMMON_CH      = 30          # 표 5.3 (twodomain_nopad30) 과 동일
ROLL_WINDOW    = 1000
ROLL_STEP      = 100
COLLAPSE_THRES = 0.55
EXT_EPOCHS_INIT = 10
EXT_EPOCHS_FT   = 30
EXT_BATCH_LR    = 1e-3
EXT_FT_WINDOWS  = 500        # T2 버퍼에서 미세조정에 쓰는 윈도우 수


def make_args(device: str, stage2_outer: int) -> SimpleNamespace:
    """compare_baselines 의 기본값을 복제한다(표 5.3 과 같은 설정).

    단 stage2_outer 만 기본 30 이 아니라 논문 CID 스윕과 같은 100 을 쓴다.
    30 으로 돌린 첫 실행에서 Ours 의 Stage 2 가 MSL 전환에서 수렴하지 못하고
    (converged=False, steps=30) 상한에 걸려, 적응이 잘린 상태의 점수가 나왔다.
    """
    return SimpleNamespace(
        seq_len=SEQ_LEN, stride=STRIDE, adapt_buffer=50,
        max_train_windows=256, llm_hidden=128, num_groups=4,
        tau_drift=0.75, inner_steps=2, outer_steps=16,
        stage2_outer=stage2_outer, swd_patience=5,
        inner_lr=1e-3, outer_lr=1e-3,
        fps_samples=32, coreset_size=64, device=device,
    )


def param_vec_oap(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])


def run_sda_instrumented(model_init, stream_x, seq_len, stride, adapt_buffer,
                         device, max_entries, tau_drift):
    """compare_baselines.run_sda 와 같은 동작에 계측만 더한다.

    첫 실행에서 ContAdapt 가 CPM 엔트리를 하나도 추가하지 않아(cpm_entries=1)
    이 팔이 실제로 적응했는지 알 수 없었다. 등록 횟수, 라우팅 유사도 s_max,
    그리고 ‖Δθ‖ 를 남겨 적응 여부를 판정할 수 있게 한다.
    """
    model = copy.deepcopy(model_init)
    before = param_vec_oap(model)

    n_reg = [0]
    original_register = model.cpm_bank.register

    def capped_register(*a, **k):
        if len(model.cpm_bank._bank) >= max_entries:
            return len(model.cpm_bank._bank) - 1
        n_reg[0] += 1
        return original_register(*a, **k)

    model.cpm_bank.register = capped_register

    stream_t = torch.from_numpy(stream_x.astype(np.float32)).to(device)
    results = model.detect_and_adapt(stream_t, window_size=seq_len,
                                     stride=stride, adapt_buffer=adapt_buffer)
    T = len(stream_x)
    scores = np.zeros(T, np.float32)
    for r in results:
        s = r["t"]; e = min(s + seq_len, T)
        scores[s:e] = np.maximum(scores[s:e], float(r["score"]))

    dtheta = float((param_vec_oap(model) - before).norm())
    rel = dtheta / float(before.norm() + 1e-12)
    smax = [r["s_max"] for r in results if r.get("s_max") is not None]
    tasks = len({r.get("task") for r in results})
    info = {
        "n_registrations": n_reg[0],
        "cpm_entries_final": len(model.cpm_bank._bank),
        "dtheta": dtheta, "dtheta_rel": rel,
        "tasks_seen": tasks,
        "smax_min": float(min(smax)) if smax else None,
        "smax_mean": float(np.mean(smax)) if smax else None,
        "tau_drift": tau_drift,
        # 등록이 0회이고 파라미터도 움직이지 않았으면 이 팔은 Freeze 와 같다.
        "adapted": bool(n_reg[0] > 0 or rel > 1e-4),
    }
    return scores, info


# ── 스트림 ────────────────────────────────────────────────────────────────────

def build_aba_stream(domain_map, target_dim, dom_a="smd", dom_b="msl"):
    """A → B → A. 복귀 구간은 첫 구간과 다른 데이터이고 이상을 포함한다.

    세 구간의 길이는 A 의 test 를 3등분한 값으로 맞춘다. B 가 더 길면 앞에서
    같은 길이만 잘라 쓴다(B 가 더 짧으면 B 전체를 쓰고 길이가 어긋난다).
    """
    A, B = domain_map[dom_a], domain_map[dom_b]
    seg = len(A.test) // 3
    parts = [
        (dom_a, pad(A.test[:seg],      target_dim), A.labels[:seg]),
        (dom_b, pad(B.test[:seg],      target_dim), B.labels[:seg]),
        (dom_a, pad(A.test[2 * seg:],  target_dim), A.labels[2 * seg:]),
    ]
    xs, ys, segs, cur = [], [], [], 0
    for name, x, y in parts:
        xs.append(x); ys.append(y)
        segs.append({"name": name, "start": cur, "end": cur + len(x)})
        cur += len(x)
    return (np.concatenate(xs).astype(np.float32),
            np.concatenate(ys).astype(int), segs)


# ── 평가 (표 5.3 과 동일 정의) ────────────────────────────────────────────────

def evaluate(scores, labels, segs):
    def _roll(sc, lb):
        r = rolling_stats(sc, lb, ROLL_WINDOW, ROLL_STEP, COLLAPSE_THRES)
        return {k: r[k] for k in ("count", "mean", "worst", "collapse", "below_random")}

    out = {
        "global_auroc": float(roc_auc_score(labels, scores))
        if labels.min() != labels.max() else None,
        "rolling_all": _roll(scores, labels),
        "per_segment": {},
    }
    for i, s in enumerate(segs):
        sl = slice(s["start"], s["end"])
        lb, sc = labels[sl], scores[sl]
        tag = f"T{i+1}_{s['name']}"
        out["per_segment"][tag] = {
            "n": int(len(lb)), "anom_rate": float(lb.mean()),
            "auroc": float(roc_auc_score(lb, sc)) if lb.min() != lb.max() else None,
            "rolling": _roll(sc, lb),
        }
    return out


# ── 외부 모델 ─────────────────────────────────────────────────────────────────

def make_windows(data, stride):
    idx = range(0, len(data) - SEQ_LEN + 1, stride)
    return np.stack([data[i:i + SEQ_LEN] for i in idx])


def score_external(model, stream_x, device):
    """윈도우 점수를 타임스텝 축으로 펼친다(on_autopilot 팔과 동일한 방식)."""
    model.eval()
    T = len(stream_x)
    Xw = make_windows(stream_x, STRIDE)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(Xw), 256):
            xb = torch.from_numpy(Xw[i:i + 256]).to(device)
            s = model.score(xb)
            chunks.append(s.detach().cpu().numpy() if torch.is_tensor(s)
                          else np.asarray(s))
    sw = np.concatenate(chunks)
    sc = np.zeros(T, np.float32)
    for i, st in enumerate(range(0, T - SEQ_LEN + 1, STRIDE)):
        if i >= len(sw):
            break
        e = min(st + SEQ_LEN, T)
        sc[st:e] = np.maximum(sc[st:e], sw[i])
    return sc


def param_vec(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])


def run_external(name, cls, train_fn, train_x, stream_x, segs, target_dim, device):
    """static 과 naive_ft 두 팔. naive_ft 는 T2 경계에서 미세조정한다."""
    print(f"\n  [{name}] 초기 학습 ({segs[0]['name'].upper()} train, "
          f"{EXT_EPOCHS_INIT} epochs) ...", flush=True)
    m = cls(target_dim, SEQ_LEN).to(device)
    train_fn(m, make_windows(train_x, 50), EXT_EPOCHS_INIT)
    sc_static = score_external(m, stream_x, device)

    # naive fine-tune: T2 구간 버퍼로 갱신한 뒤, 그 이후 구간만 새 모델로 점수를 낸다.
    b0, b1 = segs[1]["start"], segs[1]["end"]
    buf = make_windows(stream_x[b0:b1], STRIDE)[:EXT_FT_WINDOWS]
    print(f"  [{name}] T2 버퍼 {len(buf)} 윈도우로 미세조정 ({EXT_EPOCHS_FT} epochs) ...",
          flush=True)
    m_ft = copy.deepcopy(m)
    before = param_vec(m_ft)
    train_fn(m_ft, buf, EXT_EPOCHS_FT, lr=EXT_BATCH_LR)
    dtheta = float((param_vec(m_ft) - before).norm())
    rel = dtheta / float(before.norm() + 1e-12)

    sc_ft = sc_static.copy()
    sc_ft[b0:] = score_external(m_ft, stream_x, device)[b0:]
    dscore = float(np.abs(sc_ft[b0:] - sc_static[b0:]).mean())
    adapted = rel > 1e-4
    print(f"  [{name}] ‖Δθ‖={dtheta:.4f} (상대 {rel:.2e})  평균 점수변화={dscore:.6f}"
          + ("" if adapted else "   ** 적응 없음: 이 팔은 무효 **"))
    return sc_static, sc_ft, {"dtheta": dtheta, "dtheta_rel": rel,
                              "mean_score_shift": dscore, "adapted": adapted}


# ── 한 시드 ───────────────────────────────────────────────────────────────────

def reseed(seed: int, tag: int):
    """팔마다 난수 상태를 같은 자리로 되돌린다.

    되돌리지 않으면 앞 팔이 전역 RNG 를 소모한 만큼 뒤 팔의 시작 상태가 달라져,
    외부 모델(배치 셔플·드롭아웃이 torch 전역 RNG 를 쓴다)의 결과가 앞 팔의
    난수 소비량에 좌우된다. 실제로 그 탓에 TranAD 창별 평균이 실행마다
    0.745 / 0.746 처럼 흔들렸다. 팔 고유의 변동만 남기려면 여기서 끊어야 한다.
    """
    torch.manual_seed(seed * 1000 + tag)
    np.random.seed(seed * 1000 + tag)
    random.seed(seed * 1000 + tag)


def run_seed(seed, domain_map, target_dim, num_groups, args, device,
             dom_a="smd", dom_b="msl"):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    stream_x, stream_y, segs = build_aba_stream(domain_map, target_dim,
                                                dom_a, dom_b)
    print(f"\n  스트림: " + " → ".join(
        f"{s['name'].upper()}[{s['end']-s['start']}ts, "
        f"이상 {stream_y[s['start']:s['end']].mean():.3f}]" for s in segs))

    scores, meta = {}, {}

    # ── 제안 프레임워크 계열 ─────────────────────────────────────────────
    base = build_model(target_dim, num_groups, args, device)
    base_state = copy.deepcopy(base.state_dict())

    reseed(seed, 0)
    print(f"\n  [Offline Stage 1] fit_regime ({dom_a}, {dom_b}) ...", flush=True)
    pre = copy.deepcopy(base); pre.load_state_dict(copy.deepcopy(base_state))
    entry_map = offline_fit(pre, domain_map, [dom_a, dom_b], target_dim,
                            args.max_train_windows, args.stride, device)

    reseed(seed, 1)
    print("  [Freeze] ...", flush=True)
    fz = copy.deepcopy(pre)
    fz.cpm_bank._bank = [pre.cpm_bank._bank[entry_map[dom_a]]]
    scores["Freeze"] = run_freeze(fz, stream_x, args.seq_len, args.stride, device)

    reseed(seed, 2)
    print("  [ContAdapt] ...", flush=True)
    sda = copy.deepcopy(base); sda.load_state_dict(copy.deepcopy(base_state))
    first = pad(domain_map[dom_a].train, target_dim)
    n = min(args.max_train_windows * args.stride + args.seq_len, len(first))
    sda.fit_regime(torch.from_numpy(first[:n]).to(device),
                   regime_id=dom_a, warmup_stride=args.stride)
    sc_sda, info_sda = run_sda_instrumented(
        sda, stream_x, args.seq_len, args.stride, args.adapt_buffer,
        device, 3 * 2, args.tau_drift)
    scores["ContAdapt"] = sc_sda
    meta["ContAdapt"] = info_sda
    print(f"    등록 {info_sda['n_registrations']}회  "
          f"엔트리 {info_sda['cpm_entries_final']}  "
          f"상대 ‖Δθ‖={info_sda['dtheta_rel']:.3e}  "
          f"s_max min={info_sda['smax_min']}  (τ={args.tau_drift})"
          + ("" if info_sda["adapted"] else "   ** 적응 없음: Freeze 와 동일 **"))

    reseed(seed, 3)
    print("  [Ours] ...", flush=True)
    ours = copy.deepcopy(pre)
    sc, conv, trans = run_adaptive(
        ours, domain_map, entry_map, stream_x, target_dim,
        args.seq_len, args.stride, args.adapt_buffer, device,
        args.tau_drift, use_clean_stage2=True,
        stage2_outer=args.stage2_outer, swd_patience=args.swd_patience,
        label="ours")
    scores["Ours"] = sc
    meta["Ours"] = {"convergence": conv, "n_transitions": len(trans)}

    # ── 외부 공개 모델 ───────────────────────────────────────────────────
    train_x = pad(domain_map[dom_a].train, target_dim)
    for _k, (name, cls, fn) in enumerate((("USAD", USAD, train_usad),
                                          ("TranAD", TranAD, train_tranad))):
        reseed(seed, 10 + _k)
        s_st, s_ft, info = run_external(name, cls, fn, train_x, stream_x, segs,
                                        target_dim, device)
        scores[f"{name}-static"] = s_st
        scores[f"{name}-naiveFT"] = s_ft
        meta[f"{name}-naiveFT"] = info

    return {"segments": segs,
            "arms": {k: evaluate(v, stream_y, segs) for k, v in scores.items()},
            "meta": meta}


# ── main ──────────────────────────────────────────────────────────────────────

ARM_ORDER = ["USAD-static", "USAD-naiveFT", "TranAD-static", "TranAD-naiveFT",
             "Freeze", "ContAdapt", "Ours"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--data_path", default="./data")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stage2_outer", type=int, default=100,
                    help="논문 CID 스윕과 동일한 100. compare_baselines 기본값은 30이나 "
                         "그 값에서는 Ours 의 Stage 2 가 MSL 에서 수렴하지 못했다.")
    ap.add_argument("--repeats", type=int, default=1,
                    help="같은 시드로 몇 번 반복할지. 표 5.5 의 '동일 설정·동일 시드 "
                         "N회 반복' 과 같은 측정. 시드 간 분산이 아니라 실행 간 분산을 잰다.")
    ap.add_argument("--out", default="./results/appendix_aba_comparison.json")
    ap.add_argument("--dom_a", default="smd", help="복귀하는 영역 A")
    ap.add_argument("--dom_b", default="msl", help="중간에 끼는 영역 B")
    cli = ap.parse_args()

    device = torch.device(cli.device)
    args = make_args(cli.device, cli.stage2_outer)
    root = Path(cli.data_path)
    # 외부 모델 학습 함수는 자기 모듈의 DEVICE 를 쓴다. 두 계열이 같은 장치에
    # 있도록 맞춘다. 맞추지 않으면 배치만 mps 로 가고 가중치는 cpu 에 남는다.
    _ext.DEVICE = device

    print(f"도메인 적재 ({COMMON_CH}채널, 0패딩 없음): "
          f"{cli.dom_a.upper()} → {cli.dom_b.upper()} → {cli.dom_a.upper()} ...")
    domain_map = {n: load_domain(root, n) for n in (cli.dom_a, cli.dom_b)}
    domain_map = {n: select_channels(d, COMMON_CH, root) for n, d in domain_map.items()}
    target_dim = COMMON_CH
    num_groups = args.num_groups
    while target_dim % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    print(f"  target_dim={target_dim}  num_groups={num_groups}")

    t0 = time.time()
    per_seed = {}
    run_keys = []
    for s in cli.seeds:
        for rep in range(1, cli.repeats + 1):
            key = f"{s}#{rep}" if cli.repeats > 1 else str(s)
            print(f"\n{'='*70}\n시드 {s}" +
                  (f"  반복 {rep}/{cli.repeats}" if cli.repeats > 1 else "") +
                  f"\n{'='*70}")
            per_seed[key] = run_seed(s, domain_map, target_dim, num_groups,
                                     args, device, cli.dom_a, cli.dom_b)
            per_seed[key]["seed"] = s
            per_seed[key]["repeat"] = rep
            run_keys.append(key)

    # ── 요약 ─────────────────────────────────────────────────────────────
    def grab(key, arm, path):
        d = per_seed[key]["arms"][arm]
        for k in path:
            d = d[k]
        return d

    label = (f"{len(cli.seeds)}개 시드 × {cli.repeats}회 반복"
             if cli.repeats > 1 else f"{len(cli.seeds)}개 시드 평균")
    A, B = cli.dom_a.upper(), cli.dom_b.upper()
    print(f"\n{'='*104}")
    print(f"A → B → A  ({A} → {B} → {A} 복귀)   {label}")
    print(f"{'='*104}")
    hdr = (f"{'팔':<16}{'전역':>8}{'창별평균':>9}{'최악창':>8}{'무작위이하':>10}"
           f"{'  |':>3}{'T1(A)':>8}{'T2(B)':>8}{'T3(A복귀)':>10}{'T3무작위':>9}")
    print(hdr); print("-" * len(hdr))
    agg = {}
    for arm in ARM_ORDER:
        g  = [grab(s, arm, ["global_auroc"]) for s in run_keys]
        rm = [grab(s, arm, ["rolling_all", "mean"]) for s in run_keys]
        rw = [grab(s, arm, ["rolling_all", "worst"]) for s in run_keys]
        rb = [grab(s, arm, ["rolling_all", "below_random"]) for s in run_keys]
        t  = [[grab(s, arm, ["per_segment", f"T{i+1}_{per_seed[s]['segments'][i]['name']}",
                             "auroc"]) for s in run_keys] for i in range(3)]
        t3r = [grab(s, arm, ["per_segment",
                             f"T3_{per_seed[run_keys[0]]['segments'][2]['name']}",
                             "rolling", "mean"]) for s in run_keys]
        t2r = [grab(s, arm, ["per_segment",
                             f"T2_{per_seed[run_keys[0]]['segments'][1]['name']}",
                             "rolling", "mean"]) for s in run_keys]
        t3b = [grab(s, arm, ["per_segment",
                             f"T3_{per_seed[run_keys[0]]['segments'][2]['name']}",
                             "rolling", "below_random"]) for s in run_keys]
        f = lambda v: "   n/a" if v[0] is None else f"{np.mean(v):.3f}"
        print(f"{arm:<16}{f(g):>8}{f(rm):>9}{f(rw):>8}{np.mean(rb):>10.1f}"
              f"{'  |':>3}{f(t[0]):>8}{f(t[1]):>8}{f(t[2]):>10}{np.mean(t3b):>9.1f}")
        sd = lambda v: (float(np.std(np.asarray(v, dtype=float), ddof=1))
                        if len(v) > 1 and v[0] is not None else None)
        agg[arm] = {
            "global_auroc": None if g[0] is None else float(np.mean(g)),
            "window_mean": float(np.mean(rm)), "window_worst": float(np.mean(rw)),
            "below_random": float(np.mean(rb)),
            "T1": None if t[0][0] is None else float(np.mean(t[0])),
            "T2": None if t[1][0] is None else float(np.mean(t[1])),
            "T3": None if t[2][0] is None else float(np.mean(t[2])),
            "T3_below_random": float(np.mean(t3b)),
            "T2_window_mean": float(np.mean(t2r)),
            "T3_window_mean": float(np.mean(t3r)),
            "std": {"global_auroc": sd(g), "window_mean": sd(rm),
                    "T2_window_mean": sd(t2r), "T3_window_mean": sd(t3r)},
            "runs": {"global_auroc": [None if x is None else float(x) for x in g],
                     "window_mean": [float(x) for x in rm],
                     "T2_window_mean": [float(x) for x in t2r],
                     "T3_window_mean": [float(x) for x in t3r]},
        }

    # ── 실행 간 표준편차 (표 5.5 와 같은 측정) ───────────────────────────
    if len(run_keys) > 1:
        print(f"\n실행 간 표준편차  ({label})")
        h2 = (f"{'팔':<16}{'T2창별':>10}{'T3창별':>10}{'전체창별':>11}{'전역':>10}")
        print(h2); print("-" * len(h2))
        for arm in ARM_ORDER:
            s = agg[arm]["std"]
            cell = lambda v: "     n/a" if v is None else f"{v:.4f}"
            print(f"{arm:<16}{cell(s['T2_window_mean']):>10}"
                  f"{cell(s['T3_window_mean']):>10}"
                  f"{cell(s['window_mean']):>11}{cell(s['global_auroc']):>10}")
        print("\n오염 갱신이 분산을 늘렸는가  (오염팔 표준편차 − 청정팔 표준편차,")
        print("양수면 '오염을 막으면 재현성이 좋아진다'를 지지)")
        pairs = [("USAD-static", "USAD-naiveFT"),
                 ("TranAD-static", "TranAD-naiveFT"),
                 ("Ours", "ContAdapt")]
        for clean, dirty in pairs:
            if clean not in agg or dirty not in agg:
                continue
            bits = []
            for k, nm in [("T2_window_mean", "T2"), ("T3_window_mean", "T3"),
                          ("window_mean", "전체"), ("global_auroc", "전역")]:
                a, b = agg[dirty]["std"][k], agg[clean]["std"][k]
                bits.append("n/a" if a is None or b is None
                            else f"{nm} {a-b:+.4f}")
            print(f"   {dirty:<16} vs {clean:<16} " + "  ".join(bits))

    print("\n적응 계측 (각 팔이 실제로 움직였는가):")
    for s in run_keys:
        for arm, info in per_seed[s]["meta"].items():
            if "adapted" not in info:
                continue
            bits = [f"상대 ‖Δθ‖={info['dtheta_rel']:.2e}"]
            if "mean_score_shift" in info:          # 외부 모델 naive_ft
                bits.append(f"점수변화={info['mean_score_shift']:.6f}")
            if "n_registrations" in info:           # ContAdapt
                bits.append(f"등록={info['n_registrations']}회")
                bits.append(f"엔트리={info['cpm_entries_final']}")
                if info.get("smax_min") is not None:
                    bits.append(f"s_max최소={info['smax_min']:.3f}"
                                f"(τ={info['tau_drift']})")
            print(f"   런{s} {arm:<16} " + "  ".join(bits) + "  "
                  + ("OK" if info["adapted"] else "** 무효: 적응 없음 **"))

    out = {
        "experiment": "appendix_aba_comparison",
        "stream": (f"{cli.dom_a.upper()}(T1) → {cli.dom_b.upper()}(T2) → "
                   f"{cli.dom_a.upper()}(T3, 복귀·다른 구간)"),
        "note": ("TranAD/USAD 는 자체 인코더를 쓰며 용량을 맞추지 않았다. "
                 "구조가 다른 모델 간 비교이지 프로토콜만 분리한 통제 비교가 아니다."),
        "config": {"seeds": cli.seeds, "repeats": cli.repeats,
                   "dom_a": cli.dom_a, "dom_b": cli.dom_b,
                   "run_keys": run_keys, "common_channels": COMMON_CH,
                   "target_dim": target_dim, "num_groups": num_groups,
                   "seq_len": SEQ_LEN, "stride": STRIDE,
                   "rolling_window": ROLL_WINDOW, "rolling_step": ROLL_STEP,
                   "collapse_threshold": COLLAPSE_THRES,
                   "adapt_buffer": args.adapt_buffer,
                   "stage2_outer": args.stage2_outer, "tau_drift": args.tau_drift,
                   "ext_epochs_init": EXT_EPOCHS_INIT,
                   "ext_epochs_ft": EXT_EPOCHS_FT,
                   "ext_ft_windows": EXT_FT_WINDOWS},
        "aggregate": agg,
        "per_seed": per_seed,
    }
    os.makedirs("./results", exist_ok=True)
    p = cli.out
    with open(p, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n저장 → {p}\n소요 {(time.time()-t0)/60:.1f} 분")


if __name__ == "__main__":
    main()

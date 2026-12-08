"""
cid_pair_sweep.py
──────────────────────────────────────────────────────────────────────────────
임의의 (source → target) 도메인 쌍에 대해 CID 오염 스윕을 실행한다.

목적은 "효과가 나오는 쌍을 더 찾는 것"이 아니라, 식 (2)가 만드는 **사전 예측을
검증**하는 것이다:

    bias ∝ ‖∇_anomaly − ∇_clean‖

목표 도메인의 기울기 코사인(extra_test7_multidomain_gradient.json)이 낮을수록
(= 비유사도가 클수록) CID가 크게 나타나야 한다.

    SMD 0.199 · MSL 0.766  → CID 예측됨
    PSM 0.967 · HAI 0.9996 · SKAB 0.9998 → CID 없음 예측됨

따라서 결과가 어느 쪽으로 나오든 예측 검증으로서 의미가 있다. 효과가 나온 쌍만
보고하는 일이 없도록, 실행한 쌍은 전부 results/cid_pairs/ 에 남긴다.

사용:
    python3 cid_pair_sweep.py --source hai --target msl
    python3 cid_pair_sweep.py --source psm --target msl --seeds 42 123

구현은 run_experiments.run_crossdomain_contamination_sweep()에 정확히 맞춘다:
목표 도메인은 정규화된 train의 **분산 상위 dim개 채널**로 투영하고, 오염
스트림은 목표 η에 도달하도록 **복원추출로 이상 윈도우를 중복**시키며,
AUROC는 evaluate_results()와 동일하게 계산한다.
논문 설정: --outer-steps 100 --adapt-buffer 200 (use_llm=False).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

os.environ.setdefault("HF_MODEL_PATH", "./gpt2_model")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_experiments import (  # noqa: E402
    DATASETS, DEVICE, SEQ_LEN, STRIDE, WARMUP_STRIDE, SCORE_BATCH_SIZE,
    build_model,
)

ETA_LEVELS = [0.0, 0.05, 0.10, 0.14, 0.20, 0.30]
ADAPT_FRAC = 0.70
STAGE2_OUTER = 30
SWD_PATIENCE = 5
ADAPT_BUFFER = 200   # 원본: DATASET_HPS["smd"]["adapt_buffer"] = 200
OUT_DIR = "./results/cid_pairs"

# 도메인 이름 → data/ 하위 디렉터리
DATA_DIR = {"smd": "smd", "msl": "msl", "psm": "psm_flat",
            "hai": "hai_flat", "skab": "skab_flat"}
# Stage-1 학습에 쓸 최대 길이 (HAI처럼 매우 큰 도메인 대비)
MAX_TRAIN = 50_000


def load_and_norm(name):
    """run_experiments.load_dataset()과 동일한 정규화(std + 1e-8)."""
    base = f"./data/{DATA_DIR[name]}"
    train = np.load(f"{base}/train.npy").astype(np.float32)
    test = np.load(f"{base}/test.npy").astype(np.float32)
    lbls = np.load(f"{base}/labels.npy").astype(int)
    mean = train.mean(0, keepdims=True)
    std = train.std(0, keepdims=True) + 1e-8
    return (train - mean) / std, (test - mean) / std, lbls


def project_to_dim(train_n, test_n, dim):
    """채널 수를 모델 차원에 맞춘다.

    run_crossdomain_contamination_sweep()의 관례를 그대로 따른다:
    채널이 많으면 **정규화된 train의 분산 상위 `dim`개**를 고른다
    (앞에서 자르는 것이 아니다). 모자라면 zero-pad 한다.
    """
    c = train_n.shape[-1]
    if c == dim:
        return train_n, test_n
    if c > dim:
        top = np.argsort(train_n.var(0))[::-1][:dim]
        return (train_n[:, top].astype(np.float32),
                test_n[:, top].astype(np.float32))
    pad_tr = np.zeros((len(train_n), dim - c), dtype=train_n.dtype)
    pad_te = np.zeros((len(test_n), dim - c), dtype=test_n.dtype)
    return (np.concatenate([train_n, pad_tr], axis=-1),
            np.concatenate([test_n, pad_te], axis=-1))


def nonconstant(train_n):
    """학습 구간에서 변화하는 채널. float32 std 는 상수 채널에 반올림 잡음을
    남기므로 float64 로 판정한다."""
    return np.where(train_n.astype(np.float64).std(0) > 1e-6)[0]


def strict_project(src_train, src_test, tgt_train, tgt_test):
    """zero-pad 도 0분산 채널도 없이 두 도메인의 채널 수를 맞춘다.

    dim = min(양쪽의 비상수 채널 수), 각 도메인은 **자기** 학습 분산 상위 dim개를
    쓴다. num_groups 는 dim 의 2~8 범위 약수 중 가장 큰 값이며(모델은
    input_dim % num_groups == 0 을 요구한다), dim 이 소수라 약수가 없으면
    분산이 가장 낮은 채널을 하나씩 버린다.
    """
    a, b = nonconstant(src_train), nonconstant(tgt_train)
    dim = min(len(a), len(b))

    def groups(d):
        return next((g for g in range(8, 1, -1) if d % g == 0), None)

    while dim > 2 and groups(dim) is None:
        dim -= 1
    ng = groups(dim)

    def take(train_n, test_n, keep):
        top = np.sort(keep[np.argsort(train_n[:, keep].var(0))[::-1][:dim]])
        return (train_n[:, top].astype(np.float32),
                test_n[:, top].astype(np.float32), top)

    st, _, si = take(src_train, src_test, a)
    tt, te, ti = take(tgt_train, tgt_test, b)
    return st, tt, te, {"dim": int(dim), "num_groups": int(ng),
                        "src_nonconstant": int(len(a)), "tgt_nonconstant": int(len(b)),
                        "src_channels": si.tolist(), "tgt_channels": ti.tolist()}


def make_contaminated_stream(data, labels, target_eta, rng):
    """run_crossdomain_contamination_sweep()의 구현을 그대로 따른다.

    핵심: 이상 윈도우가 목표에 못 미치면 **복원추출로 중복**시켜 목표 η에
    도달한다(상한에서 자르지 않는다). actual_eta는 윈도우 비율이 아니라
    **타임스텝 비율**(stream_labels.mean())이다.
    """
    n_win = len(data) // SEQ_LEN
    windows = [data[i * SEQ_LEN:(i + 1) * SEQ_LEN] for i in range(n_win)]
    win_labels = [labels[i * SEQ_LEN:(i + 1) * SEQ_LEN] for i in range(n_win)]
    is_anom = np.array([bool(l.any()) for l in win_labels])
    norm_idx, anom_idx = np.where(~is_anom)[0], np.where(is_anom)[0]
    n_norm, n_anom = len(norm_idx), len(anom_idx)

    if target_eta == 0.0:
        sel_norm, sel_anom = list(norm_idx), []
        duplicated = False
    else:
        n_anom_t = max(1, round(target_eta * n_norm / max(1e-9, 1.0 - target_eta)))
        duplicated = bool(n_anom_t > n_anom)
        sel_anom = list(rng.choice(anom_idx, size=n_anom_t, replace=duplicated))
        sel_norm = list(norm_idx)

    all_idx = sorted(sel_norm + sel_anom)
    stream = np.concatenate([windows[i] for i in all_idx], axis=0).astype(np.float32)
    stream_labels = np.concatenate([win_labels[i] for i in all_idx], axis=0)
    act_eta = float(stream_labels.mean())          # 타임스텝 비율 (원본과 동일)
    return stream, act_eta, duplicated


def eval_auroc(model, data, labels):
    """run_experiments.scores_to_timestep / evaluate_results 와 동일하게 계산.

    주의: 미커버 구간의 초기값은 0이 아니라 **첫 윈도우 점수**이다.
    """
    x = torch.from_numpy(data.astype(np.float32)).to(DEVICE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.detect(x, stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
    scores = np.full(len(labels), res[0]["score"], dtype=float)
    for r in res:
        t, e = r["t"], min(r["t"] + SEQ_LEN, len(labels))
        scores[t:e] = np.maximum(scores[t:e], r["score"])
    return float(roc_auc_score(labels, scores))


def run_pair(source, target, seed, strict=False):
    dim = DATASETS[source]["input_dim"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    src_train, src_test, _ = load_and_norm(source)
    tgt_train, tgt_test, tgt_lbl = load_and_norm(target)
    strict_info = None
    if strict:
        # 0분산 채널도 zero-pad 도 없는 조건 (--strict_channels)
        src_train, tgt_train, tgt_test, strict_info = strict_project(
            src_train, src_test, tgt_train, tgt_test)
        dim = strict_info["dim"]
    else:
        # 출발 도메인은 모델 규격 그 자체이므로 채널 선택이 필요 없다
        # (HAI만 79→80 zero-pad).
        src_train, _ = project_to_dim(src_train, src_test, dim)
        # 목표 도메인은 **정규화된 train의 분산 상위 dim개 채널**로 투영한다
        # (원본 run_crossdomain_contamination_sweep()의 top-38 방식과 동일).
        tgt_train, tgt_test = project_to_dim(tgt_train, tgt_test, dim)

    print(f"\n[{source}→{target}] seed={seed}  model dim={dim}"
          + (f"  groups={strict_info['num_groups']}  [strict: non-constant "
             f"{source} {strict_info['src_nonconstant']}, "
             f"{target} {strict_info['tgt_nonconstant']}]" if strict else ""))
    if len(src_train) > MAX_TRAIN:
        idx = np.linspace(0, len(src_train) - 1, MAX_TRAIN, dtype=int)
        src_train = src_train[idx]

    alen = int(len(tgt_test) * ADAPT_FRAC)
    adapt, adapt_lbl = tgt_test[:alen], tgt_lbl[:alen]
    hold, hold_lbl = tgt_test[alen:], tgt_lbl[alen:]
    nat_eta = float(adapt_lbl.mean())
    print(f"  src train {src_train.shape} | adapt {adapt.shape} nat_eta={nat_eta:.3f}"
          f" | holdout {hold.shape} anom={hold_lbl.mean():.3f}")

    print("  [Stage 1] fit_regime on source clean data ...")
    cfg_backup = DATASETS[source]
    if strict:   # build_model 은 DATASETS 에서 차원을 읽는다
        DATASETS[source] = {"input_dim": dim, "num_groups": strict_info["num_groups"]}
    try:
        base = build_model(source, use_llm=False, outer_steps=STAGE2_OUTER,
                           seed=seed, key_mode="stats")
    finally:
        DATASETS[source] = cfg_backup
    base.fit_regime(torch.from_numpy(src_train).to(DEVICE),
                    regime_id=source.upper(), warmup_stride=WARMUP_STRIDE)

    x_clean = torch.from_numpy(tgt_train).to(DEVICE)
    out = {}
    for eta in ETA_LEVELS:
        t0 = time.time()
        stream, act, dup = make_contaminated_stream(adapt, adapt_lbl, eta, rng)

        x_stream = torch.from_numpy(stream).to(DEVICE)

        # (a) 3-stage: 내부 루프는 확인된 정상 데이터만 본다.
        #     오염 스트림은 외부(Wasserstein) 루프만 관찰한다.
        m3 = copy.deepcopy(base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m3.validate_regime(
                normal_data=x_clean,
                real_data=x_stream,
                regime_id=f"{target}_3stage",
                val_stride=STRIDE,
                swd_patience=SWD_PATIENCE,
                swd_eps=1e-3,
                max_outer_steps=STAGE2_OUTER,
            )
        a3 = eval_auroc(m3, hold, hold_lbl)

        # (b) continuous: 오염된 스트림에서 온라인으로 탐지기를 갱신한다
        #     (CID 무방비). extra_test2 / 논문 실행과 동일한 경로.
        mc = copy.deepcopy(base)
        bank_before = len(mc.cpm_bank)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cont_res = mc.detect_and_adapt(
                x_stream,
                window_size=SEQ_LEN,
                stride=STRIDE,
                adapt_buffer=ADAPT_BUFFER,
                score_batch_size=SCORE_BATCH_SIZE,
            )
        # ── 계측: 연속팔이 실제로 적응했는지 ─────────────────────────────
        # 적응이 0회면 이 팔은 사실상 frozen이고, 그 Δ는 CID에 대해
        # 아무것도 말해주지 않는다. 그런 점은 결과에서 무효로 표시한다.
        bank_after = len(mc.cpm_bank)
        n_adapt = bank_after - bank_before
        tasks_seen = len({r.get("task") for r in (cont_res or [])})
        smax = [r.get("s_max", 1.0) for r in (cont_res or [])]
        ac = eval_auroc(mc, hold, hold_lbl)

        valid = n_adapt > 0
        out[f"{eta:.2f}"] = {
            "eta_target": eta, "eta_actual": act, "anom_windows_duplicated": dup,
            "auroc_3stage": a3, "auroc_continuous": ac,
            "delta_cont_minus_3stage": ac - a3,
            # 계측
            "cont_n_adaptations": n_adapt,
            "cont_tasks_seen": tasks_seen,
            "cont_smax_mean": (sum(smax) / len(smax)) if smax else None,
            "cont_smax_min": min(smax) if smax else None,
            "valid_cid_comparison": valid,
        }
        flag = "  <dup anom windows>" if dup else ""
        if not valid:
            flag += "  ** INVALID: continuous arm never adapted (=frozen) **"
        print(f"    eta={eta:>5.0%} (actual {act:>5.1%}) "
              f"3stage={a3:.4f}  cont={ac:.4f}  delta={ac - a3:+.4f}"
              f"  adapts={n_adapt} smax_min={min(smax) if smax else float('nan'):.3f}"
              f"  [{time.time() - t0:.0f}s]{flag}")
        del m3, mc
    return {"source": source, "target": target, "seed": seed,
            "model_dim": dim, "natural_eta_adapt": nat_eta,
            "strict_channels": strict_info, "results": out}


def main():
    global STAGE2_OUTER, ADAPT_BUFFER, ETA_LEVELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=list(DATASETS))
    ap.add_argument("--target", required=True, choices=list(DATASETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--outer-steps", type=int, default=STAGE2_OUTER,
                    help="모델의 outer_steps. run_experiments.py 기본값은 100, "
                         "이 스크립트 기본값은 30. 연속팔의 적응 깊이를 좌우한다.")
    ap.add_argument("--adapt-buffer", type=int, default=ADAPT_BUFFER,
                    help="detect_and_adapt의 드리프트 누적 임계. run_cid_extra.py는 150.")
    ap.add_argument("--tag", default="", help="출력 파일명 접미사")
    ap.add_argument("--repeats", type=int, default=1,
                    help="각 시드를 N회 반복 실행한다. 시드 분산과 "
                         "실행 분산(비결정성)을 분리하기 위한 것.")
    ap.add_argument("--strict_channels", action="store_true",
                    help="0분산 채널도 zero-pad 도 없이 차원을 맞춘다: "
                         "dim = min(양쪽의 비상수 채널 수), 각 도메인은 자기 분산 상위 dim개.")
    ap.add_argument("--eta", type=float, nargs="+", default=None,
                    help="오염 수준을 직접 지정한다 (기본 0 .05 .10 .14 .20 .30). "
                         "스모크 테스트용.")
    args = ap.parse_args()

    STAGE2_OUTER = args.outer_steps
    ADAPT_BUFFER = args.adapt_buffer
    if args.eta is not None:
        ETA_LEVELS = list(args.eta)
    print(f"[cfg] outer_steps={STAGE2_OUTER}  adapt_buffer={ADAPT_BUFFER}"
          f"  eta={ETA_LEVELS}  strict_channels={args.strict_channels}")

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    runs = []
    for s in args.seeds:
        for rep in range(1, args.repeats + 1):
            print(f"\n{'='*60}\n  seed={s}  repeat {rep}/{args.repeats}\n{'='*60}")
            r = run_pair(args.source, args.target, s, strict=args.strict_channels)
            # 같은 시드를 여러 번 돌릴 때 키가 겹치지 않도록 표식을 붙인다
            r["run_key"] = f"{s}#{rep}" if args.repeats > 1 else str(s)
            r["repeat"] = rep
            runs.append(r)
    payload = {
        "experiment": "cid_pair_sweep",
        "note": ("Pre-registered test of Eq.(2): CID magnitude should scale with "
                 "gradient dissimilarity of the TARGET domain. Reported "
                 "regardless of outcome."),
        "source": args.source, "target": args.target,
        "seeds": args.seeds,
        "config": {"outer_steps": STAGE2_OUTER, "adapt_buffer": ADAPT_BUFFER,
                   "eta_levels": ETA_LEVELS, "adapt_frac": ADAPT_FRAC,
                   "strict_channels": args.strict_channels,
                   # build_model(..., use_llm=False) 이 스크립트의 모든 경로에서 고정
                   "use_llm": False},
        "repeats": args.repeats,
        "per_seed": {r["run_key"]: r for r in runs},
        "total_time_min": (time.time() - t0) / 60,
    }
    suffix = f"_{args.tag}" if args.tag else ""
    path = f"{OUT_DIR}/{args.source}_to_{args.target}{suffix}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"\nSaved: {path}   ({payload['total_time_min']:.1f} min)")


if __name__ == "__main__":
    main()

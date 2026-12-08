"""
run_experiments.py — Full experiment suite for On-autoPilot paper.

Runs experiments A/B/C/D as specified in revision_plan.md:
  A: Main performance comparison (MSL, SMD) — Table 1
  B: FFT spectrum + reconstruction error analysis — Table 3 + Figure synergy.png
  C: CPM drift detection + key generation ablation — Table 4
  D: Ablation study — Table 2

Datasets available:
  MSL  (55-channel) — complete
  SMD  (38-channel) — complete
  SMAP — test.npy is corrupted (= labels), skipped
  SWaT — directory missing, skipped

Usage:
  export HF_MODEL_PATH=./gpt2_model
  python run_experiments.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from copy import deepcopy
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

os.environ.setdefault("HF_MODEL_PATH", "./gpt2_model")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from on_autopilot import OnAutoPilot
from on_autopilot.models import PromptModule
from analysis import (
    fft_spectrum_analysis,
    reconstruction_error_analysis,
    drift_detection_accuracy,
    key_generation_ablation,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Set SEEDS = [42, 43, 44] for full 3-seed reproducibility (slower).
# Single seed (42) gives representative numbers; add seeds later if desired.
SEEDS = [42]
SEQ_LEN = 100
STRIDE = 10
WARMUP_STRIDE = 50
OUTER_STEPS = 100
ADAPT_BUFFER = 150
SCORE_BATCH_SIZE = 128

DATASETS = {
    "msl": {"input_dim": 55, "num_groups": 5},
    "smd": {"input_dim": 38, "num_groups": 2},
    "psm": {"input_dim": 25, "num_groups": 5},
    "skab": {"input_dim": 8, "num_groups": 2},
    "hai": {"input_dim": 80, "num_groups": 8},  # 79 sensors + 1 zero-pad → 80/8=10 per group
}

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()
print(f"[Config] Device: {DEVICE}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(dataset: str) -> tuple:
    base = os.path.join("./data", dataset.lower())
    train = np.load(os.path.join(base, "train.npy")).astype(np.float32)
    test  = np.load(os.path.join(base, "test.npy")).astype(np.float32)
    labels = np.load(os.path.join(base, "labels.npy"))

    if test.ndim != 2:
        raise ValueError(f"[{dataset}] test.npy shape {test.shape} is not 2D — skipping.")

    labels = labels.astype(int)
    mean = train.mean(0, keepdims=True)
    std  = train.std(0, keepdims=True) + 1e-8
    train = (train - mean) / std
    test  = (test  - mean) / std

    print(f"[{dataset.upper()}] train={train.shape} test={test.shape} "
          f"anomaly_rate={labels.mean():.3f}")
    return train, test, labels


def load_psm() -> tuple:
    """Load PSM (Pooled Server Metrics) from CSV files.
    Returns normalised (train, test, labels) as float32 numpy arrays.
    """
    import csv
    base = "./data/psm"

    def _read_csv_features(path: str, skip_col0: bool = True) -> np.ndarray:
        with open(path) as f:
            r = csv.reader(f)
            next(r)  # header
            rows = list(r)
        start = 1 if skip_col0 else 0
        data = []
        for row in rows:
            vals = []
            for v in row[start:]:
                try:
                    vals.append(float(v) if v.strip() else 0.0)
                except ValueError:
                    vals.append(0.0)
            data.append(vals)
        return np.array(data, dtype=np.float32)

    train  = _read_csv_features(os.path.join(base, "train.csv"))        # (132481, 25)
    test   = _read_csv_features(os.path.join(base, "test.csv"))         # (87841,  25)

    with open(os.path.join(base, "test_label.csv")) as f:
        r = csv.reader(f); next(r)
        labels = np.array([int(float(row[1])) for row in r], dtype=int)  # (87841,)

    # Normalize with train stats
    mu  = train.mean(0, keepdims=True)
    sig = train.std(0, keepdims=True) + 1e-8
    train = (train - mu) / sig
    test  = (test  - mu) / sig

    print(f"[PSM] train={train.shape} test={test.shape} "
          f"anomaly_rate={labels.mean():.3f}")
    return train, test, labels


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _point_adjust(preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    adjusted = preds.copy()
    in_anomaly = False
    seg_start = 0
    for i, label in enumerate(labels):
        if label == 1 and not in_anomaly:
            in_anomaly = True
            seg_start = i
        elif label == 0 and in_anomaly:
            if adjusted[seg_start:i].any():
                adjusted[seg_start:i] = 1
            in_anomaly = False
    if in_anomaly and adjusted[seg_start:].any():
        adjusted[seg_start:] = 1
    return adjusted


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple:
    thresholds = np.percentile(scores, np.linspace(80, 99.9, 200))
    best_f1, best_thr = 0.0, thresholds[0]
    for thr in thresholds:
        preds = _point_adjust((scores >= thr).astype(int), labels)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_f1, best_thr


def scores_to_timestep(results: list, n_timesteps: int, seq_len: int) -> np.ndarray:
    scores_raw = np.array([r["score"] for r in results])
    ts_scores = np.full(n_timesteps, scores_raw[0])
    for r in results:
        t = r["t"]
        end = min(t + seq_len, n_timesteps)
        ts_scores[t:end] = np.maximum(ts_scores[t:end], r["score"])
    return ts_scores


def evaluate_results(results: list, labels: np.ndarray, seq_len: int) -> dict:
    ts_scores = scores_to_timestep(results, len(labels), seq_len)
    auroc = roc_auc_score(labels, ts_scores)
    ap    = average_precision_score(labels, ts_scores)
    f1, thr = best_f1_threshold(ts_scores, labels)
    return {"auroc": auroc, "ap": ap, "f1": f1, "threshold": float(thr)}


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

# Dataset-specific hyperparameters to reduce false drift in noisy datasets.
# MSL has high sensor noise → tau_drift raised to 0.80 and adapt_buffer doubled
# to prevent spurious self-tuning triggers during inference (~7x speedup on MSL).
DATASET_HPS = {
    "msl": {"tau_drift": 0.80, "adapt_buffer": 500},
    "smd": {"tau_drift": 0.65, "adapt_buffer": 200},
}


def build_model(dataset: str, use_llm: bool = True, outer_steps: int = OUTER_STEPS,
                seed: int = 42, tau_drift: Optional[float] = None,
                use_moment: bool = False, use_hf_amp: bool = False,
                lambda_hf: float = 0.5,
                key_mode: str = "stats",  # "stats"=raw-signal fingerprint (paper method); "fps"=INR-latent baseline
                scl_weight: float = 1.0,
                swd_space: str = "latent") -> OnAutoPilot:
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = DATASETS[dataset]
    hps = DATASET_HPS.get(dataset, {})
    if tau_drift is None:
        tau_drift = hps.get("tau_drift", 0.65)

    return OnAutoPilot(
        input_dim=cfg["input_dim"],
        seq_len=SEQ_LEN,
        llm_hidden=128,
        use_llm=use_llm,
        num_groups=cfg["num_groups"],
        tau_drift=tau_drift,
        lambda_score=0.5,
        fps_samples=32,
        coreset_size=64,
        inner_lr=1e-3,
        outer_lr=1e-3,
        inner_steps=5,
        outer_steps=outer_steps,
        use_moment=use_moment,
        use_hf_amp=use_hf_amp,
        lambda_hf=lambda_hf,
        key_mode=key_mode,
        scl_weight=scl_weight,
        swd_space=swd_space,
        device=DEVICE,
    )


def warmup(model: OnAutoPilot, train_data: np.ndarray) -> None:
    """
    C2 Training Mode: fit on confirmed-normal training data.
    Runs STE once on clean data, registers one CPM bank entry.
    No anomaly contamination possible — training data is operator-confirmed normal.
    """
    n_win = max(1, (len(train_data) - SEQ_LEN) // WARMUP_STRIDE + 1)
    print(f"  [Warm-up] {len(train_data)} ts → {n_win} windows (stride={WARMUP_STRIDE})")
    x_train = torch.from_numpy(train_data).to(DEVICE)
    model.fit_regime(x_train, regime_id="initial", warmup_stride=WARMUP_STRIDE)
    print(f"  [Warm-up] CPM bank size: {len(model.cpm_bank)}")


def validate(model: OnAutoPilot, train_data: np.ndarray, test_data: np.ndarray,
             val_frac: float = 0.2,
             swd_patience: int = 5, swd_eps: float = 1e-3,
             max_outer_steps: int = 100) -> dict:
    """
    C2 Validation Mode: calibrate augmentation using first val_frac of test data.

    Inner loop uses clean train_data (no contamination).
    Outer loop uses the first val_frac of test_data (real mixed stream) to
    minimise SWD(Z_clean ∪ Z_aug, Z_real), stopping when SWD converges.

    Parameters
    ----------
    val_frac        : fraction of test_data to use as real deployment stream
    swd_patience    : outer evaluations without improvement before stopping
    swd_eps         : SWD improvement threshold
    max_outer_steps : safety cap
    """
    val_size = int(len(test_data) * val_frac)
    if val_size < model.seq_len * 2:
        print(f"  [Validate] SKIP — not enough data ({val_size} ts)")
        return {}
    x_normal = torch.from_numpy(train_data).to(DEVICE)
    x_real   = torch.from_numpy(test_data[:val_size]).to(DEVICE)
    print(f"  [Validate] real stream: first {val_size} ts ({val_frac*100:.0f}% of test)")
    return model.validate_regime(
        normal_data=x_normal,
        real_data=x_real,
        regime_id="validate",
        val_stride=STRIDE,
        swd_patience=swd_patience,
        swd_eps=swd_eps,
        max_outer_steps=max_outer_steps,
    )


def run_inference(model: OnAutoPilot, test_data: np.ndarray,
                  adapt_buffer: int = ADAPT_BUFFER) -> list:
    """
    C2 Inference Mode: frozen model, routes each window to the most similar
    CPM prototype. No self-tuning during inference.
    adapt_buffer param kept for API compatibility but is unused in detect().
    """
    x_stream = torch.from_numpy(test_data).to(DEVICE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.detect(x_stream, stride=STRIDE,
                            score_batch_size=SCORE_BATCH_SIZE)


# ---------------------------------------------------------------------------
# Experiment A: Main performance comparison
# ---------------------------------------------------------------------------

def experiment_a():
    print("\n" + "="*70)
    print("EXPERIMENT A: Main Performance (Table 1)")
    print("="*70)

    all_metrics = {}

    for dataset in DATASETS:
        try:
            train_data, test_data, labels = load_dataset(dataset)
        except ValueError as e:
            print(f"  Skipping {dataset}: {e}")
            continue

        ds_adapt_buffer = DATASET_HPS.get(dataset, {}).get("adapt_buffer", ADAPT_BUFFER)
        seed_metrics = []
        for seed in SEEDS:
            print(f"\n  [{dataset.upper()}] seed={seed}")
            t0 = time.time()

            model = build_model(dataset, use_llm=True, outer_steps=OUTER_STEPS, seed=seed)
            warmup(model, train_data)
            results = run_inference(model, test_data, adapt_buffer=ds_adapt_buffer)
            metrics = evaluate_results(results, labels, SEQ_LEN)
            metrics["cpm_bank_entries"] = len(model.cpm_bank)
            metrics["runtime_sec"] = time.time() - t0
            metrics["seed"] = seed
            seed_metrics.append(metrics)

            print(f"  AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  "
                  f"AP={metrics['ap']:.4f}  bank={metrics['cpm_bank_entries']}  "
                  f"time={metrics['runtime_sec']:.0f}s")

            fname = os.path.join(RESULTS_DIR, f"{dataset}_main_seed{seed}.json")
            with open(fname, "w") as f:
                json.dump({**metrics, "dataset": dataset,
                           "config": "full_model",
                           "timestamp": datetime.now().isoformat()}, f, indent=2)

        # Aggregate over seeds
        if seed_metrics:
            aurocs = [m["auroc"] for m in seed_metrics]
            f1s   = [m["f1"]    for m in seed_metrics]
            aps   = [m["ap"]    for m in seed_metrics]
            summary = {
                "dataset": dataset, "config": "full_model",
                "auroc_mean": float(np.mean(aurocs)), "auroc_std": float(np.std(aurocs)),
                "f1_mean":    float(np.mean(f1s)),    "f1_std":    float(np.std(f1s)),
                "ap_mean":    float(np.mean(aps)),    "ap_std":    float(np.std(aps)),
                "seeds": SEEDS, "timestamp": datetime.now().isoformat(),
            }
            all_metrics[dataset] = summary
            fname = os.path.join(RESULTS_DIR, f"{dataset}_main_summary.json")
            with open(fname, "w") as f:
                json.dump(summary, f, indent=2)

            print(f"\n  [{dataset.upper()}] Summary: "
                  f"AUROC={summary['auroc_mean']:.4f}±{summary['auroc_std']:.4f}  "
                  f"F1={summary['f1_mean']:.4f}±{summary['f1_std']:.4f}")

    return all_metrics


# ---------------------------------------------------------------------------
# Experiment D: Ablation Study (Table 2) — run on MSL, seed=42
# ---------------------------------------------------------------------------

def experiment_d():
    print("\n" + "="*70)
    print("EXPERIMENT D: Ablation Study (Table 2) — MSL")
    print("="*70)

    dataset = "msl"
    try:
        train_data, test_data, labels = load_dataset(dataset)
    except ValueError as e:
        print(f"  Skipping: {e}")
        return {}

    ablation_configs = [
        {"name": "Full model",         "use_llm": True,  "outer_steps": OUTER_STEPS},
        {"name": "w/o LLM encoder",    "use_llm": False, "outer_steps": OUTER_STEPS},
        {"name": "w/o Self-Tuning",    "use_llm": True,  "outer_steps": 0},
        {"name": "CPM cold-start",     "use_llm": True,  "outer_steps": OUTER_STEPS,
         "cold_start": True},
    ]

    ds_adapt_buffer = DATASET_HPS.get(dataset, {}).get("adapt_buffer", ADAPT_BUFFER)
    ablation_results = {}
    for cfg in ablation_configs:
        name = cfg["name"]
        print(f"\n  [{name}]")
        t0 = time.time()

        model = build_model(dataset, use_llm=cfg["use_llm"],
                            outer_steps=cfg["outer_steps"], seed=42)

        if cfg.get("cold_start"):
            original_retrieve = model.cpm_bank.retrieve_latest_theta
            model.cpm_bank.retrieve_latest_theta = lambda: None
            print("  (cold-start: warm-start disabled)")

        warmup(model, train_data)
        results = run_inference(model, test_data, adapt_buffer=ds_adapt_buffer)
        metrics = evaluate_results(results, labels, SEQ_LEN)
        metrics["runtime_sec"] = time.time() - t0

        if cfg.get("cold_start"):
            model.cpm_bank.retrieve_latest_theta = original_retrieve

        print(f"  AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  "
              f"AP={metrics['ap']:.4f}  time={metrics['runtime_sec']:.0f}s")

        ablation_results[name] = metrics

    # Save
    fname = os.path.join(RESULTS_DIR, "msl_ablation.json")
    with open(fname, "w") as f:
        json.dump({k: {**v, "config": k, "dataset": dataset,
                       "timestamp": datetime.now().isoformat()}
                   for k, v in ablation_results.items()}, f, indent=2)

    # Print Table 2
    print("\n  === Ablation Summary (Table 2) ===")
    print(f"  {'Config':<28} {'AUROC':>8} {'F1':>8} {'AP':>8}")
    print("  " + "-"*55)
    for name, m in ablation_results.items():
        print(f"  {name:<28} {m['auroc']:>8.4f} {m['f1']:>8.4f} {m['ap']:>8.4f}")

    return ablation_results


# ---------------------------------------------------------------------------
# Experiment D-SMD: Ablation Study on SMD (validates algorithm on clean dataset)
# ---------------------------------------------------------------------------

def experiment_d_smd():
    """
    Run the 4-config ablation on SMD to verify that the algorithmic components
    matter on the dataset where the model achieves strong performance (AUROC ~0.95).
    Uses ABLATION_STRIDE=50 (vs main STRIDE=10) to reduce inference cost per config.
    """
    print("\n" + "="*70)
    print("EXPERIMENT D-SMD: Ablation Study (Table 2) — SMD")
    print("="*70)

    ABLATION_STRIDE = 50   # faster than STRIDE=10 for ablation; ~560 windows vs 2838

    dataset = "smd"
    try:
        train_data, test_data, labels = load_dataset(dataset)
    except ValueError as e:
        print(f"  Skipping: {e}")
        return {}

    ablation_configs = [
        {"name": "Full model",      "use_llm": True,  "outer_steps": 30},
        {"name": "w/o LLM encoder", "use_llm": False, "outer_steps": 30},
        {"name": "w/o Self-Tuning", "use_llm": True,  "outer_steps": 0},
        {"name": "CPM cold-start",  "use_llm": True,  "outer_steps": 30,
         "cold_start": True},
    ]

    ds_adapt_buffer = DATASET_HPS.get(dataset, {}).get("adapt_buffer", ADAPT_BUFFER)
    ablation_results = {}

    for cfg in ablation_configs:
        name = cfg["name"]
        print(f"\n  [{name}]")
        t0 = time.time()

        model = build_model(dataset, use_llm=cfg["use_llm"],
                            outer_steps=cfg["outer_steps"], seed=42)

        if cfg.get("cold_start"):
            original_retrieve = model.cpm_bank.retrieve_latest_theta
            model.cpm_bank.retrieve_latest_theta = lambda: None
            print("  (cold-start: warm-start disabled)")

        warmup(model, train_data)
        x_stream = torch.from_numpy(test_data).to(DEVICE)
        results = model.detect(x_stream, stride=ABLATION_STRIDE,
                               score_batch_size=SCORE_BATCH_SIZE)
        metrics = evaluate_results(results, labels, SEQ_LEN)
        metrics["runtime_sec"] = time.time() - t0

        if cfg.get("cold_start"):
            model.cpm_bank.retrieve_latest_theta = original_retrieve

        print(f"  AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  "
              f"AP={metrics['ap']:.4f}  time={metrics['runtime_sec']:.0f}s")

        ablation_results[name] = metrics

    # Save
    fname = os.path.join(RESULTS_DIR, "smd_ablation.json")
    with open(fname, "w") as f:
        json.dump({k: {**v, "config": k, "dataset": dataset,
                       "timestamp": datetime.now().isoformat()}
                   for k, v in ablation_results.items()}, f, indent=2)

    # Print Table
    print("\n  === SMD Ablation Summary ===")
    print(f"  {'Config':<28} {'AUROC':>8} {'F1':>8} {'AP':>8}")
    print("  " + "-"*55)
    for name, m in ablation_results.items():
        print(f"  {name:<28} {m['auroc']:>8.4f} {m['f1']:>8.4f} {m['ap']:>8.4f}")

    return ablation_results


# ---------------------------------------------------------------------------
# Experiment B: FFT + Reconstruction Error Analysis (Table 3 + synergy.png)
# ---------------------------------------------------------------------------

def experiment_b(model_msl: Optional[OnAutoPilot] = None):
    print("\n" + "="*70)
    print("EXPERIMENT B: C1 Validation — FFT & Reconstruction Error (Table 3)")
    print("="*70)

    dataset = "msl"
    try:
        train_data, test_data, labels = load_dataset(dataset)
    except ValueError as e:
        print(f"  Skipping: {e}")
        return {}

    # Use pre-trained model or build+warmup a fresh one
    if model_msl is None:
        print("  Building fresh model for MSL (seed=42)...")
        model_msl = build_model(dataset, seed=42)
        warmup(model_msl, train_data)

    # Build sliding windows, split by anomaly label
    T = len(test_data)
    windows, win_labels = [], []
    for i in range(0, T - SEQ_LEN + 1, SEQ_LEN):
        windows.append(test_data[i:i + SEQ_LEN])
        win_labels.append(int(labels[i:i + SEQ_LEN].max()))

    x_all = torch.from_numpy(np.stack(windows)).float()
    win_labels = np.array(win_labels)
    x_normal  = x_all[win_labels == 0]
    x_anomaly = x_all[win_labels == 1]

    print(f"  Normal windows: {len(x_normal)}, Anomaly windows: {len(x_anomaly)}")

    if len(x_anomaly) == 0:
        print("  WARNING: no anomaly windows found. Skipping B.")
        return {}

    # Cap to 500 windows each for speed
    cap = 500
    if len(x_normal)  > cap: x_normal  = x_normal[:cap]
    if len(x_anomaly) > cap: x_anomaly = x_anomaly[:cap]

    fft_results  = fft_spectrum_analysis(model_msl, x_normal, x_anomaly)
    recon_results = reconstruction_error_analysis(model_msl, x_normal, x_anomaly)

    # Save raw numbers
    np.save(os.path.join(RESULTS_DIR, "fft_results.npy"), fft_results)
    np.save(os.path.join(RESULTS_DIR, "recon_errors_llm_inr_normal.npy"),
            recon_results["errors_llm_inr_normal"])
    np.save(os.path.join(RESULTS_DIR, "recon_errors_llm_inr_anomaly.npy"),
            recon_results["errors_llm_inr_anomaly"])
    np.save(os.path.join(RESULTS_DIR, "recon_errors_inr_only_normal.npy"),
            recon_results["errors_inr_only_normal"])
    np.save(os.path.join(RESULTS_DIR, "recon_errors_inr_only_anomaly.npy"),
            recon_results["errors_inr_only_anomaly"])

    # Save JSON summary
    fft_json = {k: float(v) for k, v in fft_results.items()}
    recon_json = {
        "overlap_llm_inr": float(recon_results["overlap_llm_inr"]),
        "overlap_inr_only": float(recon_results["overlap_inr_only"]),
    }
    with open(os.path.join(RESULTS_DIR, "msl_fft_analysis.json"), "w") as f:
        json.dump({**fft_json, **recon_json,
                   "dataset": dataset, "timestamp": datetime.now().isoformat()}, f, indent=2)

    # Generate synergy.png
    _generate_synergy_figure(recon_results)

    print(f"\n  [Table 3 Summary]")
    print(f"  LLM+INR  R_HF ratio : {fft_results['llm_inr_hf_ratio']:.2f}×")
    print(f"  INR only R_HF ratio : {fft_results['inr_only_hf_ratio']:.2f}×")
    print(f"  LLM+INR  recon gap  : {fft_results['llm_inr_gap_sigma']:.2f}σ")
    print(f"  INR only recon gap  : {fft_results['inr_only_gap_sigma']:.2f}σ")
    print(f"  LLM+INR  overlap    : {recon_results['overlap_llm_inr']:.4f}")
    print(f"  INR only overlap    : {recon_results['overlap_inr_only']:.4f}")

    return {"fft": fft_results, "recon": recon_results}


def experiment_b_smd(model_smd: Optional[OnAutoPilot] = None):
    """
    FFT + reconstruction error analysis on SMD.
    SMD has high AUROC (~0.95) so its error distributions should show
    clearer LLM amplification / INR rejection than MSL.
    """
    print("\n" + "="*70)
    print("EXPERIMENT B-SMD: C1 Validation — FFT & Reconstruction Error (SMD)")
    print("="*70)

    dataset = "smd"
    try:
        train_data, test_data, labels = load_dataset(dataset)
    except ValueError as e:
        print(f"  Skipping: {e}")
        return {}

    if model_smd is None:
        print("  Building fresh model for SMD (seed=42)...")
        model_smd = build_model(dataset, seed=42)
        warmup(model_smd, train_data)

    T = len(test_data)
    windows, win_labels = [], []
    for i in range(0, T - SEQ_LEN + 1, SEQ_LEN):
        windows.append(test_data[i:i + SEQ_LEN])
        win_labels.append(int(labels[i:i + SEQ_LEN].max()))

    x_all = torch.from_numpy(np.stack(windows)).float()
    win_labels = np.array(win_labels)
    x_normal  = x_all[win_labels == 0]
    x_anomaly = x_all[win_labels == 1]

    print(f"  Normal windows: {len(x_normal)}, Anomaly windows: {len(x_anomaly)}")

    if len(x_anomaly) == 0:
        print("  WARNING: no anomaly windows found. Skipping B-SMD.")
        return {}

    cap = 500
    if len(x_normal)  > cap: x_normal  = x_normal[:cap]
    if len(x_anomaly) > cap: x_anomaly = x_anomaly[:cap]

    fft_results   = fft_spectrum_analysis(model_smd, x_normal, x_anomaly)
    recon_results = reconstruction_error_analysis(model_smd, x_normal, x_anomaly)

    fft_json = {k: float(v) for k, v in fft_results.items()}
    recon_json = {
        "overlap_llm_inr":  float(recon_results["overlap_llm_inr"]),
        "overlap_inr_only": float(recon_results["overlap_inr_only"]),
    }
    with open(os.path.join(RESULTS_DIR, "smd_fft_analysis.json"), "w") as f:
        json.dump({**fft_json, **recon_json,
                   "dataset": dataset, "timestamp": datetime.now().isoformat()}, f, indent=2)

    _generate_synergy_figure(recon_results,
                             save_path=os.path.join(RESULTS_DIR, "synergy_smd.png"))

    print(f"\n  [SMD Table 3 Summary]")
    print(f"  LLM+INR  R_HF ratio : {fft_results['llm_inr_hf_ratio']:.2f}×")
    print(f"  INR only R_HF ratio : {fft_results['inr_only_hf_ratio']:.2f}×")
    print(f"  LLM+INR  recon gap  : {fft_results['llm_inr_gap_sigma']:.2f}σ")
    print(f"  INR only recon gap  : {fft_results['inr_only_gap_sigma']:.2f}σ")
    print(f"  LLM+INR  overlap    : {recon_results['overlap_llm_inr']:.4f}")
    print(f"  INR only overlap    : {recon_results['overlap_inr_only']:.4f}")

    return {"fft": fft_results, "recon": recon_results}


def _generate_synergy_figure(
    recon_results: dict,
    save_path: Optional[str] = None,
) -> None:
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "synergy.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde
    except ImportError:
        print("  [synergy.png] matplotlib/scipy not found — skipping figure generation.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    configs = [
        ("INR only (w/o LLM)",
         recon_results["errors_inr_only_normal"],
         recon_results["errors_inr_only_anomaly"], axes[0]),
        ("LLM + INR (Ours)",
         recon_results["errors_llm_inr_normal"],
         recon_results["errors_llm_inr_anomaly"], axes[1]),
    ]

    for title, data_n, data_a, ax in configs:
        for data, label, color in [
            (data_n, "Normal",  "steelblue"),
            (data_a, "Anomaly", "tomato"),
        ]:
            if len(data) < 2:
                continue
            xs = np.linspace(data.min(), data.max(), 300)
            try:
                kde = gaussian_kde(data)
                ax.plot(xs, kde(xs), label=label, color=color, linewidth=2)
                ax.fill_between(xs, kde(xs), alpha=0.15, color=color)
            except Exception:
                ax.hist(data, bins=30, label=label, color=color, alpha=0.4, density=True)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.set_xlabel("Reconstruction Error")
        ax.set_ylabel("Density")

    plt.suptitle("Reconstruction Error Distribution: INR-only vs LLM+INR", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [synergy.png] Saved → {save_path}")


# ---------------------------------------------------------------------------
# Experiment C: CPM Drift Detection (Table 4)
# ---------------------------------------------------------------------------

def experiment_c(model_msl: Optional[OnAutoPilot] = None):
    print("\n" + "="*70)
    print("EXPERIMENT C: C2 Validation — CPM Drift Detection (Table 4)")
    print("="*70)

    dataset = "msl"
    try:
        train_data, test_data, labels = load_dataset(dataset)
    except ValueError as e:
        print(f"  Skipping: {e}")
        return {}

    if model_msl is None:
        print("  Building fresh model for MSL (seed=42)...")
        model_msl = build_model(dataset, seed=42)
        warmup(model_msl, train_data)

    T = len(test_data)

    # True boundaries: MSL anomaly segments define natural regime transitions.
    # We use the START of each contiguous anomaly block as a boundary.
    true_boundaries = _find_anomaly_segment_starts(labels)
    # Limit to first 10 boundaries to keep evaluation tractable
    true_boundaries = true_boundaries[:10]
    print(f"  True boundaries (anomaly starts): {true_boundaries[:10]}")

    x_stream = torch.from_numpy(test_data.astype(np.float32))

    # Full CPM evaluation
    print("\n  [Full CPM drift detection]")
    drift_metrics = drift_detection_accuracy(
        model_msl, x_stream, true_boundaries,
        window_size=SEQ_LEN, stride=STRIDE, tolerance=100,
        adapt_buffer=ADAPT_BUFFER,
    )

    # Key generation ablation (task-split by anomaly boundaries)
    print("\n  [Key generation ablation: FPS vs Mean vs Random]")
    # Build per-task windows from contiguous segments
    boundaries_with_ends = sorted(true_boundaries)
    segment_ends = boundaries_with_ends[1:] + [T]
    x_by_task = []
    prev = 0
    for b in boundaries_with_ends + [T]:
        seg = test_data[prev:b]
        if len(seg) >= SEQ_LEN:
            wins = [seg[i:i+SEQ_LEN] for i in range(0, len(seg)-SEQ_LEN+1, SEQ_LEN)]
            if wins:
                x_by_task.append(torch.from_numpy(np.stack(wins).astype(np.float32)))
        prev = b

    if len(x_by_task) >= 2:
        key_results = key_generation_ablation(
            model_msl, x_by_task, true_boundaries,
            window_size=SEQ_LEN, tolerance=100, adapt_buffer=ADAPT_BUFFER,
        )
    else:
        print("  Not enough task segments for key ablation, skipping.")
        key_results = {}

    # Save results
    with open(os.path.join(RESULTS_DIR, "msl_drift_detection.json"), "w") as f:
        json.dump({
            "full_cpm": drift_metrics,
            "key_ablation": {k: v for k, v in key_results.items()
                             if isinstance(v, dict)
                             and all(isinstance(x, (int, float)) for x in v.values())},
            "true_boundaries": true_boundaries,
            "dataset": dataset,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2, default=float)

    return {"drift": drift_metrics, "key_ablation": key_results}


def _find_anomaly_segment_starts(labels: np.ndarray) -> List[int]:
    starts = []
    in_anom = False
    for i, v in enumerate(labels):
        if v == 1 and not in_anom:
            starts.append(i)
            in_anom = True
        elif v == 0:
            in_anom = False
    return starts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("On-autoPilot — Full Experiment Suite")
    print(f"  Device   : {DEVICE}")
    print(f"  Seeds    : {SEEDS}")
    print(f"  Datasets : {list(DATASETS.keys())} (SMAP/SWaT skipped)")
    print(f"  Results  : {RESULTS_DIR}/")
    print("=" * 70)

    t_start = time.time()

    # ---- A: Main performance -----------------------------------------------
    a_results = experiment_a()

    # ---- D: Ablation (cheaper than B/C, run after A) -----------------------
    d_results = experiment_d()

    # ---- Build MSL model once for B + C (seed=42) --------------------------
    print("\n  Building MSL model (seed=42) for B/C analysis...")
    train_data, test_data, labels = load_dataset("msl")
    model_msl = build_model("msl", seed=42)
    warmup(model_msl, train_data)

    # ---- B: FFT / synergy analysis -----------------------------------------
    b_results = experiment_b(model_msl=model_msl)

    # ---- C: CPM drift detection --------------------------------------------
    c_results = experiment_c(model_msl=model_msl)

    # ---- Final summary table -----------------------------------------------
    total_time = time.time() - t_start
    print("\n" + "="*70)
    print("FINAL SUMMARY FOR PAPER")
    print("="*70)

    print("\n[Table 1 — Main Performance]")
    print(f"  {'Dataset':<8} {'AUROC':>12} {'F1':>12} {'AP':>12}")
    print("  " + "-"*48)
    for ds, m in a_results.items():
        print(f"  {ds.upper():<8} "
              f"{m['auroc_mean']:.4f}±{m['auroc_std']:.4f}  "
              f"{m['f1_mean']:.4f}±{m['f1_std']:.4f}  "
              f"{m['ap_mean']:.4f}±{m['ap_std']:.4f}")

    if d_results:
        print("\n[Table 2 — Ablation Study (MSL)]")
        print(f"  {'Config':<28} {'AUROC':>8} {'F1':>8}")
        print("  " + "-"*46)
        for name, m in d_results.items():
            print(f"  {name:<28} {m['auroc']:>8.4f} {m['f1']:>8.4f}")

    if b_results.get("fft"):
        fft = b_results["fft"]
        print("\n[Table 3 — FFT Analysis (MSL)]")
        print(f"  {'Configuration':<25} {'R_HF (×)':>10} {'Gap (σ)':>10}")
        print("  " + "-"*47)
        for label, key in [("INR only (no LLM)", "inr_only"),
                            ("LLM + INR (ours)",  "llm_inr")]:
            hf  = fft.get(f"{key}_hf_ratio", float("nan"))
            gap = fft.get(f"{key}_gap_sigma", float("nan"))
            marker = " ← Ours" if key == "llm_inr" else ""
            print(f"  {label:<25} {hf:>10.2f} {gap:>10.2f}{marker}")

    if c_results.get("drift"):
        d = c_results["drift"]
        print("\n[Table 4 — CPM Drift Detection (MSL)]")
        print(f"  Full CPM (FPS): P={d['precision']:.3f}  R={d['recall']:.3f}  "
              f"F1={d['f1']:.3f}  lag={d['mean_delay']:.1f}")
        if c_results.get("key_ablation"):
            for strat, res in c_results["key_ablation"].items():
                if isinstance(res, dict):
                    print(f"  {strat:<22}: F1={res['f1']:.3f}  "
                          f"P={res['precision']:.3f}  R={res['recall']:.3f}")

    print(f"\n  Total experiment time: {total_time/60:.1f} min")
    print(f"  All results saved in: {RESULTS_DIR}/")
    print("  synergy.png location:", os.path.join(RESULTS_DIR, "synergy.png"))


# ---------------------------------------------------------------------------
# Quick focused run: SMD ablation + FFT analysis only (~30–40 min on MPS)
# ---------------------------------------------------------------------------

def run_smd_quick():
    """
    Fast targeted run for SMD only:
      1. SMD main performance (seed=42)               — validates AUROC ~0.95
      2. SMD ablation (Table 2)                       — validates each component
      3. SMD FFT / reconstruction-error analysis      — validates C1 claim
    Skips MSL entirely. Total estimated time on MPS: ~35–45 min.
    """
    print("=" * 70)
    print("On-autoPilot — SMD Quick Validation Run")
    print(f"  Device   : {DEVICE}")
    print(f"  Datasets : SMD only")
    print(f"  Results  : {RESULTS_DIR}/")
    print("=" * 70)

    t_start = time.time()

    # ---- SMD main performance (single seed) --------------------------------
    print("\n[1/4] SMD main performance — 3-stage C2 (seed=42)")
    train_data, test_data, labels = load_dataset("smd")
    t0 = time.time()
    model_smd = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS, seed=42)

    # Stage 1: Training mode (inner loop only on clean normal data)
    print("  Stage 1/3 — Training mode (inner loop, clean data)")
    warmup(model_smd, train_data)

    # Stage 2: Validation mode (inner+outer, augmentation calibration)
    print("  Stage 2/3 — Validation mode (inner+outer, SWD convergence)")
    conv = validate(model_smd, train_data, test_data,
                    val_frac=0.2, swd_patience=5, swd_eps=1e-3, max_outer_steps=100)
    swd_msg = (f"converged={conv.get('converged')}  "
               f"SWD={conv['swd_history'][-1]:.4f}  steps={conv.get('steps')}"
               if conv.get("swd_history") else "skipped")
    print(f"  {swd_msg}")

    # Stage 3: Inference mode (frozen model, CPM routing)
    print("  Stage 3/3 — Inference mode (frozen)")
    results = run_inference(model_smd, test_data,
                            adapt_buffer=DATASET_HPS["smd"]["adapt_buffer"])
    metrics = evaluate_results(results, labels, SEQ_LEN)
    print(f"  AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  "
          f"AP={metrics['ap']:.4f}  time={time.time()-t0:.0f}s")

    # ---- SMD ablation -------------------------------------------------------
    print("\n[2/4] SMD ablation study")
    d_smd = experiment_d_smd()

    # ---- SMD FFT / reconstruction-error analysis ----------------------------
    print("\n[3/4] SMD C1 validation (FFT + reconstruction)")
    b_smd = experiment_b_smd(model_smd=model_smd)

    print("\n[4/4] Done")

    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("SMD QUICK RUN — FINAL SUMMARY")
    print("=" * 70)
    print(f"\n  Main: AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}")

    if d_smd:
        print("\n  Ablation (SMD):")
        print(f"  {'Config':<28} {'AUROC':>8} {'F1':>8}")
        for name, m in d_smd.items():
            print(f"  {name:<28} {m['auroc']:>8.4f} {m['f1']:>8.4f}")

    if b_smd.get("fft"):
        fft = b_smd["fft"]
        print("\n  FFT Analysis (SMD):")
        print(f"  INR only  — R_HF: {fft['inr_only_hf_ratio']:.3f}×  "
              f"Recon gap: {fft['inr_only_gap_sigma']:.2f}σ")
        print(f"  LLM+INR   — R_HF: {fft['llm_inr_hf_ratio']:.3f}×  "
              f"Recon gap: {fft['llm_inr_gap_sigma']:.2f}σ")
        if b_smd.get("recon"):
            rc = b_smd["recon"]
            print(f"  Bhattacharyya overlap  LLM+INR : {rc['overlap_llm_inr']:.4f}")
            print(f"  Bhattacharyya overlap  INR only: {rc['overlap_inr_only']:.4f}")

    print(f"\n  Total time: {total_time/60:.1f} min")
    print(f"  Results saved in: {RESULTS_DIR}/")


def _compute_hfamp_r_hf(model, x_normal, x_anomaly, cutoff_frac=0.3):
    """
    Compute high-frequency power ratio for GPT-2 + HFAmplifierHead output.
    Returns (r_hf_normal_mean, r_hf_anomaly_mean, ratio).
    """
    from on_autopilot.analysis import compute_high_freq_power_ratio
    device = model.device
    model.eval()
    with torch.no_grad():
        # GPT-2 output
        z_enc_n = model.llm_encoder(x_normal.to(device))   # (N, W, D)
        z_enc_a = model.llm_encoder(x_anomaly.to(device))  # (M, W, D)
        # Apply HFAmplifierHead
        if model.hf_amplifier is not None:
            z_enc_n = model.hf_amplifier(z_enc_n)
            z_enc_a = model.hf_amplifier(z_enc_a)
        # Flatten (N, W*D) and compute R_HF
        z_n = z_enc_n.reshape(len(x_normal), -1).cpu().numpy()
        z_a = z_enc_a.reshape(len(x_anomaly), -1).cpu().numpy()
    rHF_n = compute_high_freq_power_ratio(z_n, cutoff_frac)
    rHF_a = compute_high_freq_power_ratio(z_a, cutoff_frac)
    ratio = float(rHF_a.mean() / (rHF_n.mean() + 1e-9))
    return float(rHF_n.mean()), float(rHF_a.mean()), ratio


def run_smd_hfamp():
    """
    GPT-2 + HFAmplifierHead validation on SMD.

    Compares against the GPT-2 only baseline (AUROC=0.9503, R_HF=1.00×):
      1. 3-stage C2 with HFAmp      — AUROC / F1 / AP
      2. FFT analysis                — R_HF: raw / GPT-2 / GPT-2+HFAmp
      3. Quick ablation              — Full(HFAmp) vs w/o HFAmp vs w/o STE vs cold-start

    Expected time: ~42-45 min on MPS.
    """
    print("=" * 70)
    print("On-autoPilot — GPT-2 + HFAmplifierHead Validation (SMD)")
    print(f"  Device   : {DEVICE}")
    print(f"  Baseline : AUROC=0.9503  F1=0.8210  R_HF(GPT-2)=1.00×")
    print("=" * 70)

    t_start = time.time()
    train_data, test_data, labels = load_dataset("smd")

    # -------------------------------------------------------------------------
    # [1/3] 3-stage C2 with GPT-2 + HFAmp
    # -------------------------------------------------------------------------
    print("\n[1/3] SMD 3-stage with GPT-2 + HFAmp (seed=42)")
    t0 = time.time()
    model_hfamp = build_model("smd", use_llm=True, use_hf_amp=True,
                              lambda_hf=0.5, outer_steps=OUTER_STEPS, seed=42)

    print("  Stage 1/3 — Training mode (inner loop, HFAmp)")
    warmup(model_hfamp, train_data)

    print("  Stage 2/3 — Validation mode (SWD convergence, HFAmp)")
    conv = validate(model_hfamp, train_data, test_data,
                    val_frac=0.2, swd_patience=5, swd_eps=1e-3, max_outer_steps=100)
    swd_msg = (f"converged={conv.get('converged')}  "
               f"SWD={conv['swd_history'][-1]:.4f}  steps={conv.get('steps')}"
               if conv.get("swd_history") else "skipped")
    print(f"  {swd_msg}")

    print("  Stage 3/3 — Inference mode (frozen, HFAmp)")
    results = run_inference(model_hfamp, test_data,
                            adapt_buffer=DATASET_HPS["smd"]["adapt_buffer"])
    metrics_hfamp = evaluate_results(results, labels, SEQ_LEN)
    t1 = time.time() - t0
    print(f"  AUROC={metrics_hfamp['auroc']:.4f}  F1={metrics_hfamp['f1']:.4f}  "
          f"AP={metrics_hfamp['ap']:.4f}  time={t1:.0f}s")

    # -------------------------------------------------------------------------
    # [2/3] FFT analysis: raw / GPT-2 / GPT-2+HFAmp R_HF comparison
    # -------------------------------------------------------------------------
    print("\n[2/3] FFT R_HF Analysis — raw / GPT-2 / GPT-2+HFAmp")
    T = len(test_data)
    windows, win_labels = [], []
    for i in range(0, T - SEQ_LEN + 1, SEQ_LEN):
        windows.append(test_data[i:i + SEQ_LEN])
        win_labels.append(int(labels[i:i + SEQ_LEN].max()))
    x_all = torch.from_numpy(np.stack(windows)).float()
    win_labels = np.array(win_labels)
    x_normal  = x_all[win_labels == 0][:500]
    x_anomaly = x_all[win_labels == 1][:500]
    print(f"  Normal: {len(x_normal)}  Anomaly: {len(x_anomaly)}")

    from on_autopilot.analysis import fft_spectrum_analysis, compute_high_freq_power_ratio

    # Baseline: GPT-2 only R_HF (use model without HFAmp)
    model_base = build_model("smd", use_llm=True, use_hf_amp=False,
                             outer_steps=5, seed=42)
    warmup(model_base, train_data)
    fft_base = fft_spectrum_analysis(model_base, x_normal, x_anomaly)
    # support both old keys (raw_inr_hf_ratio) and new keys (inr_only_hf_ratio)
    r_hf_raw  = fft_base.get("inr_only_hf_ratio", fft_base.get("raw_inr_hf_ratio", 1.0))
    r_hf_gpt2 = fft_base.get("llm_inr_hf_ratio", 1.0)

    # GPT-2 + HFAmp R_HF
    _, _, r_hf_hfamp = _compute_hfamp_r_hf(model_hfamp, x_normal, x_anomaly)

    print(f"\n  {'Configuration':<30} {'R_HF (anom/norm)':>18}")
    print("  " + "-" * 50)
    print(f"  {'Raw input + INR':<30} {r_hf_raw:>17.2f}×")
    print(f"  {'GPT-2 + INR':<30} {r_hf_gpt2:>17.2f}×")
    print(f"  {'GPT-2 + HFAmp + INR (Ours)':<30} {r_hf_hfamp:>17.2f}×  ← target: > {r_hf_raw:.2f}×")

    # -------------------------------------------------------------------------
    # [3/3] Quick ablation: HFAmp contribution
    # -------------------------------------------------------------------------
    print("\n[3/3] Quick ablation — HFAmp contribution (STRIDE=50)")
    ABLATION_STRIDE = 50
    ablation_configs = [
        {"name": "GPT-2 + HFAmp (Full)",  "use_llm": True,  "use_hf_amp": True,  "outer_steps": 30},
        {"name": "GPT-2 only (baseline)", "use_llm": True,  "use_hf_amp": False, "outer_steps": 30},
        {"name": "w/o Self-Tuning+HFAmp", "use_llm": True,  "use_hf_amp": True,  "outer_steps": 0},
        {"name": "CPM cold-start+HFAmp",  "use_llm": True,  "use_hf_amp": True,  "outer_steps": 30,
         "cold_start": True},
    ]
    ablation_results = {}
    for cfg in ablation_configs:
        name = cfg["name"]
        print(f"\n  [{name}]")
        ta = time.time()
        m = build_model("smd", use_llm=cfg["use_llm"], use_hf_amp=cfg["use_hf_amp"],
                        lambda_hf=0.5, outer_steps=cfg["outer_steps"], seed=42)
        if cfg.get("cold_start"):
            orig = m.cpm_bank.retrieve_latest_theta
            m.cpm_bank.retrieve_latest_theta = lambda: None
            print("  (cold-start)")
        warmup(m, train_data)
        x_stream = torch.from_numpy(test_data).to(DEVICE)
        res = m.detect(x_stream, stride=ABLATION_STRIDE,
                       score_batch_size=SCORE_BATCH_SIZE)
        mets = evaluate_results(res, labels, SEQ_LEN)
        mets["runtime_sec"] = time.time() - ta
        if cfg.get("cold_start"):
            m.cpm_bank.retrieve_latest_theta = orig
        print(f"  AUROC={mets['auroc']:.4f}  F1={mets['f1']:.4f}  "
              f"AP={mets['ap']:.4f}  time={mets['runtime_sec']:.0f}s")
        ablation_results[name] = mets

    # -------------------------------------------------------------------------
    # Save + Final summary
    # -------------------------------------------------------------------------
    total_time = time.time() - t_start

    with open(os.path.join(RESULTS_DIR, "smd_hfamp_results.json"), "w") as f:
        json.dump({
            "main": {k: float(v) for k, v in metrics_hfamp.items()},
            "r_hf": {"raw": r_hf_raw, "gpt2": r_hf_gpt2, "hfamp": r_hf_hfamp},
            "ablation": {k: {m: float(v) for m, v in vals.items()}
                         for k, vals in ablation_results.items()},
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("GPT-2 + HFAmp — FINAL SUMMARY (SMD)")
    print("=" * 70)
    print(f"\n  [Main Performance]")
    print(f"  {'':30} {'AUROC':>8} {'F1':>8} {'AP':>8}")
    print(f"  {'GPT-2 only (baseline)':<30} {'0.9503':>8} {'0.8210':>8} {'0.5610':>8}")
    print(f"  {'GPT-2 + HFAmp (Ours)':<30} {metrics_hfamp['auroc']:>8.4f} "
          f"{metrics_hfamp['f1']:>8.4f} {metrics_hfamp['ap']:>8.4f}")
    delta = metrics_hfamp['auroc'] - 0.9503
    print(f"  AUROC delta: {delta:+.4f}  ({'↑ improved' if delta > 0 else '↓ degraded' if delta < -0.002 else '≈ same'})")

    print(f"\n  [R_HF Analysis]")
    print(f"  Raw input      : {r_hf_raw:.2f}×")
    print(f"  GPT-2          : {r_hf_gpt2:.2f}×")
    print(f"  GPT-2 + HFAmp  : {r_hf_hfamp:.2f}×  ← should be > {r_hf_raw:.2f}×")

    print(f"\n  [Ablation]")
    print(f"  {'Config':<30} {'AUROC':>8} {'F1':>8}")
    for name, m in ablation_results.items():
        print(f"  {name:<30} {m['auroc']:>8.4f} {m['f1']:>8.4f}")

    print(f"\n  Total time: {total_time/60:.1f} min")
    print(f"  Results: {RESULTS_DIR}/smd_hfamp_results.json")


def run_smd_multiregime():
    """
    C2 Multi-Regime Validation on SMD.

    SMD is naturally partitioned into 3 distribution-shifted segments
    (corresponding to different server machine groups):

      T1 (0~9493):   anomaly_rate=0.0%   — baseline "Spec A"  (clean regime)
      T2 (9493~18986): anomaly_rate=16.4% — drifted "Spec B"  (largest shift: Δμ=0.24)
      T3 (18986~28479): anomaly_rate=12.0% — drifted "Spec C"

    Experiment:
      1. Fit on T1 train  → store θ1 in CPM
      2. Detect T1 test   → AUROC_T1
      3. Drift T1→T2 detected (cosine sim drops below τ_drift)
      4. Adapt cold-start vs warm-start on T2 train across multiple step budgets
      5. Detect T2 test   → AUROC_T2 (cold vs warm)
      6. Fit on T2 train  → store θ2 in CPM
      7. Adapt to T3      → AUROC_T3 (cold vs warm)

    Key measurement: warm-start reaches peak AUROC with fewer adaptation steps
    than cold-start, validating C2's warm-start claim.
    """
    print("=" * 70)
    print("On-autoPilot — C2 Multi-Regime Validation (SMD)")
    print("  T1→T2: Δmean=0.239, Δstd=0.344  (largest spec shift)")
    print("  T2→T3: Δmean=0.102, Δstd=0.178")
    print("=" * 70)

    t_start = time.time()
    train_full, test_full, labels_full = load_dataset("smd")

    # -------------------------------------------------------------------------
    # Split into 3 regimes
    # -------------------------------------------------------------------------
    N = len(train_full)
    T = N // 3                          # ~9493 timesteps per regime
    splits = {
        "T1": (0,     T),
        "T2": (T,   2*T),
        "T3": (2*T,   N),
    }
    train_segs = {k: train_full[s:e] for k, (s, e) in splits.items()}
    test_segs  = {k: test_full[s:e]  for k, (s, e) in splits.items()}
    label_segs = {k: labels_full[s:e] for k, (s, e) in splits.items()}

    for k in splits:
        ar = label_segs[k].mean()
        n  = len(train_segs[k])
        print(f"  {k}: {n} train ts, anomaly_rate={ar:.3f}")
    print()

    # Outer-step budgets for convergence curve
    STEP_BUDGETS = [5, 10, 20, 30, 50]

    # -------------------------------------------------------------------------
    # Phase 1: Fit on T1 (no anomalies → clean warm-up)
    # -------------------------------------------------------------------------
    print("[Phase 1] Fitting T1 (Spec A, clean regime)...")
    model_t1 = build_model("smd", use_llm=True, outer_steps=50, seed=42)
    warmup(model_t1, train_segs["T1"])
    conv_t1 = validate(model_t1, train_segs["T1"], test_segs["T1"],
                       val_frac=0.5, swd_patience=5, max_outer_steps=50)
    print(f"  SWD converged={conv_t1.get('converged')}  steps={conv_t1.get('steps')}")

    res_t1 = run_inference(model_t1, test_segs["T1"])
    met_t1 = evaluate_results(res_t1, label_segs["T1"], SEQ_LEN)
    print(f"  T1 AUROC={met_t1['auroc']:.4f}  F1={met_t1['f1']:.4f}")

    # Save θ1 for warm-start
    theta1 = model_t1.self_tuning_engine.snapshot_theta(model_t1.inr, model_t1.weight_predictor)
    print(f"  θ1 saved for warm-start")

    # -------------------------------------------------------------------------
    # Phase 2: Adapt to T2 — cold-start vs warm-start convergence curve
    # -------------------------------------------------------------------------
    print("\n[Phase 2] T1→T2 regime shift — cold-start vs warm-start")
    print(f"  Step budgets: {STEP_BUDGETS}")
    results_t2 = {"cold": {}, "warm": {}}

    for init, theta_init in [("cold", None), ("warm", theta1)]:
        print(f"\n  [{init}-start]")
        for n_steps in STEP_BUDGETS:
            m = build_model("smd", use_llm=True, outer_steps=n_steps, seed=42,
                            tau_drift=DATASET_HPS["smd"]["tau_drift"])
            if theta_init is not None:
                # Warm-start: load θ1
                m.inr.load_state_dict(theta_init["inr"], strict=False)
                m.weight_predictor.load_state_dict(theta_init["weight_pred"], strict=False)
            # Adapt on T2 training data (re-fit from θ)
            x_t2_train = torch.from_numpy(train_segs["T2"]).to(DEVICE)
            t0 = time.time()
            m.fit_regime(x_t2_train, regime_id=f"regime_T2_{init}",
                         warmup_stride=WARMUP_STRIDE)
            res = run_inference(m, test_segs["T2"])
            met = evaluate_results(res, label_segs["T2"], SEQ_LEN)
            met["runtime_sec"] = time.time() - t0
            met["steps"] = n_steps
            results_t2[init][n_steps] = met
            print(f"    steps={n_steps:>3}  AUROC={met['auroc']:.4f}  "
                  f"F1={met['f1']:.4f}  time={met['runtime_sec']:.0f}s")

    # -------------------------------------------------------------------------
    # Phase 3: Full-budget T2 fit → store θ2 → adapt to T3
    # -------------------------------------------------------------------------
    print("\n[Phase 3] Full T2 fit → T3 adaptation")
    model_t2 = build_model("smd", use_llm=True, outer_steps=50, seed=42)
    # warm-start from θ1
    model_t2.inr.load_state_dict(theta1["inr"], strict=False)
    model_t2.weight_predictor.load_state_dict(theta1["weight_pred"], strict=False)
    warmup(model_t2, train_segs["T2"])
    conv_t2 = validate(model_t2, train_segs["T2"], test_segs["T2"],
                       val_frac=0.5, swd_patience=5, max_outer_steps=50)
    print(f"  T2 SWD converged={conv_t2.get('converged')}  steps={conv_t2.get('steps')}")

    res_t2_full = run_inference(model_t2, test_segs["T2"])
    met_t2_full = evaluate_results(res_t2_full, label_segs["T2"], SEQ_LEN)
    print(f"  T2(full) AUROC={met_t2_full['auroc']:.4f}  F1={met_t2_full['f1']:.4f}")

    theta2 = model_t2.self_tuning_engine.snapshot_theta(model_t2.inr, model_t2.weight_predictor)
    print(f"  θ2 saved for warm-start")

    results_t3 = {"cold": {}, "warm": {}}
    print(f"\n  T2→T3 — cold vs warm-start")
    for init, theta_init in [("cold", None), ("warm", theta2)]:
        print(f"  [{init}-start]")
        for n_steps in STEP_BUDGETS:
            m = build_model("smd", use_llm=True, outer_steps=n_steps, seed=42)
            if theta_init is not None:
                m.inr.load_state_dict(theta_init["inr"], strict=False)
                m.weight_predictor.load_state_dict(theta_init["weight_pred"], strict=False)
            x_t3_train = torch.from_numpy(train_segs["T3"]).to(DEVICE)
            t0 = time.time()
            m.fit_regime(x_t3_train, regime_id=f"regime_T3_{init}",
                         warmup_stride=WARMUP_STRIDE)
            res = run_inference(m, test_segs["T3"])
            met = evaluate_results(res, label_segs["T3"], SEQ_LEN)
            met["runtime_sec"] = time.time() - t0
            met["steps"] = n_steps
            results_t3[init][n_steps] = met
            print(f"    steps={n_steps:>3}  AUROC={met['auroc']:.4f}  "
                  f"F1={met['f1']:.4f}  time={met['runtime_sec']:.0f}s")

    # -------------------------------------------------------------------------
    # Save & Summary
    # -------------------------------------------------------------------------
    total_time = time.time() - t_start

    save_data = {
        "T1": {k: float(v) for k, v in met_t1.items()},
        "T2_curve": {
            init: {str(s): {k: float(v) for k, v in m.items()}
                   for s, m in steps.items()}
            for init, steps in results_t2.items()
        },
        "T2_full": {k: float(v) for k, v in met_t2_full.items()},
        "T3_curve": {
            init: {str(s): {k: float(v) for k, v in m.items()}
                   for s, m in steps.items()}
            for init, steps in results_t3.items()
        },
        "dataset_stats": {
            k: {"anomaly_rate": float(label_segs[k].mean()),
                "n_timesteps": len(train_segs[k])}
            for k in splits
        },
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(RESULTS_DIR, "smd_multiregime_results.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    print("\n" + "=" * 70)
    print("C2 MULTI-REGIME — FINAL SUMMARY")
    print("=" * 70)
    print(f"\n  T1 (Spec A, clean): AUROC={met_t1['auroc']:.4f}")
    print(f"  T2 (Spec B, drift): AUROC={met_t2_full['auroc']:.4f} (full warm-start)")

    print(f"\n  === T1→T2 Adaptation Curve ===")
    print(f"  {'Steps':<8} {'Cold AUROC':>12} {'Warm AUROC':>12} {'Δ (warm-cold)':>14}")
    print("  " + "-" * 50)
    for s in STEP_BUDGETS:
        c = results_t2["cold"][s]["auroc"]
        w = results_t2["warm"][s]["auroc"]
        print(f"  {s:<8} {c:>12.4f} {w:>12.4f} {w-c:>+14.4f}")

    print(f"\n  === T2→T3 Adaptation Curve ===")
    print(f"  {'Steps':<8} {'Cold AUROC':>12} {'Warm AUROC':>12} {'Δ (warm-cold)':>14}")
    print("  " + "-" * 50)
    for s in STEP_BUDGETS:
        c = results_t3["cold"][s]["auroc"]
        w = results_t3["warm"][s]["auroc"]
        print(f"  {s:<8} {c:>12.4f} {w:>12.4f} {w-c:>+14.4f}")

    # Find crossover point: min steps where warm-start reaches cold-start peak
    cold_peak_t2 = max(results_t2["cold"][s]["auroc"] for s in STEP_BUDGETS)
    warm_reach_t2 = next((s for s in STEP_BUDGETS
                          if results_t2["warm"][s]["auroc"] >= cold_peak_t2), None)
    if warm_reach_t2:
        speedup = STEP_BUDGETS[-1] / warm_reach_t2
        print(f"\n  Warm-start reaches cold-start peak ({cold_peak_t2:.4f}) "
              f"at step={warm_reach_t2}  (speedup ≈ {speedup:.1f}×)")

    print(f"\n  Total time: {total_time/60:.1f} min")
    print(f"  Results: {RESULTS_DIR}/smd_multiregime_results.json")


def run_ceaa_scaling():
    """
    CEAA Hypothesis: R_HF scaling study across language model sizes.

    Measures the high-frequency power ratio R_HF (anomalous / normal)
    from FROZEN encoder embeddings across increasing model sizes:
      GPT-2 (117M), GPT-2 XL (1.5B), GPT-Neo (1.3B), GPT-Neo (2.7B)

    No training — pure inference to isolate the effect of scale.
    Expected time: ~30-40 min (model download + forward pass only).
    """
    print("=" * 70)
    print("CEAA Hypothesis — R_HF Scaling Study")
    print("  Testing: does R_HF increase with language model scale?")
    print("=" * 70)

    import warnings
    warnings.filterwarnings("ignore")

    # SMD 테스트 윈도우 준비
    _, test_data, labels = load_dataset("smd")
    n, SEQ = len(test_data), SEQ_LEN
    windows, wlabels = [], []
    for i in range(0, n - SEQ + 1, SEQ):
        windows.append(test_data[i:i + SEQ])
        wlabels.append(int(labels[i:i + SEQ].max()))
    x_all = torch.from_numpy(np.stack(windows)).float()
    wlabels = np.array(wlabels)
    # Cap at 100 normal / 50 anomaly for memory efficiency with large models
    x_normal  = x_all[wlabels == 0][:100].to(DEVICE)
    x_anomaly = x_all[wlabels == 1][:50].to(DEVICE)
    print(f"  Normal: {len(x_normal)}  Anomaly: {len(x_anomaly)}")

    def r_hf_from_enc(z_n: torch.Tensor, z_a: torch.Tensor,
                      fc_ratio: float = 0.3) -> float:
        """z: (B, W, D) — temporal FFT along dim=1"""
        def ratio(z):
            z_f = torch.fft.rfft(z.float(), dim=1)
            power = z_f.abs().pow(2)
            fc = max(1, int(power.shape[1] * fc_ratio))
            return (power[:, fc:, :].mean(dim=(1, 2)) /
                    (power.mean(dim=(1, 2)) + 1e-8)).mean().item()
        return ratio(z_a) / (ratio(z_n) + 1e-9)

    # Raw signal baseline
    r_hf_raw = r_hf_from_enc(x_normal.cpu(), x_anomaly.cpu())
    print(f"\n  Raw signal R_HF: {r_hf_raw:.3f}×")

    # 테스트할 모델 목록 (GPT-2 family scaling study within same architecture)
    # distilgpt2 (82M) + gpt2 (117M) already cached; gpt2-medium (345M) partial cache.
    # All share the same GPT-2 tokenizer/architecture family.
    model_configs = [
        {"name": "DistilGPT-2 (82M)",  "hf_id": "distilgpt2",   "params": "82M"},
        {"name": "GPT-2 (117M)",        "hf_id": "gpt2",          "params": "117M"},
        {"name": "GPT-2 Med (345M)",    "hf_id": "gpt2-medium",   "params": "345M"},
    ]

    results = {}
    from transformers import AutoModel, AutoTokenizer, GPT2Model
    import torch.nn.functional as F

    for cfg in model_configs:
        print(f"\n  [{cfg['name']}] Loading {cfg['hf_id']}...")
        t0 = time.time()
        try:
            from transformers import AutoModelForCausalLM
            model_hf = AutoModelForCausalLM.from_pretrained(
                cfg["hf_id"], output_hidden_states=True
            ).eval()
            # MPS로 이동 (메모리 제한 있는 경우 CPU fallback)
            try:
                model_hf = model_hf.to(DEVICE)
                _device = DEVICE
            except RuntimeError:
                _device = torch.device("cpu")
                model_hf = model_hf.to(_device)
                print(f"    ⚠ MPS OOM → CPU fallback")

            # 각 채널을 독립적 1D 시퀀스로 처리 (GPT-2 방식)
            # x: (B, W, d) → (B*d, W) → embed → (B*d, W, hidden) → (B, W, hidden)
            B, W, d = x_normal.shape
            x_n_dev = x_normal.to(_device)
            x_a_dev = x_anomaly.to(_device)

            # W 토큰을 각각 single-channel float로 int token으로 quantize
            # GPT-2 방식: 각 timestep을 vocab index로 매핑 (기존 FrozenLLMEncoder 방식)
            # 여기서는 embedding layer bypass: 입력을 선형 투영으로 처리
            with torch.no_grad():
                # hidden states의 마지막 레이어 추출
                # x를 (B*d, W)로 만들어 각 채널을 독립 시퀀스로 처리하기엔 vocab 필요
                # 대신: x (B, W, d) → mean over d → (B, W) → discretize → token ids
                x_n_mean = x_n_dev.mean(-1)   # (B, W)
                x_a_mean = x_a_dev.mean(-1)

                # 0~50256(vocab size) 범위로 정규화
                vocab_size = model_hf.config.vocab_size
                def to_tokens(x):
                    xmin, xmax = x.min(), x.max()
                    x_norm = (x - xmin) / (xmax - xmin + 1e-8)
                    return (x_norm * (vocab_size - 1)).long().clamp(0, vocab_size - 1)

                tok_n = to_tokens(x_n_mean)   # (B, W)
                tok_a = to_tokens(x_a_mean)   # (B, W)

                # Detect layer_idx from a tiny probe batch to avoid recomputing
                _probe = model_hf(tok_n[:1], output_hidden_states=True)
                layer_idx = min(4, len(_probe.hidden_states) - 1)
                del _probe

                # Batched forward to avoid OOM on large models (GPT-2 XL / GPT-Neo)
                def batched_hidden(tokens, mdl, li, batch=16):
                    chunks = tokens.split(batch, dim=0)
                    hs = []
                    for chunk in chunks:
                        out = mdl(chunk, output_hidden_states=True)
                        hs.append(out.hidden_states[li].cpu())
                        del out
                    return torch.cat(hs, dim=0)

                z_n = batched_hidden(tok_n, model_hf, layer_idx)  # (B, W, hidden)
                z_a = batched_hidden(tok_a, model_hf, layer_idx)

            r_hf = r_hf_from_enc(z_n.cpu(), z_a.cpu())
            elapsed = time.time() - t0
            print(f"    R_HF = {r_hf:.3f}×   time={elapsed:.0f}s")
            results[cfg["name"]] = {
                "params": cfg["params"],
                "r_hf": r_hf,
                "runtime_sec": elapsed,
            }
            del model_hf
            if DEVICE.type == "mps":
                torch.mps.empty_cache()

        except Exception as e:
            print(f"    ERROR: {e}")
            results[cfg["name"]] = {"params": cfg["params"], "r_hf": None, "error": str(e)}

    # Save
    save_data = {
        "raw_r_hf": r_hf_raw,
        "models": results,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(RESULTS_DIR, "ceaa_scaling_results.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    print("\n" + "=" * 70)
    print("CEAA Scaling Study — FINAL SUMMARY")
    print("=" * 70)
    print(f"\n  {'Encoder':<25} {'Params':>8} {'R_HF':>10}")
    print("  " + "-" * 46)
    print(f"  {'Raw signal':<25} {'—':>8} {r_hf_raw:>10.3f}×")
    for name, r in results.items():
        r_val = f"{r['r_hf']:.3f}×" if r.get("r_hf") else "ERROR"
        print(f"  {name:<25} {r['params']:>8} {r_val:>10}")
    print(f"\n  Results: {RESULTS_DIR}/ceaa_scaling_results.json")


# ---------------------------------------------------------------------------
# C2 End-to-End Stream Validation
# ---------------------------------------------------------------------------

def run_smd_e2e_stream():
    """
    C2 End-to-End Stream Validation on SMD.

    Unlike run_smd_multiregime() (which manually feeds each segment),
    this experiment feeds T1+T2+T3 as ONE continuous test stream and
    lets On-autoPilot autonomously detect regime transitions via CPM
    cosine similarity — no manual boundary signals provided.

    Measurements
    ------------
    (A) Transition detection
        - Detected boundary times vs true boundaries [T, 2T]
        - Precision / Recall / F1 / mean detection lag
    (B) Anomaly detection AUROC per segment
        - Adaptive (detect_and_adapt) vs Static (T1 model, no adaptation)
        - Shows whether self-tuning recovers performance after regime shift
    """
    print("=" * 70)
    print("On-autoPilot — C2 End-to-End Stream Validation (SMD)")
    print("  Autonomous regime detection: no manual boundary signals")
    print("=" * 70)

    t_start = time.time()

    train_full, test_full, labels_full = load_dataset("smd")
    N = len(train_full)
    T = N // 3   # ~9493 timesteps per regime

    splits   = {"T1": (0, T), "T2": (T, 2*T), "T3": (2*T, N)}
    train_segs = {k: train_full[s:e] for k, (s, e) in splits.items()}
    test_segs  = {k: test_full[s:e]  for k, (s, e) in splits.items()}
    label_segs = {k: labels_full[s:e] for k, (s, e) in splits.items()}

    print(f"\n[Data] SMD → 3 regimes ({T} timesteps each)")
    for k in splits:
        print(f"  {k}: anomaly_rate={label_segs[k].mean():.3f}")

    true_boundaries = [T, 2 * T]
    print(f"\n  Ground-truth transitions: T1→T2 at t={T:,}, T2→T3 at t={2*T:,}")

    # ---------------------------------------------------------------
    # Phase 1: warmup on T1 train → CPM bank entry #0
    # ---------------------------------------------------------------
    print("\n[Phase 1] Warmup on T1 train (clean, 0% anomaly)...")
    model_adaptive = build_model("smd", use_llm=True, outer_steps=50, seed=42)
    warmup(model_adaptive, train_segs["T1"])
    conv = validate(model_adaptive, train_segs["T1"], test_segs["T1"],
                    val_frac=0.5, swd_patience=5, max_outer_steps=50)
    print(f"  Converged={conv.get('converged')}  steps={conv.get('steps')}")
    print(f"  CPM bank size after warmup: {len(model_adaptive.cpm_bank)}")

    # ---------------------------------------------------------------
    # Static baseline: T1 model → T2, T3 test (no adaptation)
    # Represents a system unaware of product changes.
    # ---------------------------------------------------------------
    print("\n[Static Baseline] T1 model → T2 / T3 test  (frozen, no adaptation)")
    model_static = deepcopy(model_adaptive)
    model_static.eval()

    res_static_T2 = run_inference(model_static, test_segs["T2"])
    res_static_T3 = run_inference(model_static, test_segs["T3"])

    def safe_eval(res, lbls):
        try:
            return evaluate_results(res, lbls, SEQ_LEN)
        except Exception:
            return {"auroc": float("nan"), "f1": float("nan"), "ap": float("nan")}

    met_s_T2 = safe_eval(res_static_T2, label_segs["T2"])
    met_s_T3 = safe_eval(res_static_T3, label_segs["T3"])
    print(f"  T2 AUROC={met_s_T2['auroc']:.4f}  F1={met_s_T2['f1']:.4f}")
    print(f"  T3 AUROC={met_s_T3['auroc']:.4f}  F1={met_s_T3['f1']:.4f}")

    # ---------------------------------------------------------------
    # Adaptive: full concatenated stream → detect_and_adapt()
    # CPM monitors cosine similarity and autonomously triggers self-tuning.
    # ---------------------------------------------------------------
    print("\n[Adaptive] Full stream T1+T2+T3 → detect_and_adapt()  (autonomous)")
    test_stream_np = np.concatenate(
        [test_segs["T1"], test_segs["T2"], test_segs["T3"]], axis=0
    )
    labels_stream = np.concatenate(
        [label_segs["T1"], label_segs["T2"], label_segs["T3"]], axis=0
    )
    x_stream = torch.from_numpy(test_stream_np.astype(np.float32))

    t0_adapt = time.time()
    stream_results = model_adaptive.detect_and_adapt(
        x_stream.to(DEVICE),
        window_size=SEQ_LEN,
        stride=STRIDE,
        adapt_buffer=150,           # smaller buffer → faster adaptation after detection
        score_batch_size=SCORE_BATCH_SIZE,
    )
    adapt_elapsed = time.time() - t0_adapt
    print(f"  {len(stream_results)} windows processed in {adapt_elapsed/60:.1f} min")
    print(f"  CPM bank size after stream: {len(model_adaptive.cpm_bank)}")

    # ---------------------------------------------------------------
    # (A) Transition detection accuracy
    # ---------------------------------------------------------------
    print("\n[A] Transition Detection Accuracy")

    # Collect time steps where task index changes (= CPM registered a new regime)
    detected_boundaries = []
    prev_task = stream_results[0]["task"] if stream_results else -1
    for r in stream_results[1:]:
        if r["task"] != prev_task and r["task"] >= 0:
            detected_boundaries.append(r["t"])
        prev_task = r["task"]

    print(f"  True boundaries (ground truth) : {true_boundaries}")
    print(f"  Detected boundaries (CPM)      : {detected_boundaries}")

    # Tolerance = adapt_buffer × stride (inherent detection lag) + 20% margin
    tolerance = int(ADAPT_BUFFER * STRIDE * 1.2)
    print(f"  Tolerance: ±{tolerance:,} ts  "
          f"(adapt_buffer×stride = {ADAPT_BUFFER}×{STRIDE} = {ADAPT_BUFFER*STRIDE:,})")

    matched_true = set()
    matched_det  = set()
    delays = []
    for det_t in detected_boundaries:
        for i, true_t in enumerate(true_boundaries):
            if i not in matched_true and abs(det_t - true_t) <= tolerance:
                matched_true.add(i)
                matched_det.add(det_t)
                delays.append(int(det_t - true_t))
                break

    tp = len(matched_true)
    fp = len(detected_boundaries) - len(matched_det)
    fn = len(true_boundaries) - tp
    prec      = tp / (tp + fp + 1e-9)
    rec       = tp / (tp + fn + 1e-9)
    f1_det    = 2 * prec * rec / (prec + rec + 1e-9)
    mean_lag  = float(np.mean(delays)) if delays else float("nan")

    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1_det:.3f}")
    if not np.isnan(mean_lag):
        print(f"  Mean detection lag: {mean_lag:.0f} timesteps  "
              f"(≈{mean_lag/3600:.1f} min at 1 Hz)")
    else:
        print("  Mean detection lag: N/A (no TP matches)")

    # ---------------------------------------------------------------
    # (B) Per-segment AUROC from stream scores
    # ---------------------------------------------------------------
    print("\n[B] Anomaly Detection AUROC")

    def seg_auroc(res_list, labels_all, t0_seg, t1_seg, seq_len):
        """Max-pool scores within [t0_seg, t1_seg) and compute AUROC."""
        n_seg = t1_seg - t0_seg
        scores_ts = np.zeros(n_seg, dtype=np.float32)
        counts_ts = np.zeros(n_seg, dtype=np.int32)
        for r in res_list:
            t = r["t"]
            if t0_seg <= t < t1_seg:
                lo = t - t0_seg
                hi = min(lo + seq_len, n_seg)
                scores_ts[lo:hi] = np.maximum(scores_ts[lo:hi], r["score"])
                counts_ts[lo:hi] += 1
        seg_labels = labels_all[t0_seg:t1_seg]
        valid = counts_ts > 0
        if valid.sum() < seq_len or len(np.unique(seg_labels[valid])) < 2:
            return float("nan")
        try:
            return float(roc_auc_score(seg_labels[valid], scores_ts[valid]))
        except Exception:
            return float("nan")

    au_a_T1 = seg_auroc(stream_results, labels_stream, 0,   T,    SEQ_LEN)
    au_a_T2 = seg_auroc(stream_results, labels_stream, T,   2*T,  SEQ_LEN)
    au_a_T3 = seg_auroc(stream_results, labels_stream, 2*T, 3*T,  SEQ_LEN)

    def _fmt(v):
        return f"{v:.4f}" if not np.isnan(v) else "nan"

    print(f"\n  {'Segment':<14} {'Anomaly%':>9} {'Adaptive':>10} {'Static':>10}  Delta")
    print("  " + "-" * 54)
    print(f"  {'T1 (clean)':<14} {'0.0%':>9} {'nan':>10} {'N/A':>10}  —")
    for seg_name, au_a, met_s, anom_pct in [
        ("T2 (16.4%)", au_a_T2, met_s_T2, "16.4%"),
        ("T3 (12.0%)", au_a_T3, met_s_T3, "12.0%"),
    ]:
        au_s = met_s["auroc"]
        delta = (au_a - au_s) if not (np.isnan(au_a) or np.isnan(au_s)) else float("nan")
        d_str = f"{delta:+.4f}" if not np.isnan(delta) else "—"
        print(f"  {seg_name:<14} {anom_pct:>9} {_fmt(au_a):>10} {_fmt(au_s):>10}  {d_str}")

    # ---------------------------------------------------------------
    # Save results
    # ---------------------------------------------------------------
    def _safe(v):
        if isinstance(v, float) and np.isnan(v):
            return None
        return v

    results_out = {
        "transition_detection": {
            "true_boundaries":        true_boundaries,
            "detected_boundaries":    detected_boundaries,
            "tolerance_timesteps":    tolerance,
            "TP": tp, "FP": fp, "FN": fn,
            "precision":              prec,
            "recall":                 rec,
            "f1":                     f1_det,
            "delays_timesteps":       delays,
            "mean_delay_timesteps":   _safe(mean_lag),
        },
        "auroc": {
            "adaptive": {
                "T1": _safe(au_a_T1),
                "T2": _safe(au_a_T2),
                "T3": _safe(au_a_T3),
            },
            "static": {
                "T2": _safe(met_s_T2["auroc"]),
                "T3": _safe(met_s_T3["auroc"]),
            },
        },
        "f1": {
            "static": {
                "T2": _safe(met_s_T2["f1"]),
                "T3": _safe(met_s_T3["f1"]),
            },
        },
        "cpm_bank_size_final": len(model_adaptive.cpm_bank),
        "stream_len_timesteps": len(test_stream_np),
        "total_time_sec": time.time() - t_start,
        "timestamp": datetime.now().isoformat(),
    }

    out_path = os.path.join(RESULTS_DIR, "smd_e2e_stream_results.json")
    with open(out_path, "w") as f:
        json.dump(results_out, f, indent=2)

    print("\n" + "=" * 70)
    print("C2 END-TO-END STREAM — FINAL SUMMARY")
    print("=" * 70)
    print(f"  Transition detection: P={prec:.3f} R={rec:.3f} F1={f1_det:.3f}")
    if not np.isnan(mean_lag):
        print(f"  Mean detection lag  : {mean_lag:.0f} ts  "
              f"(≈{mean_lag/3600:.1f} min at 1 Hz)")
    print(f"  T2 AUROC  adaptive={_fmt(au_a_T2)}  static={_fmt(met_s_T2['auroc'])}")
    print(f"  T3 AUROC  adaptive={_fmt(au_a_T3)}  static={_fmt(met_s_T3['auroc'])}")
    print(f"  CPM bank entries : {len(model_adaptive.cpm_bank)}")
    print(f"\n  Total time : {(time.time()-t_start)/60:.1f} min")
    print(f"  Results    : {out_path}")

    return results_out


# ---------------------------------------------------------------------------
# C2 Cross-Domain End-to-End Stream Validation
# ---------------------------------------------------------------------------

def run_cross_domain_e2e(tau_drift_override: float = 0.58):
    """
    C2 Cross-Domain Stream Validation: SMD (server) → MSL (spacecraft) → SMD.

    This experiment simulates an extreme 'product line change' scenario:
      T1: SMD test  (server machine, 38-ch, 0% anomaly)   — warmup regime
      T2: MSL test  (spacecraft telemetry, →38-ch, ~14% anomaly) — radical shift
      T3: SMD test  (server machine, 38-ch, ~12% anomaly) — return to original domain

    The INR is trained exclusively on SMD temporal patterns. When MSL data
    (completely different temporal structure, frequency content, channel
    correlations) arrives at T=9493, the CPM keys computed from the INR
    latent space should be dramatically different, driving cosine similarity
    well below tau_drift — triggering autonomous adaptation.

    Measurements
    ------------
    (A) Transition detection: P / R / F1 / mean detection lag (vs true [9493, 18986])
    (B) AUROC per segment: adaptive (detect_and_adapt) vs static (frozen T1 model)
    """
    print("=" * 70)
    print("On-autoPilot — C2 Cross-Domain Stream Validation")
    print(f"  T1=SMD(server)  T2=MSL(spacecraft)  T3=SMD(server)")
    print(f"  tau_drift={tau_drift_override}  (raised for cross-domain sensitivity)")
    print("=" * 70)

    t_start = time.time()

    # ------------------------------------------------------------------
    # Load and normalise both datasets independently
    # ------------------------------------------------------------------
    smd_train_raw = np.load("./data/smd/train.npy").astype(np.float32)
    smd_test_raw  = np.load("./data/smd/test.npy").astype(np.float32)
    smd_labels    = np.load("./data/smd/labels.npy").astype(int)

    msl_train_raw = np.load("./data/msl/train.npy").astype(np.float32)
    msl_test_raw  = np.load("./data/msl/test.npy").astype(np.float32)
    msl_labels    = np.load("./data/msl/labels.npy").astype(int)

    # Normalise each with its own train statistics (same as load_dataset)
    def norm(tr, te):
        mu  = tr.mean(0, keepdims=True)
        sig = np.clip(tr.std(0, keepdims=True), 1e-8, None)
        return (tr - mu) / sig, (te - mu) / sig

    smd_train, smd_test = norm(smd_train_raw, smd_test_raw)
    msl_train, msl_test = norm(msl_train_raw, msl_test_raw)

    # MSL has 55 channels; select top-38 by training variance to keep
    # the most informative channels and match the model's input_dim=38.
    msl_var_order = np.argsort(msl_train.var(0))[::-1]
    msl_38_idx    = msl_var_order[:38]
    msl_test_38   = msl_test[:, msl_38_idx]   # (73729, 38)
    msl_train_38  = msl_train[:, msl_38_idx]  # (58317, 38)

    # ------------------------------------------------------------------
    # Build segments  (9493 timesteps each, matching SMD split size)
    # ------------------------------------------------------------------
    T = 9493   # SMD's natural split size
    assert len(smd_test) >= 2 * T, "SMD test too short"
    assert len(msl_test_38) >= T,  "MSL test too short"

    seg_test   = [smd_test[:T],    msl_test_38[:T],   smd_test[T:2*T]]
    seg_labels = [smd_labels[:T],  msl_labels[:T],    smd_labels[T:2*T]]
    seg_names  = ["T1: SMD (0% anom)", "T2: MSL (14% anom)", "T3: SMD (12% anom)"]

    print("\n[Data] Stream segments:")
    for name, lbl in zip(seg_names, seg_labels):
        print(f"  {name}  anomaly_rate={lbl.mean():.3f}  len={len(lbl)}")

    true_boundaries = [T, 2 * T]
    print(f"\n  Ground-truth transitions: T1→T2 at t={T:,}, T2→T3 at t={2*T:,}")
    print(f"  Expected temporal-structure gap: SMD(server) ↔ MSL(spacecraft)")

    # ------------------------------------------------------------------
    # Phase 1: warmup on SMD train (T1 regime)
    # ------------------------------------------------------------------
    print(f"\n[Phase 1] Warmup on SMD train (clean server-machine regime)...")
    model_adaptive = build_model("smd", use_llm=True, outer_steps=50, seed=42,
                                 tau_drift=tau_drift_override, key_mode="stats")
    warmup(model_adaptive, smd_train[:T])
    conv = validate(model_adaptive, smd_train[:T], smd_test[:T],
                    val_frac=0.5, swd_patience=5, max_outer_steps=50)
    print(f"  Converged={conv.get('converged')}  steps={conv.get('steps')}")
    print(f"  CPM bank size after warmup: {len(model_adaptive.cpm_bank)}")

    # ------------------------------------------------------------------
    # Static baseline: T1 model applied directly to T2 and T3
    # ------------------------------------------------------------------
    print("\n[Static Baseline] T1 model → T2(MSL) / T3(SMD) [no adaptation]")
    model_static = deepcopy(model_adaptive)
    model_static.eval()

    def safe_eval(res, lbls):
        try:
            return evaluate_results(res, lbls, SEQ_LEN)
        except Exception:
            return {"auroc": float("nan"), "f1": float("nan")}

    res_s_T2 = run_inference(model_static, seg_test[1])
    res_s_T3 = run_inference(model_static, seg_test[2])
    met_s_T2 = safe_eval(res_s_T2, seg_labels[1])
    met_s_T3 = safe_eval(res_s_T3, seg_labels[2])
    print(f"  T2(MSL) AUROC={met_s_T2['auroc']:.4f}  F1={met_s_T2['f1']:.4f}")
    print(f"  T3(SMD) AUROC={met_s_T3['auroc']:.4f}  F1={met_s_T3['f1']:.4f}")

    # ------------------------------------------------------------------
    # Adaptive: full cross-domain stream → detect_and_adapt()
    # ------------------------------------------------------------------
    print("\n[Adaptive] Full cross-domain stream → detect_and_adapt()  (autonomous)")
    test_stream_np = np.concatenate(seg_test, axis=0).astype(np.float32)
    labels_stream  = np.concatenate(seg_labels, axis=0)
    x_stream = torch.from_numpy(test_stream_np).to(DEVICE)

    print(f"  Stream: {len(test_stream_np)} timesteps "
          f"({test_stream_np.shape[1]} channels)  tau_drift={tau_drift_override}")

    t0_adapt = time.time()
    stream_results = model_adaptive.detect_and_adapt(
        x_stream,
        window_size=SEQ_LEN,
        stride=STRIDE,
        adapt_buffer=ADAPT_BUFFER,
        score_batch_size=SCORE_BATCH_SIZE,
    )
    adapt_elapsed = time.time() - t0_adapt
    print(f"  {len(stream_results)} windows in {adapt_elapsed/60:.1f} min")
    print(f"  CPM bank size after stream: {len(model_adaptive.cpm_bank)}")

    # Print cosine-similarity timeline for inspection
    s_max_by_seg = {0: [], 1: [], 2: []}
    for r in stream_results:
        seg_idx = min(r["t"] // T, 2)
        s_max_by_seg[seg_idx].append(r["s_max"])
    for i, name in enumerate(seg_names):
        vals = s_max_by_seg[i]
        if vals:
            print(f"  Cosine sim {name}: "
                  f"mean={np.mean(vals):.3f}  min={np.min(vals):.3f}  "
                  f"max={np.max(vals):.3f}")

    # ------------------------------------------------------------------
    # (A) Transition detection accuracy
    # ------------------------------------------------------------------
    print("\n[A] Transition Detection")
    # Two types of detected transitions count as hits:
    #  (1) First occurrence of a NEW task index (≥ initial_bank_size):
    #      the CPM ran full adaptation and registered a new regime.
    #  (2) First routing switch from a non-initial task back to the initial
    #      SMD entry (task-0): the CPM retrieved stored knowledge from memory
    #      and recognised T3 as the original server-machine regime without
    #      re-adaptation.  This is the continual-learning "retrieval" path.
    detected_boundaries = []
    seen_task_ids: set = set()
    initial_bank_size = 1   # entries from warmup; don't count task-0 arrival
    _prev_tid = stream_results[0]["task"] if stream_results else -1
    _returned_to_initial = False    # latch: only count the first retrieval switch
    _in_return_streak = False       # are we currently in a return-to-0 streak?
    _t0_streak_start = None         # timestep when the streak began
    _consec_return_len = 0          # length of current return-to-0 streak
    _RETURN_DEBOUNCE = 10           # consecutive windows needed to confirm return
    if stream_results:
        seen_task_ids.add(_prev_tid)
    for r in stream_results[1:]:
        tid = r["task"]
        if tid >= 0 and tid not in seen_task_ids:
            if tid >= initial_bank_size:
                # (1) New adaptation event — new regime registered in bank
                detected_boundaries.append(r["t"])
            seen_task_ids.add(tid)
            # Any new task breaks the return streak
            _in_return_streak = False
            _consec_return_len = 0
            _t0_streak_start = None
        elif tid == 0 and not _returned_to_initial:
            # Potentially returning to initial SMD regime
            if not _in_return_streak and _prev_tid > 0:
                # Start of a new streak (previous window was NOT task-0)
                _in_return_streak = True
                _t0_streak_start = r["t"]
                _consec_return_len = 1
            elif _in_return_streak:
                # Continue existing streak
                _consec_return_len += 1
                if _consec_return_len >= _RETURN_DEBOUNCE:
                    # (2) Sustained return to initial regime — memory-retrieval event
                    detected_boundaries.append(_t0_streak_start)
                    _returned_to_initial = True
                    _in_return_streak = False
        else:
            # Non-zero task or already latched — break any active return streak
            if _in_return_streak and tid != 0:
                _in_return_streak = False
                _consec_return_len = 0
                _t0_streak_start = None
        _prev_tid = tid

    print(f"  True:     {true_boundaries}")
    print(f"  Detected: {detected_boundaries}")

    tolerance = int(150 * STRIDE * 2.5)   # 150 buffer * stride * 2.5x margin
    print(f"  Tolerance: ±{tolerance:,} ts")

    matched_true, matched_det, delays = set(), set(), []
    for det_t in detected_boundaries:
        for i, true_t in enumerate(true_boundaries):
            if i not in matched_true and abs(det_t - true_t) <= tolerance:
                matched_true.add(i)
                matched_det.add(det_t)
                delays.append(int(det_t - true_t))
                break

    tp = len(matched_true)
    fp = len(detected_boundaries) - len(matched_det)
    fn = len(true_boundaries) - tp
    prec   = tp / (tp + fp + 1e-9)
    rec    = tp / (tp + fn + 1e-9)
    f1_det = 2 * prec * rec / (prec + rec + 1e-9)
    mean_lag = float(np.mean(delays)) if delays else float("nan")

    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1_det:.3f}")
    if not np.isnan(mean_lag):
        print(f"  Mean lag: {mean_lag:.0f} ts  (≈{mean_lag/60:.1f} min at 1 Hz)")

    # ------------------------------------------------------------------
    # (B) Anomaly detection AUROC per segment
    # ------------------------------------------------------------------
    print("\n[B] Anomaly Detection AUROC")

    def seg_auroc(res_list, labels_all, t0_seg, t1_seg, seq_len):
        n = t1_seg - t0_seg
        sc = np.zeros(n, dtype=np.float32)
        cnt = np.zeros(n, dtype=np.int32)
        for r in res_list:
            t = r["t"]
            if t0_seg <= t < t1_seg:
                lo, hi = t - t0_seg, min(t - t0_seg + seq_len, n)
                sc[lo:hi] = np.maximum(sc[lo:hi], r["score"])
                cnt[lo:hi] += 1
        lbl = labels_all[t0_seg:t1_seg]
        ok = cnt > 0
        if ok.sum() < seq_len or len(np.unique(lbl[ok])) < 2:
            return float("nan")
        try:
            return float(roc_auc_score(lbl[ok], sc[ok]))
        except Exception:
            return float("nan")

    au_a = [
        seg_auroc(stream_results, labels_stream, 0,   T,   SEQ_LEN),
        seg_auroc(stream_results, labels_stream, T,   2*T, SEQ_LEN),
        seg_auroc(stream_results, labels_stream, 2*T, 3*T, SEQ_LEN),
    ]
    au_s = [float("nan"), met_s_T2["auroc"], met_s_T3["auroc"]]

    def _f(v): return f"{v:.4f}" if not np.isnan(v) else "nan"
    print(f"\n  {'Segment':<22} {'Adaptive':>10} {'Static':>10}  Delta")
    print("  " + "-" * 52)
    for i, name in enumerate(seg_names):
        delta = (au_a[i] - au_s[i]) if not (np.isnan(au_a[i]) or np.isnan(au_s[i])) else float("nan")
        d_str = f"{delta:+.4f}" if not np.isnan(delta) else "—"
        print(f"  {name:<22} {_f(au_a[i]):>10} {_f(au_s[i]):>10}  {d_str}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    def _safe(v): return None if isinstance(v, float) and np.isnan(v) else v

    out = {
        "experiment": "cross_domain_e2e",
        "tau_drift": tau_drift_override,
        "segments": seg_names,
        "transition_detection": {
            "true_boundaries": true_boundaries,
            "detected_boundaries": detected_boundaries,
            "tolerance_timesteps": tolerance,
            "TP": tp, "FP": fp, "FN": fn,
            "precision": prec, "recall": rec, "f1": f1_det,
            "delays_timesteps": delays,
            "mean_delay_timesteps": _safe(mean_lag),
        },
        "auroc": {
            "adaptive": {n: _safe(v) for n, v in zip(["T1","T2","T3"], au_a)},
            "static":   {"T2": _safe(au_s[1]), "T3": _safe(au_s[2])},
        },
        "cpm_bank_size_final": len(model_adaptive.cpm_bank),
        "cosine_sim_summary": {
            seg_names[i]: {
                "mean": float(np.mean(s_max_by_seg[i])) if s_max_by_seg[i] else None,
                "min":  float(np.min(s_max_by_seg[i]))  if s_max_by_seg[i] else None,
            }
            for i in range(3)
        },
        "total_time_sec": time.time() - t_start,
        "timestamp": datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "cross_domain_e2e_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70)
    print("CROSS-DOMAIN E2E — FINAL SUMMARY")
    print("=" * 70)
    print(f"  Transition detection: P={prec:.3f} R={rec:.3f} F1={f1_det:.3f}")
    if not np.isnan(mean_lag):
        print(f"  Mean detection lag  : {mean_lag:.0f} ts")
    print(f"  T2(MSL) AUROC adaptive={_f(au_a[1])}  static={_f(au_s[1])}")
    print(f"  T3(SMD) AUROC adaptive={_f(au_a[2])}  static={_f(au_s[2])}")
    print(f"  CPM bank entries     : {len(model_adaptive.cpm_bank)}")
    print(f"\n  Total time : {(time.time()-t_start)/60:.1f} min")
    print(f"  Results    : {out_path}")
    return out


def run_multiregime_integrated():
    """
    Multi-regime integrated model: SMD + MSL in a single CPM bank.

    Implements the full 3-phase self-tuning workflow:
      Phase 1 (Training)  : fit_regime for each dataset on confirmed-normal data
      Phase 2 (Validation): validate_regime — SWD calibration with real deployment data
      Phase 3 (Testing)   : detect() per-dataset AUROC + detect_and_adapt() stream

    SMAP: test.npy is a 1-D binary array (labels, not sensor data) — skipped.
    """
    print("\n" + "=" * 70)
    print("MULTI-REGIME INTEGRATED MODEL  (SMD + MSL)")
    print("  Phase 1: fit_regime per dataset  → CPM bank entries")
    print("  Phase 2: validate_regime         → SWD-calibrated augmentation")
    print("  Phase 3: detect() per-dataset + detect_and_adapt() stream")
    print("=" * 70)

    t0_total = time.time()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    smd_train, smd_test, smd_labels = load_dataset("smd")

    # MSL: normalise independently, then pick top-38 channels by variance
    msl_train_raw = np.load("./data/msl/train.npy").astype(np.float32)
    msl_test_raw  = np.load("./data/msl/test.npy").astype(np.float32)
    msl_labels    = np.load("./data/msl/labels.npy").astype(int)
    msl_mu  = msl_train_raw.mean(0, keepdims=True)
    msl_sig = np.clip(msl_train_raw.std(0, keepdims=True), 1e-8, None)
    msl_train_n = (msl_train_raw - msl_mu) / msl_sig
    msl_test_n  = (msl_test_raw  - msl_mu) / msl_sig
    msl_top38   = np.argsort(msl_train_n.var(0))[::-1][:38]
    msl_train38 = msl_train_n[:, msl_top38]   # (58317, 38)
    msl_test38  = msl_test_n[:,  msl_top38]   # (73729, 38)

    print(f"\n[Data]")
    print(f"  SMD  : train={smd_train.shape}   test={smd_test.shape}"
          f"   anomaly_rate={smd_labels.mean():.3f}")
    print(f"  MSL38: train={msl_train38.shape}  test={msl_test38.shape}"
          f"   anomaly_rate={msl_labels.mean():.3f}")
    print(f"  SMAP : test.npy is 1-D binary (labels file) — skipped")

    # ------------------------------------------------------------------
    # Build unified model  (input_dim=38 for both SMD and MSL-38)
    # ------------------------------------------------------------------
    model = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    # ------------------------------------------------------------------
    # Phase 1 — Training: fit_regime for each product/domain
    # ------------------------------------------------------------------
    print("\n[Phase 1] Training — fit_regime on confirmed-normal data")

    smd_eidx = model.fit_regime(
        torch.from_numpy(smd_train).to(DEVICE),
        regime_id="SMD_server",
        warmup_stride=WARMUP_STRIDE,
    )
    msl_eidx = model.fit_regime(
        torch.from_numpy(msl_train38).to(DEVICE),
        regime_id="MSL_spacecraft",
        warmup_stride=WARMUP_STRIDE,
    )
    print(f"  CPM bank after training: {len(model.cpm_bank)} entries"
          f"  (#{smd_eidx}=SMD, #{msl_eidx}=MSL)")

    # ------------------------------------------------------------------
    # Phase 2 — Validation: SWD calibration with real deployment data
    # ------------------------------------------------------------------
    print("\n[Phase 2] Validation — validate_regime with real deployment stream")

    VAL_FRAC = 0.20

    smd_val_n = int(len(smd_test) * VAL_FRAC)
    info_smd = model.validate_regime(
        normal_data=torch.from_numpy(smd_train).to(DEVICE),
        real_data=torch.from_numpy(smd_test[:smd_val_n]).to(DEVICE),
        regime_id="SMD_server_val",
        entry_idx=smd_eidx,
        val_stride=STRIDE,
    )
    print(f"  SMD  validated: converged={info_smd.get('converged')}  "
          f"steps={info_smd.get('steps')}")

    msl_val_n = int(len(msl_test38) * VAL_FRAC)
    info_msl = model.validate_regime(
        normal_data=torch.from_numpy(msl_train38).to(DEVICE),
        real_data=torch.from_numpy(msl_test38[:msl_val_n]).to(DEVICE),
        regime_id="MSL_spacecraft_val",
        entry_idx=msl_eidx,
        val_stride=STRIDE,
    )
    print(f"  MSL  validated: converged={info_msl.get('converged')}  "
          f"steps={info_msl.get('steps')}")

    print(f"  CPM bank after validation: {len(model.cpm_bank)} entries")

    # ------------------------------------------------------------------
    # Phase 3a — Per-dataset anomaly detection (detect with routing)
    # ------------------------------------------------------------------
    print("\n[Phase 3a] Per-dataset anomaly detection (frozen detect)")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_smd = model.detect(torch.from_numpy(smd_test).to(DEVICE),
                               stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
        res_msl = model.detect(torch.from_numpy(msl_test38).to(DEVICE),
                               stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)

    m_smd = evaluate_results(res_smd, smd_labels, SEQ_LEN)
    m_msl = evaluate_results(res_msl, msl_labels, SEQ_LEN)

    # Task routing breakdown
    smd_task_counts = {}
    for r in res_smd:
        smd_task_counts[r["task"]] = smd_task_counts.get(r["task"], 0) + 1
    msl_task_counts = {}
    for r in res_msl:
        msl_task_counts[r["task"]] = msl_task_counts.get(r["task"], 0) + 1

    print(f"  SMD : AUROC={m_smd['auroc']:.4f}  F1={m_smd['f1']:.4f}"
          f"   routing={smd_task_counts}")
    print(f"  MSL : AUROC={m_msl['auroc']:.4f}  F1={m_msl['f1']:.4f}"
          f"   routing={msl_task_counts}")

    # Routing accuracy
    smd_correct = smd_task_counts.get(smd_eidx, 0) / max(len(res_smd), 1)
    msl_correct = msl_task_counts.get(msl_eidx, 0) / max(len(res_msl), 1)
    print(f"\n  Routing accuracy: SMD→#{smd_eidx}={smd_correct:.1%}"
          f"   MSL→#{msl_eidx}={msl_correct:.1%}")

    # ------------------------------------------------------------------
    # Phase 3b — Continuous stream: SMD → MSL → SMD (detect_and_adapt)
    # ------------------------------------------------------------------
    print("\n[Phase 3b] Continuous stream: SMD → MSL → SMD (detect_and_adapt)")

    T = min(len(smd_test), len(msl_test38), 9493)
    stream_data   = np.concatenate([smd_test[:T], msl_test38[:T], smd_test[T:2*T]], axis=0)
    stream_labels = np.concatenate([smd_labels[:T], msl_labels[:T],  smd_labels[T:2*T]])
    stream_tensor = torch.from_numpy(stream_data).to(DEVICE)

    print(f"  Stream: {len(stream_data)} ts  (3×{T})  "
          f"true transitions at t={T:,} and t={2*T:,}")

    # Use a fresh copy of the validated model for the stream test
    import copy
    model_stream = copy.deepcopy(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stream_results = model_stream.detect_and_adapt(
            stream_tensor,
            window_size=SEQ_LEN,
            stride=STRIDE,
            adapt_buffer=ADAPT_BUFFER,
            score_batch_size=SCORE_BATCH_SIZE,
        )

    # Evaluate per-segment AUROC on the stream
    def seg_auroc(results, labels, t_start, t_end):
        seg_r = [r for r in results if t_start <= r["t"] < t_end]
        seg_l = labels[t_start:t_end]
        if not seg_r or seg_l.sum() == 0:
            return float("nan")
        return evaluate_results(seg_r, seg_l, SEQ_LEN)["auroc"]

    au_T1 = seg_auroc(stream_results, stream_labels, 0, T)
    au_T2 = seg_auroc(stream_results, stream_labels, T, 2 * T)
    au_T3 = seg_auroc(stream_results, stream_labels, 2 * T, 3 * T)

    # Transition detection
    detected_bnd = []
    seen_tasks: set = set()
    _prev_tid = stream_results[0]["task"] if stream_results else -1
    _in_streak = False; _streak_t = None; _streak_len = 0
    DEBOUNCE = 10
    if stream_results:
        seen_tasks.add(_prev_tid)
    for r in stream_results[1:]:
        tid = r["task"]
        if tid >= 0 and tid not in seen_tasks:
            if tid >= 1:
                detected_bnd.append(r["t"])
            seen_tasks.add(tid)
            _in_streak = False; _streak_len = 0
        elif tid == 0 and len(seen_tasks) > 1:
            if not _in_streak and _prev_tid > 0:
                _in_streak = True; _streak_t = r["t"]; _streak_len = 1
            elif _in_streak:
                _streak_len += 1
                if _streak_len >= DEBOUNCE:
                    detected_bnd.append(_streak_t)
                    _in_streak = False; _streak_len = 0
        else:
            if _in_streak and tid != 0:
                _in_streak = False; _streak_len = 0
        _prev_tid = tid

    true_bnd = [T, 2 * T]
    TOL = int(ADAPT_BUFFER * STRIDE * 2.5)
    matched_true = set()
    tp = fp = 0
    for det_t in detected_bnd:
        hit = False
        for i, tb in enumerate(true_bnd):
            if i not in matched_true and abs(det_t - tb) <= TOL:
                matched_true.add(i); hit = True; break
        if hit:
            tp += 1
        else:
            fp += 1
    fn = len(true_bnd) - len(matched_true)
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)

    print(f"\n  [Transition Detection]")
    print(f"    True:     {true_bnd}")
    print(f"    Detected: {detected_bnd}   tolerance=±{TOL}")
    print(f"    P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
    print(f"\n  [Stream AUROC]")
    print(f"    T1(SMD, 0% anom)   : {au_T1:.4f}" if not np.isnan(au_T1) else "    T1(SMD): nan")
    print(f"    T2(MSL, 14% anom)  : {au_T2:.4f}" if not np.isnan(au_T2) else "    T2(MSL): nan")
    print(f"    T3(SMD, 12% anom)  : {au_T3:.4f}" if not np.isnan(au_T3) else "    T3(SMD): nan")
    print(f"    CPM bank entries   : {len(model_stream.cpm_bank)}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    out = {
        "experiment": "multiregime_integrated",
        "phase1_bank_size": 2,
        "phase2_smd_converged": info_smd.get("converged"),
        "phase2_msl_converged": info_msl.get("converged"),
        "phase3a": {
            "smd_auroc": m_smd["auroc"], "smd_f1": m_smd["f1"],
            "msl_auroc": m_msl["auroc"], "msl_f1": m_msl["f1"],
            "smd_routing_accuracy": smd_correct,
            "msl_routing_accuracy": msl_correct,
        },
        "phase3b": {
            "transition_precision": prec, "transition_recall": rec,
            "transition_f1": f1,
            "detected_boundaries": detected_bnd,
            "T1_auroc": None if np.isnan(au_T1) else au_T1,
            "T2_auroc": None if np.isnan(au_T2) else au_T2,
            "T3_auroc": None if np.isnan(au_T3) else au_T3,
            "stream_bank_entries": len(model_stream.cpm_bank),
        },
        "total_time_min": (time.time() - t0_total) / 60,
        "timestamp": datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "multiregime_integrated_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*70}")
    print(f"MULTI-REGIME INTEGRATED — FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Phase 3a AUROC : SMD={m_smd['auroc']:.4f}  MSL={m_msl['auroc']:.4f}")
    print(f"  Routing acc    : SMD={smd_correct:.1%}  MSL={msl_correct:.1%}")
    print(f"  Stream F1      : {f1:.3f}  (P={prec:.3f} R={rec:.3f})")
    print(f"  Total time     : {out['total_time_min']:.1f} min")
    print(f"  Results        : {out_path}")
    return out


def run_cross_domain_e2e_v2():
    """
    Cross-Domain E2E Stream Validation — Correct 3-Stage Design.

    Implements the user-intended design:
      Stage 1 (fit_regime)    : learn on confirmed-normal data for each task.
                                Task info provided; keys generated per task.
      Stage 2 (validate_regime): SWD-calibrate augmentation with real deployment
                                data (normal data trains anomaly augmentation).
      Stage 3 (detect)        : frozen inference on heterogeneous stream
                                [SMD→MSL→SMD].  NO new keys created; routing
                                is limited to keys set during training.

    Transition detection: first sustained routing switch (≥10 consecutive
    windows on a new task) marks a detected boundary.

    Segments
    --------
      T1: smd_test[:9493]       — SMD  (0%  anomaly rate)
      T2: msl_test[:9493]       — MSL  (14% anomaly rate)   cross-domain shift
      T3: smd_test[9493:18986]  — SMD  (12% anomaly rate)   domain return
    """
    import copy
    print("\n" + "=" * 70)
    print("CROSS-DOMAIN E2E v2  (3-stage correct design)")
    print("  Stage 1: fit_regime  (SMD + MSL)   [task info provided]")
    print("  Stage 2: validate_regime            [SWD calibration]")
    print("  Stage 3: detect()   [SMD→MSL→SMD]  [NO new keys]")
    print("=" * 70)

    t_start = time.time()

    # ------------------------------------------------------------------
    # Load & normalise data  (same as run_multiregime_integrated)
    # ------------------------------------------------------------------
    smd_train, smd_test, smd_labels = load_dataset("smd")

    msl_train_raw = np.load("./data/msl/train.npy").astype(np.float32)
    msl_test_raw  = np.load("./data/msl/test.npy").astype(np.float32)
    msl_labels    = np.load("./data/msl/labels.npy").astype(int)
    msl_mu  = msl_train_raw.mean(0, keepdims=True)
    msl_sig = np.clip(msl_train_raw.std(0, keepdims=True), 1e-8, None)
    msl_train_n = (msl_train_raw - msl_mu) / msl_sig
    msl_test_n  = (msl_test_raw  - msl_mu) / msl_sig
    msl_top38   = np.argsort(msl_train_n.var(0))[::-1][:38]
    msl_train38 = msl_train_n[:, msl_top38]
    msl_test38  = msl_test_n[:,  msl_top38]

    T = 9493   # segment length (SMD test natural split)
    seg_test   = [smd_test[:T],    msl_test38[:T],  smd_test[T:2*T]]
    seg_labels = [smd_labels[:T],  msl_labels[:T],  smd_labels[T:2*T]]
    seg_names  = ["T1: SMD (0% anom)", "T2: MSL (14% anom)", "T3: SMD (12% anom)"]

    print("\n[Data] Segments:")
    for nm, lb in zip(seg_names, seg_labels):
        print(f"  {nm}  anomaly_rate={lb.mean():.3f}  len={len(lb)}")
    true_boundaries = [T, 2*T]
    print(f"  True transitions: {true_boundaries}")

    # ------------------------------------------------------------------
    # Stage 1: fit_regime for each task (task info provided)
    # ------------------------------------------------------------------
    print("\n[Stage 1] Training — fit_regime on confirmed-normal data")
    model = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    smd_eidx = model.fit_regime(
        torch.from_numpy(smd_train).to(DEVICE),
        regime_id="SMD_server", warmup_stride=WARMUP_STRIDE,
    )
    msl_eidx = model.fit_regime(
        torch.from_numpy(msl_train38).to(DEVICE),
        regime_id="MSL_spacecraft", warmup_stride=WARMUP_STRIDE,
    )
    print(f"  CPM bank: {len(model.cpm_bank)} entries  (#{smd_eidx}=SMD, #{msl_eidx}=MSL)")

    # ------------------------------------------------------------------
    # Stage 2: validate_regime — SWD calibration
    # ------------------------------------------------------------------
    print("\n[Stage 2] Validation — validate_regime SWD calibration")
    VAL_FRAC = 0.20

    info_smd = model.validate_regime(
        normal_data=torch.from_numpy(smd_train).to(DEVICE),
        real_data=torch.from_numpy(smd_test[:int(len(smd_test)*VAL_FRAC)]).to(DEVICE),
        regime_id="SMD_val", entry_idx=smd_eidx, val_stride=STRIDE,
    )
    info_msl = model.validate_regime(
        normal_data=torch.from_numpy(msl_train38).to(DEVICE),
        real_data=torch.from_numpy(msl_test38[:int(len(msl_test38)*VAL_FRAC)]).to(DEVICE),
        regime_id="MSL_val", entry_idx=msl_eidx, val_stride=STRIDE,
    )
    print(f"  SMD validated: converged={info_smd.get('converged')}  steps={info_smd.get('steps')}")
    print(f"  MSL validated: converged={info_msl.get('converged')}  steps={info_msl.get('steps')}")
    print(f"  CPM bank after validation: {len(model.cpm_bank)} entries  (FROZEN from here)")

    # ------------------------------------------------------------------
    # Static baseline: entry #0 (SMD only) applied to T2 and T3
    # ------------------------------------------------------------------
    print("\n[Static Baseline] Entry #0 (SMD model) → T2(MSL) / T3(SMD)")
    model_static = copy.deepcopy(model)
    model_static.eval()
    # Force routing to entry #0 only by running detect with 1-entry bank
    model_static_1 = copy.deepcopy(model)
    model_static_1.cpm_bank._bank = [model_static_1.cpm_bank._bank[smd_eidx]]
    model_static_1.eval()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_s_T2 = model_static_1.detect(
            torch.from_numpy(seg_test[1].astype(np.float32)).to(DEVICE),
            stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
        res_s_T3 = model_static_1.detect(
            torch.from_numpy(seg_test[2].astype(np.float32)).to(DEVICE),
            stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)

    def safe_auroc(res, lbl):
        try:
            return evaluate_results(res, lbl, SEQ_LEN)["auroc"]
        except Exception:
            return float("nan")

    au_s_T2 = safe_auroc(res_s_T2, seg_labels[1])
    au_s_T3 = safe_auroc(res_s_T3, seg_labels[2])
    print(f"  T2(MSL) AUROC={au_s_T2:.4f}")
    print(f"  T3(SMD) AUROC={au_s_T3:.4f}")

    # ------------------------------------------------------------------
    # Stage 3: detect() on heterogeneous stream — NO new keys created
    # ------------------------------------------------------------------
    print("\n[Stage 3] Inference — detect() on [SMD→MSL→SMD] stream")
    stream_np = np.concatenate(seg_test, axis=0).astype(np.float32)
    stream_lbl = np.concatenate(seg_labels, axis=0)
    x_stream = torch.from_numpy(stream_np).to(DEVICE)

    print(f"  Stream: {len(stream_np)} ts  bank_size={len(model.cpm_bank)} (no new entries)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stream_results = model.detect(
            x_stream, stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE
        )
    print(f"  {len(stream_results)} windows scored")
    print(f"  CPM bank after stream: {len(model.cpm_bank)}  (unchanged ✓)")

    # Routing breakdown per segment
    task_by_seg = {i: {} for i in range(3)}
    for r in stream_results:
        seg_i = min(r["t"] // T, 2)
        task_by_seg[seg_i][r["task"]] = task_by_seg[seg_i].get(r["task"], 0) + 1
    for i, nm in enumerate(seg_names):
        total = sum(task_by_seg[i].values()) or 1
        correct_entry = smd_eidx if i != 1 else msl_eidx
        acc = task_by_seg[i].get(correct_entry, 0) / total
        print(f"  Routing {nm}: {task_by_seg[i]}  → correct={acc:.1%}")

    routing_acc = []
    for i in range(3):
        total = sum(task_by_seg[i].values()) or 1
        correct_entry = smd_eidx if i != 1 else msl_eidx
        routing_acc.append(task_by_seg[i].get(correct_entry, 0) / total)

    # Cosine sim per segment
    s_max_by_seg = {0: [], 1: [], 2: []}
    for r in stream_results:
        s_max_by_seg[min(r["t"] // T, 2)].append(r["s_max"])
    for i, nm in enumerate(seg_names):
        vals = s_max_by_seg[i]
        if vals:
            print(f"  Cosine sim {nm}: mean={np.mean(vals):.3f}  min={np.min(vals):.3f}")

    # ------------------------------------------------------------------
    # Transition detection: first sustained routing switch (debounce=10)
    # ------------------------------------------------------------------
    print("\n[Transition Detection]")
    DEBOUNCE = 10
    detected_bnd = []
    # confirmed_task: the currently stable task (won't re-trigger for same task)
    # candidate_task: current streak task (may differ from confirmed)
    _confirmed_task = stream_results[0]["task"] if stream_results else -1
    _candidate_task = _confirmed_task
    _streak_start_t = stream_results[0]["t"] if stream_results else 0
    _streak_len = 0

    for r in stream_results[1:]:
        tid = r["task"]
        if tid != _candidate_task:
            # Task changed → reset candidate streak
            _candidate_task = tid
            _streak_start_t = r["t"]
            _streak_len = 1
        else:
            _streak_len += 1
            if _streak_len == DEBOUNCE and _candidate_task != _confirmed_task:
                # Sustained switch on a DIFFERENT task than confirmed → boundary
                detected_bnd.append(_streak_start_t)
                _confirmed_task = _candidate_task  # update confirmed to new task

    print(f"  True:     {true_boundaries}")
    print(f"  Detected: {detected_bnd}")

    TOL = int(ADAPT_BUFFER * STRIDE * 2.5)   # = 3750 ts
    print(f"  Tolerance: ±{TOL} ts")

    matched_true, delays = set(), []
    for det_t in detected_bnd:
        for i, tb in enumerate(true_boundaries):
            if i not in matched_true and abs(det_t - tb) <= TOL:
                matched_true.add(i)
                delays.append(det_t - tb)
                break

    tp = len(matched_true)
    fp = len(detected_bnd) - tp
    fn = len(true_boundaries) - tp
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1_d = 2*prec*rec / max(prec+rec, 1e-9)
    mean_lag = float(np.mean(delays)) if delays else float("nan")

    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1_d:.3f}")
    if not np.isnan(mean_lag):
        print(f"  Mean lag: {mean_lag:.0f} ts  ({mean_lag/60:.1f} min at 1 Hz)")

    # ------------------------------------------------------------------
    # AUROC per segment (adaptive)
    # ------------------------------------------------------------------
    def seg_auroc(res_list, labels_all, t0_s, t1_s):
        n = t1_s - t0_s
        sc = np.zeros(n, dtype=np.float32)
        cnt = np.zeros(n, dtype=np.int32)
        for r in res_list:
            t = r["t"]
            if t0_s <= t < t1_s:
                lo, hi = t - t0_s, min(t - t0_s + SEQ_LEN, n)
                sc[lo:hi] = np.maximum(sc[lo:hi], r["score"])
                cnt[lo:hi] += 1
        lbl = labels_all[t0_s:t1_s]
        ok = cnt > 0
        if ok.sum() < SEQ_LEN or len(np.unique(lbl[ok])) < 2:
            return float("nan")
        try:
            return float(roc_auc_score(lbl[ok], sc[ok]))
        except Exception:
            return float("nan")

    au_a = [
        seg_auroc(stream_results, stream_lbl, 0,   T),
        seg_auroc(stream_results, stream_lbl, T,   2*T),
        seg_auroc(stream_results, stream_lbl, 2*T, 3*T),
    ]
    au_s = [float("nan"), au_s_T2, au_s_T3]

    def _f(v): return f"{v:.4f}" if not np.isnan(v) else "nan"
    print("\n[AUROC per segment]")
    print(f"  {'Segment':<22} {'Adaptive':>10} {'Static':>10}  Delta")
    print("  " + "-"*52)
    for i, nm in enumerate(seg_names):
        delta = (au_a[i]-au_s[i]) if not (np.isnan(au_a[i]) or np.isnan(au_s[i])) else float("nan")
        d_str = f"{delta:+.4f}" if not np.isnan(delta) else "—"
        print(f"  {nm:<22} {_f(au_a[i]):>10} {_f(au_s[i]):>10}  {d_str}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    def _safe(v): return None if isinstance(v, float) and np.isnan(v) else v

    out = {
        "experiment": "cross_domain_e2e_v2",
        "design": "3-stage (fit+validate+detect only, no new keys during stream)",
        "cpm_bank_size": len(model.cpm_bank),
        "segments": seg_names,
        "transition_detection": {
            "true_boundaries": true_boundaries,
            "detected_boundaries": detected_bnd,
            "tolerance_timesteps": TOL,
            "TP": tp, "FP": fp, "FN": fn,
            "precision": prec, "recall": rec, "f1": f1_d,
            "delays_timesteps": delays,
            "mean_delay_timesteps": _safe(mean_lag),
        },
        "auroc": {
            "adaptive": {nm: _safe(v) for nm, v in zip(["T1","T2","T3"], au_a)},
            "static":   {"T2": _safe(au_s[1]), "T3": _safe(au_s[2])},
        },
        "routing_accuracy": {
            "T1_SMD": routing_acc[0],
            "T2_MSL": routing_acc[1],
            "T3_SMD": routing_acc[2],
        },
        "total_time_min": (time.time() - t_start) / 60,
        "timestamp": datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "cross_domain_e2e_v2_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "="*70)
    print("CROSS-DOMAIN E2E v2 — FINAL SUMMARY")
    print("="*70)
    print(f"  Transition: P={prec:.3f} R={rec:.3f} F1={f1_d:.3f}  lag={_safe(mean_lag)} ts")
    print(f"  T2 AUROC: adaptive={_f(au_a[1])}  static={_f(au_s[1])}")
    print(f"  T3 AUROC: adaptive={_f(au_a[2])}  static={_f(au_s[2])}")
    print(f"  Routing : T1={routing_acc[0]:.1%}  T2={routing_acc[1]:.1%}  T3={routing_acc[2]:.1%}")
    print(f"  CPM bank: {len(model.cpm_bank)} entries (NO new entries created)")
    print(f"  Time: {out['total_time_min']:.1f} min")
    print(f"  Results: {out_path}")
    return out


def run_smd_adaptive():
    """
    SMD experiment with Adaptive Frequency Routing (validation).
    SMD is a HIGH-FREQUENCY dataset — the router should give α≈1 (INR dominant)
    and adaptive score should be similar to or slightly better than pure INR.
    This confirms the router does NOT hurt high-frequency datasets.
    """
    import time, warnings
    t0 = time.time()

    print("\n" + "=" * 70)
    print("SMD — Adaptive Frequency Routing Validation")
    print("=" * 70)

    smd_train, smd_test, smd_labels = load_dataset("smd")

    model = build_model("smd", use_llm=False, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    print("\n[Stage 1] fit_regime on SMD train...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eidx = model.fit_regime(
            torch.from_numpy(smd_train).to(DEVICE),
            regime_id="SMD_server",
            warmup_stride=WARMUP_STRIDE,
        )

    val_n = int(len(smd_train) * 0.20)
    print(f"\n[Stage 2] validate_regime on SMD train tail ({val_n} rows)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.validate_regime(
            normal_data=torch.from_numpy(smd_train[:-val_n]).to(DEVICE),
            real_data=torch.from_numpy(smd_train[-val_n:]).to(DEVICE),
            regime_id="SMD_val",
            entry_idx=eidx,
            val_stride=STRIDE,
        )

    print("\n[Stage 3] detect() on SMD test (frozen)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inr_results = model.detect(
            torch.from_numpy(smd_test).to(DEVICE),
            stride=STRIDE,
            score_batch_size=SCORE_BATCH_SIZE,
        )

    print("\n[Router] Fitting AdaptiveFrequencyRouter on SMD train...")
    router = AdaptiveFrequencyRouter(hf_frac=0.5)
    router.fit(smd_train, seq_len=SEQ_LEN, stride=WARMUP_STRIDE)

    print("\n[Eval] Comparing scoring strategies on SMD...")
    metrics_inr = evaluate_results(inr_results, smd_labels, SEQ_LEN)
    print(f"  (A) Standard INR only:  AUROC={metrics_inr['auroc']:.4f}  F1={metrics_inr['f1']:.4f}")

    # Pure drift
    ts = np.array([r["t"] for r in inr_results])
    wins_test = np.stack([
        smd_test[t : min(t + SEQ_LEN, len(smd_test))] if (t + SEQ_LEN <= len(smd_test))
        else np.pad(smd_test[t:], ((0, t + SEQ_LEN - len(smd_test)), (0, 0)))
        for t in ts
    ], axis=0)
    stats_test = router._window_stats(wins_test)
    drift_raw  = router._mahalanobis(stats_test)
    drift_results = [{**r, "score": float(d)} for r, d in zip(inr_results, drift_raw)]
    metrics_drift = evaluate_results(drift_results, smd_labels, SEQ_LEN)
    print(f"  (B) Pure Drift (Mahal): AUROC={metrics_drift['auroc']:.4f}  F1={metrics_drift['f1']:.4f}")

    # Adaptive
    adaptive_results, r_hf_arr, alpha_arr = router.score(smd_test, inr_results, seq_len=SEQ_LEN)
    metrics_adaptive = evaluate_results(adaptive_results, smd_labels, SEQ_LEN)
    print(f"  (C) Adaptive (blend):   AUROC={metrics_adaptive['auroc']:.4f}  F1={metrics_adaptive['f1']:.4f}")

    print(f"\n  r_hf stats: mean={r_hf_arr.mean():.4f}  std={r_hf_arr.std():.4f}")
    print(f"  alpha stats: mean={alpha_arr.mean():.4f}  (expected ≈ 1.0 for HF dataset)")

    elapsed = (time.time() - t0) / 60
    out = {
        "experiment": "smd_adaptive",
        "inr":      {"auroc": metrics_inr["auroc"],      "f1": metrics_inr["f1"]},
        "drift":    {"auroc": metrics_drift["auroc"],    "f1": metrics_drift["f1"]},
        "adaptive": {"auroc": metrics_adaptive["auroc"], "f1": metrics_adaptive["f1"]},
        "rhf_mean": float(r_hf_arr.mean()),
        "alpha_mean": float(alpha_arr.mean()),
        "total_time_min": elapsed,
    }
    out_path = os.path.join(RESULTS_DIR, "smd_adaptive_seed42.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results saved: {out_path}  ({elapsed:.1f} min)")
    return out


def run_psm_main():
    """
    3-stage On-autoPilot evaluation on PSM (Pooled Server Metrics, 25-ch, eBay).
    Stage 1: fit_regime on normal train data
    Stage 2: validate_regime with real test data (SWD calibration)
    Stage 3: frozen detect() on full test set
    """
    import time, warnings
    t0 = time.time()

    print("=" * 70)
    print("PSM — On-autoPilot 3-stage evaluation")
    print("=" * 70)

    psm_train, psm_test, psm_labels = load_psm()

    # Build model with PSM config (25 channels, 5 groups)
    # use_llm=False: raw input → INR (GPT-2 suppresses HF anomaly signal)
    model = build_model("psm", use_llm=False, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    # ------------------------------------------------------------------
    # Stage 1: fit_regime on confirmed-normal training data
    # ------------------------------------------------------------------
    print("\n[Stage 1] fit_regime on PSM train (confirmed normal)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eidx = model.fit_regime(
            torch.from_numpy(psm_train).to(DEVICE),
            regime_id="PSM_server",
            warmup_stride=WARMUP_STRIDE,
        )
    print(f"  CPM bank: {len(model.cpm_bank)} entries (entry #{eidx}=PSM)")

    # ------------------------------------------------------------------
    # Stage 2: validate_regime with TAIL of normal train data
    # (avoids 27.8% anomaly contamination in test set)
    # ------------------------------------------------------------------
    val_n = int(len(psm_train) * 0.20)  # last 20% of train (all normal)
    print(f"\n[Stage 2] validate_regime on PSM train tail [{len(psm_train)-val_n}:] (normal-only, {val_n} rows)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conv = model.validate_regime(
            normal_data=torch.from_numpy(psm_train[:-val_n]).to(DEVICE),
            real_data=torch.from_numpy(psm_train[-val_n:]).to(DEVICE),
            regime_id="PSM_server_val",
            entry_idx=eidx,
            val_stride=STRIDE,
        )
    print(f"  converged={conv.get('converged')}  steps={conv.get('steps')}  "
          f"SWD={conv['swd_history'][-1]:.4f}" if conv.get('swd_history') else "")

    # ------------------------------------------------------------------
    # Stage 3: frozen detect on full test
    # ------------------------------------------------------------------
    print("\n[Stage 3] detect() on full PSM test (frozen model)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = model.detect(
            torch.from_numpy(psm_test).to(DEVICE),
            stride=STRIDE,
            score_batch_size=SCORE_BATCH_SIZE,
        )

    metrics = evaluate_results(results, psm_labels, SEQ_LEN)

    elapsed = (time.time() - t0) / 60
    print(f"\n{'='*70}")
    print(f"PSM FINAL RESULTS")
    print(f"{'='*70}")
    print(f"  AUROC  = {metrics['auroc']:.4f}")
    print(f"  F1     = {metrics['f1']:.4f}")
    print(f"  PR-AUC = {metrics['ap']:.4f}")
    print(f"  Total time: {elapsed:.1f} min")

    out = {
        "experiment": "psm_main",
        "auroc": metrics["auroc"], "f1": metrics["f1"], "ap": metrics["ap"],
        "total_time_min": elapsed,
    }
    import json
    out_path = os.path.join(RESULTS_DIR, "psm_main_seed42.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results: {out_path}")
    return out


def load_hai() -> tuple:
    """
    Load HAI 21.03 dataset (KAIST Hardware-in-the-loop Augmented ICS).
    Train: train1~3.csv.gz  (all normal, 0% attack, 921K rows)
    Test:  test1~5.csv.gz   (1.5~2.9% attack rate, 402K rows total)
    79 sensor channels, ICS process attacks = step-change anomalies.
    """
    import gzip, csv, glob

    base = "./data/hai/hai-21.03"
    LABEL_COLS = {'time', 'attack', 'attack_P1', 'attack_P2', 'attack_P3'}

    def _read_gz(path: str) -> tuple:
        with gzip.open(path, 'rt') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
        sensor_idx = [i for i, h in enumerate(header) if h not in LABEL_COLS]
        attack_idx = header.index('attack')
        X, y = [], []
        for row in rows:
            try:
                X.append([float(row[i]) if row[i] else 0.0 for i in sensor_idx])
                y.append(int(float(row[attack_idx])))
            except (ValueError, IndexError):
                pass
        return np.array(X, dtype=np.float32), np.array(y, dtype=int)

    # Train: all 3 train files (all normal)
    train_X_parts = []
    for f in sorted(glob.glob(os.path.join(base, "train*.csv.gz"))):
        Xf, _ = _read_gz(f)
        train_X_parts.append(Xf)
    train_X = np.concatenate(train_X_parts, axis=0)

    # Test: all 5 test files
    test_X_parts, test_y_parts = [], []
    for f in sorted(glob.glob(os.path.join(base, "test*.csv.gz"))):
        Xf, yf = _read_gz(f)
        test_X_parts.append(Xf)
        test_y_parts.append(yf)
    test_X = np.concatenate(test_X_parts, axis=0)
    test_y = np.concatenate(test_y_parts, axis=0)

    # Normalise by train stats
    mu  = train_X.mean(0, keepdims=True)
    sig = train_X.std(0,  keepdims=True) + 1e-8
    train_X = (train_X - mu) / sig
    test_X  = (test_X  - mu) / sig

    # Pad to 80 channels (79 is prime, needs divisible by num_groups=8)
    pad = np.zeros((train_X.shape[0], 1), dtype=np.float32)
    train_X = np.concatenate([train_X, pad], axis=1)
    pad_t = np.zeros((test_X.shape[0], 1), dtype=np.float32)
    test_X = np.concatenate([test_X,  pad_t], axis=1)

    print(f"[HAI] train={train_X.shape}  test={test_X.shape}  "
          f"anomaly_rate={test_y.mean():.4f}")
    return train_X, test_X, test_y


def run_hai_main():
    """
    3-stage On-autoPilot evaluation on HAI 21.03 (ICS, 79-ch).
    Stage 1: fit_regime on normal train data (921K rows, 0% attack)
    Stage 2: validate_regime on tail of normal train (no contamination)
    Stage 3: frozen detect on full test set
    """
    import time, warnings
    t0 = time.time()

    print("=" * 70)
    print("HAI 21.03 — On-autoPilot 3-stage evaluation")
    print("=" * 70)

    hai_train, hai_test, hai_labels = load_hai()

    # Build model — 79 channels, use_llm=False (raw → INR)
    model = build_model("hai", use_llm=False, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    # Stage 1: fit_regime on normal train data
    # Use subset (first 100K rows) to keep fit_regime fast
    train_subset = hai_train[:100_000]
    print(f"\n[Stage 1] fit_regime on HAI train subset ({len(train_subset)} rows)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eidx = model.fit_regime(
            torch.from_numpy(train_subset).to(DEVICE),
            regime_id="HAI_ics",
            warmup_stride=WARMUP_STRIDE,
        )
    print(f"  CPM bank: {len(model.cpm_bank)} entries (entry #{eidx}=HAI)")

    # Stage 2: validate_regime on last 20% of train subset (normal-only)
    val_n = int(len(train_subset) * 0.20)
    print(f"\n[Stage 2] validate_regime on HAI train tail (normal-only, {val_n} rows)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conv = model.validate_regime(
            normal_data=torch.from_numpy(train_subset[:-val_n]).to(DEVICE),
            real_data=torch.from_numpy(train_subset[-val_n:]).to(DEVICE),
            regime_id="HAI_ics_val",
            entry_idx=eidx,
            val_stride=STRIDE,
        )
    swd_last = conv['swd_history'][-1] if conv.get('swd_history') else float('nan')
    print(f"  converged={conv.get('converged')}  steps={conv.get('steps')}  SWD={swd_last:.4f}")

    # Stage 3: frozen detect on full test
    print(f"\n[Stage 3] detect() on HAI test ({len(hai_test)} rows, frozen model)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = model.detect(
            torch.from_numpy(hai_test).to(DEVICE),
            stride=STRIDE,
            score_batch_size=SCORE_BATCH_SIZE,
        )

    metrics = evaluate_results(results, hai_labels, SEQ_LEN)
    elapsed = (time.time() - t0) / 60

    print(f"\n{'='*70}")
    print(f"HAI FINAL RESULTS")
    print(f"{'='*70}")
    print(f"  AUROC  = {metrics['auroc']:.4f}")
    print(f"  F1     = {metrics['f1']:.4f}")
    print(f"  PR-AUC = {metrics['ap']:.4f}")
    print(f"  Total time: {elapsed:.1f} min")

    out = {
        "experiment": "hai_main",
        "auroc": metrics["auroc"], "f1": metrics["f1"], "ap": metrics["ap"],
        "total_time_min": elapsed,
    }
    out_path = os.path.join(RESULTS_DIR, "hai_main_seed42.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results: {out_path}")
    return out


def load_skab() -> tuple:
    """
    Load SKAB (Skoltech Anomaly Benchmark) dataset.
    Train: anomaly-free/anomaly-free.csv  (all normal, 8 sensor channels)
    Test:  valve1/*.csv + valve2/*.csv + other/*.csv  (anomaly column included)
    Returns: (train, test, labels) as numpy arrays, z-score normalized by train stats.
    """
    import csv, glob

    base = "./data/skab"
    SENSOR_COLS = [
        "Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
        "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"
    ]

    def _read_csv(path: str, has_label: bool) -> tuple:
        with open(path) as f:
            rows = list(csv.reader(f, delimiter=';'))
        header = rows[0]
        sensor_idx = [header.index(c) for c in SENSOR_COLS]
        X, y = [], []
        for row in rows[1:]:
            try:
                X.append([float(row[i]) for i in sensor_idx])
                if has_label:
                    y.append(int(float(row[header.index("anomaly")])))
                else:
                    y.append(0)
            except (ValueError, IndexError):
                pass
        return np.array(X, dtype=np.float32), np.array(y, dtype=int)

    # Train: anomaly-free only
    train_X, _ = _read_csv(os.path.join(base, "anomaly-free", "anomaly-free.csv"),
                            has_label=False)

    # Test: all valve1/valve2/other files concatenated
    test_X_list, test_y_list = [], []
    for folder in ("valve1", "valve2", "other"):
        pattern = os.path.join(base, folder, "*.csv")
        for fpath in sorted(glob.glob(pattern)):
            Xf, yf = _read_csv(fpath, has_label=True)
            test_X_list.append(Xf)
            test_y_list.append(yf)

    test_X  = np.concatenate(test_X_list,  axis=0)
    test_y  = np.concatenate(test_y_list,  axis=0)

    # Normalise by train stats
    mu  = train_X.mean(0, keepdims=True)
    sig = train_X.std(0,  keepdims=True) + 1e-8
    train_X = (train_X - mu) / sig
    test_X  = (test_X  - mu) / sig

    print(f"[SKAB] train={train_X.shape}  test={test_X.shape}  "
          f"anomaly_rate={test_y.mean():.3f}")
    return train_X, test_X, test_y


def run_skab_main():
    """
    3-stage On-autoPilot evaluation on SKAB (pump/valve sensor, 8-ch).
    Stage 1: fit_regime on anomaly-free normal data
    Stage 2: validate_regime on tail of normal train (no contamination)
    Stage 3: frozen detect on full test set
    """
    import time, warnings
    t0 = time.time()

    print("=" * 70)
    print("SKAB — On-autoPilot 3-stage evaluation")
    print("=" * 70)

    skab_train, skab_test, skab_labels = load_skab()

    # Build model — 8 channels, use_llm=False (raw → INR, matches spectral bias design)
    model = build_model("skab", use_llm=False, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    # Stage 1: fit_regime on anomaly-free training data
    print("\n[Stage 1] fit_regime on SKAB anomaly-free train...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eidx = model.fit_regime(
            torch.from_numpy(skab_train).to(DEVICE),
            regime_id="SKAB_pump",
            warmup_stride=WARMUP_STRIDE,
        )
    print(f"  CPM bank: {len(model.cpm_bank)} entries (entry #{eidx}=SKAB)")

    # Stage 2: validate_regime on last 20% of train (normal-only, no contamination)
    val_n = int(len(skab_train) * 0.20)
    print(f"\n[Stage 2] validate_regime on SKAB train tail (normal-only, {val_n} rows)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conv = model.validate_regime(
            normal_data=torch.from_numpy(skab_train[:-val_n]).to(DEVICE),
            real_data=torch.from_numpy(skab_train[-val_n:]).to(DEVICE),
            regime_id="SKAB_pump_val",
            entry_idx=eidx,
            val_stride=STRIDE,
        )
    swd_last = conv['swd_history'][-1] if conv.get('swd_history') else float('nan')
    print(f"  converged={conv.get('converged')}  steps={conv.get('steps')}  SWD={swd_last:.4f}")

    # Stage 3: frozen detect on full test
    print("\n[Stage 3] detect() on full SKAB test (frozen model)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = model.detect(
            torch.from_numpy(skab_test).to(DEVICE),
            stride=STRIDE,
            score_batch_size=SCORE_BATCH_SIZE,
        )

    metrics = evaluate_results(results, skab_labels, SEQ_LEN)
    elapsed = (time.time() - t0) / 60

    print(f"\n{'='*70}")
    print(f"SKAB FINAL RESULTS")
    print(f"{'='*70}")
    print(f"  AUROC  = {metrics['auroc']:.4f}")
    print(f"  F1     = {metrics['f1']:.4f}")
    print(f"  PR-AUC = {metrics['ap']:.4f}")
    print(f"  Total time: {elapsed:.1f} min")

    out = {
        "experiment": "skab_main",
        "auroc": metrics["auroc"], "f1": metrics["f1"], "ap": metrics["ap"],
        "total_time_min": elapsed,
    }
    out_path = os.path.join(RESULTS_DIR, "skab_main_seed42.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results: {out_path}")
    return out


# ---------------------------------------------------------------------------
# Adaptive Frequency Router
# ---------------------------------------------------------------------------

class AdaptiveFrequencyRouter:
    """
    Dual-path anomaly scorer based on high-frequency power ratio (r_hf).

    Architecture:
      - High r_hf window (spike-like anomaly)  → rely on INR spectral-bias score
      - Low r_hf window  (gradual-drift anomaly) → rely on Mahalanobis drift score
      - Blending: final = α(r_hf) × inr_norm + (1-α) × drift_norm
        where α = clip(r_hf / r_hf_normal_mean, 0, 1)

    Fit on confirmed-normal training windows; zero additional trainable parameters.
    """

    def __init__(self, hf_frac: float = 0.5):
        """
        hf_frac : fraction of FFT bins treated as high-frequency (top hf_frac).
        """
        self.hf_frac = hf_frac
        self.normal_mean: Optional[np.ndarray] = None
        self.normal_inv_cov: Optional[np.ndarray] = None
        self.drift_p95: float = 1.0
        self.normal_rhf_mean: float = 0.5
        self.normal_rhf_std: float = 0.1

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _window_stats(self, wins: np.ndarray) -> np.ndarray:
        """[N, W, d] → [N, 2d]: per-channel mean and std."""
        return np.concatenate([wins.mean(1), wins.std(1)], axis=1)

    def _rhf_batch(self, wins: np.ndarray) -> np.ndarray:
        """[N, W, d] → [N]: mean high-freq power ratio per window."""
        fft_mag = np.abs(np.fft.rfft(wins, axis=1))          # [N, W//2+1, d]
        power   = fft_mag ** 2                                 # [N, W//2+1, d]
        n_bins  = power.shape[1]
        hf_start = int(n_bins * (1.0 - self.hf_frac))
        hf_power = power[:, hf_start:, :].sum(axis=(1, 2))   # [N]
        tot_power = power.sum(axis=(1, 2)) + 1e-10             # [N]
        return hf_power / tot_power

    def _mahalanobis(self, stats: np.ndarray) -> np.ndarray:
        """[N, 2d] → [N]: Mahalanobis distance from normal_mean."""
        diff = stats - self.normal_mean
        return np.sqrt(np.clip(
            np.einsum('ni,ij,nj->n', diff, self.normal_inv_cov, diff),
            0, None
        ))

    # ------------------------------------------------------------------
    # Fit / Score
    # ------------------------------------------------------------------
    def fit(self, train_data: np.ndarray, seq_len: int = 100, stride: int = 50) -> None:
        """
        Fit the drift detector on confirmed-normal training data.

        Parameters
        ----------
        train_data : [T, d] float32, all-normal timesteps
        seq_len    : window length (must match inference)
        stride     : sub-sampling stride to keep memory small
        """
        T, d = train_data.shape
        n_wins = max(1, (T - seq_len) // stride + 1)
        wins = np.stack([train_data[i*stride : i*stride + seq_len]
                         for i in range(n_wins)], axis=0)   # [N, W, d]

        stats = self._window_stats(wins)                      # [N, 2d]
        self.normal_mean = stats.mean(0)                      # [2d]

        cov = np.cov(stats.T) + 1e-6 * np.eye(stats.shape[1])
        self.normal_inv_cov = np.linalg.pinv(cov)

        normal_drift = self._mahalanobis(stats)
        self.drift_p95 = float(np.percentile(normal_drift, 95)) + 1e-8

        rhf = self._rhf_batch(wins)
        self.normal_rhf_mean = float(rhf.mean())
        self.normal_rhf_std  = float(rhf.std()) + 1e-8

        print(f"  [Router] fitted  n_wins={n_wins}  "
              f"r_hf_mean={self.normal_rhf_mean:.4f}±{self.normal_rhf_std:.4f}  "
              f"drift_p95={self.drift_p95:.4f}")

    def score(self, test_data: np.ndarray,
              inr_results: list,
              seq_len: int = 100) -> tuple:
        """
        Compute adaptive blended scores for all windows in inr_results.

        Parameters
        ----------
        test_data   : [T, d] float32 test time-series
        inr_results : list of dicts with keys 't' and 'score' (from model.detect())
        seq_len     : window length

        Returns
        -------
        blended_results : list of dicts (same format, score replaced)
        r_hf_arr        : [N] r_hf value per window
        alpha_arr       : [N] blend weight (1=INR, 0=drift)
        """
        T = len(test_data)
        ts  = np.array([r["t"] for r in inr_results])
        inr_scores = np.array([r["score"] for r in inr_results], dtype=np.float64)

        # Build windows [N, W, d]
        wins = np.stack([
            test_data[t : min(t + seq_len, T)] if (t + seq_len <= T)
            else np.pad(test_data[t:], ((0, t + seq_len - T), (0, 0)))
            for t in ts
        ], axis=0)

        r_hf  = self._rhf_batch(wins)                # [N]
        stats = self._window_stats(wins)              # [N, 2d]
        drift_raw  = self._mahalanobis(stats)         # [N]

        # Normalise both to comparable unit scale
        inr_p95   = float(np.percentile(inr_scores, 95)) + 1e-8
        inr_norm  = inr_scores  / inr_p95
        drift_norm = drift_raw  / self.drift_p95

        # Blend weight α: based on how far r_hf EXCEEDS the normal baseline.
        # α → 0  when r_hf ≈ normal_mean  (gradual drift domain → drift detector)
        # α → 1  when r_hf >> normal_mean  (spike/step-change → INR spectral bias)
        # Threshold: 3σ above normal mean (covers 99.7% of normal windows at α=1)
        excess = r_hf - self.normal_rhf_mean
        alpha  = np.clip(excess / (3.0 * self.normal_rhf_std + 1e-8), 0.0, 1.0)

        blended = alpha * inr_norm + (1.0 - alpha) * drift_norm

        blended_results = [
            {**r, "score": float(b)}
            for r, b in zip(inr_results, blended)
        ]
        return blended_results, r_hf, alpha

    def dataset_route(self, inr_results: list, test_data: np.ndarray,
                      seq_len: int = 100,
                      hf_threshold: float = 0.05) -> tuple:
        """
        Dataset-level routing: choose scoring method ONCE based on
        normal_rhf_mean computed during fit().

          normal_rhf_mean < hf_threshold  → Drift (Mahalanobis): gradual drift
          normal_rhf_mean >= hf_threshold → INR spectral bias: spike detection

        This avoids per-window blending noise and is calibration-free.
        Returns (results, method_used: str)
        """
        if self.normal_rhf_mean < hf_threshold:
            method = "drift"
            ts = np.array([r["t"] for r in inr_results])
            T  = len(test_data)
            wins = np.stack([
                test_data[t : min(t + seq_len, T)] if (t + seq_len <= T)
                else np.pad(test_data[t:], ((0, t + seq_len - T), (0, 0)))
                for t in ts
            ], axis=0)
            stats    = self._window_stats(wins)
            drift_raw = self._mahalanobis(stats)
            results  = [{**r, "score": float(d)} for r, d in zip(inr_results, drift_raw)]
        else:
            method  = "inr"
            results = inr_results

        print(f"  [Router] r_hf_mean={self.normal_rhf_mean:.4f}  "
              f"threshold={hf_threshold}  → {method.upper()} detector selected")
        return results, method


def run_psm_adaptive():
    """
    PSM experiment with Adaptive Frequency Routing.

    Compares three scoring strategies on PSM (gradual drift, 27.8% anomaly):
      (A) Standard INR: pure spectral-bias reconstruction error
      (B) Pure Drift:   Mahalanobis distance of window statistics (no INR)
      (C) Adaptive:     α(r_hf) × INR_norm + (1-α) × Drift_norm

    The adaptive router is expected to improve on (A) because PSM anomalies
    are low-frequency gradual degradation events that INR cannot detect well.
    """
    import time, warnings
    t0 = time.time()

    print("\n" + "=" * 70)
    print("PSM — Adaptive Frequency Routing Experiment")
    print("=" * 70)

    psm_train, psm_test, psm_labels = load_psm()

    # ------------------------------------------------------------------
    # Build and run standard 3-stage On-autoPilot (same as run_psm_main)
    # ------------------------------------------------------------------
    model = build_model("psm", use_llm=False, outer_steps=OUTER_STEPS,
                        seed=42, key_mode="stats")

    print("\n[Stage 1] fit_regime on PSM train (confirmed normal)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eidx = model.fit_regime(
            torch.from_numpy(psm_train).to(DEVICE),
            regime_id="PSM_server",
            warmup_stride=WARMUP_STRIDE,
        )
    print(f"  CPM bank: {len(model.cpm_bank)} entries")

    val_n = int(len(psm_train) * 0.20)
    print(f"\n[Stage 2] validate_regime on PSM train tail (normal-only, {val_n} rows)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conv = model.validate_regime(
            normal_data=torch.from_numpy(psm_train[:-val_n]).to(DEVICE),
            real_data=torch.from_numpy(psm_train[-val_n:]).to(DEVICE),
            regime_id="PSM_server_val",
            entry_idx=eidx,
            val_stride=STRIDE,
        )

    print("\n[Stage 3] detect() on full PSM test (frozen model)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inr_results = model.detect(
            torch.from_numpy(psm_test).to(DEVICE),
            stride=STRIDE,
            score_batch_size=SCORE_BATCH_SIZE,
        )

    # ------------------------------------------------------------------
    # Fit Adaptive Frequency Router on normal training data
    # ------------------------------------------------------------------
    print("\n[Router] Fitting AdaptiveFrequencyRouter on PSM train...")
    router = AdaptiveFrequencyRouter(hf_frac=0.5)
    router.fit(psm_train, seq_len=SEQ_LEN, stride=WARMUP_STRIDE)

    # ------------------------------------------------------------------
    # Compare scoring strategies
    # ------------------------------------------------------------------
    print("\n[Eval] Comparing scoring strategies...")

    # (A) Standard INR score
    metrics_inr = evaluate_results(inr_results, psm_labels, SEQ_LEN)
    print(f"  (A) Standard INR only:  AUROC={metrics_inr['auroc']:.4f}  "
          f"F1={metrics_inr['f1']:.4f}")

    # (B) Pure Drift score (Mahalanobis, no INR)
    # Build fake results using drift score only
    ts  = np.array([r["t"] for r in inr_results])
    wins_test = np.stack([
        psm_test[t : min(t + SEQ_LEN, len(psm_test))] if (t + SEQ_LEN <= len(psm_test))
        else np.pad(psm_test[t:], ((0, t + SEQ_LEN - len(psm_test)), (0, 0)))
        for t in ts
    ], axis=0)
    stats_test = router._window_stats(wins_test)
    drift_raw  = router._mahalanobis(stats_test)
    drift_results = [{**r, "score": float(d)} for r, d in zip(inr_results, drift_raw)]
    metrics_drift = evaluate_results(drift_results, psm_labels, SEQ_LEN)
    print(f"  (B) Pure Drift (Mahal): AUROC={metrics_drift['auroc']:.4f}  "
          f"F1={metrics_drift['f1']:.4f}")

    # (C) Adaptive blended score
    adaptive_results, r_hf_arr, alpha_arr = router.score(
        psm_test, inr_results, seq_len=SEQ_LEN)
    metrics_adaptive = evaluate_results(adaptive_results, psm_labels, SEQ_LEN)
    print(f"  (C) Adaptive (blend):   AUROC={metrics_adaptive['auroc']:.4f}  "
          f"F1={metrics_adaptive['f1']:.4f}")

    print(f"\n  r_hf stats: mean={r_hf_arr.mean():.4f}  "
          f"std={r_hf_arr.std():.4f}  "
          f"min={r_hf_arr.min():.4f}  max={r_hf_arr.max():.4f}")
    print(f"  alpha stats: mean={alpha_arr.mean():.4f}  "
          f"(1=INR dominant, 0=drift dominant)")

    elapsed = (time.time() - t0) / 60
    print(f"\n  Total time: {elapsed:.1f} min")

    out = {
        "experiment": "psm_adaptive",
        "inr":      {"auroc": metrics_inr["auroc"],      "f1": metrics_inr["f1"],      "ap": metrics_inr["ap"]},
        "drift":    {"auroc": metrics_drift["auroc"],    "f1": metrics_drift["f1"],    "ap": metrics_drift["ap"]},
        "adaptive": {"auroc": metrics_adaptive["auroc"], "f1": metrics_adaptive["f1"], "ap": metrics_adaptive["ap"]},
        "rhf_mean": float(r_hf_arr.mean()),
        "alpha_mean": float(alpha_arr.mean()),
        "total_time_min": elapsed,
    }
    out_path = os.path.join(RESULTS_DIR, "psm_adaptive_seed42.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results saved: {out_path}")
    return out


def run_smd_continual_comparison():
    """
    Continual-setting comparison on SMD (3 sequential tasks).

    Evaluates three approaches in the T1 → T2 → T3 continual scenario:
      1. No-Adapt   : T1 model frozen throughout; no recalibration on T2/T3.
      2. Seq-Retrain: fresh model trained from random init on each task's
                      normal data (no knowledge transfer).
      3. On-autoPilot: warm-start recalibration from θ_{t-1} (ours).

    All three share the same T1 normal training data and use identical
    evaluation segments and hyperparameters.  Results are saved to
    results/smd_continual_comparison.json.
    """
    import copy, warnings
    print("=" * 70)
    print("Continual-Setting Comparison — SMD (T1 → T2 → T3)")
    print("  1. No-Adapt   (T1 model frozen)")
    print("  2. Seq-Retrain (fresh init per task, no warm-start)")
    print("  3. On-autoPilot (warm-start from θ_{t-1})")
    print("=" * 70)

    t_start = time.time()
    train_full, test_full, labels_full = load_dataset("smd")

    N = len(train_full)
    T = N // 3  # ~9493 timesteps per regime
    splits = {"T1": (0, T), "T2": (T, 2*T), "T3": (2*T, N)}
    train_segs = {k: train_full[s:e] for k, (s, e) in splits.items()}
    test_segs  = {k: test_full[s:e]  for k, (s, e) in splits.items()}
    label_segs = {k: labels_full[s:e] for k, (s, e) in splits.items()}

    for k in splits:
        print(f"  {k}: anomaly_rate={label_segs[k].mean():.3f}  len={len(train_segs[k])}")

    STEPS = OUTER_STEPS  # 50

    # ------------------------------------------------------------------
    # Shared: fit T1 (clean baseline — same for all 3 conditions)
    # ------------------------------------------------------------------
    print("\n[Shared] Training T1 (Spec A, 0% anomaly) ...")
    model_t1 = build_model("smd", use_llm=True, outer_steps=STEPS, seed=42)
    warmup(model_t1, train_segs["T1"])
    conv_t1 = validate(model_t1, train_segs["T1"], test_segs["T1"],
                       val_frac=0.5, swd_patience=5, max_outer_steps=STEPS)
    print(f"  SWD converged={conv_t1.get('converged')}  steps={conv_t1.get('steps')}")

    # T1 theta snapshot for warm-start
    theta1 = model_t1.self_tuning_engine.snapshot_theta(
        model_t1.inr, model_t1.weight_predictor)

    out = {}  # results container

    # ------------------------------------------------------------------
    # 1. No-Adapt baseline: T1 model frozen → eval on T2, T3
    # ------------------------------------------------------------------
    print("\n[1/3] No-Adapt baseline (T1 model frozen) ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_na_t2 = run_inference(model_t1, test_segs["T2"])
        res_na_t3 = run_inference(model_t1, test_segs["T3"])

    def _ev(res, lbl):
        try:
            m = evaluate_results(res, lbl, SEQ_LEN)
            return {"auroc": round(m["auroc"], 4), "f1": round(m["f1"], 4),
                    "ap": round(m["ap"], 4)}
        except Exception:
            return {"auroc": float("nan"), "f1": float("nan"), "ap": float("nan")}

    m_na_t2 = _ev(res_na_t2, label_segs["T2"])
    m_na_t3 = _ev(res_na_t3, label_segs["T3"])
    print(f"  T2 AUROC={m_na_t2['auroc']:.4f}  T3 AUROC={m_na_t3['auroc']:.4f}")
    out["no_adapt"] = {"T2": m_na_t2, "T3": m_na_t3}

    # ------------------------------------------------------------------
    # 2. Sequential-Retrain: fresh model from random init per task
    # ------------------------------------------------------------------
    print("\n[2/3] Sequential-Retrain (cold-start per task) ...")

    # T2 retrain (fresh)
    model_rt2 = build_model("smd", use_llm=True, outer_steps=STEPS, seed=42)
    warmup(model_rt2, train_segs["T2"])
    conv_rt2 = validate(model_rt2, train_segs["T2"], test_segs["T2"],
                        val_frac=0.5, swd_patience=5, max_outer_steps=STEPS)
    print(f"  T2 retrain: converged={conv_rt2.get('converged')}  steps={conv_rt2.get('steps')}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_rt2 = run_inference(model_rt2, test_segs["T2"])
    m_rt2 = _ev(res_rt2, label_segs["T2"])

    # T3 retrain (fresh, does NOT use T2 knowledge)
    model_rt3 = build_model("smd", use_llm=True, outer_steps=STEPS, seed=42)
    warmup(model_rt3, train_segs["T3"])
    conv_rt3 = validate(model_rt3, train_segs["T3"], test_segs["T3"],
                        val_frac=0.5, swd_patience=5, max_outer_steps=STEPS)
    print(f"  T3 retrain: converged={conv_rt3.get('converged')}  steps={conv_rt3.get('steps')}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_rt3 = run_inference(model_rt3, test_segs["T3"])
    m_rt3 = _ev(res_rt3, label_segs["T3"])

    print(f"  T2 AUROC={m_rt2['auroc']:.4f}  T3 AUROC={m_rt3['auroc']:.4f}")
    out["seq_retrain"] = {"T2": m_rt2, "T3": m_rt3}

    # ------------------------------------------------------------------
    # 3. On-autoPilot: warm-start recalibration
    # ------------------------------------------------------------------
    print("\n[3/3] On-autoPilot (warm-start from θ_{t-1}) ...")

    # T2 — warm-start from θ1
    model_ws2 = build_model("smd", use_llm=True, outer_steps=STEPS, seed=42)
    model_ws2.inr.load_state_dict(theta1["inr"])
    model_ws2.weight_predictor.load_state_dict(theta1["weight_pred"])
    warmup(model_ws2, train_segs["T2"])
    conv_ws2 = validate(model_ws2, train_segs["T2"], test_segs["T2"],
                        val_frac=0.5, swd_patience=5, max_outer_steps=STEPS)
    print(f"  T2 warm-start: converged={conv_ws2.get('converged')}  steps={conv_ws2.get('steps')}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_ws2 = run_inference(model_ws2, test_segs["T2"])
    m_ws2 = _ev(res_ws2, label_segs["T2"])

    theta2 = model_ws2.self_tuning_engine.snapshot_theta(
        model_ws2.inr, model_ws2.weight_predictor)

    # T3 — warm-start from θ2
    model_ws3 = build_model("smd", use_llm=True, outer_steps=STEPS, seed=42)
    model_ws3.inr.load_state_dict(theta2["inr"])
    model_ws3.weight_predictor.load_state_dict(theta2["weight_pred"])
    warmup(model_ws3, train_segs["T3"])
    conv_ws3 = validate(model_ws3, train_segs["T3"], test_segs["T3"],
                        val_frac=0.5, swd_patience=5, max_outer_steps=STEPS)
    print(f"  T3 warm-start: converged={conv_ws3.get('converged')}  steps={conv_ws3.get('steps')}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_ws3 = run_inference(model_ws3, test_segs["T3"])
    m_ws3 = _ev(res_ws3, label_segs["T3"])

    print(f"  T2 AUROC={m_ws2['auroc']:.4f}  T3 AUROC={m_ws3['auroc']:.4f}")
    out["on_autopilot"] = {"T2": m_ws2, "T3": m_ws3}

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = (time.time() - t_start) / 60
    print("\n" + "=" * 70)
    print("CONTINUAL COMPARISON — FINAL SUMMARY")
    print("=" * 70)
    print(f"  {'Method':<20} {'T2 AUROC':>10} {'T3 AUROC':>10} {'Avg':>10}")
    print("  " + "-" * 52)
    for method_key, label in [
        ("no_adapt",    "No-Adapt"),
        ("seq_retrain", "Seq-Retrain"),
        ("on_autopilot","On-autoPilot"),
    ]:
        t2a = out[method_key]["T2"]["auroc"]
        t3a = out[method_key]["T3"]["auroc"]
        avg = (t2a + t3a) / 2 if not (
            isinstance(t2a, float) and (t2a != t2a)) else float("nan")
        print(f"  {label:<20} {t2a:>10.4f} {t3a:>10.4f} {avg:>10.4f}")

    result = {
        "experiment": "smd_continual_comparison",
        "tasks": {"T1": "0% anomaly", "T2": "16.4% anomaly", "T3": "12.0% anomaly"},
        "methods": out,
        "total_time_min": round(elapsed, 2),
        "timestamp": __import__("datetime").datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "smd_continual_comparison.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Time: {elapsed:.1f} min")
    print(f"  Results: {out_path}")
    return result


def run_smd_multiseed():
    """
    Multi-seed validation for SMD main result (Table 1).

    Runs the full 3-stage pipeline (warmup → validate → inference) with
    seeds 42, 123, 456 and reports mean ± std for AUROC, F1, PR-AUC.

    Seed 42 result is loaded from existing results/smd_main_seed42.json
    if available (avoiding redundant ~20-min re-run).
    """
    import warnings
    print("=" * 70)
    print("Multi-seed SMD Validation  (seeds: 42, 123, 456)")
    print("=" * 70)

    t_start = time.time()
    train_data, test_data, labels = load_dataset("smd")
    SEEDS = [42, 123, 456]
    records = []

    for seed in SEEDS:
        seed_path = os.path.join(RESULTS_DIR, f"smd_main_seed{seed}.json")
        # Reuse existing result for seed 42
        if seed == 42 and os.path.exists(seed_path):
            with open(seed_path) as f:
                rec = json.load(f)
            records.append(rec)
            print(f"  Seed {seed}: loaded from cache  "
                  f"AUROC={rec['auroc']:.4f}  F1={rec['f1']:.4f}")
            continue

        print(f"\n  Seed {seed}: running full 3-stage pipeline ...")
        t0 = time.time()
        model = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS, seed=seed)

        warmup(model, train_data)
        validate(model, train_data, test_data,
                 val_frac=0.2, swd_patience=5, swd_eps=1e-3, max_outer_steps=100)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = run_inference(model, test_data,
                                    adapt_buffer=DATASET_HPS["smd"]["adapt_buffer"])
        metrics = evaluate_results(results, labels, SEQ_LEN)

        elapsed_s = time.time() - t0
        rec = {
            "auroc": metrics["auroc"], "ap": metrics["ap"], "f1": metrics["f1"],
            "seed": seed, "dataset": "smd", "config": "full_model",
            "runtime_sec": elapsed_s,
            "timestamp": __import__("datetime").datetime.now().isoformat(),
        }
        with open(seed_path, "w") as f:
            json.dump(rec, f, indent=2)
        records.append(rec)
        print(f"  Seed {seed}: AUROC={rec['auroc']:.4f}  F1={rec['f1']:.4f}  "
              f"({elapsed_s/60:.1f} min)")

    # Aggregate  (np already imported at module top)
    aurocs = np.array([r["auroc"] for r in records])
    f1s    = np.array([r["f1"]    for r in records])
    aps    = np.array([r["ap"]    for r in records])

    summary = {
        "experiment": "smd_multiseed",
        "seeds": SEEDS,
        "auroc": {"mean": float(aurocs.mean()), "std": float(aurocs.std()),
                  "values": aurocs.tolist()},
        "f1":    {"mean": float(f1s.mean()),    "std": float(f1s.std()),
                  "values": f1s.tolist()},
        "ap":    {"mean": float(aps.mean()),    "std": float(aps.std()),
                  "values": aps.tolist()},
        "total_time_min": round((time.time() - t_start) / 60, 2),
        "timestamp": __import__("datetime").datetime.now().isoformat(),
    }

    out_path = os.path.join(RESULTS_DIR, "smd_multiseed_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("MULTI-SEED SUMMARY")
    print("=" * 70)
    print(f"  AUROC : {aurocs.mean():.4f} ± {aurocs.std():.4f}  "
          f"(values: {[f'{v:.4f}' for v in aurocs]})")
    print(f"  F1    : {f1s.mean():.4f} ± {f1s.std():.4f}")
    print(f"  PR-AUC: {aps.mean():.4f} ± {aps.std():.4f}")
    print(f"  Results: {out_path}")
    return summary


def run_contamination_sweep():
    """
    Contamination-Induced Drift Experiment (key novelty experiment).

    For each contamination level η ∈ [0%, 5%, 10%, 14%, 20%, 30%]:
      1. Build a contaminated T2 adaptation stream at level η
         (η = fraction of windows that contain ≥1 anomalous timestep).
      2. 3-stage (frozen): validate_regime(contaminated stream) → detect(T3).
      3. Continuous adapt (detect_and_adapt): adapt on contaminated stream →
         detect(T3).
      4. Evaluate AUROC on held-out T3 for both conditions.

    Expected result: 3-stage AUROC is stable across η; continuous-adapt AUROC
    degrades monotonically as η increases, because Wasserstein calibration
    biases toward anomalous patterns.

    Results saved to: results/smd_contamination_sweep.json
    """
    import copy, warnings

    print("=" * 70)
    print("Contamination-Induced Drift Sweep — SMD")
    print("  eta levels: 0%, 5%, 10%, 14%, 20%, 30%")
    print("=" * 70)

    t_start = time.time()
    train_full, test_full, labels_full = load_dataset("smd")

    N = len(train_full)
    T = N // 3
    train_t1 = train_full[0:T]        # clean normal data for T1 training
    test_t2  = test_full[T:2*T]       # adaptation stream (mixed anomaly)
    label_t2 = labels_full[T:2*T]
    test_t3  = test_full[2*T:N]       # held-out evaluation set
    label_t3 = labels_full[2*T:N]

    print(f"  T1 train : {len(train_t1)} ts")
    print(f"  T2 adapt : {len(test_t2)} ts, natural_eta={label_t2.mean():.3f}")
    print(f"  T3 holdout: {len(test_t3)} ts, anomaly_rate={label_t3.mean():.3f}")

    # ------------------------------------------------------------------
    # Helper: build contaminated stream at target eta
    # ------------------------------------------------------------------
    def make_contaminated_stream(data, labels, target_eta, rng):
        """
        Window data into non-overlapping SEQ_LEN chunks, tag each chunk as
        anomalous (any label == 1) or normal, then subsample/oversample the
        anomaly chunks to reach target_eta.  Returns (stream_data, stream_labels).
        """
        n_win = len(data) // SEQ_LEN
        windows    = [data[i*SEQ_LEN:(i+1)*SEQ_LEN]   for i in range(n_win)]
        win_labels = [labels[i*SEQ_LEN:(i+1)*SEQ_LEN] for i in range(n_win)]
        is_anom    = np.array([bool(l.any()) for l in win_labels])

        norm_idx = np.where(~is_anom)[0]
        anom_idx = np.where(is_anom)[0]
        n_norm   = len(norm_idx)
        n_anom   = len(anom_idx)
        nat_eta  = n_anom / max(1, n_norm + n_anom)
        print(f"    natural_eta={nat_eta:.3f}  "
              f"({n_norm} normal + {n_anom} anomaly windows)")

        if target_eta == 0.0:
            sel_norm = list(norm_idx)
            sel_anom = []
        else:
            # Desired ratio: n_anom_target / (n_norm + n_anom_target) = target_eta
            n_anom_target = max(1, round(target_eta * n_norm / (1.0 - target_eta)))
            if n_anom_target <= n_anom:
                sel_anom = list(rng.choice(anom_idx, size=n_anom_target, replace=False))
            else:
                sel_anom = list(rng.choice(anom_idx, size=n_anom_target, replace=True))
            sel_norm = list(norm_idx)

        # Rebuild in temporal order (sorted indices preserve original ordering)
        all_idx = sorted(sel_norm + sel_anom)
        stream_data   = np.concatenate([windows[i]    for i in all_idx], axis=0)
        stream_labels = np.concatenate([win_labels[i] for i in all_idx], axis=0)
        actual_eta = float(stream_labels.mean())
        print(f"    target_eta={target_eta:.2f}  actual_eta={actual_eta:.3f}  "
              f"stream_len={len(stream_data)}")
        return stream_data, stream_labels

    # ------------------------------------------------------------------
    # Train T1 base model once (clean; shared across all η conditions)
    # ------------------------------------------------------------------
    print("\n[Shared] Training T1 base model on clean normal data ...")
    model_base = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS, seed=42)
    warmup(model_base, train_t1)
    theta_t1 = model_base.self_tuning_engine.snapshot_theta(
        model_base.inr, model_base.weight_predictor)
    print(f"  T1 fit done. CPM bank size: {len(model_base.cpm_bank)}")
    del model_base  # free memory

    ETA_LEVELS = [0.0, 0.05, 0.10, 0.14, 0.20, 0.30]
    rng = np.random.default_rng(42)
    sweep_results = {}

    for eta in ETA_LEVELS:
        print(f"\n{'─'*50}")
        print(f"η = {eta:.2f}  ({eta*100:.0f}%  contamination)")
        print(f"{'─'*50}")

        stream_data, stream_labels = make_contaminated_stream(
            test_t2, label_t2, eta, rng)

        x_normal = torch.from_numpy(train_t1).to(DEVICE)
        x_stream = torch.from_numpy(stream_data).to(DEVICE)
        x_t3     = torch.from_numpy(test_t3).to(DEVICE)

        # ── Condition A: 3-stage frozen ──────────────────────────────
        print("  [A] 3-stage: validate_regime → frozen detect ...")
        model_3s = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS, seed=42)
        model_3s.inr.load_state_dict(theta_t1["inr"])
        model_3s.weight_predictor.load_state_dict(theta_t1["weight_pred"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warmup(model_3s, train_t1)
            model_3s.validate_regime(
                normal_data=x_normal,
                real_data=x_stream,
                regime_id="validate",
                val_stride=STRIDE,
                swd_patience=5,
                swd_eps=1e-3,
                max_outer_steps=OUTER_STEPS,
            )
            res_3s = model_3s.detect(x_t3, stride=STRIDE,
                                     score_batch_size=SCORE_BATCH_SIZE)
        try:
            m_3s = evaluate_results(res_3s, label_t3, SEQ_LEN)
            auroc_3s = m_3s["auroc"]
        except Exception as exc:
            print(f"    eval error: {exc}")
            auroc_3s = float("nan")
        print(f"  [A] 3-stage    T3 AUROC = {auroc_3s:.4f}")
        del model_3s

        # ── Condition B: Continuous adapt (detect_and_adapt) ─────────
        print("  [B] Continuous: detect_and_adapt → detect ...")
        model_ca = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS, seed=42)
        model_ca.inr.load_state_dict(theta_t1["inr"])
        model_ca.weight_predictor.load_state_dict(theta_t1["weight_pred"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warmup(model_ca, train_t1)
            model_ca.detect_and_adapt(
                x_stream,
                window_size=SEQ_LEN,
                stride=STRIDE,
                adapt_buffer=DATASET_HPS["smd"]["adapt_buffer"],
                score_batch_size=SCORE_BATCH_SIZE,
            )
            res_ca = model_ca.detect(x_t3, stride=STRIDE,
                                     score_batch_size=SCORE_BATCH_SIZE)
        try:
            m_ca = evaluate_results(res_ca, label_t3, SEQ_LEN)
            auroc_ca = m_ca["auroc"]
        except Exception as exc:
            print(f"    eval error: {exc}")
            auroc_ca = float("nan")
        print(f"  [B] Continuous T3 AUROC = {auroc_ca:.4f}")
        del model_ca

        delta = (auroc_ca - auroc_3s) if not (
            np.isnan(auroc_ca) or np.isnan(auroc_3s)) else float("nan")
        sweep_results[f"{eta:.2f}"] = {
            "eta": eta,
            "actual_eta": float(stream_labels.mean()),
            "auroc_3stage": round(auroc_3s, 4) if not np.isnan(auroc_3s) else None,
            "auroc_continuous": round(auroc_ca, 4) if not np.isnan(auroc_ca) else None,
            "delta": round(delta, 4) if not np.isnan(delta) else None,
        }

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    elapsed = (time.time() - t_start) / 60
    print("\n" + "=" * 70)
    print("CONTAMINATION SWEEP — SUMMARY")
    print("=" * 70)
    print(f"  {'eta':>6}  {'3-stage':>10}  {'Continuous':>10}  {'Delta':>9}")
    print("  " + "-" * 44)
    for eta in ETA_LEVELS:
        r = sweep_results[f"{eta:.2f}"]
        a3 = r["auroc_3stage"]     or float("nan")
        ac = r["auroc_continuous"] or float("nan")
        dl = r["delta"]            or float("nan")
        print(f"  {eta:>6.2f}  {a3:>10.4f}  {ac:>10.4f}  {dl:>+9.4f}")

    out = {
        "experiment": "smd_contamination_sweep",
        "description": (
            "Contamination-Induced Drift: 3-stage frozen vs continuous adapt "
            "evaluated on T3 holdout for varying η contamination of T2 stream."
        ),
        "t1_train_len": int(len(train_t1)),
        "t2_adapt_len": int(len(test_t2)),
        "t3_holdout_len": int(len(test_t3)),
        "t3_anomaly_rate": float(label_t3.mean()),
        "eta_levels": ETA_LEVELS,
        "results": sweep_results,
        "total_time_min": round(elapsed, 2),
        "timestamp": datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "smd_contamination_sweep.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Total time : {elapsed:.1f} min")
    print(f"  Results    : {out_path}")
    return out


def run_crossdomain_contamination_sweep():
    """
    Cross-Domain Contamination-Induced Drift Sweep (SMD → MSL).

    Cleanest test of the contamination hypothesis:
      - Base model trained on SMD (clean) only.
      - New domain encountered: MSL (contaminated at rate η).
      - 3-stage: validate_regime uses CLEAN MSL normal data for STE inner
        loop; contaminated stream only affects augmentation SWD calibration.
      - Continuous: detect_and_adapt updates INR/weight_predictor DIRECTLY
        from contaminated MSL stream during drift-triggered adaptation.
      - Both evaluate on the same fixed MSL holdout (last 30% of MSL test).

    Because MSL and SMD are completely different systems (spacecraft vs server),
    contamination-induced bias should be clearly visible as AUROC degradation
    on the MSL holdout for the continuous-adapt condition as η increases.

    Results saved to: results/crossdomain_contamination_sweep.json
    """
    import copy, warnings

    print("=" * 70)
    print("Cross-Domain Contamination Sweep  (SMD → MSL)")
    print("  Base domain : SMD  (clean Stage-1 training)")
    print("  New domain  : MSL  (contaminated adaptation stream)")
    print("  Evaluation  : MSL holdout AUROC  (last 30%% of MSL test)")
    print("  η levels    : 0%%, 5%%, 10%%, 14%%, 20%%, 30%%")
    print("=" * 70)

    t_start = time.time()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    smd_train, _, _ = load_dataset("smd")

    msl_train_raw = np.load("./data/msl/train.npy").astype(np.float32)
    msl_test_raw  = np.load("./data/msl/test.npy").astype(np.float32)
    msl_labels    = np.load("./data/msl/labels.npy").astype(int)

    # Project MSL to 38-channel (top-38 by variance) to match SMD model dim
    msl_mu   = msl_train_raw.mean(0, keepdims=True)
    msl_sig  = np.clip(msl_train_raw.std(0, keepdims=True), 1e-8, None)
    msl_n    = (msl_train_raw - msl_mu) / msl_sig
    msl_test_n = (msl_test_raw - msl_mu) / msl_sig
    top38       = np.argsort(msl_n.var(0))[::-1][:38]
    msl_train38 = msl_n[:, top38].astype(np.float32)       # clean MSL normal
    msl_test38  = msl_test_n[:, top38].astype(np.float32)

    # Split MSL test: 70% adaptation stream, 30% holdout
    ADAPT_FRAC  = 0.70
    adapt_len   = int(len(msl_test38) * ADAPT_FRAC)
    msl_adapt      = msl_test38[:adapt_len]
    msl_holdout    = msl_test38[adapt_len:]
    msl_adapt_lbl  = msl_labels[:adapt_len]
    msl_holdout_lbl = msl_labels[adapt_len:]

    print(f"\n  SMD train    : {len(smd_train)} ts  (38-ch, clean)")
    print(f"  MSL train    : {len(msl_train38)} ts  (38-ch top-var, clean)")
    print(f"  MSL adapt    : {len(msl_adapt)} ts  natural_η={msl_adapt_lbl.mean():.3f}")
    print(f"  MSL holdout  : {len(msl_holdout)} ts  anomaly_rate={msl_holdout_lbl.mean():.3f}")

    # ------------------------------------------------------------------
    # Helper: build contaminated stream at target η
    # ------------------------------------------------------------------
    def make_contaminated_stream(data, labels, target_eta, rng):
        n_win      = len(data) // SEQ_LEN
        windows    = [data[i*SEQ_LEN:(i+1)*SEQ_LEN]   for i in range(n_win)]
        win_labels = [labels[i*SEQ_LEN:(i+1)*SEQ_LEN] for i in range(n_win)]
        is_anom    = np.array([bool(l.any()) for l in win_labels])
        norm_idx   = np.where(~is_anom)[0]
        anom_idx   = np.where(is_anom)[0]
        n_norm, n_anom = len(norm_idx), len(anom_idx)
        nat_eta    = n_anom / max(1, n_norm + n_anom)
        print(f"    natural_η={nat_eta:.3f}  ({n_norm} normal + {n_anom} anomaly windows)")

        if target_eta == 0.0:
            sel_norm, sel_anom = list(norm_idx), []
        else:
            n_anom_t = max(1, round(target_eta * n_norm / max(1e-9, 1.0 - target_eta)))
            sel_anom = list(rng.choice(anom_idx, size=n_anom_t,
                                       replace=(n_anom_t > n_anom)))
            sel_norm = list(norm_idx)

        all_idx       = sorted(sel_norm + sel_anom)
        stream_data   = np.concatenate([windows[i]    for i in all_idx], axis=0)
        stream_labels = np.concatenate([win_labels[i] for i in all_idx], axis=0)
        actual_eta    = float(stream_labels.mean())
        print(f"    target_η={target_eta:.2f}  actual_η={actual_eta:.3f}  "
              f"len={len(stream_data)}")
        return stream_data, stream_labels

    # ------------------------------------------------------------------
    # Stage 1: fit_regime on SMD clean data (shared base model)
    # ------------------------------------------------------------------
    print("\n[Stage 1] fit_regime — SMD clean data only ...")
    model_base = build_model("smd", use_llm=True, outer_steps=OUTER_STEPS,
                             seed=42, key_mode="stats")
    model_base.fit_regime(
        torch.from_numpy(smd_train).to(DEVICE),
        regime_id="SMD", warmup_stride=WARMUP_STRIDE,
    )
    print(f"  CPM bank: {len(model_base.cpm_bank)} entry (SMD only)")

    # Pre-build tensors for reuse
    x_normal_msl  = torch.from_numpy(msl_train38).to(DEVICE)
    x_holdout_msl = torch.from_numpy(msl_holdout).to(DEVICE)

    ETA_LEVELS   = [0.0, 0.05, 0.10, 0.14, 0.20, 0.30]
    rng          = np.random.default_rng(42)
    sweep_results = {}

    for eta in ETA_LEVELS:
        print(f"\n{'─'*55}")
        print(f"η = {eta:.2f}  ({eta*100:.0f}%%  contamination)")
        print(f"{'─'*55}")

        stream_data, stream_labels = make_contaminated_stream(
            msl_adapt, msl_adapt_lbl, eta, rng)
        x_stream = torch.from_numpy(stream_data.astype(np.float32)).to(DEVICE)

        # ── Condition A: 3-stage (clean STE, contaminated SWD only) ──────────
        # validate_regime inner loop uses clean msl_train38 (no contamination
        # of INR / weight_predictor).  Contaminated stream affects only the
        # augmentation SWD calibration (outer loop).
        print("  [A] 3-stage : validate_regime(clean STE inner + contaminated SWD)")
        model_3s = copy.deepcopy(model_base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_3s.validate_regime(
                normal_data=x_normal_msl,
                real_data=x_stream,
                regime_id="MSL_val",
                val_stride=STRIDE,
                swd_patience=5,
                swd_eps=1e-3,
                max_outer_steps=OUTER_STEPS,
            )
            res_3s = model_3s.detect(
                x_holdout_msl, stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
        try:
            auroc_3s = evaluate_results(res_3s, msl_holdout_lbl, SEQ_LEN)["auroc"]
        except Exception as exc:
            print(f"    3-stage eval error: {exc}")
            auroc_3s = float("nan")
        print(f"  [A] 3-stage    MSL holdout AUROC = {auroc_3s:.4f}")
        del model_3s

        # ── Condition B: Continuous adapt (detect_and_adapt) ─────────────────
        # detect_and_adapt updates INR + weight_predictor DIRECTLY from the
        # contaminated MSL stream when a regime transition is triggered.
        # Anomalous patterns in the stream bias the model toward anomalies.
        print("  [B] Continuous: detect_and_adapt(contaminated stream)")
        model_ca = copy.deepcopy(model_base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_ca.detect_and_adapt(
                x_stream,
                window_size=SEQ_LEN,
                stride=STRIDE,
                adapt_buffer=DATASET_HPS["smd"]["adapt_buffer"],
                score_batch_size=SCORE_BATCH_SIZE,
            )
            res_ca = model_ca.detect(
                x_holdout_msl, stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
        try:
            auroc_ca = evaluate_results(res_ca, msl_holdout_lbl, SEQ_LEN)["auroc"]
        except Exception as exc:
            print(f"    continuous eval error: {exc}")
            auroc_ca = float("nan")
        print(f"  [B] Continuous MSL holdout AUROC = {auroc_ca:.4f}")
        del model_ca

        delta = (auroc_ca - auroc_3s) if not (
            np.isnan(auroc_ca) or np.isnan(auroc_3s)) else float("nan")
        sweep_results[f"{eta:.2f}"] = {
            "eta": eta,
            "actual_eta": float(stream_labels.mean()),
            "auroc_3stage":    round(auroc_3s, 4) if not np.isnan(auroc_3s) else None,
            "auroc_continuous": round(auroc_ca, 4) if not np.isnan(auroc_ca) else None,
            "delta": round(delta, 4) if not np.isnan(delta) else None,
        }

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = (time.time() - t_start) / 60
    print("\n" + "=" * 70)
    print("CROSS-DOMAIN CONTAMINATION SWEEP — SUMMARY")
    print("=" * 70)
    print(f"  {'η':>6}  {'3-stage':>10}  {'Continuous':>10}  {'Δ(cont−3s)':>12}")
    print("  " + "-" * 46)
    for eta in ETA_LEVELS:
        r  = sweep_results[f"{eta:.2f}"]
        a3 = r["auroc_3stage"]     or float("nan")
        ac = r["auroc_continuous"] or float("nan")
        dl = r["delta"]            or float("nan")
        print(f"  {eta:>6.2f}  {a3:>10.4f}  {ac:>10.4f}  {dl:>+12.4f}")

    out = {
        "experiment": "crossdomain_contamination_sweep",
        "description": (
            "Cross-domain contamination: base=SMD, adapt/eval=MSL. "
            "3-stage inner loop uses clean MSL normal data (robust); "
            "continuous adapt uses contaminated MSL stream (biased)."
        ),
        "base_domain": "SMD (38-ch)",
        "new_domain":  "MSL (top-38 of 55-ch)",
        "msl_adapt_len": int(len(msl_adapt)),
        "msl_holdout_len": int(len(msl_holdout)),
        "msl_holdout_anomaly_rate": float(msl_holdout_lbl.mean()),
        "eta_levels": ETA_LEVELS,
        "results": sweep_results,
        "total_time_min": round(elapsed, 2),
        "timestamp": datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "crossdomain_contamination_sweep.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Total time : {elapsed:.1f} min")
    print(f"  Results    : {out_path}")
    return out


def run_msl_psm_contamination_sweep():
    """
    Cross-Domain Contamination-Induced Drift Sweep (MSL → PSM).

    Second CID validation on a completely independent domain pair:
      - Base model trained on MSL spacecraft telemetry (top-25 channels).
      - New domain: PSM (Pooled Server Metrics, 25 channels).
      - Same 3-stage vs. continuous-adapt protocol as SMD→MSL experiment.

    MSL (spacecraft) and PSM (server pool) have entirely different physical
    processes and anomaly mechanisms, making cross-domain contamination
    clearly harmful for continuous adaptation.

    Results saved to: results/msl_psm_contamination_sweep.json
    """
    import copy, warnings

    print("=" * 70)
    print("Cross-Domain Contamination Sweep  (MSL → PSM)")
    print("  Base domain : MSL  (top-25-ch spacecraft telemetry)")
    print("  New domain  : PSM  (25-ch pooled server metrics)")
    print("  Evaluation  : PSM holdout AUROC  (last 30%% of PSM test)")
    print("  η levels    : 0%%, 5%%, 10%%, 14%%, 20%%, 30%%")
    print("=" * 70)

    t_start = time.time()

    # ------------------------------------------------------------------
    # Load MSL (base domain) — project to top-25 channels by variance
    # ------------------------------------------------------------------
    msl_train_raw = np.load("./data/msl/train.npy").astype(np.float32)
    msl_mu   = msl_train_raw.mean(0, keepdims=True)
    msl_sig  = np.clip(msl_train_raw.std(0, keepdims=True), 1e-8, None)
    msl_n    = (msl_train_raw - msl_mu) / msl_sig
    top25    = np.argsort(msl_n.var(0))[::-1][:25]
    msl_train25 = msl_n[:, top25].astype(np.float32)   # (T_msl, 25) clean

    print(f"\n  MSL train (top-25ch): {msl_train25.shape}  [clean base-domain data]")

    # ------------------------------------------------------------------
    # Load PSM (new domain) — already 25 channels
    # ------------------------------------------------------------------
    psm_train, psm_test, psm_labels = load_psm()   # normalised by load_psm()
    print(f"  PSM test: {psm_test.shape}  anomaly_rate={psm_labels.mean():.3f}")

    # Split PSM test: 70% adaptation stream, 30% holdout
    ADAPT_FRAC      = 0.70
    adapt_len       = int(len(psm_test) * ADAPT_FRAC)
    psm_adapt       = psm_test[:adapt_len]
    psm_holdout     = psm_test[adapt_len:]
    psm_adapt_lbl   = psm_labels[:adapt_len]
    psm_holdout_lbl = psm_labels[adapt_len:]

    print(f"  PSM adapt  : {len(psm_adapt)} ts  natural_η={psm_adapt_lbl.mean():.3f}")
    print(f"  PSM holdout: {len(psm_holdout)} ts  anomaly_rate={psm_holdout_lbl.mean():.3f}")

    # ------------------------------------------------------------------
    # Helper: build contaminated stream at target η
    # ------------------------------------------------------------------
    def make_contaminated_stream(data, labels, target_eta, rng):
        n_win      = len(data) // SEQ_LEN
        windows    = [data[i*SEQ_LEN:(i+1)*SEQ_LEN]   for i in range(n_win)]
        win_labels = [labels[i*SEQ_LEN:(i+1)*SEQ_LEN] for i in range(n_win)]
        is_anom    = np.array([bool(l.any()) for l in win_labels])
        norm_idx   = np.where(~is_anom)[0]
        anom_idx   = np.where(is_anom)[0]
        n_norm, n_anom = len(norm_idx), len(anom_idx)
        nat_eta    = n_anom / max(1, n_norm + n_anom)
        print(f"    natural_η={nat_eta:.3f}  ({n_norm} normal + {n_anom} anomaly windows)")

        if target_eta == 0.0:
            sel_norm, sel_anom = list(norm_idx), []
        else:
            n_anom_t = max(1, round(target_eta * n_norm / max(1e-9, 1.0 - target_eta)))
            sel_anom = list(rng.choice(anom_idx, size=n_anom_t,
                                       replace=(n_anom_t > n_anom)))
            sel_norm = list(norm_idx)

        all_idx       = sorted(sel_norm + sel_anom)
        stream_data   = np.concatenate([windows[i]    for i in all_idx], axis=0)
        stream_labels = np.concatenate([win_labels[i] for i in all_idx], axis=0)
        actual_eta    = float(stream_labels.mean())
        print(f"    target_η={target_eta:.2f}  actual_η={actual_eta:.3f}  "
              f"len={len(stream_data)}")
        return stream_data, stream_labels

    # ------------------------------------------------------------------
    # Stage 1: fit_regime on MSL clean data  (25-ch model)
    # ------------------------------------------------------------------
    print("\n[Stage 1] fit_regime — MSL top-25ch clean data ...")
    # Use PSM config for model (input_dim=25, num_groups=5)
    model_base = build_model("psm", use_llm=True, outer_steps=OUTER_STEPS,
                             seed=42, key_mode="stats")
    model_base.fit_regime(
        torch.from_numpy(msl_train25).to(DEVICE),
        regime_id="MSL", warmup_stride=WARMUP_STRIDE,
    )
    print(f"  CPM bank: {len(model_base.cpm_bank)} entry (MSL only)")

    # Pre-build tensors for reuse
    x_normal_psm  = torch.from_numpy(psm_train.astype(np.float32)).to(DEVICE)
    x_holdout_psm = torch.from_numpy(psm_holdout.astype(np.float32)).to(DEVICE)

    ETA_LEVELS    = [0.0, 0.05, 0.10, 0.14, 0.20, 0.30]
    rng           = np.random.default_rng(42)
    sweep_results = {}

    for eta in ETA_LEVELS:
        print(f"\n{'─'*55}")
        print(f"η = {eta:.2f}  ({eta*100:.0f}%%  contamination)")
        print(f"{'─'*55}")

        stream_data, stream_labels = make_contaminated_stream(
            psm_adapt, psm_adapt_lbl, eta, rng)
        x_stream = torch.from_numpy(stream_data.astype(np.float32)).to(DEVICE)

        # ── Condition A: 3-stage ────────────────────────────────────────────
        # STE inner loop uses clean PSM train data; contaminated stream only
        # affects augmentation SWD calibration (outer loop).
        print("  [A] 3-stage : validate_regime(clean PSM train + contaminated adapt)")
        model_3s = copy.deepcopy(model_base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_3s.validate_regime(
                normal_data=x_normal_psm,
                real_data=x_stream,
                regime_id="PSM_val",
                val_stride=STRIDE,
                swd_patience=5,
                swd_eps=1e-3,
                max_outer_steps=OUTER_STEPS,
            )
            res_3s = model_3s.detect(
                x_holdout_psm, stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
        try:
            auroc_3s = evaluate_results(res_3s, psm_holdout_lbl, SEQ_LEN)["auroc"]
        except Exception as exc:
            print(f"    3-stage eval error: {exc}")
            auroc_3s = float("nan")
        print(f"  [A] 3-stage    PSM holdout AUROC = {auroc_3s:.4f}")
        del model_3s

        # ── Condition B: Continuous adapt ───────────────────────────────────
        # detect_and_adapt updates INR + weight_predictor directly from the
        # contaminated PSM stream during drift-triggered adaptation.
        print("  [B] Continuous: detect_and_adapt(contaminated PSM stream)")
        model_ca = copy.deepcopy(model_base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_ca.detect_and_adapt(
                x_stream,
                window_size=SEQ_LEN,
                stride=STRIDE,
                adapt_buffer=DATASET_HPS.get("psm", {}).get("adapt_buffer", ADAPT_BUFFER),
                score_batch_size=SCORE_BATCH_SIZE,
            )
            res_ca = model_ca.detect(
                x_holdout_psm, stride=STRIDE, score_batch_size=SCORE_BATCH_SIZE)
        try:
            auroc_ca = evaluate_results(res_ca, psm_holdout_lbl, SEQ_LEN)["auroc"]
        except Exception as exc:
            print(f"    continuous eval error: {exc}")
            auroc_ca = float("nan")
        print(f"  [B] Continuous PSM holdout AUROC = {auroc_ca:.4f}")
        del model_ca

        delta = (auroc_ca - auroc_3s) if not (
            np.isnan(auroc_ca) or np.isnan(auroc_3s)) else float("nan")
        sweep_results[f"{eta:.2f}"] = {
            "eta": eta,
            "actual_eta": float(stream_labels.mean()),
            "auroc_3stage":    round(auroc_3s, 4) if not np.isnan(auroc_3s) else None,
            "auroc_continuous": round(auroc_ca, 4) if not np.isnan(auroc_ca) else None,
            "delta": round(delta, 4) if not np.isnan(delta) else None,
        }

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = (time.time() - t_start) / 60
    print("\n" + "=" * 70)
    print("MSL→PSM CONTAMINATION SWEEP — SUMMARY")
    print("=" * 70)
    print(f"  {'η':>6}  {'3-stage':>10}  {'Continuous':>10}  {'Δ(cont−3s)':>12}")
    print("  " + "-" * 46)
    for eta in ETA_LEVELS:
        r  = sweep_results[f"{eta:.2f}"]
        a3 = r["auroc_3stage"]     or float("nan")
        ac = r["auroc_continuous"] or float("nan")
        dl = r["delta"]            or float("nan")
        print(f"  {eta:>6.2f}  {a3:>10.4f}  {ac:>10.4f}  {dl:>+12.4f}")

    out = {
        "experiment": "msl_psm_contamination_sweep",
        "description": (
            "Cross-domain contamination: base=MSL (top-25ch), new/eval=PSM. "
            "3-stage inner loop uses clean PSM train data (robust); "
            "continuous adapt uses contaminated PSM stream (biased)."
        ),
        "base_domain": "MSL (top-25 of 55-ch)",
        "new_domain":  "PSM (25-ch pooled server metrics)",
        "psm_adapt_len": int(len(psm_adapt)),
        "psm_holdout_len": int(len(psm_holdout)),
        "psm_holdout_anomaly_rate": float(psm_holdout_lbl.mean()),
        "eta_levels": ETA_LEVELS,
        "results": sweep_results,
        "total_time_min": round(elapsed, 2),
        "timestamp": datetime.now().isoformat(),
    }
    out_path = os.path.join(RESULTS_DIR, "msl_psm_contamination_sweep.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Total time : {elapsed:.1f} min")
    print(f"  Results    : {out_path}")
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "smd_quick":
        run_smd_quick()
    elif len(sys.argv) > 1 and sys.argv[1] == "smd_hfamp":
        run_smd_hfamp()
    elif len(sys.argv) > 1 and sys.argv[1] == "smd_multiregime":
        run_smd_multiregime()
    elif len(sys.argv) > 1 and sys.argv[1] == "ceaa_scaling":
        run_ceaa_scaling()
    elif len(sys.argv) > 1 and sys.argv[1] == "smd_e2e":
        run_smd_e2e_stream()
    elif len(sys.argv) > 1 and sys.argv[1] == "cross_domain_e2e":
        tau = float(sys.argv[2]) if len(sys.argv) > 2 else 0.75
        run_cross_domain_e2e(tau_drift_override=tau)
    elif len(sys.argv) > 1 and sys.argv[1] == "multiregime":
        run_multiregime_integrated()
    elif len(sys.argv) > 1 and sys.argv[1] == "psm":
        run_psm_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "skab":
        run_skab_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "hai":
        run_hai_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "psm_adaptive":
        run_psm_adaptive()
    elif len(sys.argv) > 1 and sys.argv[1] == "smd_adaptive":
        run_smd_adaptive()
    elif len(sys.argv) > 1 and sys.argv[1] == "cross_domain_e2e_v2":
        run_cross_domain_e2e_v2()
    elif len(sys.argv) > 1 and sys.argv[1] == "smd_continual":
        run_smd_continual_comparison()
    elif len(sys.argv) > 1 and sys.argv[1] == "smd_multiseed":
        run_smd_multiseed()
    elif len(sys.argv) > 1 and sys.argv[1] == "contamination_sweep":
        run_contamination_sweep()
    elif len(sys.argv) > 1 and sys.argv[1] == "crossdomain_contamination":
        run_crossdomain_contamination_sweep()
    elif len(sys.argv) > 1 and sys.argv[1] == "msl_psm_contamination":
        run_msl_psm_contamination_sweep()
    else:
        main()

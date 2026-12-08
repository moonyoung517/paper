"""
compare_baselines.py — Five-way consistent baseline comparison.

Methods (all use identical INR backbone, use_llm=False):

  oracle     fit_regime(all domains, clean) OFFLINE
             Knows drift boundaries → at each segment start:
               validate_regime(normal_data=clean_train, real_data=stream_head) → Stage 2
               detect(frozen)                                                   → Stage 3

  freeze     fit_regime(first domain, clean) only.
             Parameters never updated. Static scoring throughout.

  sda        fit_regime(first domain, clean) only.
             No pre-built CPM keys for other domains.
             detect_and_adapt from stream (CPM entries built online, capped at 3×|domains|).

  no_3stage  fit_regime(all domains, clean) OFFLINE.
             Boundary-free: CPM detects drift autonomously.
             At adaptation: validate_regime(normal_data=STREAM_BUFFER, real_data=stream_buffer)
             → Stage 2 uses contaminated data for inner loop (no CID protection).

  ours       fit_regime(all domains, clean) OFFLINE.
             Boundary-free: CPM detects drift autonomously.
             At adaptation: validate_regime(normal_data=CLEAN_TRAIN, real_data=stream_buffer)
             → Stage 2 uses confirmed-clean data for inner loop (CID-safe).

Convergence is tracked per-method per-domain: results include stage2_converged flags.
If validate_regime does not converge, the result is still used but flagged.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from on_autopilot import OnAutoPilot
from on_autopilot.models import PromptModule


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DomainData:
    name: str
    train: np.ndarray   # normalized float32
    test:  np.ndarray
    labels: np.ndarray  # int32


def load_domain(root: Path, name: str) -> DomainData:
    for candidate in [name, f"{name}_flat"]:
        base = root / candidate
        if (base / "train.npy").exists():
            break
    else:
        raise FileNotFoundError(f"Cannot find domain '{name}' under {root}")
    train  = np.load(base / "train.npy").astype(np.float32)
    test   = np.load(base / "test.npy").astype(np.float32)
    labels = np.load(base / "labels.npy").astype(np.int32)
    mu, sig = train.mean(0, keepdims=True), train.std(0, keepdims=True) + 1e-8
    return DomainData(name, (train - mu) / sig, (test - mu) / sig, labels)


def select_channels(d: DomainData, k: int, root: Path) -> DomainData:
    """Keep k channels of a domain so every domain has the same channel count and
    no zero-padding is needed, which removes the channel-count cue from the
    fingerprint. Channels are ranked by raw training variance after discarding
    near-constant or discrete (<10 distinct values) channels; the ranking looks at
    neither test data nor labels, and nothing here is tuned for routing."""
    for candidate in [d.name, f"{d.name}_flat"]:
        base = root / candidate
        if (base / "train.npy").exists():
            break
    raw = np.load(base / "train.npy").astype(np.float64)
    ok = [j for j in range(raw.shape[1])
          if raw[:, j].std() > 1e-6 and len(np.unique(raw[:, j])) >= 10]
    if len(ok) < k:
        ok = list(range(raw.shape[1]))
    keep = sorted(sorted(ok, key=lambda j: -raw[:, j].var())[:k])
    return DomainData(d.name, d.train[:, keep], d.test[:, keep], d.labels)


def pad(x: np.ndarray, d: int) -> np.ndarray:
    if x.shape[1] == d:
        return x
    out = np.zeros((x.shape[0], d), np.float32)
    out[:, :x.shape[1]] = x
    return out


def make_sequence(scenario: str) -> List[str]:
    if scenario == "two_domain":
        return ["smd", "msl", "smd"]
    if scenario == "four_domain":
        # five_domain without SKAB, whose enrolment split does not represent its
        # test stream (enrolment_coverage.py) and whose 8 channels would cut every
        # other domain to 8 once channel counts are matched without padding.
        return ["smd", "msl", "hai", "psm", "msl", "psm", "hai", "smd"]
    return ["smd", "msl", "hai", "psm", "skab", "msl", "psm", "hai", "skab", "smd"]


def build_stream(domain_map, sequence, max_pts, target_dim):
    xs, ys, segs, cursor = [], [], [], 0
    for name in sequence:
        d = domain_map[name]
        n = min(max_pts, len(d.test)) if max_pts > 0 else len(d.test)
        x = pad(d.test[:n], target_dim)
        xs.append(x); ys.append(d.labels[:n])
        segs.append((name, cursor, cursor + n))
        cursor += n
    return np.concatenate(xs), np.concatenate(ys), segs


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(target_dim, num_groups, args, device,
                inner_steps=None, outer_steps=None) -> OnAutoPilot:
    return OnAutoPilot(
        input_dim=target_dim,
        seq_len=args.seq_len,
        llm_hidden=args.llm_hidden,
        use_llm=False,
        num_groups=num_groups,
        tau_drift=args.tau_drift,
        lambda_score=0.5,
        fps_samples=args.fps_samples,
        coreset_size=args.coreset_size,
        inner_lr=args.inner_lr,
        outer_lr=args.outer_lr,
        inner_steps=inner_steps or args.inner_steps,
        outer_steps=outer_steps or args.outer_steps,
        key_mode="stats",
        device=device,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: fit_regime on clean domain data
# ─────────────────────────────────────────────────────────────────────────────

def offline_fit(model: OnAutoPilot, domain_map: Dict[str, DomainData],
                domain_order: List[str], target_dim: int,
                max_train_windows: int, stride: int, device: torch.device) -> Dict[str, int]:
    """
    Run fit_regime for each domain in order.
    Returns mapping domain_name → CPM bank entry index.
    """
    entry_map: Dict[str, int] = {}
    for name in domain_order:
        d = domain_map[name]
        x = pad(d.train, target_dim)
        # Limit windows
        starts = list(range(0, max(1, len(x) - model.seq_len + 1), stride))[:max_train_windows]
        windows = np.stack([x[s:s + model.seq_len] for s in starts])
        x_t = torch.from_numpy(windows.reshape(-1, windows.shape[-1])).to(device)
        # fit_regime expects raw time-series (T, d), not pre-windowed
        # Pass the train array directly; fit_regime will window it internally
        x_full = torch.from_numpy(x[:starts[-1] + model.seq_len]).to(device)
        idx = model.fit_regime(x_full, regime_id=name, warmup_stride=stride)
        entry_map[name] = idx
        print(f"  [Stage1] {name:6s} → CPM entry #{idx}  "
              f"({len(windows)} windows, train_ts={len(x_full)})")
    return entry_map


# ─────────────────────────────────────────────────────────────────────────────
# Scoring utilities
# ─────────────────────────────────────────────────────────────────────────────

def score_window(model: OnAutoPilot, xw_t: torch.Tensor,
                 kn: Optional[torch.Tensor]) -> float:
    with torch.no_grad():
        s, _, _ = model.forward(xw_t, kn=kn)
    return float(s.item())


def get_kn(model: OnAutoPilot, entry_idx: int, device: torch.device):
    e = model.cpm_bank._bank[entry_idx]
    return e["kn"].to(device) if e["kn"] is not None else None


# ─────────────────────────────────────────────────────────────────────────────
# Method: FREEZE
# ─────────────────────────────────────────────────────────────────────────────

def run_freeze(model_init: OnAutoPilot, stream_x: np.ndarray,
               seq_len: int, stride: int, device: torch.device) -> np.ndarray:
    model = copy.deepcopy(model_init)
    T = len(stream_x)
    scores = np.zeros(T, np.float32)
    entry = model.cpm_bank._bank[-1]
    kn = entry["kn"].to(device) if entry["kn"] is not None else None
    for t in range(0, T - seq_len + 1, stride):
        xw = torch.from_numpy(stream_x[t:t + seq_len].astype(np.float32)).unsqueeze(0).to(device)
        v = score_window(model, xw, kn)
        scores[t:t + seq_len] = np.maximum(scores[t:t + seq_len], v)
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Method: ORACLE (knows boundaries, 3-stage with clean inner loop)
# ─────────────────────────────────────────────────────────────────────────────

def run_oracle(model_init: OnAutoPilot, domain_map: Dict[str, DomainData],
               entry_map: Dict[str, int], segments: List[Tuple[str, int, int]],
               stream_x: np.ndarray, target_dim: int,
               seq_len: int, stride: int, device: torch.device,
               stage2_outer: int, swd_patience: int,
               adapt_buffer: int) -> Tuple[np.ndarray, dict]:
    model = copy.deepcopy(model_init)
    T = len(stream_x)
    scores = np.zeros(T, np.float32)
    conv_log: dict = {}

    for domain_name, seg_start, seg_end in segments:
        entry_idx = entry_map[domain_name]
        seg_len = seg_end - seg_start

        # Stage 2: use first portion of segment as real_data
        stage2_ts = min(adapt_buffer * seq_len, seg_len // 3)
        stage2_ts = max(stage2_ts, seq_len * 2)  # at least 2 windows

        if stage2_ts <= seg_len and stage2_ts >= seq_len * 2:
            x_real_np = stream_x[seg_start:seg_start + stage2_ts]
            x_clean_np = pad(domain_map[domain_name].train, target_dim)
            x_real_t = torch.from_numpy(x_real_np.astype(np.float32)).to(device)
            x_clean_t = torch.from_numpy(x_clean_np.astype(np.float32)).to(device)
            try:
                info = model.validate_regime(
                    normal_data=x_clean_t,
                    real_data=x_real_t,
                    regime_id=f"oracle_{domain_name}",
                    entry_idx=entry_idx,
                    max_outer_steps=stage2_outer,
                    swd_patience=swd_patience,
                )
                key = f"{domain_name}_seg{seg_start}"
                conv_log[key] = {"converged": info["converged"], "steps": info["steps"]}
            except Exception as e:
                print(f"  [oracle] Stage2 failed for {domain_name}: {e}")
                conv_log[f"{domain_name}_seg{seg_start}"] = {"converged": False, "steps": 0}

        # Stage 3: detect (frozen)
        kn = get_kn(model, entry_idx, device)
        for t in range(0, seg_len - seq_len + 1, stride):
            xw = torch.from_numpy(
                stream_x[seg_start + t:seg_start + t + seq_len].astype(np.float32)
            ).unsqueeze(0).to(device)
            v = score_window(model, xw, kn)
            abs_t = seg_start + t
            scores[abs_t:abs_t + seq_len] = np.maximum(scores[abs_t:abs_t + seq_len], v)

    return scores, conv_log


# ─────────────────────────────────────────────────────────────────────────────
# Method: SDA (online CPM, detect_and_adapt, capped)
# ─────────────────────────────────────────────────────────────────────────────

def run_sda(model_init: OnAutoPilot, stream_x: np.ndarray,
            seq_len: int, stride: int, adapt_buffer: int,
            device: torch.device, max_entries: int) -> np.ndarray:
    """
    SDA wraps detect_and_adapt but stops adaptation when CPM bank hits max_entries.
    We monkey-patch cpm_bank.register to enforce the cap.
    """
    model = copy.deepcopy(model_init)

    # Patch register to cap entries
    original_register = model.cpm_bank.register
    def capped_register(*args, **kwargs):
        if len(model.cpm_bank._bank) >= max_entries:
            return len(model.cpm_bank._bank) - 1  # no-op
        return original_register(*args, **kwargs)
    model.cpm_bank.register = capped_register

    stream_t = torch.from_numpy(stream_x.astype(np.float32)).to(device)
    results = model.detect_and_adapt(
        stream_t, window_size=seq_len, stride=stride, adapt_buffer=adapt_buffer
    )
    T = len(stream_x)
    scores = np.zeros(T, np.float32)
    for r in results:
        s = r["t"]
        e = min(s + seq_len, T)
        scores[s:e] = np.maximum(scores[s:e], float(r["score"]))
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Methods: OURS / NO_3STAGE (boundary-free, pre-built CPM, custom streaming)
# ─────────────────────────────────────────────────────────────────────────────

def _kept_runs(mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    """Contiguous True runs of `mask` that are at least `min_len` long."""
    runs, start = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    return runs


def _filtered_buffer(model: OnAutoPilot, buf_raw: np.ndarray, entry_idx: int,
                     t0: int, seq_len: int, stride: int, device: torch.device,
                     keep_frac: Optional[float], use_labels: bool,
                     stream_y: Optional[np.ndarray], log: Optional[List[dict]],
                     domain: str) -> torch.Tensor:
    """Score-threshold filtering of the Stage-2 buffer (MemStream / EATA style).

    Buffer windows are scored by the detector as it stands when the transition
    is confirmed, against the entering regime's stored normality standard. The
    highest-scoring (1 - keep_frac) windows are dropped; with use_labels=True the
    windows that truly contain an anomaly are dropped instead, an upper bound on
    what any filter could achieve. Every timestep covered by a dropped window is
    removed and only contiguous runs of at least one window are passed on, so
    validate_regime never sees a window spanning an artificial seam.
    """
    from sklearn.metrics import roc_auc_score
    T = len(buf_raw)
    starts = list(range(0, T - seq_len + 1, stride))
    kn = get_kn(model, entry_idx, device)
    sc = np.array([score_window(model, torch.from_numpy(
        buf_raw[s:s + seq_len].astype(np.float32)).unsqueeze(0).to(device), kn)
        for s in starts])
    lab = None
    if stream_y is not None:
        lab = np.array([int(stream_y[t0 + s:t0 + s + seq_len].max() > 0) for s in starts])
    keep = (lab == 0) if use_labels else (sc <= np.quantile(sc, keep_frac))

    mask = np.ones(T, bool)
    for s, k in zip(starts, keep):
        if not k:
            mask[s:s + seq_len] = False
    runs = _kept_runs(mask, seq_len)
    fallback = False
    if not runs:                        # filter removed everything usable
        fallback = True
        mask = np.zeros(T, bool)
        for s, k in zip(starts, keep):
            if k:
                mask[s:s + seq_len] = True
        runs = _kept_runs(mask, seq_len) or [(0, T)]
    x = np.concatenate([buf_raw[a:b] for a, b in runs])

    if log is not None and lab is not None:
        y_buf = stream_y[t0:t0 + T]
        y_kept = np.concatenate([y_buf[a:b] for a, b in runs])
        n_anom = int(lab.sum())
        log.append({
            "domain": domain, "t_start": int(t0), "n_windows": len(starts),
            "anomalous_windows": n_anom,
            "dropped_windows": int((~keep).sum()),
            "anomalous_windows_dropped": int(((~keep) & (lab == 1)).sum()),
            "eta_before": float(y_buf.mean()),
            "eta_after": float(y_kept.mean()),
            "kept_timesteps": int(len(x)), "buffer_timesteps": int(T),
            "runs": len(runs), "fallback": fallback,
            # how well the detector's own scores separate anomalous windows
            "score_auroc": (float(roc_auc_score(lab, sc))
                            if 0 < n_anom < len(lab) else None),
        })
    return torch.from_numpy(x.astype(np.float32)).to(device)


def run_adaptive(
    model_init: OnAutoPilot,
    domain_map: Dict[str, DomainData],
    entry_map: Dict[str, int],
    stream_x: np.ndarray,
    target_dim: int,
    seq_len: int, stride: int, adapt_buffer: int,
    device: torch.device,
    tau_drift: float,
    use_clean_stage2: bool,
    stage2_outer: int,
    swd_patience: int,
    label: str = "adaptive",
    stage2_filter_keep: Optional[float] = None,
    filter_oracle: bool = False,
    stream_y: Optional[np.ndarray] = None,
    filter_log: Optional[List[dict]] = None,
) -> Tuple[np.ndarray, dict, List[dict]]:
    """
    Shared implementation for Ours (use_clean_stage2=True) and
    no_3stage (use_clean_stage2=False).

    Stage 2 trigger: CPM routing switches to a DIFFERENT entry and stays there
    for `adapt_buffer` consecutive windows (domain transition confirmed).
    This fires at every domain transition — including returns to known domains —
    so the calibration difference (clean vs contaminated inner loop) is always tested.

    After Stage 2, scoring continues with the re-calibrated entry (Stage 3).

    Returns: (scores, conv_log, transition_log)
      transition_log entries: {t_first_hint, t_confirmed, new_entry, new_domain}
        t_first_hint  = pending_start_t (first window where CPM switched routing)
        t_confirmed   = t_ptr (when adapt_buffer threshold was crossed → Stage 2 fires)
    """
    model = copy.deepcopy(model_init)
    T = len(stream_x)
    scores = np.zeros(T, np.float32)
    conv_log: dict = {}
    transition_log: List[dict] = []   # Q1 routing events

    idx_to_domain = {v: k for k, v in entry_map.items()}
    key_interval  = max(1, adapt_buffer // 10)

    # State
    current_entry    = list(entry_map.values())[0]
    pending_entry    = None   # candidate new entry accumulating
    pending_count    = 0
    pending_start_t  = None
    cooldown         = 0
    steps_since_key  = 0
    key_buf          = deque(maxlen=key_interval)
    _cached_best     = current_entry
    _cached_smax     = 1.0
    # Stage 2 is run only on the FIRST streaming encounter with each entry.
    # On domain return, stored calibrated params are retrieved directly (no re-run).
    stage2_done: set = set()

    for t_ptr in range(0, T - seq_len + 1, stride):
        xw_np = stream_x[t_ptr:t_ptr + seq_len]
        xw_t  = torch.from_numpy(xw_np.astype(np.float32)).unsqueeze(0).to(device)

        # --- Score with current entry (Stage 3) ---
        kn = get_kn(model, current_entry, device)
        v  = score_window(model, xw_t, kn)
        scores[t_ptr:t_ptr + seq_len] = np.maximum(scores[t_ptr:t_ptr + seq_len], v)

        # --- CPM key refresh (batched, rolling) ---
        if steps_since_key >= key_interval or t_ptr == 0:
            key_buf.append(xw_t.squeeze(0).detach())
            x_roll = torch.stack(list(key_buf)).to(device)
            k = model.cpm_bank.generate_key(x_raw=x_roll)
            _, best_idx, s_max = model.cpm_bank.detect_drift(k)
            # best_idx = closest matching entry regardless of tau
            _cached_best, _cached_smax = best_idx, s_max
            steps_since_key = 0
        else:
            best_idx, s_max = _cached_best, _cached_smax
            steps_since_key += 1

        if cooldown > 0:
            cooldown -= 1
            continue

        # --- Domain transition detection: CPM routes to a different entry ---
        if best_idx >= 0 and best_idx != current_entry:
            if pending_entry != best_idx:
                # New candidate — reset accumulator
                pending_entry   = best_idx
                pending_count   = 1
                pending_start_t = t_ptr
            else:
                pending_count += 1

            if pending_count >= adapt_buffer:
                target_d    = idx_to_domain.get(pending_entry)
                is_return   = pending_entry in stage2_done

                # Log Q1 routing event (every detected transition, return or new)
                transition_log.append({
                    "t_first_hint": pending_start_t,
                    "t_confirmed":  t_ptr,
                    "new_entry":    int(pending_entry),
                    "new_domain":   target_d or f"entry{pending_entry}",
                    "is_return":    is_return,
                })

                if not is_return:
                    # ── First streaming visit: run Stage 2 for online calibration
                    buf_raw = stream_x[pending_start_t: t_ptr + seq_len]
                    x_buf   = torch.from_numpy(buf_raw.astype(np.float32)).to(device)

                    if target_d is not None:
                        if use_clean_stage2:
                            clean_np = pad(domain_map[target_d].train, target_dim)
                            x_normal = torch.from_numpy(clean_np.astype(np.float32)).to(device)
                        elif stage2_filter_keep is not None or filter_oracle:
                            x_normal = _filtered_buffer(
                                model, buf_raw, pending_entry, pending_start_t,
                                seq_len, stride, device, stage2_filter_keep,
                                filter_oracle, stream_y, filter_log, target_d)
                        else:
                            x_normal = x_buf   # contaminated inner loop

                        try:
                            info = model.validate_regime(
                                normal_data=x_normal,
                                real_data=x_buf,
                                regime_id=f"{label}_{target_d}",
                                entry_idx=pending_entry,
                                max_outer_steps=stage2_outer,
                                swd_patience=swd_patience,
                            )
                            ckey = f"{target_d}_t{pending_start_t}"
                            conv_log[ckey] = {
                                "converged": info["converged"],
                                "steps":     info["steps"],
                            }
                            if not info["converged"]:
                                print(f"  [{label}] Stage2 not converged: "
                                      f"{target_d} at t={pending_start_t} "
                                      f"(steps={info['steps']})")
                        except Exception as exc:
                            print(f"  [{label}] Stage2 error ({target_d}): {exc}")
                            conv_log[f"{target_d}_t{pending_start_t}"] = {
                                "converged": False, "steps": 0}

                    stage2_done.add(pending_entry)
                else:
                    # ── Domain return: restore stored theta (INR + weight_pred + prompt),
                    # then score with the correct per-entry calibrated model state.
                    # Without this, the shared INR remains in the PREVIOUS domain's
                    # calibrated state, producing wrong scores for the returning domain.
                    entry_data = model.cpm_bank._bank[pending_entry]
                    theta = entry_data.get("theta")
                    if theta is not None:
                        if "inr" in theta:
                            model.inr.load_state_dict(
                                {k: v.to(device) for k, v in theta["inr"].items()},
                                strict=False)
                        if "weight_pred" in theta:
                            model.weight_predictor.load_state_dict(
                                {k: v.to(device) for k, v in theta["weight_pred"].items()},
                                strict=False)
                    if entry_data.get("prompt") is not None:
                        model.prompt.load_state_dict(entry_data["prompt"], strict=False)
                    print(f"  [{label}] Domain return → {target_d} at t={pending_start_t}"
                          f" (theta restored, skipping Stage 2)")

                current_entry  = pending_entry
                pending_entry  = None
                pending_count  = 0
                pending_start_t = None
                cooldown        = adapt_buffer   # debounce
        else:
            # Routing stable at current entry — cancel any pending transition
            pending_entry  = None
            pending_count  = 0
            pending_start_t = None

    return scores, conv_log, transition_log


# ─────────────────────────────────────────────────────────────────────────────
# Q1: Routing / domain-detection metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_routing_metrics(
    transition_log: List[dict],
    stream_segs: List[Tuple[str, int, int]],
    adapt_buffer: int,
    stride: int,
) -> dict:
    """
    Precision / Recall / F1 / lag / FA for domain-transition detection.

    GT boundaries: stream_segs[1:] → each seg_start is a true transition point.
    Detected boundaries: transition_log[i]["t_first_hint"] — first window where
      CPM routing switched to the new domain.

    Match tolerance: adapt_buffer * stride * 3 (generous upper bound).
    A GT boundary is matched if exactly one detected event falls in [B, B + tol].
    Unmatched detected events are false alarms (FA).
    """
    gt_boundaries = [seg_start for _, seg_start, _ in stream_segs[1:]]
    tol = adapt_buffer * stride * 3

    detected_t = [d["t_first_hint"] for d in transition_log]

    matched_gt: set  = set()
    matched_det: set = set()
    lags: List[float] = []

    early_tol = adapt_buffer * stride // 2   # allow slight early detection

    for i, b in enumerate(gt_boundaries):
        best_j, best_lag = None, float("inf")
        for j, dt in enumerate(detected_t):
            if b - early_tol <= dt <= b + tol:
                lag = dt - b   # negative = early detection
                if abs(lag) < abs(best_lag):
                    best_lag, best_j = lag, j
        if best_j is not None:
            matched_gt.add(i)
            matched_det.add(best_j)
            lags.append(best_lag)

    tp = len(matched_gt)
    fp = len(detected_t) - len(matched_det)   # false alarms
    fn = len(gt_boundaries) - tp              # missed detections

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "precision":      round(precision, 4),
        "recall":         round(recall, 4),
        "f1":             round(f1, 4),
        "lag_mean":       round(float(np.mean(lags)), 1) if lags else None,
        "lag_median":     round(float(np.median(lags)), 1) if lags else None,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "n_gt_boundaries": len(gt_boundaries),
        "n_detected":      len(detected_t),
        "detected_events": transition_log,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def global_auroc(scores, labels):
    if labels.min() == labels.max():
        return None
    return float(roc_auc_score(labels, scores))


def per_domain_auroc(scores, labels, segments):
    out: dict = {}
    for name, s, e in segments:
        y = labels[s:e]; sc = scores[s:e]
        if y.min() == y.max():
            continue
        out.setdefault(name, []).append(float(roc_auc_score(y, sc)))
    return {k: float(np.mean(v)) for k, v in out.items()}


def per_segment_auroc(scores, labels, segments):
    """Per-segment AUROC with visit index for repeated domains.
    Returns list of {domain, visit, seg_start, seg_end, n_anomaly, auroc}.
    auroc=None when all labels are identical (unmeasurable).
    """
    visit_count: dict = {}
    out = []
    for name, s, e in segments:
        visit = visit_count.get(name, 0)
        visit_count[name] = visit + 1
        y = labels[s:e]; sc = scores[s:e]
        if y.min() == y.max():
            auroc = None
        else:
            auroc = round(float(roc_auc_score(y, sc)), 4)
        out.append({
            "domain":    name,
            "visit":     visit + 1,
            "seg_start": s,
            "seg_end":   e,
            "n_anomaly": int(y.sum()),
            "auroc":     auroc,
        })
    return out


def compute_recovery(per_seg: dict, method_names: List[str]) -> dict:
    """For domains with 2+ measurable-AUROC visits, compute V1→V2 delta per method.
    Returns {domain: {method: {v1, v2, delta}}}.
    """
    ref = per_seg[method_names[0]]
    domain_valid_visits: dict = {}
    for entry in ref:
        if entry["auroc"] is not None:
            domain_valid_visits.setdefault(entry["domain"], []).append(entry["visit"])

    multi = [d for d, vs in domain_valid_visits.items() if len(vs) >= 2]
    if not multi:
        return {}

    recovery: dict = {}
    for domain in multi:
        recovery[domain] = {}
        for method in method_names:
            segs = [s for s in per_seg[method]
                    if s["domain"] == domain and s["auroc"] is not None]
            if len(segs) < 2:
                continue
            v1, v2 = segs[0]["auroc"], segs[1]["auroc"]
            recovery[domain][method] = {
                "v1": v1, "v2": v2, "delta": round(v2 - v1, 4),
            }
    return recovery


def rolling_stats(scores, labels, window, step, threshold):
    vals = []
    for s in range(0, len(scores) - window + 1, step):
        y = labels[s:s + window]
        if y.min() == y.max():
            continue
        vals.append(float(roc_auc_score(y, scores[s:s + window])))
    if not vals:
        return {"count": 0, "mean": None, "worst": None,
                "collapse": None, "below_random": None}
    return {
        "count":        len(vals),
        "mean":         float(np.mean(vals)),
        "worst":        float(min(vals)),
        "collapse":     int(sum(v < threshold for v in vals)),
        "below_random": int(sum(v < 0.5 for v in vals)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path",      default="./data")
    p.add_argument("--scenario",       choices=["two_domain","four_domain","five_domain"],
                   default="two_domain")
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--device",         default="cpu")
    p.add_argument("--seq_len",        type=int,   default=100)
    p.add_argument("--stride",         type=int,   default=10)
    p.add_argument("--adapt_buffer",   type=int,   default=50)
    p.add_argument("--max_test_points",type=int,   default=5000)
    p.add_argument("--max_train_windows", type=int, default=256)
    p.add_argument("--llm_hidden",     type=int,   default=128)
    p.add_argument("--num_groups",     type=int,   default=4)
    p.add_argument("--tau_drift",      type=float, default=0.75)
    p.add_argument("--inner_steps",    type=int,   default=2)
    p.add_argument("--outer_steps",    type=int,   default=16)
    p.add_argument("--stage2_outer",   type=int,   default=30)
    p.add_argument("--swd_patience",   type=int,   default=5)
    p.add_argument("--inner_lr",       type=float, default=1e-3)
    p.add_argument("--outer_lr",       type=float, default=1e-3)
    p.add_argument("--fps_samples",    type=int,   default=32)
    p.add_argument("--coreset_size",   type=int,   default=64)
    p.add_argument("--rolling_window", type=int,   default=1000)
    p.add_argument("--rolling_step",   type=int,   default=100)
    p.add_argument("--collapse_threshold", type=float, default=0.55)
    p.add_argument("--output",         default=None)
    p.add_argument("--common_channels", type=int, default=0,
                   help="keep this many channels per domain (no zero-padding), "
                        "so the fingerprint cannot use channel count; 0 = off")
    p.add_argument("--with_filter",    action="store_true",
                   help="also run score-filtered Stage-2 arms (run after Ours, "
                        "so the existing arms are unaffected)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    data_root = Path(args.data_path)
    sequence  = make_sequence(args.scenario)
    domains   = sorted(set(sequence))

    print(f"Loading {len(domains)} domains: {domains}")
    domain_map = {n: load_domain(data_root, n) for n in domains}
    if args.common_channels:
        domain_map = {n: select_channels(d, args.common_channels, data_root)
                      for n, d in domain_map.items()}
        print(f"common_channels={args.common_channels}: "
              + ", ".join(f"{n} {d.train.shape[1]}ch" for n, d in domain_map.items()))

    target_dim = max(d.train.shape[1] for d in domain_map.values())
    num_groups = args.num_groups
    while target_dim % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    print(f"target_dim={target_dim}  num_groups={num_groups}")

    stream_x, stream_y, stream_segs = build_stream(
        domain_map, sequence, args.max_test_points, target_dim)
    print(f"Stream: {len(stream_x)} timesteps, {len(stream_segs)} segments")

    # ── Shared base model (random init, same seed for all methods) ──────────
    base = build_model(target_dim, num_groups, args, device)
    base_state = copy.deepcopy(base.state_dict())

    # ── Domain order for offline Stage 1 (unique domains in stream order) ──
    seen, domain_order = set(), []
    for n in sequence:
        if n not in seen:
            domain_order.append(n)
            seen.add(n)

    # ─── Pre-build CPM bank for Oracle / no_3stage / Ours ──────────────────
    print("\n=== Offline Stage 1: fit_regime for all domains ===")
    pretrain_model = copy.deepcopy(base)
    pretrain_model.load_state_dict(copy.deepcopy(base_state))
    entry_map = offline_fit(
        pretrain_model, domain_map, domain_order,
        target_dim, args.max_train_windows, args.stride, device)
    pretrain_state = copy.deepcopy(pretrain_model.state_dict())
    print(f"CPM bank size after offline Stage 1: {len(pretrain_model.cpm_bank._bank)}")

    # ─── Freeze baseline ────────────────────────────────────────────────────
    print("\n=== FREEZE ===")
    t0 = time.time()
    freeze_model = copy.deepcopy(pretrain_model)
    # Reset bank to first domain only
    first_entry = entry_map[domain_order[0]]
    freeze_model.cpm_bank._bank = [pretrain_model.cpm_bank._bank[first_entry]]
    freeze_scores = run_freeze(freeze_model, stream_x, args.seq_len, args.stride, device)
    print(f"  done in {time.time()-t0:.1f}s")

    # ─── Oracle baseline ────────────────────────────────────────────────────
    print("\n=== ORACLE (knows boundaries, clean Stage 2) ===")
    t0 = time.time()
    oracle_model = copy.deepcopy(pretrain_model)
    oracle_scores, oracle_conv = run_oracle(
        oracle_model, domain_map, entry_map, stream_segs,
        stream_x, target_dim, args.seq_len, args.stride, device,
        args.stage2_outer, args.swd_patience, args.adapt_buffer)
    print(f"  done in {time.time()-t0:.1f}s  convergence: {oracle_conv}")

    # ─── SDA baseline ───────────────────────────────────────────────────────
    print("\n=== SDA (online CPM, contaminated, capped) ===")
    t0 = time.time()
    sda_model = copy.deepcopy(base)
    sda_model.load_state_dict(copy.deepcopy(base_state))
    # Stage 1 for first domain only
    first_domain = domain_order[0]
    first_train = pad(domain_map[first_domain].train, target_dim)
    first_len = min(args.max_train_windows * args.stride + args.seq_len, len(first_train))
    sda_model.fit_regime(
        torch.from_numpy(first_train[:first_len]).to(device),
        regime_id=first_domain, warmup_stride=args.stride)
    max_sda_entries = 3 * len(domain_order)
    sda_scores = run_sda(
        sda_model, stream_x, args.seq_len, args.stride,
        args.adapt_buffer, device, max_sda_entries)
    print(f"  done in {time.time()-t0:.1f}s  "
          f"CPM entries created: {len(sda_model.cpm_bank._bank)}")

    # ─── no_3stage ──────────────────────────────────────────────────────────
    print("\n=== NO_3STAGE (pre-built CPM, contaminated Stage 2) ===")
    t0 = time.time()
    no3_model = copy.deepcopy(pretrain_model)
    no3_scores, no3_conv, no3_trans = run_adaptive(
        no3_model, domain_map, entry_map, stream_x, target_dim,
        args.seq_len, args.stride, args.adapt_buffer, device,
        args.tau_drift, use_clean_stage2=False,
        stage2_outer=args.stage2_outer, swd_patience=args.swd_patience,
        label="no3stage")
    print(f"  done in {time.time()-t0:.1f}s  convergence: {no3_conv}")

    # ─── Ours ───────────────────────────────────────────────────────────────
    print("\n=== OURS (pre-built CPM, clean Stage 2) ===")
    t0 = time.time()
    ours_model = copy.deepcopy(pretrain_model)
    ours_scores, ours_conv, ours_trans = run_adaptive(
        ours_model, domain_map, entry_map, stream_x, target_dim,
        args.seq_len, args.stride, args.adapt_buffer, device,
        args.tau_drift, use_clean_stage2=True,
        stage2_outer=args.stage2_outer, swd_patience=args.swd_patience,
        label="ours")
    print(f"  done in {time.time()-t0:.1f}s  convergence: {ours_conv}")

    # ─── Score-filtered Stage 2 (optional; after Ours so it cannot perturb it) ─
    filter_runs: dict = {}
    if args.with_filter:
        for fname, keep, use_lab in (("filter90", 0.9, False),
                                     ("filter70", 0.7, False),
                                     ("filter_labels", None, True)):
            print(f"\n=== {fname.upper()} (pre-built CPM, filtered Stage 2) ===")
            t0 = time.time()
            flog: List[dict] = []
            f_model = copy.deepcopy(pretrain_model)
            f_scores, f_conv, f_trans = run_adaptive(
                f_model, domain_map, entry_map, stream_x, target_dim,
                args.seq_len, args.stride, args.adapt_buffer, device,
                args.tau_drift, use_clean_stage2=False,
                stage2_outer=args.stage2_outer, swd_patience=args.swd_patience,
                label=fname, stage2_filter_keep=keep, filter_oracle=use_lab,
                stream_y=stream_y, filter_log=flog)
            print(f"  done in {time.time()-t0:.1f}s  filter: {flog}")
            filter_runs[fname] = (f_scores, f_conv, f_trans, flog)

    # ─── Metrics ─────────────────────────────────────────────────────────────
    methods = {
        "freeze":    freeze_scores,
        "oracle":    oracle_scores,
        "sda":       sda_scores,
        "no_3stage": no3_scores,
        "ours":      ours_scores,
    }
    for _fn, _fr in filter_runs.items():
        methods[_fn] = _fr[0]

    # ─── Q1 Routing metrics ──────────────────────────────────────────────────
    n_gt = len(stream_segs) - 1  # GT boundaries (all but first segment)
    # Oracle: knows boundaries → perfect detection by definition
    oracle_routing = {
        "precision": 1.0, "recall": 1.0, "f1": 1.0,
        "lag_mean": 0.0, "lag_median": 0.0,
        "true_positives": n_gt, "false_positives": 0, "false_negatives": 0,
        "n_gt_boundaries": n_gt, "n_detected": n_gt,
        "detected_events": [{"t_first_hint": s, "t_confirmed": s,
                              "new_entry": entry_map.get(name, -1),
                              "new_domain": name}
                            for name, s, _ in stream_segs[1:]],
    }
    # Freeze: no detection capability
    freeze_routing = {
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "lag_mean": None, "lag_median": None,
        "true_positives": 0, "false_positives": 0, "false_negatives": n_gt,
        "n_gt_boundaries": n_gt, "n_detected": 0, "detected_events": [],
    }
    ours_routing    = compute_routing_metrics(
        ours_trans, stream_segs, args.adapt_buffer, args.stride)
    no3_routing     = compute_routing_metrics(
        no3_trans, stream_segs, args.adapt_buffer, args.stride)
    # SDA: detect_and_adapt doesn't expose explicit transition log → report N/A
    sda_routing = {"note": "not_available (detect_and_adapt internal)"}

    routing_metrics = {
        "oracle":    oracle_routing,
        "freeze":    freeze_routing,
        "ours":      ours_routing,
        "no_3stage": no3_routing,
        "sda":       sda_routing,
    }
    for _fn, _fr in filter_runs.items():
        routing_metrics[_fn] = compute_routing_metrics(
            _fr[2], stream_segs, args.adapt_buffer, args.stride)

    print("\n=== Q1 Routing Metrics ===")
    for mname in ["oracle", "ours", "no_3stage", "freeze"]:
        rm = routing_metrics[mname]
        if "note" in rm:
            print(f"  {mname:12s}: N/A")
        else:
            print(f"  {mname:12s}: P={rm['precision']:.3f}  R={rm['recall']:.3f}  "
                  f"F1={rm['f1']:.3f}  lag_mean={rm['lag_mean']}  "
                  f"TP={rm['true_positives']} FP={rm['false_positives']} "
                  f"FN={rm['false_negatives']}")

    # ─── Per-segment AUROC (for all methods) ────────────────────────────────
    per_seg: dict = {}
    for name, sc in methods.items():
        per_seg[name] = per_segment_auroc(sc, stream_y, stream_segs)

    # ─── Recovery analysis (visit 1 → visit 2 for repeated domains) ─────────
    recovery = compute_recovery(per_seg, list(methods.keys()))

    result = {
        "scenario":    args.scenario,
        "seed":        args.seed,
        "target_dim":  target_dim,
        "use_llm":     False,
        "outer_steps": args.outer_steps,
        "inner_steps": args.inner_steps,
        "adapt_buffer": args.adapt_buffer,
        "tau_drift":   args.tau_drift,
        "stage2_outer": args.stage2_outer,
        "swd_patience": args.swd_patience,
        "global_auroc": {},
        "per_domain_auroc": {},
        "per_segment_auroc": per_seg,
        "recovery_analysis": recovery,
        "rolling_robustness": {},
        "stage2_convergence": {
            "oracle":    oracle_conv,
            "no_3stage": no3_conv,
            "ours":      ours_conv,
        },
        "routing_metrics": routing_metrics,
        "sda_entries_created": len(sda_model.cpm_bank._bank),
    }
    for _fn, _fr in filter_runs.items():
        result["stage2_convergence"][_fn] = _fr[1]
    if filter_runs:
        result["filter_diagnostics"] = {_fn: _fr[3] for _fn, _fr in filter_runs.items()}

    print("\n=== Results ===")
    for name, sc in methods.items():
        ga = global_auroc(sc, stream_y)
        pd = per_domain_auroc(sc, stream_y, stream_segs)
        rr = rolling_stats(sc, stream_y,
                           args.rolling_window, args.rolling_step,
                           args.collapse_threshold)
        result["global_auroc"][name] = ga
        result["per_domain_auroc"][name] = pd
        result["rolling_robustness"][name] = rr
        print(f"  {name:12s}: global={ga:.4f}  "
              f"rolling_collapse={rr['collapse']}  below_random={rr['below_random']}")
        for d, v in pd.items():
            print(f"               {d}={v:.4f}", end="")
        print()

    if recovery:
        print("\n=== AUROC Recovery (Visit 1 → Visit 2) ===")
        for domain, by_method in recovery.items():
            print(f"  {domain}:")
            for method, r in by_method.items():
                arrow = "↑" if r["delta"] > 0.005 else ("↓" if r["delta"] < -0.005 else "≈")
                print(f"    {method:12s}: V1={r['v1']:.4f} → V2={r['v2']:.4f}"
                      f"  Δ={r['delta']:+.4f} {arrow}")

    # ─── Save ────────────────────────────────────────────────────────────────
    out_path = args.output or f"results/baselines_{args.scenario}_seed{args.seed}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    print(f"\nSaved → {out_path}")

    # Print JSON for capture
    print(json.dumps(result))


if __name__ == "__main__":
    main()

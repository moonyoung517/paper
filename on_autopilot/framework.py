"""
framework.py — On-autoPilot: Unsupervised Continual Anomaly Detection.

Implements Algorithm 1 from the paper:

  Phase 1  — Task Identification
    Compute query key k_{query} via FPS on Z_t
    S_max = max_i cos(k_{query}, k_i^{CPM})
    If S_max < τ_drift  →  new regime detected

  Phase 2  — Self-Tuning (bi-level optimisation)
    Warm-start θ ← θ_{t-1}  (from CPM bank)
    Run Self-Tuning Engine: (θ*, a*) on D_t-normal

  Phase 3  — Knowledge Consolidation
    k_t    = FPS(Z_t)
    Kn_t   = CoreSet(Z_t)
    CPM.register(k_t, p_t, Kn_t, θ*)

Anomaly score (Section 4.5):
    S(t) = λ · ||x_t - x̂_t||²  +  (1-λ) · min_{m ∈ Kn_t} dist(z_t, m)

Saliency / root-cause (Section 4.5):
    ĝ = ∇_x S(t)             (gradient w.r.t. input)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .augmentation import DifferentiableAugmentation
from .cpm import CPMMemoryBank
from .models import (FrozenLLMEncoder, FrozenMOMENTEncoder, HFAmplifierHead,
                     GroupBasedINR, PromptModule, WeightPredictor)
from .self_tuning import SelfTuningEngine
from .simple_feat_extractor import SimpleFeatExtractor


class OnAutoPilot(nn.Module):
    """
    On-autoPilot: Frozen LLM-Guided Self-Tuning Framework for
    Unsupervised Continual Anomaly Detection in industrial MTS.

    Parameters
    ----------
    input_dim     : int   — number of sensor channels (d)
    seq_len       : int   — sliding window length (W)
    llm_hidden    : int   — LLM hidden dimension (default 768 for GPT-2 small)
    llm_extract_layer : int — which GPT-2 hidden layer to extract (default 5)
    inr_global_hidden : int — global SIREN hidden dim (default 64)
    inr_group_hidden  : int — per-group SIREN hidden dim (default 32)
    num_groups    : int   — number of channel groups for GroupBasedINR
    prompt_dim    : int   — prompt vector dimension
    tau_drift     : float — cosine-sim threshold for drift detection
    lambda_score  : float — λ weighting between recon and latent score
    fps_samples   : int   — FPS samples for key generation
    coreset_size  : int   — CoreSet size for normality standard
    inner_lr / outer_lr / inner_steps / outer_steps : self-tuning hyperparms
    use_moment    : bool  — use MOMENT-1-small instead of GPT-2 as backbone
    use_hf_amp    : bool  — attach HFAmplifierHead on top of the backbone
    lambda_hf     : float — weight of HF amplification loss in inner loop
    device        : torch.device
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        llm_hidden: int = 768,
        use_llm: bool = True,
        llm_extract_layer: int = 5,
        inr_global_hidden: int = 64,
        inr_group_hidden: int = 32,
        num_groups: int = 4,
        prompt_dim: int = 64,
        tau_drift: float = 0.65,
        lambda_score: float = 0.5,
        fps_samples: int = 32,
        coreset_size: int = 64,
        inner_lr: float = 1e-3,
        outer_lr: float = 1e-3,
        inner_steps: int = 5,
        outer_steps: int = 50,
        use_moment: bool = False,
        use_hf_amp: bool = False,
        lambda_hf: float = 0.5,
        key_mode: str = "fps",
        scl_weight: float = 1.0,   # 0.0 disables SCL (ablation)
        swd_space: str = "latent", # "latent" | "raw" (ablation)
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = device
        self.lambda_score = lambda_score
        self.lambda_hf = lambda_hf
        self.swd_space = swd_space
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.use_llm = use_llm
        self.use_moment = use_moment
        self.use_hf_amp = use_hf_amp
        self.feat_dim = llm_hidden
        if prompt_dim != inr_global_hidden:
            raise ValueError("prompt_dim must equal inr_global_hidden for latent prompt injection")

        # ---- Core modules --------------------------------------------------
        if use_moment:
            # MOMENT-1-small: frozen time-series foundation model
            self.llm_encoder = FrozenMOMENTEncoder(
                input_dim=input_dim,
                seq_len=seq_len,
                enc_hidden=llm_hidden,
            )
        elif use_llm:
            self.llm_encoder = FrozenLLMEncoder(
                input_dim=input_dim,
                seq_len=seq_len,
                llm_hidden=llm_hidden,
                extract_layer=llm_extract_layer,
            )
        else:
            self.llm_encoder = SimpleFeatExtractor(
                input_dim=input_dim,
                seq_len=seq_len,
                output_dim=llm_hidden,
            )

        # ---- HF Amplifier (trainable, optional) ----------------------------
        # Sits on top of the frozen encoder; trained by STE inner loop.
        self.hf_amplifier: Optional[nn.Module] = None
        if use_hf_amp:
            self.hf_amplifier = HFAmplifierHead(
                in_dim=llm_hidden,
                seq_len=seq_len,
                out_dim=llm_hidden,  # keep same dim for downstream compatibility
            )

        self.inr = GroupBasedINR(
            input_dim=input_dim,
            num_groups=num_groups,
            global_hidden=inr_global_hidden,
            group_hidden=inr_group_hidden,
        )

        self.weight_predictor = WeightPredictor(
            llm_dim=self.feat_dim,
            inr_hidden=inr_global_hidden,
        )

        self.prompt = PromptModule(prompt_dim=prompt_dim)

        # ---- CPM Memory Bank -----------------------------------------------
        self.cpm_bank = CPMMemoryBank(
            key_dim=inr_global_hidden,
            prompt_dim=prompt_dim,
            tau_drift=tau_drift,
            fps_samples=fps_samples,
            coreset_size=coreset_size,
            device=self.device,
            key_mode=key_mode,
            input_dim=input_dim,
            seq_len=seq_len,
        )

        # ---- Augmentation --------------------------------------------------
        self.augmentation = DifferentiableAugmentation(
            seq_len=seq_len, n_channels=input_dim
        )

        # ---- Self-Tuning Engine -------------------------------------------
        self.self_tuning_engine = SelfTuningEngine(
            inner_lr=inner_lr,
            outer_lr=outer_lr,
            inner_steps=inner_steps,
            outer_steps=outer_steps,
            scl_weight=scl_weight,
            device=self.device,
        )

        self.to(self.device)

    # ------------------------------------------------------------------
    # Time coordinate helper
    # ------------------------------------------------------------------

    def _time_coords(self, batch_size: int) -> torch.Tensor:
        """Return normalised time coordinates t ∈ [0, 1] of shape (B, W, 1)."""
        t = torch.linspace(0, 1, self.seq_len, device=self.device)
        t = t.view(1, self.seq_len, 1).expand(batch_size, -1, -1)
        return t

    # ------------------------------------------------------------------
    # Forward pass — compute anomaly scores for a batch of windows
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        kn: Optional[torch.Tensor] = None,
        _precomputed_omega: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x  : (B, W, d) — input windows
        kn : (C, D) or None — normality standard Kn_t from CPM bank
        _precomputed_omega : (B, inr_hidden) or None — skip LLM if already computed

        Returns
        -------
        scores : (B,)       anomaly score S(t)
        z      : (B, D)     mean INR latent
        x_hat  : (B, W, d)  INR reconstruction
        """
        x = x.to(self.device)
        B = x.shape[0]
        t = self._time_coords(B)

        # Encoder + optional HF amplification — skipped when omega is pre-computed
        if _precomputed_omega is not None:
            omega = _precomputed_omega.to(self.device)
        else:
            z_enc = self.llm_encoder(x)              # (B, W, enc_hidden)
            if self.hf_amplifier is not None:
                z_enc = self.hf_amplifier(z_enc)     # (B, W, enc_hidden), trainable
            omega = self.weight_predictor(z_enc)     # (B, inr_hidden)
            omega = self.prompt(omega)               # (B, inr_hidden)

        # INR reconstruction + latent in ONE pass (avoids double global_net call)
        x_hat, z_seq = self.inr.forward_with_latent(t, omega=omega)  # (B,W,d), (B,W,D)
        z = z_seq.mean(1)                           # (B, D)

        # Reconstruction score
        recon_score = (x - x_hat).pow(2).mean(dim=[1, 2])  # (B,)

        # Latent-distance score
        if kn is not None:
            kn = kn.to(self.device)
            latent_score = self.cpm_bank.latent_distance(z, kn)  # (B,)
        else:
            latent_score = torch.zeros_like(recon_score)

        # Combined score (Eq. in Section 4.5)
        scores = self.lambda_score * recon_score + (1 - self.lambda_score) * latent_score

        return scores, z, x_hat

    # ------------------------------------------------------------------
    # Gradient saliency for explainable root-cause localisation
    # ------------------------------------------------------------------

    def compute_saliency(
        self,
        x: torch.Tensor,
        kn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute channel-wise saliency ĝ = ∇_x S(t).

        Parameters
        ----------
        x  : (B, W, d)
        kn : (C, D) normality standard

        Returns
        -------
        g_hat : (B, d) mean |gradient| over time dimension
        """
        x = x.to(self.device).requires_grad_(True)
        scores, _, _ = self.forward(x, kn=kn)
        total_score = scores.sum()
        total_score.backward()
        g = x.grad.abs().mean(dim=1)  # (B, d) — average over W
        return g

    # ------------------------------------------------------------------
    # Algorithm 1: autonomous stream processing
    # ------------------------------------------------------------------

    def detect_and_adapt(
        self,
        x_stream: torch.Tensor,
        window_size: int = 100,
        stride: int = 1,
        adapt_buffer: int = 200,
        score_batch_size: int = 256,
    ) -> List[dict]:
        """
        On-autoPilot stream inference (Algorithm 1).

        Processes `x_stream` sample-by-sample (or in windows).
        Triggers self-tuning + CPM registration on detected regime transitions.

        Performance notes
        -----------------
        * The LLM is called ONCE per window, not twice.
          Phase 1 (key generation) and Phase 3 (scoring) share the same
          omega computed from a single LLM forward pass.
        * Scoring is batched: windows are accumulated and scored together
          in groups of `score_batch_size`, halving GPU round-trips.
        * FPS is only run when `omega` has changed (after adaptation or
          when CPM bank grows), not for every single window.

        Parameters
        ----------
        x_stream       : (T, d) — raw MTS time series
        window_size    : int    — sliding window W (must match self.seq_len)
        stride         : int    — sliding stride
        adapt_buffer   : int    — number of windows to accumulate before adapting
        score_batch_size: int   — windows scored per GPU batch (default 256)

        Returns
        -------
        results : list of dicts with keys
                  't'     : time-step index
                  'score' : scalar anomaly score
                  'task'  : current task index (-1 on first window)
                  's_max' : max cosine similarity at this window
        """
        assert window_size == self.seq_len, (
            f"window_size {window_size} must match seq_len {self.seq_len}"
        )

        T, d = x_stream.shape
        results: List[dict] = []
        buffer_windows: List[torch.Tensor] = []

        current_task_idx = -1
        current_kn: Optional[torch.Tensor] = None

        # Pending scoring queue: list of (t_ptr, omega, s_max, task_idx)
        # We batch-score these together for efficiency.
        pending: List[dict] = []

        # Cache the last computed key so we skip FPS on consecutive same-task windows
        _last_key: Optional[torch.Tensor] = None
        _last_drift: bool = True
        _last_best_idx: int = -1
        _last_s_max: float = 0.0
        _key_refresh_interval: int = max(1, adapt_buffer // 10)
        _steps_since_key_refresh: int = 0

        # Rolling key buffer: accumulate ALL incoming windows to compute a
        # robust batch-average key at each refresh interval.  This smooths out
        # per-window anomaly noise so individual anomalous windows no longer
        # dominate the regime fingerprint.
        from collections import deque as _deque
        _key_window_buf: _deque = _deque(maxlen=_key_refresh_interval)

        # Stable-routing hysteresis: when non-drift persists for N consecutive
        # windows, the current regime is considered stable and the drift buffer
        # is cleared.  This prevents within-regime anomalous windows from
        # accumulating to adapt_buffer and triggering false adaptation.
        #
        # Threshold = 15 windows (≈ 150 timesteps at stride=10).
        #  * At 12–14% anomaly rate (in-regime): P(15 consec no-drift)=0.86^15≈11%.
        #    Resets less frequently, allowing gradual cross-domain drift to accumulate
        #    even when MSL normal windows (sim≈0.55) briefly clear the threshold.  ✓
        #  * At 80–90% drift rate (genuine cross-domain shift): P(15 consec
        #    no-drift)=0.15^15≈0% → reset essentially never fires → buffer fills
        #    cleanly to adapt_buffer and triggers correct adaptation.  ✓
        _no_drift_streak: int = 0
        _hysteresis_reset: int = 15  # 15 consecutive no-drift windows → reset buffer

        # Cooldown: after adaptation, skip drift accumulation for N windows to
        # allow the new regime key to stabilise before accepting more drift.
        _adapt_cooldown: int = 0
        _cooldown_len: int = adapt_buffer

        def _flush_pending() -> None:
            """Score all pending windows in one GPU batch."""
            if not pending:
                return
            xs = torch.stack([p["xw"] for p in pending], dim=0).to(self.device)  # (B, W, d)
            omegas = torch.stack([p["omega"] for p in pending], dim=0)            # (B, D)

            with torch.no_grad():
                # Pass pre-computed omega to avoid re-running LLM
                scores, _, _ = self.forward(xs, kn=current_kn, _precomputed_omega=omegas)

            for p, s in zip(pending, scores.cpu()):
                results.append({
                    "t":     p["t"],
                    "score": s.item(),
                    "task":  p["task"],
                    "s_max": p["s_max"],
                })
            pending.clear()

        t_ptr = 0
        while t_ptr + window_size <= T:
            xw = x_stream[t_ptr:t_ptr + window_size].unsqueeze(0)  # (1, W, d)

            # ---- Compute LLM features ONCE per window --------------------
            with torch.no_grad():
                z_llm = self.llm_encoder(xw.to(self.device))       # (1, W, llm_hidden)
                omega = self.weight_predictor(z_llm)                # (1, inr_hidden)
                omega = self.prompt(omega)                          # (1, inr_hidden)

            # ---- Phase 1: Task Identification (with key caching) --------
            # Refresh FPS key every _key_refresh_interval steps to avoid
            # running FPS (O(W*fps_samples)) on every single window.
            should_refresh = (
                _steps_since_key_refresh >= _key_refresh_interval
                or _last_key is None
            )

            if should_refresh:
                # Accumulate window into rolling buffer for robust key estimation
                _key_window_buf.append(xw.squeeze(0))
                if self.cpm_bank.key_mode in ("stats", "stats_blocknorm", "mean", "mean_std", "mean_std_freq", "random"):
                    # Stats key: compute from a batch of recent windows to smooth
                    # out per-window anomaly noise — individual anomalous windows
                    # no longer dominate the regime fingerprint.
                    x_roll = torch.stack(list(_key_window_buf), dim=0)  # (N, W, d)
                    k_query = self.cpm_bank.generate_key(x_raw=x_roll)
                else:
                    with torch.no_grad():
                        t_coords_1 = self._time_coords(1)
                        z_seq = self.inr.get_latent(t_coords_1, omega=omega)  # (1, W, D)
                        Z_flat = z_seq.reshape(-1, z_seq.shape[-1])            # (W, D)
                    k_query = self.cpm_bank.generate_key(Z=Z_flat)
                drift, best_idx, s_max = self.cpm_bank.detect_drift(k_query)
                _last_key = k_query
                _last_drift = drift
                _last_best_idx = best_idx
                _last_s_max = s_max
                _steps_since_key_refresh = 0
            else:
                # Re-use cached drift decision; only recompute key+drift at intervals
                k_query = _last_key
                drift = _last_drift
                best_idx = _last_best_idx
                s_max = _last_s_max
                _steps_since_key_refresh += 1

            if drift:
                # Skip drift accumulation during post-adaptation cooldown
                if _adapt_cooldown > 0:
                    _adapt_cooldown -= 1
                    # Still route to best existing entry (even if sim < tau_drift)
                    current_task_idx = best_idx if best_idx >= 0 else current_task_idx
                    if best_idx >= 0:
                        entry = self.cpm_bank._bank[best_idx]
                        current_kn = entry["kn"].to(self.device) if entry["kn"] is not None else None
                        if entry.get("prompt") is not None:
                            self.prompt.load_state_dict(entry["prompt"], strict=False)
                    pending.append({
                        "t":     t_ptr,
                        "xw":    xw.squeeze(0).cpu(),
                        "omega": omega.squeeze(0).cpu(),
                        "task":  current_task_idx,
                        "s_max": s_max,
                    })
                    t_ptr += stride
                    continue

                # Flush pending before entering drift accumulation.
                # Before flushing, route scoring to the best available entry so
                # that windows scored during drift accumulation use the correct
                # normality standard (e.g. T3/SMD windows use entry #0/SMD kn,
                # not the stale entry #1/MSL kn from the previous regime).
                if best_idx >= 0 and best_idx != current_task_idx and not self.cpm_bank.is_empty():
                    current_task_idx = best_idx
                    _be = self.cpm_bank._bank[best_idx]
                    current_kn = _be["kn"].to(self.device) if _be["kn"] is not None else None
                    if _be.get("prompt") is not None:
                        self.prompt.load_state_dict(_be["prompt"], strict=False)
                    with torch.no_grad():
                        _z_re = self.llm_encoder(xw.to(self.device))
                        omega = self.weight_predictor(_z_re)
                        omega = self.prompt(omega)
                _flush_pending()

                _no_drift_streak = 0
                buffer_windows.append(xw.squeeze(0))

                if len(buffer_windows) >= adapt_buffer:
                    x_buf = torch.stack(buffer_windows, dim=0)  # (N, W, d)
                    n_train = max(1, int(0.8 * x_buf.shape[0]))
                    x_train = x_buf[:n_train]
                    x_val   = x_buf[n_train:] if n_train < x_buf.shape[0] else x_buf[-1:]
                    t_train = self._time_coords(x_train.shape[0])
                    t_val   = self._time_coords(x_val.shape[0])

                    p_new = PromptModule(prompt_dim=self.prompt.prompt.shape[0]).to(self.device)
                    self.augmentation.reset_parameters()

                    # ---- Phase 2: Self-Tuning ---------------------------
                    theta_warm = self.cpm_bank.retrieve_latest_theta()
                    self.self_tuning_engine.run(
                        inr=self.inr,
                        weight_pred=self.weight_predictor,
                        prompt=p_new,
                        llm_encoder=self.llm_encoder,
                        augmentation=self.augmentation,
                        x_train=x_train.to(self.device),
                        t_coords=t_train.to(self.device),
                        x_val=x_val.to(self.device),
                        t_val=t_val.to(self.device),
                        theta_init=theta_warm,
                    )

                    # ---- Phase 3: Knowledge Consolidation ---------------
                    with torch.no_grad():
                        z_llm_buf = self.llm_encoder(x_train.to(self.device))
                        omega_buf = self.weight_predictor(z_llm_buf)
                        omega_buf = p_new(omega_buf)
                        z_seq_buf = self.inr.get_latent(t_train.to(self.device), omega=omega_buf)
                        Z_buf = z_seq_buf.reshape(-1, z_seq_buf.shape[-1])

                    # Key for consolidated entry
                    if self.cpm_bank.key_mode in ("stats", "stats_blocknorm", "mean", "mean_std", "mean_std_freq", "random"):
                        # Compute stats key from entire training buffer
                        k_new = self.cpm_bank.generate_key(x_raw=x_train)
                    else:
                        k_new = k_query.detach()
                    kn_new = self.cpm_bank.build_kn(Z_buf)
                    theta_snap = self.self_tuning_engine.snapshot_theta(
                        self.inr, self.weight_predictor
                    )

                    # Deduplication: if the new key is already well-represented
                    # by an existing bank entry, route to that entry rather than
                    # registering a duplicate (e.g. T3=SMD matching T1=SMD entry).
                    #
                    # We use tau_dedup = tau_drift * 0.65 (permissive) instead of
                    # tau_drift (strict) because test streams contain anomalous
                    # windows that shift the stats key away from the clean training
                    # key — e.g. T3 (SMD, 12% anom) produces sim≈0.44 to entry #0
                    # while tau_drift=0.58 → standard detect_drift would call this
                    # a new regime.  The lower tau_dedup (≈0.38) correctly recognises
                    # 0.44 > 0.38 as an existing SMD regime rather than creating a
                    # redundant entry #2.
                    _tau_dedup = max(0.25, self.cpm_bank.tau_drift * 0.65)
                    if not self.cpm_bank.is_empty():
                        _keys_all = torch.stack(
                            [e["key"] for e in self.cpm_bank._bank], dim=0
                        ).to(k_new.device)
                        _sims_ded = F.cosine_similarity(
                            k_new.unsqueeze(0).expand(len(_keys_all), -1), _keys_all, dim=1
                        )
                        _s_max_ded, _best_ded = _sims_ded.max(0)
                        _dup_match = _s_max_ded.item() >= _tau_dedup
                    else:
                        _dup_match = False
                        _best_ded = torch.tensor(0)

                    if _dup_match:
                        # Existing entry matches — update its kn/theta and reuse
                        _ded_idx = int(_best_ded.item())
                        self.cpm_bank._bank[_ded_idx]["kn"] = kn_new.detach().cpu()
                        if theta_snap is not None:
                            self.cpm_bank._bank[_ded_idx]["theta"] = theta_snap
                        current_task_idx = _ded_idx
                    else:
                        # Genuinely new regime — register
                        self.cpm_bank.register(k_new, p_new, kn_new, theta_snap)
                        current_task_idx = len(self.cpm_bank) - 1

                    self.prompt.load_state_dict(p_new.state_dict(), strict=False)
                    current_kn = kn_new
                    buffer_windows.clear()

                    # Post-adaptation cooldown: suppress drift accumulation for
                    # _cooldown_len windows so the new entry key can stabilise.
                    _adapt_cooldown = _cooldown_len

                    # Force key refresh after adaptation
                    _last_key = None
                    _steps_since_key_refresh = _key_refresh_interval

            else:
                # Retrieve matched task — restore full theta when switching regime
                if best_idx != current_task_idx:
                    _flush_pending()
                    current_task_idx = best_idx
                    entry = self.cpm_bank._bank[best_idx]
                    current_kn = entry["kn"].to(self.device) if entry["kn"] is not None else None
                    # Restore regime-specific INR + weight_pred + prompt
                    theta = entry.get("theta")
                    if theta is not None:
                        if "inr" in theta:
                            self.inr.load_state_dict(
                                {k: v.to(self.device) for k, v in theta["inr"].items()},
                                strict=False)
                        if "weight_pred" in theta:
                            self.weight_predictor.load_state_dict(
                                {k: v.to(self.device) for k, v in theta["weight_pred"].items()},
                                strict=False)
                    if entry.get("prompt") is not None:
                        self.prompt.load_state_dict(entry["prompt"], strict=False)
                    # Recompute omega with restored theta (LLM encoder is frozen so z_llm reuse ok)
                    with torch.no_grad():
                        z_llm_re = self.llm_encoder(xw.to(self.device))
                        omega = self.weight_predictor(z_llm_re)
                        omega = self.prompt(omega)
                else:
                    entry = self.cpm_bank._bank[best_idx]
                    current_kn = entry["kn"].to(self.device) if entry["kn"] is not None else None
                    if entry.get("prompt") is not None:
                        self.prompt.load_state_dict(entry["prompt"], strict=False)

                # Hysteresis: sustained no-drift resets the drift buffer.
                # This prevents sporadic anomalous windows from accumulating
                # across a stable regime and triggering false adaptation.
                _no_drift_streak += 1
                if _no_drift_streak >= _hysteresis_reset and buffer_windows:
                    buffer_windows.clear()
                    _no_drift_streak = 0

            # ---- Enqueue for batched scoring (omega already computed) ----
            pending.append({
                "t":     t_ptr,
                "xw":    xw.squeeze(0).cpu(),
                "omega": omega.squeeze(0).cpu(),
                "task":  current_task_idx,
                "s_max": s_max,
            })

            # Flush once the batch is full
            if len(pending) >= score_batch_size:
                _flush_pending()

            t_ptr += stride

        # Flush any remaining windows
        _flush_pending()

        return results

    # ------------------------------------------------------------------
    # C2 (new design): explicit train / inference separation
    # ------------------------------------------------------------------

    def fit_regime(
        self,
        normal_data: torch.Tensor,
        regime_id: str = "regime_0",
        warmup_stride: int = 50,
    ) -> int:
        """
        [C2 Training Mode] Fit on confirmed-normal data for one product/regime.

        Called when an operator introduces a new product with a regime signal
        and a set of confirmed-normal samples.  Runs the Self-Tuning Engine on
        CLEAN normal data only, then registers one CPM bank entry.

        No anomaly contamination is possible here because the operator
        explicitly provides the normal-sample set.

        Parameters
        ----------
        normal_data   : (T, d) Tensor of confirmed normal samples
        regime_id     : human-readable label for logging
        warmup_stride : stride used when extracting training windows

        Returns
        -------
        entry_idx : int — index of the newly registered CPM bank entry
        """
        self.train()
        normal_data = normal_data.to(self.device)

        # ---- Build training windows from normal data ----------------------
        T = normal_data.shape[0]
        windows = []
        t = 0
        while t + self.seq_len <= T:
            windows.append(normal_data[t : t + self.seq_len])
            t += warmup_stride

        if len(windows) < 2:
            raise ValueError(
                f"[fit_regime] Too few windows ({len(windows)}) for '{regime_id}'. "
                f"Need at least 2 (data length {T}, seq_len {self.seq_len})."
            )

        x_buf   = torch.stack(windows, dim=0)          # (N, W, d)
        n_train = max(1, int(0.8 * len(x_buf)))
        x_train = x_buf[:n_train]
        x_val   = x_buf[n_train:] if n_train < len(x_buf) else x_buf[-1:]
        t_train = self._time_coords(x_train.shape[0])
        t_val   = self._time_coords(x_val.shape[0])

        # ---- Fresh prompt for this regime ---------------------------------
        p_new = PromptModule(prompt_dim=self.prompt.prompt.shape[0]).to(self.device)
        self.augmentation.reset_parameters()

        # Warm-start θ from previous regime if available
        theta_warm = self.cpm_bank.retrieve_latest_theta()

        # ---- Run STE inner loop only (no outer loop — data is confirmed normal)
        self.self_tuning_engine.run(
            inr=self.inr,
            weight_pred=self.weight_predictor,
            prompt=p_new,
            llm_encoder=self.llm_encoder,
            augmentation=self.augmentation,
            x_train=x_train,
            t_coords=t_train,
            x_val=x_val,
            t_val=t_val,
            theta_init=theta_warm,
            inner_only=True,   # outer loop skipped: no real-world distribution yet
            hf_amplifier=self.hf_amplifier,
            lambda_hf=self.lambda_hf,
        )

        # ---- Build CPM bank entry -----------------------------------------
        # Process in mini-batches to avoid OOM on large datasets (e.g. MSL)
        _LLM_BATCH = 64
        with torch.no_grad():
            z_llm_chunks, omega_chunks, z_seq_chunks = [], [], []
            for _b0 in range(0, len(x_train), _LLM_BATCH):
                _xb  = x_train[_b0 : _b0 + _LLM_BATCH]
                _tb  = t_train[_b0 : _b0 + _LLM_BATCH]
                _z   = self.llm_encoder(_xb)
                _om  = self.weight_predictor(_z)
                _om  = p_new(_om)
                _zs  = self.inr.get_latent(_tb, omega=_om)
                z_llm_chunks.append(_z)
                omega_chunks.append(_om)
                z_seq_chunks.append(_zs)
            z_llm_buf = torch.cat(z_llm_chunks, dim=0)
            omega_buf = torch.cat(omega_chunks, dim=0)
            z_seq_buf = torch.cat(z_seq_chunks, dim=0)
            Z_buf     = z_seq_buf.reshape(-1, z_seq_buf.shape[-1])

        if self.cpm_bank.key_mode in ("stats", "stats_blocknorm", "mean", "mean_std", "mean_std_freq", "random"):
            k_new = self.cpm_bank.generate_key(x_raw=x_train)
        else:
            k_new = self.cpm_bank.generate_key(Z=Z_buf)
        kn_new     = self.cpm_bank.build_kn(Z_buf)
        theta_snap = self.self_tuning_engine.snapshot_theta(self.inr, self.weight_predictor)

        self.cpm_bank.register(k_new, p_new, kn_new, theta_snap)
        self.prompt.load_state_dict(p_new.state_dict(), strict=False)

        entry_idx = len(self.cpm_bank) - 1
        print(
            f"  [CPM] Regime '{regime_id}' registered → entry #{entry_idx}"
            f"  (bank={len(self.cpm_bank)}, windows={len(windows)})"
        )
        return entry_idx

    def validate_regime(
        self,
        normal_data: torch.Tensor,
        real_data: torch.Tensor,
        regime_id: str = "regime_0",
        entry_idx: int = -1,
        warmup_stride: int = 50,
        val_stride: int = 10,
        swd_patience: int = 5,
        swd_eps: float = 1e-3,
        max_outer_steps: int = 100,
        inner_only: bool = False,
    ) -> dict:
        """
        [C2 Validation Mode] Calibrate augmentation using real deployment data.

        Inner loop: runs on `normal_data` (confirmed clean, no contamination).
        Outer loop: minimises W(Z_clean ∪ Z_aug, Z_real) using `real_data`.
                    Tunes augmentation params `a` so synthetic anomalies match
                    the actual anomaly distribution of this deployment context.

        Stops automatically when ΔSWD < swd_eps for `swd_patience` consecutive
        outer evaluations (SWD convergence = augmentation is calibrated).
        Updates the most recent CPM bank entry with the calibrated model.

        Parameters
        ----------
        normal_data    : (T_n, d) confirmed-normal samples (from fit_regime)
        real_data      : (T_r, d) real deployment stream (mixed normal+anomaly)
        regime_id      : label for logging
        warmup_stride  : stride for extracting windows from normal_data
        val_stride     : stride for extracting windows from real_data
        swd_patience   : outer evaluations without improvement before stopping
        swd_eps        : minimum SWD improvement threshold
        max_outer_steps: safety cap on total outer steps

        Returns
        -------
        dict with keys converged, swd_history, steps
        """
        self.train()
        normal_data = normal_data.to(self.device)
        real_data   = real_data.to(self.device)

        # ---- Build windows from confirmed-normal data (inner loop) --------
        windows_n = []
        t = 0
        while t + self.seq_len <= normal_data.shape[0]:
            windows_n.append(normal_data[t : t + self.seq_len])
            t += warmup_stride
        if len(windows_n) < 2:
            raise ValueError(
                f"[validate_regime] Too few normal windows ({len(windows_n)})."
            )
        x_train = torch.stack(windows_n, dim=0)
        t_train = self._time_coords(x_train.shape[0])

        # ---- Build windows from real deployment data (outer loop SWD) -----
        windows_r = []
        t = 0
        while t + self.seq_len <= real_data.shape[0]:
            windows_r.append(real_data[t : t + self.seq_len])
            t += val_stride
        if len(windows_r) < 2:
            raise ValueError(
                f"[validate_regime] Too few real windows ({len(windows_r)})."
            )
        x_real = torch.stack(windows_r, dim=0)
        t_real = self._time_coords(x_real.shape[0])

        # ---- Use the target CPM entry (entry_idx) as warm-start point -------
        if not self.cpm_bank.is_empty():
            _warm_idx = entry_idx if (0 <= entry_idx < len(self.cpm_bank._bank)) \
                        else len(self.cpm_bank._bank) - 1
            entry = self.cpm_bank._bank[_warm_idx]
            p_val = PromptModule(prompt_dim=self.prompt.prompt.shape[0]).to(self.device)
            if entry.get("prompt") is not None:
                p_val.load_state_dict(entry["prompt"], strict=False)
            theta_warm = entry.get("theta")
        else:
            p_val      = PromptModule(prompt_dim=self.prompt.prompt.shape[0]).to(self.device)
            theta_warm = None

        self.augmentation.reset_parameters()

        # ---- Run STE: inner on clean data, outer on real data -------------
        original_steps = self.self_tuning_engine.outer_steps
        self.self_tuning_engine.outer_steps = max_outer_steps

        conv_info = self.self_tuning_engine.run(
            inr=self.inr,
            weight_pred=self.weight_predictor,
            prompt=p_val,
            llm_encoder=self.llm_encoder,
            augmentation=self.augmentation,
            x_train=x_train,          # inner loop: confirmed-normal only
            t_coords=t_train,
            x_val=x_real,             # outer loop SWD target: real deployment data
            t_val=t_real,
            theta_init=theta_warm,
            inner_only=inner_only,    # False=full bi-level, True=inner loop only
            swd_patience=swd_patience,
            swd_eps=swd_eps,
            hf_amplifier=self.hf_amplifier,
            lambda_hf=self.lambda_hf,
            swd_space=self.swd_space,
        )

        self.self_tuning_engine.outer_steps = original_steps

        # ---- Rebuild CPM entry with calibrated model ----------------------
        # Mini-batch inference to avoid OOM on large normal_data sets
        _LLM_BATCH = 64
        with torch.no_grad():
            z_llm_chunks, omega_chunks, z_seq_chunks = [], [], []
            for _b0 in range(0, len(x_train), _LLM_BATCH):
                _xb  = x_train[_b0 : _b0 + _LLM_BATCH]
                _tb  = t_train[_b0 : _b0 + _LLM_BATCH]
                _z   = self.llm_encoder(_xb)
                _om  = self.weight_predictor(_z)
                _om  = p_val(_om)
                _zs  = self.inr.get_latent(_tb, omega=_om)
                z_llm_chunks.append(_z)
                omega_chunks.append(_om)
                z_seq_chunks.append(_zs)
            z_llm_buf = torch.cat(z_llm_chunks, dim=0)
            omega_buf = torch.cat(omega_chunks, dim=0)
            z_seq_buf = torch.cat(z_seq_chunks, dim=0)
            Z_buf     = z_seq_buf.reshape(-1, z_seq_buf.shape[-1])

        if self.cpm_bank.key_mode in ("stats", "stats_blocknorm", "mean", "mean_std", "mean_std_freq", "random"):
            k_new = self.cpm_bank.generate_key(x_raw=x_train)
        else:
            k_new = self.cpm_bank.generate_key(Z=Z_buf)
        kn_new     = self.cpm_bank.build_kn(Z_buf)
        theta_snap = self.self_tuning_engine.snapshot_theta(self.inr, self.weight_predictor)

        updated_entry = {
            "key":    k_new.detach().cpu(),
            "prompt": {k: v.detach().cpu() for k, v in p_val.state_dict().items()},
            "kn":     kn_new.detach().cpu(),
            "theta":  theta_snap,
        }
        # Update the specified bank entry (default: last entry)
        update_idx = entry_idx if (entry_idx >= 0) else (len(self.cpm_bank._bank) - 1)
        if not self.cpm_bank.is_empty() and 0 <= update_idx < len(self.cpm_bank._bank):
            self.cpm_bank._bank[update_idx] = updated_entry
        else:
            self.cpm_bank._bank.append(updated_entry)

        self.prompt.load_state_dict(p_val.state_dict(), strict=False)

        swd_final  = conv_info["swd_history"][-1] if conv_info["swd_history"] else float("nan")
        print(
            f"  [CPM] Regime '{regime_id}' validated  "
            f"converged={conv_info['converged']}  "
            f"SWD={swd_final:.4f}  steps={conv_info['steps']}"
        )
        return conv_info

    def detect(
        self,
        x_stream: torch.Tensor,
        stride: int = 10,
        score_batch_size: int = 256,
    ) -> List[dict]:
        """
        [C2 Inference Mode] Frozen anomaly detection with prototype routing.

        For each window the method selects the most similar CPM prototype
        (highest cosine similarity) and scores using that prototype's normality
        standard (Kn) and learned prompt.  No self-tuning or bank updates occur —
        the model is fully frozen throughout inference.

        Parameters
        ----------
        x_stream        : (T, d) test stream (may contain anomalies)
        stride          : sliding window stride
        score_batch_size: windows scored per GPU batch

        Returns
        -------
        results : list of dicts  {t, score, task, s_max}
        """
        self.eval()
        T, d = x_stream.shape
        results:  List[dict] = []
        pending:  List[dict] = []

        # Initialise with the first bank entry (will be updated by routing)
        current_task_idx = 0 if not self.cpm_bank.is_empty() else -1
        current_kn: Optional[torch.Tensor] = None

        if not self.cpm_bank.is_empty():
            e0 = self.cpm_bank._bank[0]
            if e0.get("prompt") is not None:
                self.prompt.load_state_dict(e0["prompt"], strict=False)
            current_kn = e0["kn"].to(self.device) if e0["kn"] is not None else None

        # Key-refresh interval: re-run FPS every N windows (same optimisation
        # as detect_and_adapt — avoids expensive FPS on every single window)
        _key_refresh_interval = 20
        _steps_since_refresh  = _key_refresh_interval   # trigger on first window
        _last_s_max: float    = 0.0

        def _flush() -> None:
            if not pending:
                return
            xs     = torch.stack([p["xw"]    for p in pending], dim=0).to(self.device)
            omegas = torch.stack([p["omega"] for p in pending], dim=0)
            with torch.no_grad():
                scores, _, _ = self.forward(
                    xs, kn=current_kn, _precomputed_omega=omegas
                )
            for p, s in zip(pending, scores.cpu()):
                results.append({
                    "t":     p["t"],
                    "score": s.item(),
                    "task":  p["task"],
                    "s_max": p["s_max"],
                })
            pending.clear()

        t_ptr = 0
        while t_ptr + self.seq_len <= T:
            xw = x_stream[t_ptr : t_ptr + self.seq_len].unsqueeze(0)  # (1, W, d)

            # LLM feature extraction (frozen)
            with torch.no_grad():
                z_llm = self.llm_encoder(xw.to(self.device))
                omega = self.weight_predictor(z_llm)
                omega = self.prompt(omega)

            # Prototype routing — refresh every _key_refresh_interval steps
            if not self.cpm_bank.is_empty() and len(self.cpm_bank) > 1:
                _steps_since_refresh += 1
                if _steps_since_refresh >= _key_refresh_interval:
                    with torch.no_grad():
                        t1    = self._time_coords(1)
                        z_seq = self.inr.get_latent(t1, omega=omega)
                        Z_flat = z_seq.reshape(-1, z_seq.shape[-1])
                    if self.cpm_bank.key_mode in ("stats", "stats_blocknorm", "mean", "mean_std", "mean_std_freq", "random"):
                        k_query = self.cpm_bank.generate_key(x_raw=xw.squeeze(0))
                    else:
                        k_query = self.cpm_bank.generate_key(Z=Z_flat)

                    # Always pick the best entry — no drift threshold in inference
                    _, best_idx, s_max = self.cpm_bank.detect_drift(k_query)
                    best_idx = max(0, best_idx)

                    if best_idx != current_task_idx:
                        # Flush pending items under the OLD kn before switching
                        _flush()
                        current_task_idx = best_idx
                        entry = self.cpm_bank._bank[best_idx]
                        current_kn = (
                            entry["kn"].to(self.device)
                            if entry["kn"] is not None else None
                        )
                        # Restore full theta (INR + weight_pred) for this regime
                        theta = entry.get("theta")
                        if theta is not None:
                            if "inr" in theta:
                                self.inr.load_state_dict(
                                    {k: v.to(self.device) for k, v in theta["inr"].items()},
                                    strict=False)
                            if "weight_pred" in theta:
                                self.weight_predictor.load_state_dict(
                                    {k: v.to(self.device) for k, v in theta["weight_pred"].items()},
                                    strict=False)
                        if entry.get("prompt") is not None:
                            self.prompt.load_state_dict(entry["prompt"], strict=False)
                        # Recompute omega with fully restored regime parameters
                        with torch.no_grad():
                            omega = self.weight_predictor(z_llm)
                            omega = self.prompt(omega)

                    _last_s_max = s_max
                    _steps_since_refresh = 0

            pending.append({
                "t":     t_ptr,
                "xw":    xw.squeeze(0).cpu(),
                "omega": omega.squeeze(0).cpu(),
                "task":  current_task_idx,
                "s_max": _last_s_max,
            })

            if len(pending) >= score_batch_size:
                _flush()

            t_ptr += stride

        _flush()
        return results

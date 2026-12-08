"""
self_tuning.py — Differentiable Self-Tuning Engine.

Implements the bi-level optimisation described in Section 4.2:

  Inner loop  (θ update):
    θ* = argmin_{θ} L_trn(θ; D_trn, D_aug)
       = L_recon + L_SCL  (supervised by augmented negatives)

  Outer loop  (a update):
        a* = argmin_{a} SWD(Z_trn ∪ Z_aug(a), Z_val)
       ← gradient through the inner loop via second-order grads

The outer loop uses Sliced Wasserstein Distance as a distribution-level
alignment signal against an unlabeled validation stream in INR latent
space.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from .losses import TSContrastiveLoss, reconstruction_loss, sliced_wasserstein, hf_amplification_loss


class SelfTuningEngine:
    """
    Differentiable Self-Tuning Engine (bi-level optimisation).

    Parameters
    ----------
    inner_lr     : float — inner-loop learning rate for θ
    outer_lr     : float — outer-loop learning rate for augmentation params a
    inner_steps  : int   — number of inner gradient steps per outer update
    outer_steps  : int   — total outer-loop iterations
    scl_margin   : float — margin ε in TS-SCL
    device       : torch.device
    """

    def __init__(
        self,
        inner_lr: float = 1e-3,
        outer_lr: float = 1e-3,
        inner_steps: int = 5,
        outer_steps: int = 50,
        scl_margin: float = 1.0,
        scl_weight: float = 1.0,   # 0.0 = w/o SCL ablation
        device: torch.device = torch.device("cpu"),
    ):
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.outer_steps = outer_steps
        self.scl_loss = TSContrastiveLoss(margin=scl_margin)
        self.scl_weight = scl_weight
        self.device = device

    # ------------------------------------------------------------------
    # Inner loop: update detector θ on (D_trn, D_aug)
    # ------------------------------------------------------------------

    def inner_loop(
        self,
        inr: nn.Module,
        weight_pred: nn.Module,
        prompt: nn.Module,
        llm_encoder: nn.Module,
        augmentation: nn.Module,
        x_clean: torch.Tensor,
        x_pos: torch.Tensor,
        t_coords: torch.Tensor,
        create_graph: bool = False,
        hf_amplifier: Optional[nn.Module] = None,
        lambda_hf: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One inner-loop pass.

        Computes L_trn = L_recon + L_SCL [+ λ_hf · L_HF] on (x_clean, x_aug).

        If `hf_amplifier` is provided, a frequency-domain amplification loss
        L_HF is added to encourage the amplifier to produce high-HF embeddings
        for anomalous windows and low-HF embeddings for normal windows.

        Parameters
        ----------
        inr, weight_pred, prompt, llm_encoder, augmentation : nn.Module
        x_clean      : (B, W, d) normal windows
        x_pos        : (B, W, d) temporally adjacent windows (positives)
        t_coords     : (B, W, 1) normalised time coordinates
        create_graph : keep second-order graph for outer-loop grad
        hf_amplifier : optional HFAmplifierHead (trainable, part of θ)
        lambda_hf    : weight of L_HF in total loss (default 0.5)

        Returns
        -------
        loss     : scalar Tensor
        z_anchor : (B, D) latent of clean windows (used by outer loop)
        """
        B = x_clean.shape[0]

        # --- Augmented windows (anomalous negatives) --------------------
        x_aug = augmentation(x_clean)  # (B, W, d)

        # --- Single batched encoder call: [clean | aug | pos] -----------
        x_all = torch.cat([x_clean, x_aug, x_pos], dim=0)  # (3B, W, d)
        z_enc_all = llm_encoder(x_all)                      # (3B, W, enc_dim)
        z_enc_clean, z_enc_aug, z_enc_pos = z_enc_all.chunk(3, dim=0)

        # --- Optional HF amplification (trainable head) -----------------
        if hf_amplifier is not None:
            z_amp_clean = hf_amplifier(z_enc_clean)  # (B, W, enc_dim)
            z_amp_aug   = hf_amplifier(z_enc_aug)
            z_amp_pos   = hf_amplifier(z_enc_pos)
            # HF amplification loss: push anomaly HF up, normal HF down
            l_hf = hf_amplification_loss(z_amp_clean, z_amp_aug)
        else:
            z_amp_clean = z_enc_clean
            z_amp_aug   = z_enc_aug
            z_amp_pos   = z_enc_pos
            l_hf        = torch.tensor(0.0, device=x_clean.device)

        # --- Compute omegas per split -----------------------------------
        omega_clean = prompt(weight_pred(z_amp_clean))  # (B, inr_hidden)
        omega_aug   = prompt(weight_pred(z_amp_aug))
        omega_pos   = prompt(weight_pred(z_amp_pos))

        # --- INR reconstruction on clean windows (with omega) -----------
        x_hat, z_latent_clean = inr.forward_with_latent(t_coords, omega=omega_clean)
        l_recon = reconstruction_loss(x_clean, x_hat)

        # --- TS-SCL latents (anchor, pos, neg) --------------------------
        z_anchor = z_latent_clean.mean(1)           # (B, D) — reuse from above

        with torch.no_grad():
            z_pos = inr.get_latent(t_coords, omega=omega_pos).mean(1)  # (B, D)

        z_neg = inr.get_latent(t_coords, omega=omega_aug).mean(1)      # (B, D)

        l_scl = self.scl_loss(z_anchor, z_pos.detach(), z_neg)

        loss = l_recon + self.scl_weight * l_scl + lambda_hf * l_hf
        return loss, z_anchor

    # ------------------------------------------------------------------
    # Full bi-level run
    # ------------------------------------------------------------------

    def run(
        self,
        inr: nn.Module,
        weight_pred: nn.Module,
        prompt: nn.Module,
        llm_encoder: nn.Module,
        augmentation: nn.Module,
        x_train: torch.Tensor,
        t_coords: torch.Tensor,
        x_val: Optional[torch.Tensor] = None,
        t_val: Optional[torch.Tensor] = None,
        theta_init: Optional[dict] = None,
        inner_only: bool = False,
        swd_patience: int = 5,
        swd_eps: float = 1e-3,
        hf_amplifier: Optional[nn.Module] = None,
        lambda_hf: float = 0.5,
        swd_space: str = "latent",  # "latent" (Z from INR) | "raw" (ω from weight_pred)
    ) -> dict:
        """
        Run the Self-Tuning Engine.

        Supports two modes controlled by `inner_only`:

        Training mode (inner_only=True):
          Only the inner loop runs.  Used when only confirmed-normal data is
          available.  θ (INR, weight_pred, prompt) is updated; augmentation
          params a are NOT updated (outer loop skipped entirely).

        Validation mode (inner_only=False):
          Both loops run.  x_train supplies the inner loop (clean normal data);
          x_val supplies the outer loop SWD target (real mixed data).
          Augmentation params a are calibrated so that synthetic anomalies
          match the real deployment distribution.
          Stops early when SWD improvement < swd_eps for swd_patience
          consecutive outer evaluations.

        Parameters
        ----------
        inr, weight_pred, prompt, llm_encoder, augmentation : nn.Module
        x_train    : (N, W, d) confirmed-normal windows (inner loop source)
        t_coords   : (N, W, 1) time coordinates for x_train
        x_val      : (M, W, d) real deployment windows (outer loop SWD target)
                     If None and inner_only=False, falls back to x_train.
        t_val      : (M, W, 1) time coordinates for x_val
        theta_init : warm-start state_dict {inr, weight_pred}
        inner_only : skip outer loop entirely (training mode)
        swd_patience: outer evaluations without improvement before early stop
        swd_eps    : minimum SWD improvement to count as progress

        Returns
        -------
        dict with keys:
          converged   : bool   — True if SWD early-stop triggered
          swd_history : list   — SWD value at each outer evaluation
          steps       : int    — total outer steps executed
        """
        # Warm-start θ from previous regime
        if theta_init is not None:
            inr.load_state_dict(theta_init.get("inr", inr.state_dict()), strict=False)
            weight_pred.load_state_dict(
                theta_init.get("weight_pred", weight_pred.state_dict()), strict=False
            )

        if x_val is None or t_val is None:
            x_val = x_train
            t_val = t_coords

        inr.to(self.device)
        weight_pred.to(self.device)
        prompt.to(self.device)
        llm_encoder.to(self.device)
        augmentation.to(self.device)

        # Move hf_amplifier to device if provided
        if hf_amplifier is not None:
            hf_amplifier.to(self.device)

        # Optimisers — hf_amplifier is part of θ (trained by inner loop)
        theta_params = (
            list(inr.parameters())
            + list(weight_pred.parameters())
            + list(prompt.parameters())
            + (list(hf_amplifier.parameters()) if hf_amplifier is not None else [])
        )
        opt_theta = optim.Adam(theta_params, lr=self.inner_lr)
        opt_a = optim.Adam(list(augmentation.parameters()), lr=self.outer_lr)

        N = x_train.shape[0]
        M = x_val.shape[0]
        batch_size = min(32, N)
        val_batch_size = min(32, M)

        swd_history: list = []
        converged = False
        last_step = 0

        for outer_step in range(self.outer_steps):
            last_step = outer_step
            # Sample mini-batch from confirmed-normal training data
            idx = torch.randperm(N)[:batch_size]
            xb = x_train[idx].to(self.device)
            tb = t_coords[idx].to(self.device)

            # Positive: adjacent window (wrap-around)
            pos_idx = (idx + 1) % N
            xb_pos = x_train[pos_idx].to(self.device)

            # ---- Inner loop (always runs, always on clean normal data) ------
            for inner_step in range(self.inner_steps):
                opt_theta.zero_grad()
                # Keep graph for second-order grad only when outer loop will run.
                need_graph = (
                    (not inner_only)
                    and (outer_step % 5 == 0)
                    and (inner_step == self.inner_steps - 1)
                )
                inner_loss, _ = self.inner_loop(
                    inr, weight_pred, prompt, llm_encoder, augmentation,
                    xb, xb_pos, tb,
                    create_graph=need_graph,
                    hf_amplifier=hf_amplifier,
                    lambda_hf=lambda_hf,
                )
                inner_loss.backward(retain_graph=need_graph)
                opt_theta.step()

            # ---- Outer loop (skipped in training mode) --------------------
            if inner_only or (outer_step % 5 != 0):
                continue

            opt_a.zero_grad()

            # z_clean / z_aug / z_val: feature vectors for SWD
            # swd_space="latent" → INR latent Z (default, spectral-bias structured)
            # swd_space="raw"    → weight_pred output ω (pre-INR, generic encoding)
            with torch.no_grad():
                z_llm_clean = llm_encoder(xb)
                omega_clean  = weight_pred(z_llm_clean)
                omega_clean  = prompt(omega_clean)
                if swd_space == "latent":
                    z_clean = inr.get_latent(tb, omega=omega_clean).reshape(-1, inr.global_hidden)
                else:  # raw: use ω directly as feature vector
                    z_clean = omega_clean.reshape(omega_clean.shape[0], -1)

            # z_aug: synthetic anomalies (grad flows through augmentation)
            x_aug     = augmentation(xb)
            z_llm_aug = llm_encoder(x_aug)
            omega_aug = weight_pred(z_llm_aug)
            omega_aug = prompt(omega_aug)
            if swd_space == "latent":
                z_aug = inr.get_latent(tb, omega=omega_aug).reshape(-1, inr.global_hidden)
            else:
                z_aug = omega_aug.reshape(omega_aug.shape[0], -1)

            # z_val: real deployment windows (SWD target, no grad)
            val_idx = torch.randperm(M)[:val_batch_size]
            xv = x_val[val_idx].to(self.device)
            tv = t_val[val_idx].to(self.device)
            with torch.no_grad():
                z_llm_val = llm_encoder(xv)
                omega_val  = weight_pred(z_llm_val)
                omega_val  = prompt(omega_val)
                if swd_space == "latent":
                    z_val = inr.get_latent(tv, omega=omega_val).reshape(-1, inr.global_hidden)
                else:
                    z_val = omega_val.reshape(omega_val.shape[0], -1)

            z_mix = torch.cat([z_clean.detach(), z_aug], dim=0)

            # Minimise W(Z_clean ∪ Z_aug, Z_val_real)
            swd = sliced_wasserstein(z_mix, z_val.detach())
            swd.backward()
            opt_a.step()

            # ---- SWD convergence tracking ---------------------------------
            swd_val = float(swd.item())
            swd_history.append(swd_val)

            if len(swd_history) >= swd_patience + 1:
                # Improvement = best in the window before last vs current
                window = swd_history[-(swd_patience + 1):]
                improvement = window[0] - min(window[1:])
                if improvement < swd_eps:
                    converged = True
                    break

        return {
            "converged":   converged,
            "swd_history": swd_history,
            "steps":       last_step + 1,
        }

    def snapshot_theta(
        self, inr: nn.Module, weight_pred: nn.Module
    ) -> dict:
        """Return a CPU state_dict snapshot of θ (for warm-start storage)."""
        return {
            "inr": deepcopy({k: v.cpu() for k, v in inr.state_dict().items()}),
            "weight_pred": deepcopy(
                {k: v.cpu() for k, v in weight_pred.state_dict().items()}
            ),
        }

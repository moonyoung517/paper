"""
cpm.py — Continual Prompting Module (CPM) for industrial MTS.

Key differences from the image-based CPM (Liu et al., 2024)
------------------------------------------------------------
1. **Unsupervised key generation** via Furthest Point Sampling (FPS) on
   unlabelled MTS streams — no contrastive labels required.
2. **Multi-channel normality standard** Kn_t built via greedy CoreSet
   sampling in the INR latent space Z, capturing inter-channel correlations.
3. **No explicit task boundary** — regime transition detected purely by
   cosine similarity falling below threshold τ_drift.

Memory bank entry: (k_t, p_t, Kn_t)
  k_t  : task key  — representative latent vector (FPS on Z)
  p_t  : prompt    — learnable task-specific bias (PromptModule weights)
  Kn_t : normality standard — CoreSet subset of Z_trn
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
import numpy as np

from .models import PromptModule


# ---------------------------------------------------------------------------
# Furthest Point Sampling
# ---------------------------------------------------------------------------

def furthest_point_sampling(
    points: torch.Tensor, n_samples: int
) -> torch.Tensor:
    """
    Greedy Furthest Point Sampling (FPS).

    Iteratively selects the point with the maximum minimum distance to
    the already-selected set.  O(N · k) runtime.

    Parameters
    ----------
    points   : (N, D)
    n_samples: int  — number of points to select (k)

    Returns
    -------
    selected : (n_samples, D)
    """
    N, D = points.shape
    n_samples = min(n_samples, N)

    selected_idx = torch.zeros(n_samples, dtype=torch.long, device=points.device)
    # Initialise: pick a random seed
    selected_idx[0] = torch.randint(0, N, (1,)).item()

    # Distances from each point to the nearest selected point
    min_dists = torch.full((N,), float("inf"), device=points.device)

    for i in range(1, n_samples):
        last = points[selected_idx[i - 1]].unsqueeze(0)  # (1, D)
        dists = torch.cdist(points, last).squeeze(-1)     # (N,)
        min_dists = torch.minimum(min_dists, dists)
        selected_idx[i] = min_dists.argmax()

    return points[selected_idx]  # (n_samples, D)


# ---------------------------------------------------------------------------
# Greedy CoreSet Sampling
# ---------------------------------------------------------------------------

def coreset_sampling(
    embeddings: torch.Tensor, n_samples: int
) -> torch.Tensor:
    """
    Greedy CoreSet selection in embedding space (Roth et al., 2022).

    Iteratively adds the point with maximum distance to the current coreset
    until `n_samples` points are selected.

    Parameters
    ----------
    embeddings : (N, D)  — latent vectors Z_trn
    n_samples  : int     — coreset size

    Returns
    -------
    coreset : (n_samples, D)
    """
    N, D = embeddings.shape
    n_samples = min(n_samples, N)

    # Start with the embedding closest to the centroid
    centroid = embeddings.mean(0, keepdim=True)  # (1, D)
    init_idx = torch.cdist(embeddings, centroid).squeeze(-1).argmin().item()

    selected = [int(init_idx)]
    min_dists = torch.cdist(embeddings, embeddings[selected]).squeeze(-1)  # (N,)

    for _ in range(1, n_samples):
        # Point with max dist to current coreset
        new_idx = min_dists.argmax().item()
        selected.append(int(new_idx))
        new_dists = torch.cdist(
            embeddings, embeddings[[new_idx]]
        ).squeeze(-1)  # (N,)
        min_dists = torch.minimum(min_dists, new_dists)

    return embeddings[selected]  # (n_samples, D)


# ---------------------------------------------------------------------------
# CPM Memory Bank
# ---------------------------------------------------------------------------

class CPMMemoryBank:
    """
    Continual Prompting Module memory bank.

    Stores a list of (k_t, p_t, Kn_t) triplets, one per detected regime.

    Attributes
    ----------
    tau_drift   : float — cosine similarity threshold for drift detection
    key_dim     : int   — dimensionality of task keys k_t
    prompt_dim  : int   — dimensionality of prompt embeddings p_t
    fps_samples : int   — number of FPS samples for key generation
    coreset_size: int   — CoreSet size for normality standard Kn_t
    device      : torch.device
    """

    def __init__(
        self,
        key_dim: int,
        prompt_dim: int,
        tau_drift: float = 0.65,
        fps_samples: int = 32,
        coreset_size: int = 64,
        device: torch.device = torch.device("cpu"),
        key_mode: str = "fps",
        input_dim: int = 38,
        seq_len: int = 100,
    ):
        self.key_dim = key_dim
        self.prompt_dim = prompt_dim
        self.tau_drift = tau_drift
        self.fps_samples = fps_samples
        self.coreset_size = coreset_size
        self.device = device
        self.key_mode = key_mode  # "fps" | "stats"
        self.input_dim = input_dim
        self.seq_len = seq_len

        # Bank: list of dicts with keys 'key', 'prompt', 'kn', 'theta'
        self._bank: List[dict] = []

        # Fixed random projection for stats-based keys.
        # Feature groups (each of size input_dim = d):
        #   (1) channel means, (2) channel stds,
        #   (3) low-freq power ratio, (4) high-freq power ratio,
        #   (5) lag-1 autocorrelation, (6) kurtosis
        # Total feat_dim = 6 * input_dim
        # Feature dims per key_mode:
        #   mean          : d  (means only)
        #   mean_std      : 2d (means + stds)
        #   mean_std_freq : 4d (means + stds + lo_r + hi_r)
        #   stats         : 6d (means + stds + lo_r + hi_r + ac1 + kurt)
        _feat_dim_map = {
            "mean": input_dim,
            "mean_std": 2 * input_dim,
            "mean_std_freq": 4 * input_dim,
            "stats": 6 * input_dim,
            "stats_blocknorm": 6 * input_dim,   # same projection as "stats"
        }
        if key_mode in _feat_dim_map:
            feat_dim = _feat_dim_map[key_mode]
            rng = np.random.RandomState(2025)
            proj = rng.randn(feat_dim, key_dim).astype(np.float32)
            # QR-orthonormalise for better isotropy
            proj, _ = np.linalg.qr(proj if feat_dim >= key_dim
                                   else proj.T)
            if feat_dim < key_dim:
                proj = proj.T
            proj = proj[:feat_dim, :key_dim]
            self._key_proj: torch.Tensor = torch.from_numpy(proj)  # (feat_dim, key_dim)
        elif key_mode == "random":
            # Fixed random unit vector — domain-agnostic baseline
            rng = np.random.RandomState(2025)
            self._random_key_seed = rng

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._bank)

    def is_empty(self) -> bool:
        return len(self._bank) == 0

    def generate_key(
        self,
        Z: Optional[torch.Tensor] = None,
        x_raw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate task key k_query.

        key_mode='stats' : Statistical fingerprint (6 feature groups) — Ours.
        key_mode='mean'  : Channel means only — minimal baseline.
        key_mode='random': Fixed random unit vector — domain-agnostic baseline.
        key_mode='fps'   : FPS on INR latent Z — latent-space baseline.

        Returns
        -------
        k_query : (key_dim,) — L2-normalised key vector
        """
        if self.key_mode == "stats":
            assert x_raw is not None, "x_raw required for key_mode='stats'"
            return self._stats_key(x_raw)
        elif self.key_mode == "stats_blocknorm":
            assert x_raw is not None, "x_raw required for key_mode='stats_blocknorm'"
            return self._stats_blocknorm_key(x_raw)
        elif self.key_mode == "mean":
            assert x_raw is not None, "x_raw required for key_mode='mean'"
            return self._mean_key(x_raw)
        elif self.key_mode == "mean_std":
            assert x_raw is not None, "x_raw required for key_mode='mean_std'"
            return self._mean_std_key(x_raw)
        elif self.key_mode == "mean_std_freq":
            assert x_raw is not None, "x_raw required for key_mode='mean_std_freq'"
            return self._mean_std_freq_key(x_raw)
        elif self.key_mode == "random":
            # Returns a deterministic random unit vector — same every call
            # (simulates a key that carries no domain information)
            v = torch.randn(self.key_dim, generator=torch.Generator().manual_seed(42))
            return F.normalize(v, dim=0).to(
                x_raw.device if x_raw is not None else
                (Z.device if Z is not None else torch.device("cpu"))
            )
        else:  # fps
            assert Z is not None, "Z required for key_mode='fps'"
            if Z.dim() == 3:
                Z = Z.reshape(-1, Z.shape[-1])
            pts = furthest_point_sampling(Z.detach(), self.fps_samples)
            return pts.mean(0)

    def _stats_key(self, x_raw: torch.Tensor) -> torch.Tensor:
        """
        Domain-discriminative key from raw MTS statistics.

        Extracts four groups of per-channel features that capture the
        temporal signature of a regime independently of the model weights:
          (1) channel means       — DC level / operating point
          (2) channel stds        — amplitude / variability
          (3) low-freq power ratio — slow trends (0..W/3 bins)
          (4) high-freq power ratio — rapid fluctuations (2W/3..W bins)

        These statistics are genuinely different across sensor domains
        (server machines vs spacecraft vs industrial actuators) even after
        z-score normalisation, because the temporal structure differs.

        Parameters
        ----------
        x_raw : (W, d) | (N, W, d) | (B*W, d)
            Raw (normalised) MTS windows for the current regime.

        Returns
        -------
        key : (key_dim,) — L2-normalised
        """
        x = x_raw.detach().float()

        # --- reshape to (N, W, d) ----------------------------------------
        if x.dim() == 2:
            # Could be (W, d) single window or (N*W, d) flattened batch.
            # Treat as (N=1, W, d) and use all rows.
            x = x.unsqueeze(0)           # (1, W, d)  or  might be wrong shape
        # x: (N, W, d)
        N, W, d = x.shape

        # --- (1) & (2) channel statistics per window, then average ----------
        mu  = x.mean(dim=1)             # (N, d)
        sig = x.std(dim=1) + 1e-8      # (N, d)

        # --- (3) & (4) FFT power bands along time axis -----------------------
        xf    = torch.fft.rfft(x, dim=1)        # (N, W//2+1, d)
        power = xf.abs().pow(2)                  # (N, W//2+1, d)
        n_f   = power.shape[1]
        lo    = power[:, :max(1, n_f // 3), :].mean(dim=1)   # (N, d) low-freq
        hi    = power[:, max(1, 2*n_f//3):, :].mean(dim=1)   # (N, d) high-freq
        tot   = power.mean(dim=1) + 1e-8                      # (N, d)
        lo_r  = lo / tot   # low-freq power ratio
        hi_r  = hi / tot   # high-freq power ratio

        # --- (5) lag-1 autocorrelation (temporal dependency structure) -------
        # ac1_i = E[x_{t+1,i} * x_{t,i}]  — captures sensor dynamics
        ac1 = (x[:, 1:, :] * x[:, :-1, :]).mean(dim=1)   # (N, d)

        # --- (6) kurtosis (tail heaviness / spike characteristics) ----------
        x_c  = x - mu.unsqueeze(1)                        # centred
        mu4  = (x_c.pow(4)).mean(dim=1)                   # (N, d)
        kurt = mu4 / (sig.pow(4) + 1e-8)                  # (N, d)
        # clamp to avoid extreme outliers dominating the key
        kurt = kurt.clamp(-10.0, 10.0)

        # --- average over N windows, then concatenate -----------------------
        feat = torch.cat([
            mu.mean(0),    # (d,)
            sig.mean(0),   # (d,)
            lo_r.mean(0),  # (d,)
            hi_r.mean(0),  # (d,)
            ac1.mean(0),   # (d,)
            kurt.mean(0),  # (d,)
        ], dim=0)          # (6*d,)

        # --- project to key_dim and L2-normalise ----------------------------
        proj = self._key_proj.to(x.device)   # (6*d, key_dim)
        key  = feat @ proj                    # (key_dim,)
        return F.normalize(key, dim=0)

    def _stats_blocknorm_key(self, x_raw: torch.Tensor) -> torch.Tensor:
        """
        Same six feature groups as `_stats_key`, each L2-normalised before
        concatenation.

        `_stats_key` concatenates the groups at their raw scales, so the
        largest-norm groups (low-frequency power ratio, kurtosis) dominate the
        cosine similarity and can bury the group that actually separates two
        regimes. Opt-in: the default key_mode="stats" is unchanged, and every
        result reported with it was produced by `_stats_key`.
        See fingerprint_blocknorm_check.py.
        """
        x = x_raw.detach().float()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        mu = x.mean(dim=1)
        sig = x.std(dim=1) + 1e-8
        power = torch.fft.rfft(x, dim=1).abs().pow(2)
        n_f = power.shape[1]
        lo = power[:, :max(1, n_f // 3), :].mean(dim=1)
        hi = power[:, max(1, 2 * n_f // 3):, :].mean(dim=1)
        tot = power.mean(dim=1) + 1e-8
        ac1 = (x[:, 1:, :] * x[:, :-1, :]).mean(dim=1)
        x_c = x - mu.unsqueeze(1)
        kurt = ((x_c.pow(4)).mean(dim=1) / (sig.pow(4) + 1e-8)).clamp(-10.0, 10.0)
        groups = [mu.mean(0), sig.mean(0), (lo / tot).mean(0), (hi / tot).mean(0),
                  ac1.mean(0), kurt.mean(0)]
        feat = torch.cat([F.normalize(g, dim=0) for g in groups], dim=0)
        key = feat @ self._key_proj.to(x.device)
        return F.normalize(key, dim=0)

    def _mean_key(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Channel-means-only key (ablation baseline)."""
        x = x_raw.detach().float()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        mu = x.mean(dim=1).mean(dim=0)       # (d,)
        proj = self._key_proj.to(x.device)   # (d, key_dim)
        key  = mu @ proj
        return F.normalize(key, dim=0)

    def _mean_std_key(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Mean + Std key (2-group ablation)."""
        x = x_raw.detach().float()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        N, W, d = x.shape
        mu  = x.mean(dim=1).mean(dim=0)          # (d,)
        sig = (x.std(dim=1) + 1e-8).mean(dim=0)  # (d,)
        feat = torch.cat([mu, sig], dim=0)         # (2d,)
        proj = self._key_proj.to(x.device)
        return F.normalize(feat @ proj, dim=0)

    def _mean_std_freq_key(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Mean + Std + Freq-bands key (4-group ablation)."""
        x = x_raw.detach().float()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        N, W, d = x.shape
        mu  = x.mean(dim=1)              # (N, d)
        sig = x.std(dim=1) + 1e-8       # (N, d)
        xf    = torch.fft.rfft(x, dim=1)
        power = xf.abs().pow(2)
        n_f   = power.shape[1]
        lo    = power[:, :max(1, n_f // 3), :].mean(dim=1)
        hi    = power[:, max(1, 2*n_f//3):, :].mean(dim=1)
        tot   = power.mean(dim=1) + 1e-8
        lo_r  = lo / tot
        hi_r  = hi / tot
        feat = torch.cat([
            mu.mean(0), sig.mean(0), lo_r.mean(0), hi_r.mean(0)
        ], dim=0)   # (4d,)
        proj = self._key_proj.to(x.device)
        return F.normalize(feat @ proj, dim=0)

    def detect_drift(self, k_query: torch.Tensor) -> Tuple[bool, int, float]:
        """
        Test whether the query key matches any stored key above τ_drift.

        Parameters
        ----------
        k_query : (D,)

        Returns
        -------
        drift    : bool  — True if no stored key exceeds τ_drift
        best_idx : int   — index of best matching entry (-1 if bank empty)
        s_max    : float — maximum cosine similarity found
        """
        if self.is_empty():
            return True, -1, 0.0

        keys = torch.stack([e["key"] for e in self._bank], dim=0).to(k_query.device)  # (M, D)
        sims = F.cosine_similarity(
            k_query.unsqueeze(0).expand(len(keys), -1), keys, dim=1
        )  # (M,)
        s_max, best_idx = sims.max(0)
        drift = s_max.item() < self.tau_drift
        return drift, int(best_idx.item()), float(s_max.item())

    def retrieve(self, k_query: torch.Tensor) -> Optional[dict]:
        """
        Retrieve the most similar bank entry for the query key.
        Returns None if the bank is empty.
        """
        if self.is_empty():
            return None
        _, best_idx, _ = self.detect_drift(k_query)
        return self._bank[best_idx]

    def retrieve_latest_theta(self) -> Optional[dict]:
        """Return the warm-start θ_{t-1} from the most recently stored entry."""
        if self.is_empty():
            return None
        return self._bank[-1].get("theta")

    def register(
        self,
        key: torch.Tensor,
        prompt: PromptModule,
        kn: torch.Tensor,
        theta_state: Optional[dict] = None,
    ) -> None:
        """
        Store a new (k_t, p_t, Kn_t, θ*) entry in the bank.

        Parameters
        ----------
        key         : (D,)     task key
        prompt      : PromptModule with learned weights (p_t)
        kn          : (C, D)   CoreSet normality standard
        theta_state : dict     state_dict snapshot of detector θ* (optional)
        """
        entry = {
            "key": key.detach().cpu(),
            "prompt": {k: v.detach().cpu() for k, v in prompt.state_dict().items()},
            "kn": kn.detach().cpu(),
            "theta": theta_state,
        }
        self._bank.append(entry)

    def build_kn(self, Z_trn: torch.Tensor) -> torch.Tensor:
        """
        Build normality standard Kn_t via CoreSet sampling of Z_trn.

        Parameters
        ----------
        Z_trn : (N, D) or (B, W, D)

        Returns
        -------
        kn : (coreset_size, D)
        """
        if Z_trn.dim() == 3:
            Z_trn = Z_trn.reshape(-1, Z_trn.shape[-1])
        return coreset_sampling(Z_trn.detach(), self.coreset_size)

    # ------------------------------------------------------------------
    # Anomaly scoring helper
    # ------------------------------------------------------------------

    def latent_distance(
        self, z_t: torch.Tensor, kn: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute min distance from z_t to normality standard Kn_t.

        Parameters
        ----------
        z_t : (B, D)  or (B, W, D)
        kn  : (C, D)

        Returns
        -------
        dist : (B,) or (B, W)
        """
        squeeze = z_t.dim() == 2
        if squeeze:
            z_t = z_t.unsqueeze(1)  # (B, 1, D)

        # (B, W, D) vs (C, D) → (B, W, C)
        dists = torch.cdist(z_t, kn.to(z_t.device))  # (B, W, C)
        min_dist = dists.min(dim=-1).values  # (B, W)

        return min_dist.squeeze(1) if squeeze else min_dist

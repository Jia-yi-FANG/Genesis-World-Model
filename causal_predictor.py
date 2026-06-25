"""Causal predictor: learns P(success | object_z, action) from interactive experience.

Architecture: V-JEPA z (32-dim) + AdaLN-zero action conditioning → MLP → P(success).
Actions modulate hidden representations via adaptive layer norm with zero-initialization,
following LeWorldModel (Maes et al., 2026, arXiv:2603.19312).

Compared to simple [z; action_onehot] concatenation, AdaLN-zero:
  - Prevents action signal from dominating early training (gate starts at 0)
  - Scales gracefully to more actions (cond dim independent of n_actions)
  - Learns when to "open" each action channel rather than attending to all

Training happens online during exploration via BCE + contrastive auxiliary loss.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple


def _adaLN_block(in_features: int, cond_dim: int, dropout: float = 0.1):
    """Create a single AdaLN-zero block: LayerNorm → Linear → ReLU → Dropout.

    Modulation: (shift, scale, gate) = f(action_emb), zero-initialized.
    AdaLN(x) = gate * ReLU(Linear(LayerNorm(x) * (1+scale) + shift)) + residual
    """
    return AdaLNBlock(in_features, cond_dim, dropout)


class AdaLNBlock(nn.Module):
    """MLP block with adaptive layer norm conditioned on action embedding."""

    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        # Produce (shift, scale, gate) for this block
        self.adaLN_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, dim * 3),
        )
        # Zero-init: gate=0 → block starts as identity
        nn.init.zeros_(self.adaLN_mod[-1].weight)
        nn.init.zeros_(self.adaLN_mod[-1].bias)
        # Scale the last layer's weight initialization so output is small at start
        nn.init.xavier_uniform_(self.linear.weight, gain=0.02)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_mod(cond).chunk(3, dim=-1)
        h = self.norm(x)
        h = h * (1.0 + scale) + shift
        h = F.relu(self.linear(h))
        h = self.dropout(h)
        return x + h * gate  # residual + gated modulation


class CausalPredictor(nn.Module):
    """Predict action success probability from object z-vector.

    Input:  z_obj (32-dim), action_index [0..5]
    Output: P(success) ∈ [0, 1]

    Architecture (AdaLN-zero, LeWorldModel-style):
      z → Linear(32, 64) → AdaLN-Block(64) → Linear(64, 32) → AdaLN-Block(32) → Linear(32, 1)
      action → onehot(6) → Linear(6, cond_dim) → SiLU → adaLN-mod per block
    """

    def __init__(self, z_dim: int = 32, n_actions: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.n_actions = n_actions
        cond_dim = hidden_dim  # action embedding dimension

        # Action embedding → shared condition vector
        self.action_embed = nn.Sequential(
            nn.Linear(n_actions, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # MLP body with AdaLN conditioning
        self.fc_in = nn.Linear(z_dim, hidden_dim)   # 32 → 64
        self.block1 = AdaLNBlock(hidden_dim, cond_dim, dropout=0.1)  # 64 → 64
        self.fc_mid = nn.Linear(hidden_dim, hidden_dim // 2)  # 64 → 32
        self.block2 = AdaLNBlock(hidden_dim // 2, cond_dim, dropout=0.1)  # 32 → 32
        self.fc_out = nn.Linear(hidden_dim // 2, 1)  # 32 → 1

        # Contrastive head: projects z + action embedding to shared space
        self.proj = nn.Sequential(
            nn.Linear(z_dim + cond_dim, 32),
            nn.LayerNorm(32),
        )

    def _get_cond(self, action_idx: torch.Tensor) -> torch.Tensor:
        """Compute action conditioning vector."""
        action_onehot = F.one_hot(action_idx, self.n_actions).float().to(action_idx.device)
        return self.action_embed(action_onehot)

    def forward(self, z_obj: torch.Tensor, action_idx: torch.Tensor) -> torch.Tensor:
        """Predict success probability.

        Args:
            z_obj: (N, 32) object z-vectors
            action_idx: (N,) action indices [0..5]

        Returns:
            prob: (N,) success probabilities
        """
        cond = self._get_cond(action_idx)
        x = self.fc_in(z_obj)
        x = self.block1(x, cond)
        x = self.fc_mid(x)
        x = self.block2(x, cond)
        logits = self.fc_out(x).squeeze(-1)
        return torch.sigmoid(logits)

    def project(self, z_obj: torch.Tensor, action_idx: torch.Tensor) -> torch.Tensor:
        """Project (z, action) to contrastive embedding space."""
        cond = self._get_cond(action_idx)
        x = torch.cat([z_obj, cond], dim=-1)
        return F.normalize(self.proj(x), dim=-1)

    def compute_uncertainty(self, z_obj: torch.Tensor, action_idx: torch.Tensor,
                            n_samples: int = 10) -> torch.Tensor:
        """MC Dropout-style uncertainty via ensemble of forward passes.

        Higher uncertainty = the model is less confident about this prediction.
        Used by the active explorer to prioritize informative interactions.
        """
        self.train()  # keep dropout active
        probs = []
        with torch.no_grad():
            for _ in range(n_samples):
                p = self.forward(z_obj, action_idx)
                probs.append(p)
        probs = torch.stack(probs, dim=0)  # (n_samples, N)
        uncertainty = probs.var(dim=0)
        self.eval()
        return uncertainty

    def train_step(self, z_obj: torch.Tensor, action_idx: torch.Tensor,
                   outcomes: torch.Tensor, optimizer: torch.optim.Optimizer,
                   lambda_contrast: float = 0.1, temperature: float = 0.1) -> dict:
        """One training step with BCE loss + contrastive auxiliary.

        The contrastive term pulls (z, action) pairs that share the same outcome
        closer in embedding space and pushes opposite-outcome pairs apart.
        """
        self.train()
        optimizer.zero_grad()

        pred = self.forward(z_obj, action_idx)
        bce = F.binary_cross_entropy(pred, outcomes.float())

        # Contrastive auxiliary
        embeddings = self.project(z_obj, action_idx)
        sim = embeddings @ embeddings.T / temperature

        pos_mask = (outcomes.unsqueeze(0) == outcomes.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.0)

        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim)
        denom = exp_sim.sum(dim=1) - exp_sim.diag()
        num = (exp_sim * pos_mask).sum(dim=1)

        valid = pos_mask.sum(dim=1) > 0
        contrast = torch.tensor(0.0, device=z_obj.device)
        if valid.any():
            contrast = -torch.log((num[valid] + 1e-8) / (denom[valid] + 1e-8)).mean()

        loss = bce + lambda_contrast * contrast
        loss.backward()
        optimizer.step()

        self.eval()
        with torch.no_grad():
            acc = ((pred > 0.5) == outcomes.bool()).float().mean()

        return {'loss': loss.item(), 'bce': bce.item(), 'contrast': contrast.item(),
                'acc': acc.item()}

    def batch_train(self, experiences: List[Dict], epochs: int = 50,
                    lr: float = 0.001, lambda_contrast: float = 0.1,
                    batch_size: int = 32, verbose: bool = True) -> List[dict]:
        """Train on a batch of collected experiences.

        Each experience dict: {'z_obj': np.array, 'action': int, 'outcome': int}
        """
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        device = next(self.parameters()).device

        z_all = torch.tensor(np.stack([e['z_obj'] for e in experiences]),
                             dtype=torch.float32, device=device)
        act_all = torch.tensor([e['action'] for e in experiences],
                               dtype=torch.long, device=device)
        out_all = torch.tensor([e['outcome'] for e in experiences],
                               dtype=torch.float32, device=device)

        n = len(experiences)
        history = []
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                metrics = self.train_step(z_all[idx], act_all[idx], out_all[idx],
                                          opt, lambda_contrast=lambda_contrast)

            if verbose and (ep % 20 == 0 or ep == 1 or ep == epochs):
                with torch.no_grad():
                    full_pred = self.forward(z_all, act_all)
                    full_acc = ((full_pred > 0.5) == out_all.bool()).float().mean()
                print(f'  epoch {ep:3d}/{epochs}  loss={metrics["loss"]:.4f}  '
                      f'acc={full_acc.item():.3f}', flush=True)
                history.append({'epoch': ep, **metrics, 'full_acc': full_acc.item()})

        return history


# ═══════════════════════════════════════════════════════════════
# Action definitions (matches functional_physics.py)
# ═══════════════════════════════════════════════════════════════

ACTION_NAMES = ['抓取', '倾倒', '切割', '滚动', '容纳', '敲击']
ACTION_NAMES_EN = ['grasp', 'pour', 'cut', 'roll', 'contain', 'strike']

_physics_backend = 'functional'  # 'functional' or 'mujoco'
_mujoco_oracle = None


def set_physics_backend(backend='mujoco'):
    """Switch physics backend. 'mujoco' = real rigid-body, 'functional' = analytic.

    Call once at startup before any oracle queries.
    """
    global _physics_backend
    if backend not in ('mujoco', 'functional'):
        raise ValueError(f"Unknown backend: {backend}")
    _physics_backend = backend


def run_physics_oracle(obj_id: int, action_idx: int) -> dict:
    """Query the physics engine for ground-truth action outcome.

    Uses MuJoCo real physics when backend='mujoco', otherwise falls back
    to analytic functional_physics.

    Returns dict with success, success_prob, force, stability, precision.
    """
    global _mujoco_oracle
    if _physics_backend == 'mujoco':
        if _mujoco_oracle is None:
            from genesis_physics import MuJoCoPhysicsOracle
            _mujoco_oracle = MuJoCoPhysicsOracle()
        return _mujoco_oracle.run_action(obj_id, action_idx)

    from functional_physics import compute_functional_fingerprint
    fp = compute_functional_fingerprint(obj_id)
    base = action_idx * 4
    success = float(fp[base])
    force = float(fp[base + 1])
    stability = float(fp[base + 2])
    precision = float(fp[base + 3])
    return {
        'success': int(success > 0.5),
        'success_prob': success,
        'force': force,
        'stability': stability,
        'precision': precision,
    }

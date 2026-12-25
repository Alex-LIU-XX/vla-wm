# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Value-augmented V-JEPA 2-AC transition model.

The visual encoder stays frozen and produces 256 x 1408 visual tokens.
A 7D proprioceptive state is encoded by the predictor's state_encoder into a
1024-d token.  The structured latent is therefore

    z_t = (v_t, s_t),  v_t in R^(256 x 1408), s_t in R^1024

The action block (a_t, ..., a_{t+L-1}) is encoded by a causal action-block
encoder.  The visual predictor maps (v_t, s_t, action_block, L) -> v_{t+L}.
A small state-delta head maps (s_t, action_block) -> delta state, which is
integrated into s_{t+L}.  A shared value head reads the predicted visual
latent and state token and outputs a single progress scalar.

One call to `transition` is one transition.  `rollout` chains transitions and
uses the predicted latent/state (not teacher forcing), so multi-step scoring
can be trained end-to-end.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Differentiable pose helpers (same convention as tools/make_one_episode and
# run/train_jepa_macro_chunk: xyz + roll/pitch/yaw + gripper delta).
# ---------------------------------------------------------------------------
def euler_to_matrix(a: torch.Tensor) -> torch.Tensor:
    cx, cy, cz = torch.cos(a[..., 0]), torch.cos(a[..., 1]), torch.cos(a[..., 2])
    sx, sy, sz = torch.sin(a[..., 0]), torch.sin(a[..., 1]), torch.sin(a[..., 2])
    return torch.stack([
        torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        torch.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        torch.stack([-sy, cy * sx, cy * cx], -1),
    ], -2)


def matrix_to_euler(R: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        torch.atan2(R[..., 2, 1], R[..., 2, 2]),
        torch.atan2(-R[..., 2, 0], torch.sqrt(R[..., 2, 1] ** 2 + R[..., 2, 2] ** 2)),
        torch.atan2(R[..., 1, 0], R[..., 0, 0]),
    ], -1)


def state_delta(s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
    """Delta in the repository's 7D convention: xyz, rotation-matrix delta, gripper."""
    R0 = euler_to_matrix(s0[..., 3:6])
    R1 = euler_to_matrix(s1[..., 3:6])
    return torch.cat([
        s1[..., :3] - s0[..., :3],
        matrix_to_euler(R1 @ torch.swapaxes(R0, -1, -2)),
        s1[..., 6:7] - s0[..., 6:7],
    ], -1)


def apply_state_delta(s0: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    R0 = euler_to_matrix(s0[..., 3:6])
    Rd = euler_to_matrix(delta[..., 3:6])
    return torch.cat([
        s0[..., :3] + delta[..., :3],
        matrix_to_euler(Rd @ R0),
        torch.clamp(s0[..., 6:7] + delta[..., 6:7], 0.0, 1.0),
    ], -1)


def pool_visual_tokens(visual: torch.Tensor) -> torch.Tensor:
    """mean+max pool of per-token L2-normalized visual tokens, output 2*D."""
    v = visual.float()
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
    return torch.cat([v.mean(1), v.max(1).values], 1)


# ---------------------------------------------------------------------------
# Action block encoder
# ---------------------------------------------------------------------------
class ActionBlockEncoder(nn.Module):
    """Causal transformer from a variable-length 7D action block to one token."""

    def __init__(
        self,
        action_dim: int = 7,
        hidden_dim: int = 256,
        out_dim: int = 1024,
        depth: int = 2,
        num_heads: int = 4,
        max_len: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.max_len = max_len
        self.in_proj = nn.Linear(action_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        self.length_embedding = nn.Embedding(max_len + 1, hidden_dim)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """actions: [B, L, 7] (already normalized); lengths: [B] long."""
        B, L, _ = actions.shape
        if L > self.max_len:
            raise ValueError(f"action block length {L} exceeds max_len {self.max_len}")
        lengths = lengths.to(actions.device).long()
        device = actions.device
        pos = torch.arange(L, device=device)
        valid = pos[None, :] < lengths[:, None]  # [B, L]
        x = self.in_proj(actions) * valid.unsqueeze(-1)
        x = x + self.position[:, :L] + self.length_embedding(lengths)[:, None]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
        for layer in self.layers:
            x = layer(
                x,
                src_mask=causal,
                src_key_padding_mask=~valid,
            )
        last = (lengths - 1).clamp_min(0)
        h = x[torch.arange(B, device=device), last]
        return self.out_proj(self.norm(h))


class StateDeltaHead(nn.Module):
    """Predict the 7D state delta for a transition from latent state + action."""

    def __init__(self, state_dim: int = 1024, action_dim: int = 1024,
                 hidden_dim: int = 512, state_out_dim: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, state_out_dim),
        )

    def forward(self, state_token: torch.Tensor, action_token: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state_token, action_token], dim=-1))


class ValueHead(nn.Module):
    """Shared value/reward head on a structured latent.

    Output is a single scalar: absolute progress in [0, 1].  The first Linear
    accepts visual mean+max pooling (2*1408) concatenated with the 1024-d
    proprio token.
    """

    def __init__(self, visual_dim: int = 2816, state_dim: int = 1024,
                 hidden_dim: int = 512, out_dim: int = 1):
        super().__init__()
        self.visual_dim = visual_dim
        self.state_dim = state_dim
        self.net = nn.Sequential(
            nn.Linear(visual_dim + state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, pooled_visual: torch.Tensor, state_token: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([pooled_visual, state_token], dim=-1))




class ACValuePredictor(nn.Module):
    """Structured-latent V-JEPA-AR + state dynamics + value head.

    Inputs to `transition` are a raw current visual latent, the current raw
    7D state, a raw action block [B, L, 7] (normalized by the caller), and
    lengths [B].  The visual latent and state are normalized/encoded inside.
    """

    def __init__(
        self,
        predictor: nn.Module,
        max_len: int = 32,
        action_hidden_dim: int = 256,
        action_depth: int = 2,
        action_num_heads: int = 4,
        state_hidden_dim: int = 512,
        value_hidden_dim: int = 512,
    ):
        super().__init__()
        self.predictor = predictor
        self.visual_dim = predictor.predictor_embed.in_features
        self.state_dim = predictor.predictor_embed.out_features
        self.max_len = max_len
        self.action_block_encoder = ActionBlockEncoder(
            action_dim=7,
            hidden_dim=action_hidden_dim,
            out_dim=self.state_dim,
            depth=action_depth,
            num_heads=action_num_heads,
            max_len=max_len,
        )
        self.state_delta_head = StateDeltaHead(
            state_dim=self.state_dim,
            action_dim=self.state_dim,
            hidden_dim=state_hidden_dim,
        )
        self.value_head = ValueHead(
            visual_dim=2 * self.visual_dim,
            state_dim=self.state_dim,
            hidden_dim=value_hidden_dim,
        )

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Raw 7D state -> predictor-space proprio token (1024-d)."""
        return self.predictor.state_encoder(state)

    def normalize_visual(self, visual: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(visual.float(), (visual.size(-1),))

    def score(self, visual: torch.Tensor, state: torch.Tensor | None = None,
              state_token: torch.Tensor | None = None) -> torch.Tensor:
        """Score a latent.  Returns progress [B, 1]."""
        if state_token is None:
            if state is None:
                raise ValueError("state or state_token required")
            state_token = self.encode_state(state)
        v = self.normalize_visual(visual)
        return self.value_head(pool_visual_tokens(v), state_token)

    def transition(
        self,
        visual: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """One transition: (v_t, s_t) + action block -> (v_t+L, s_t+L)."""
        v_t = self.normalize_visual(visual)
        s_t = state.float()
        state_token = self.encode_state(s_t)
        action_token = self.action_block_encoder(actions, lengths)

        v_next = self.predictor(
            v_t,
            action_tokens=action_token.unsqueeze(1),
            state_tokens=state_token.unsqueeze(1),
        )
        v_next = self.normalize_visual(v_next)
        delta = self.state_delta_head(state_token, action_token)
        s_next = apply_state_delta(s_t, delta)
        state_next = self.encode_state(s_next)

        value_current = self.value_head(pool_visual_tokens(v_t), state_token)
        value_next = self.value_head(pool_visual_tokens(v_next), state_next)
        return {
            "visual": v_next,
            "state": s_next,
            "state_token": state_next,
            "delta": delta,
            "action_token": action_token,
            "value_current": value_current,
            "value_next": value_next,
        }

    def rollout(
        self,
        visual: torch.Tensor,
        state: torch.Tensor,
        action_blocks: list[torch.Tensor],
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Roll out K transitions using predicted latent/state at every step.

        `action_blocks[k]` is the real action block used for transition k+1.
        Returns current value and the list of transition outputs.
        """
        v = self.normalize_visual(visual)
        s = state.float()
        value_current = self.score(v, state=s)
        outputs = []
        for actions in action_blocks:
            out = self.transition(v, s, actions, lengths)
            outputs.append(out)
            v = out["visual"]
            s = out["state"]
        return value_current, outputs

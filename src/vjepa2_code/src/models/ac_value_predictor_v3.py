# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Pure-latent V-JEPA 2-AC value model (v3).

Pipeline:
    image/state -> z_t = FiLM(predictor_embed(v_t), state_encoder(s_t))
    z_{t+L} = transition(z_t, action_block)
    progress = process_head(z_t)
    rollout(z_t, actions) -> z_{t+kL}, progress_k

Unlike v2, there is no state input to the process/value head, and no
deterministic state integration during rollout.  State is fused into every
visual token, and the whole latent (image + state) is the only input and
output of the transition.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ac_value_predictor import ActionBlockEncoder, euler_to_matrix, matrix_to_euler


def compose_action_block(actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Compose 7D DROID deltas into one net 7D delta (float32)."""
    lengths = lengths.to(actions.device).long()
    B, L, _ = actions.shape
    with torch.autocast(device_type=actions.device.type, enabled=False):
        actions = actions.float()
        net = actions.new_zeros(B, 7)
        R = torch.eye(3, device=actions.device, dtype=actions.dtype).expand(B, 3, 3).clone()
        for i in range(L):
            valid = (lengths > i).to(actions.dtype)[:, None]
            a = actions[:, i] * valid
            net[:, :3] += a[:, :3]
            R = euler_to_matrix(a[:, 3:6]) @ R
            net[:, 6] += a[:, 6]
        net[:, 3:6] = matrix_to_euler(R)
    return net


class StateFiLM(nn.Module):
    """State-conditioned channel-wise scale/shift for visual tokens."""

    def __init__(self, dim: int = 1024, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        # Start as identity: z = e_n + state_gate * u_n.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state_token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta = self.net(state_token).chunk(2, dim=-1)
        return gamma, beta


class LatentValueHead(nn.Module):
    """Progress head that reads the pooled fused latent only (no state arg)."""

    def __init__(self, dim: int = 1024, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


class ACValuePredictorV3(nn.Module):
    def __init__(
        self,
        predictor: nn.Module,
        max_len: int = 32,
        action_hidden_dim: int = 256,
        action_depth: int = 2,
        action_num_heads: int = 4,
        value_hidden_dim: int = 512,
        use_official_action_residual: bool = True,
    ):
        super().__init__()
        self.predictor = predictor
        self.latent_dim = predictor.predictor_embed.out_features
        self.max_len = max_len
        self.use_official_action_residual = use_official_action_residual
        self.action_block_encoder = ActionBlockEncoder(
            action_dim=7,
            hidden_dim=action_hidden_dim,
            out_dim=self.latent_dim,
            depth=action_depth,
            num_heads=action_num_heads,
            max_len=max_len,
        )
        self.film = StateFiLM(self.latent_dim)
        self.state_gate = nn.Parameter(torch.tensor(1.0))
        # Residual latent delta head.  Start at persistence: z_{t+L}=z_t.
        # L1(z_t, z_{t+L}) is ~0.277 on val, much better than raw random
        # transition output; the model learns the action-conditioned delta.
        self.latent_head = nn.Linear(self.latent_dim, self.latent_dim)
        nn.init.zeros_(self.latent_head.weight)
        nn.init.zeros_(self.latent_head.bias)
        self.value_head = LatentValueHead(self.latent_dim, value_hidden_dim)
        if use_official_action_residual:
            self.action_gate = nn.Parameter(torch.tensor(1e-3))

    def normalize_visual(self, visual: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(visual.float(), (visual.size(-1),))

    def encode(self, visual: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """image + 7D state -> one 256 x 1024 fused latent label."""
        v = self.normalize_visual(visual)
        e = self.predictor.predictor_embed(v)
        e = F.layer_norm(e, (self.latent_dim,))
        u = self.predictor.state_encoder(state.float())
        u = F.layer_norm(u, (self.latent_dim,))
        gamma, beta = self.film(u)
        z = e * (1.0 + gamma[:, None, :]) + beta[:, None, :] + self.state_gate * u[:, None, :]
        return z

    def pool_latent(self, latent: torch.Tensor) -> torch.Tensor:
        z = F.layer_norm(latent.float(), (latent.size(-1),))
        return torch.cat([z.mean(1), z.max(1).values], 1)

    def process(self, latent: torch.Tensor) -> torch.Tensor:
        """Progress score from latent only."""
        return self.value_head(self.pool_latent(latent))

    def transition(
        self,
        latent: torch.Tensor,
        actions_raw: torch.Tensor,
        actions_norm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """latent + action block -> next latent (no explicit state input)."""
        block_token = self.action_block_encoder(actions_norm, lengths)
        if self.use_official_action_residual:
            net_action = compose_action_block(actions_raw, lengths)
            official_token = self.predictor.action_encoder(net_action)
            action_token = block_token + self.action_gate * official_token
        else:
            action_token = block_token
        # The official AC blocks expect two conditioning tokens.  The state
        # information is already fused into latent; use the latent mean as the
        # second summary token.
        z_summary = latent.mean(1, keepdim=True)
        x = torch.cat([action_token.unsqueeze(1), z_summary, latent], dim=1)
        attn_mask = self.predictor.attn_mask[: x.size(1), : x.size(1)].to(x.device, non_blocking=True)
        T = 1
        H = self.predictor.grid_height
        W = self.predictor.grid_width
        for blk in self.predictor.predictor_blocks:
            x = blk(
                x,
                mask=None,
                attn_mask=attn_mask,
                T=T,
                H=H,
                W=W,
                action_tokens=2,
            )
        x = x[:, 2:, :]
        x = self.predictor.predictor_norm(x)
        return latent + self.latent_head(x)

    def rollout(
        self,
        latent: torch.Tensor,
        action_raw_blocks: list[torch.Tensor],
        action_norm_blocks: list[torch.Tensor],
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        p0 = self.process(latent)
        z = latent
        outs = []
        for raw, norm in zip(action_raw_blocks, action_norm_blocks):
            z = self.transition(z, raw, norm, lengths)
            outs.append({"latent": z, "value_next": self.process(z)})
        return p0, outs

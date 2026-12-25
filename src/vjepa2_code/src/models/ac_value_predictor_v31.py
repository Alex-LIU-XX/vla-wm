# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""v3.1: pure-latent model with token-level action conditioning.

Adds to v3:
  * per-token action FiLM after the AC predictor blocks, so the action token
    can modulate every visual token (not only the global mean);
  * an auxiliary state readout head used only during training, which forces
    the predicted latent to preserve/update the 7D proprioceptive state.
The inference interface (latent -> progress, latent+action -> latent) is
unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ac_value_predictor_v3 import ACValuePredictorV3, compose_action_block


class ActionTokenFiLM(nn.Module):
    """Action token -> per-token channel scale/shift (zero-init identity)."""

    def __init__(self, dim: int = 1024, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, action_token: torch.Tensor):
        gamma, beta = self.net(action_token).chunk(2, dim=-1)
        # bounded modulation for stability
        return torch.tanh(gamma), beta


class StateReadout(nn.Module):
    """Auxiliary 7D state decoder from pooled latent (not used at inference)."""

    def __init__(self, latent_dim: int = 1024, hidden_dim: int = 512, out_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled)



class TokenActionAdapter(nn.Module):
    """Per-token action cross-attention residual.

    Each visual token forms a scalar gate from its content and the action
    token; the gate multiplies an action value vector.  Unlike the channel-wise
    action FiLM, this can produce a different action effect for every token,
    which is the missing path for token-deviation action effects.
    """

    def __init__(self, dim: int = 1024):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)
        self.scale = dim ** -0.5

    def forward(self, x: torch.Tensor, action_token: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(action_token).unsqueeze(1)
        v = self.v(action_token).unsqueeze(1)
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) * self.scale)
        return x + gate * v

class ChannelActionAdapter(nn.Module):
    """Per-token, per-channel action gating.

    Difference from TokenActionAdapter: the gate is a D-dimensional vector per
    token (not a scalar), so the action can select a different channel pattern
    for every token.  This gives the transition the capacity to model
    token-deviation action effects directly.
    """

    def __init__(self, dim: int = 1024):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)
        self.scale = dim ** -0.5

    def forward(self, x: torch.Tensor, action_token: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(action_token).unsqueeze(1)
        v = self.v(action_token).unsqueeze(1)
        gate = torch.sigmoid(q * k * self.scale)
        return x + gate * v


class CenteredChannelActionAdapter(nn.Module):
    """Per-token channel action adapter with zero-mean gate across tokens.

    Subtracting the token-mean gate removes the global-shift component, so the
    adapter can only change token deviations.  Used for the token-deviation
    diagnostic/fix experiment.
    """

    def __init__(self, dim: int = 1024):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)
        self.scale = dim ** -0.5

    def forward(self, x: torch.Tensor, action_token: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(action_token).unsqueeze(1)
        v = self.v(action_token).unsqueeze(1)
        gate = torch.sigmoid(q * k * self.scale)
        gate = gate - gate.mean(dim=1, keepdim=True)
        return x + gate * v


class ACValuePredictorV31(ACValuePredictorV3):
    def __init__(
        self,
        predictor: nn.Module,
        max_len: int = 32,
        action_hidden_dim: int = 256,
        action_depth: int = 2,
        action_num_heads: int = 4,
        value_hidden_dim: int = 512,
        use_official_action_residual: bool = True,
        use_token_film: bool = True,
        use_state_readout: bool = True,
        use_token_adapter: bool = True,
        use_channel_adapter: bool = True,
        use_centered_adapter: bool = True,
    ):
        super().__init__(
            predictor,
            max_len=max_len,
            action_hidden_dim=action_hidden_dim,
            action_depth=action_depth,
            action_num_heads=action_num_heads,
            value_hidden_dim=value_hidden_dim,
            use_official_action_residual=use_official_action_residual,
        )
        self.use_token_film = use_token_film
        self.use_state_readout = use_state_readout
        self.use_token_adapter = use_token_adapter
        self.use_channel_adapter = use_channel_adapter
        self.use_centered_adapter = use_centered_adapter
        self.action_film = ActionTokenFiLM(self.latent_dim)
        self.state_readout = StateReadout(self.latent_dim)
        self.token_adapter = TokenActionAdapter(self.latent_dim)
        self.channel_adapter = ChannelActionAdapter(self.latent_dim)
        self.centered_adapter = CenteredChannelActionAdapter(self.latent_dim)

    def transition(
        self,
        latent: torch.Tensor,
        actions_raw: torch.Tensor,
        actions_norm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        block_token = self.action_block_encoder(actions_norm, lengths)
        if self.use_official_action_residual:
            net_action = compose_action_block(actions_raw, lengths)
            official_token = self.predictor.action_encoder(net_action)
            action_token = block_token + self.action_gate * official_token
        else:
            action_token = block_token
        z_summary = latent.mean(1, keepdim=True)
        x = torch.cat([action_token.unsqueeze(1), z_summary, latent], dim=1)
        attn_mask = self.predictor.attn_mask[: x.size(1), : x.size(1)].to(x.device, non_blocking=True)
        T = 1
        H = self.predictor.grid_height
        W = self.predictor.grid_width
        for blk in self.predictor.predictor_blocks:
            x = blk(
                x, mask=None, attn_mask=attn_mask, T=T, H=H, W=W,
                action_tokens=2,
            )
        x = x[:, 2:, :]
        x = self.predictor.predictor_norm(x)
        if self.use_centered_adapter:
            x = self.centered_adapter(x, action_token)
        if self.use_channel_adapter:
            x = self.channel_adapter(x, action_token)
        if self.use_token_adapter:
            x = self.token_adapter(x, action_token)
        if self.use_token_film:
            gamma, beta = self.action_film(action_token)
            x = x * (1.0 + gamma[:, None, :]) + beta[:, None, :]
        return latent + self.latent_head(x)

    def read_state(self, latent: torch.Tensor) -> torch.Tensor:
        return self.state_readout(self.pool_latent(latent))

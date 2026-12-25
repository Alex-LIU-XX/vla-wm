# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Deterministic-state V-JEPA 2-AC value model.

Changes from the first version:
- next state is not predicted by a learned head.  The action is a 7D
  DROID state-delta; applying the action block to the current state gives the
  next state exactly.
- the action block token is augmented with the official VJEPA action encoder
  applied to the net block delta (a residual).  This reuses the pretrained
  DROID action representation and gives the visual predictor an explicit
  net-action token.
- K=0 is a valid rollout (direct score of the current latent); K>1 chains the
  visual predictor and uses the deterministic state update.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ac_value_predictor import (
    ActionBlockEncoder,
    ValueHead,
    apply_state_delta,
    euler_to_matrix,
    matrix_to_euler,
    pool_visual_tokens,
)


class ACValuePredictorV2(nn.Module):
    """Structured-latent VJEPA-AR with deterministic state transition.

    The transition input is (v_t, s_t, action_block_raw, action_block_norm, L):
    - v_t is the current visual latent;
    - s_t is the current raw 7D state, encoded to u_t by the official
      state_encoder and passed to the predictor;
    - action_block_raw is the DROID state-delta sequence, used for exact state
      integration and the official action-encoder residual;
    - action_block_norm is the same sequence z-scored for the new action-block
      encoder; the two tokens are added before the predictor.
    """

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
        self.visual_dim = predictor.predictor_embed.in_features
        self.state_dim = predictor.predictor_embed.out_features
        self.max_len = max_len
        self.use_official_action_residual = use_official_action_residual
        self.action_block_encoder = ActionBlockEncoder(
            action_dim=7,
            hidden_dim=action_hidden_dim,
            out_dim=self.state_dim,
            depth=action_depth,
            num_heads=action_num_heads,
            max_len=max_len,
        )
        self.value_head = ValueHead(
            visual_dim=2 * self.visual_dim,
            state_dim=self.state_dim,
            hidden_dim=value_hidden_dim,
        )
        if use_official_action_residual:
            # Official action tokens have norm ~0.015; the new block token has
            # norm ~18.  Start with a small residual scale so the pretrained
            # action encoder is the main action representation, then let the
            # block token grow if sequence information is useful.
            self.action_gate = nn.Parameter(torch.tensor(1e-3))

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        return self.predictor.state_encoder(state)

    def normalize_visual(self, visual: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(visual.float(), (visual.size(-1),))

    def score(self, visual: torch.Tensor, state: torch.Tensor | None = None,
              state_token: torch.Tensor | None = None) -> torch.Tensor:
        if state_token is None:
            if state is None:
                raise ValueError("state or state_token required")
            state_token = self.encode_state(state)
        v = self.normalize_visual(visual)
        return self.value_head(pool_visual_tokens(v), state_token)

    # ------------------------------------------------------------------
    # deterministic state and net-action helpers
    # ------------------------------------------------------------------
    def compose_action_block(self, actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Compose a block of 7D DROID deltas into one net 7D delta.

        actions: [B, L, 7] raw state deltas; lengths: [B] long.
        Rotation convention matches `apply_state_delta`: R_next = R_delta @ R.
        """
        lengths = lengths.to(actions.device).long()
        B, L, _ = actions.shape
        # This is a deterministic integration, not a learned layer.  Keep it
        # in float32: under bf16 autocast a tiny rotation difference can flip
        # the Euler branch near +/-pi and create a large apparent state jump.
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

    def integrate_state_block(self, state: torch.Tensor, actions: torch.Tensor,
                              lengths: torch.Tensor) -> torch.Tensor:
        """Apply raw DROID actions sequentially; exact for valid deltas."""
        lengths = lengths.to(actions.device).long()
        L = actions.size(1)
        with torch.autocast(device_type=state.device.type, enabled=False):
            s = state.float()
            actions_f = actions.float()
            for i in range(L):
                valid = (lengths > i).to(actions.dtype)[:, None]
                a = actions_f[:, i] * valid
                s = apply_state_delta(s, a)
        return s

    def transition(
        self,
        visual: torch.Tensor,
        state: torch.Tensor,
        actions_raw: torch.Tensor,
        actions_norm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        v_t = self.normalize_visual(visual)
        s_t = state.float()
        state_token = self.encode_state(s_t)
        block_token = self.action_block_encoder(actions_norm, lengths)
        net_action = self.compose_action_block(actions_raw, lengths)
        if self.use_official_action_residual:
            official_token = self.predictor.action_encoder(net_action)
            action_token = block_token + self.action_gate * official_token
        else:
            official_token = None
            action_token = block_token

        v_next = self.predictor(
            v_t,
            action_tokens=action_token.unsqueeze(1),
            state_tokens=state_token.unsqueeze(1),
        )
        v_next = self.normalize_visual(v_next)
        s_next = self.integrate_state_block(s_t, actions_raw, lengths)
        state_next = self.encode_state(s_next)
        value_current = self.value_head(pool_visual_tokens(v_t), state_token)
        value_next = self.value_head(pool_visual_tokens(v_next), state_next)
        return {
            "visual": v_next,
            "state": s_next,
            "state_token": state_next,
            "action_token": action_token,
            "official_action_token": official_token,
            "net_action": net_action,
            "value_current": value_current,
            "value_next": value_next,
        }

    def rollout(
        self,
        visual: torch.Tensor,
        state: torch.Tensor,
        action_raw_blocks: list[torch.Tensor],
        action_norm_blocks: list[torch.Tensor],
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        v = self.normalize_visual(visual)
        s = state.float()
        value_current = self.score(v, state=s)
        outputs = []
        for raw, norm in zip(action_raw_blocks, action_norm_blocks):
            out = self.transition(v, s, raw, norm, lengths)
            outputs.append(out)
            v = out["visual"]
            s = out["state"]
        return value_current, outputs

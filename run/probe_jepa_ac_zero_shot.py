"""Zero-shot action-conditioned latent diagnostics for V-JEPA 2-AC.

Protocol: 4 fps clips, pure autoregressive latent rollout from one frame.
State is rolled with the candidate action (DROID convention); no future state
or frame is leaked. Reports h=1/2 latent errors, persistence / zero-action
baselines, and an 8-way action-chunk ranking test.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

# The pretrained 2-AC predictor uses float32 RoPE position grids; cast them to
# the activation dtype to allow bf16 inference without a q/k-v dtype mismatch.
_orig_rope = _vj_mod.rotate_queries_or_keys
def _rope_dtype_fix(x, pos):
    return _orig_rope(x, pos.to(x.dtype))
_vj_mod.rotate_queries_or_keys = _rope_dtype_fix

CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
DEV = "cuda"


def euler_to_matrix(angles):
    """angles [...,3] xyz Euler -> [...,3,3]."""
    cx, cy, cz = np.cos(angles[..., 0]), np.cos(angles[..., 1]), np.cos(angles[..., 2])
    sx, sy, sz = np.sin(angles[..., 0]), np.sin(angles[..., 1]), np.sin(angles[..., 2])
    # R = Rz @ Ry @ Rx, matching scipy Rotation "xyz" intrinsic? SciPy uses
    # extrinsic xyz = Rz @ Ry @ Rx; this is what poses_to_diff uses.
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx
    return np.stack([
        np.stack([r00, r01, r02], -1),
        np.stack([r10, r11, r12], -1),
        np.stack([r20, r21, r22], -1),
    ], -2)


def matrix_to_euler(R):
    """[...,3,3] -> [...,3] xyz Euler (extrinsic xyz: Rz Ry Rx)."""
    # R = Rz Ry Rx -> pitch from -r20
    sy = -R[..., 2, 0]
    cy = np.sqrt(R[..., 2, 1] ** 2 + R[..., 2, 2] ** 2)
    pitch = np.arctan2(sy, cy)
    # avoid gimbal branch (very rare here)
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([roll, pitch, yaw], -1)


def compute_new_pose_np(pose, action):
    """pose, action [B,7] -> next pose [B,7] (DROID convention)."""
    xyz = pose[:, :3] + action[:, :3]
    R0 = euler_to_matrix(pose[:, 3:6])
    dR = euler_to_matrix(action[:, 3:6])
    ang = matrix_to_euler(dR @ R0)
    grip = np.clip(pose[:, 6:7] + action[:, 6:7], 0.0, 1.0)
    return np.concatenate([xyz, ang, grip], 1).astype(np.float32)


def load_encoder_predictor():
    encoder, predictor = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    encoder.load_state_dict(_clean_backbone_key(state["encoder"]), strict=True)
    predictor.load_state_dict(_clean_backbone_key(state["predictor"]), strict=True)
    return encoder.cuda().eval().to(torch.bfloat16), predictor.cuda().eval().to(torch.bfloat16)


@torch.no_grad()
def rollout(predictor, z0, s0, actions, state_mode="raw", action_scale=1.0,
            state_true=None, z_dim=1408, chunk=256):
    """AR rollout H steps.

    z0 [B,N,D] normalized features; s0 [B,7] raw; actions [B,H,7] raw.
    state_mode: raw | norm | zero | canon | canon_norm.
    If state_true is given ([B,H,7]), states are teacher-forced to those values.
    For fair online evaluation, omit state_true and states are rolled from s0.
    """
    B, H, _ = actions.shape
    z0 = F.layer_norm(z0.float(), (z_dim,))
    canon = torch.tensor([0.58043909, -0.00202123, 0.24755727, -3.0666156,
                          0.0305298, -1.9127512, 0.99697137], device=DEV, dtype=torch.float32)
    if state_true is not None:
        raw_state = None
    else:
        raw_state = s0.clone().float()
        if state_mode in ("zero",):
            raw_state = torch.zeros_like(raw_state)
        elif state_mode in ("canon", "canon_norm"):
            raw_state = canon[None].repeat(B, 1)

    def transform(s):
        if state_mode in ("zero",):
            return torch.zeros_like(s)
        if state_mode == "norm":
            return (s - STATE_MEAN) / STATE_STD
        if state_mode == "canon":
            return canon[None].repeat(len(s), 1).to(s.device)
        if state_mode == "canon_norm":
            return (canon[None].repeat(len(s), 1).to(s.device) - STATE_MEAN) / STATE_STD
        return s

    z_hist, a_hist, s_hist = z0.reshape(B, 256, z_dim), [], []
    for h in range(H):
        if state_true is not None:
            s_cur = state_true[:, h].float()
        else:
            s_cur = raw_state.float()
        s_hist.append(transform(s_cur).unsqueeze(1))
        a_hist.append((actions[:, h].float() * action_scale).unsqueeze(1))
        z_chunks = []
        for j in range(0, B, chunk):
            sl = slice(j, min(j + chunk, B))
            pred = predictor(z_hist[sl].to(torch.bfloat16), torch.cat(a_hist, 1)[sl].to(torch.bfloat16), torch.cat(s_hist, 1)[sl].to(torch.bfloat16))[:, -256:]
            z_chunks.append(pred)
        pred = torch.cat(z_chunks, 0).float()
        pred = F.layer_norm(pred, (z_dim,))
        z_hist = torch.cat([z_hist, pred.reshape(B, 256, z_dim)], 1)
        if state_true is None:
            raw_state = torch.from_numpy(
                compute_new_pose_np(raw_state.cpu().numpy(), actions[:, h].cpu().numpy())
            ).to(raw_state.device)
        outs = pred
    return outs


def encode_state_variant(S, mode):
    if mode == "norm":
        return (S - STATE_MEAN) / STATE_STD
    return S


def make_candidates(actions, rng, k=8):
    """actions [B,H,7] -> candidates [B,k,H,7], candidate 0 is true."""
    B, H, D = actions.shape
    cand = np.zeros((B, k, H, D), np.float32)
    for b in range(B):
        cand[b, 0] = actions[b]
        cand[b, 1] = 0.0
        cand[b, 2] = -actions[b]
        # single-step reversal / temporal swap
        cand[b, 3] = actions[b][::-1].copy()
        for j in range(4, k):
            other = rng.integers(0, B)
            cand[b, j] = actions[other]
    return torch.from_numpy(cand)


def main():
    global STATE_MEAN, STATE_STD
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=300)
    ap.add_argument("--horizon", type=int, default=2)
    ap.add_argument("--state_mode", default="raw")
    ap.add_argument("--action_scale", type=float, default=1.0)
    ap.add_argument("--teacher_states", action="store_true")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    RNG = np.random.default_rng(0)
    meta = np.load(DATA / "meta_arrays.npz")
    S, AD, ep, task, clips = meta["state"], meta["action_droid"], meta["episode"], meta["task"], meta["clips8"]
    feats_path = DATA / "features_ext_2ac.npy"
    feats = np.load(feats_path, mmap_mode="r")
    # state normalization stats from non-target train episodes
    tr_eps = np.setdiff1d(np.unique(ep), np.unique(ep[task == 9])).tolist()
    tr_eps = [e for e in tr_eps if e <= 306]
    tr_mask = np.isin(ep, tr_eps)
    STATE_MEAN = torch.tensor(S[tr_mask].mean(0), device=DEV, dtype=torch.float32)
    STATE_STD = torch.tensor(S[tr_mask].std(0) + 1e-4, device=DEV, dtype=torch.float32)
    print("state mean", STATE_MEAN.tolist(), "std", STATE_STD.tolist(), flush=True)

    # target and in-domain validation clips
    target_eps = np.unique(ep[task == 9])
    val_eps = [e for e in np.unique(ep) if 307 <= e <= 382]
    for name, eps in [("target9", target_eps), ("val_in_domain", val_eps)]:
        cidx = np.where(np.isin(ep[clips[:, 0]], eps))[0]
        if args.clips and len(cidx) > args.clips:
            cidx = RNG.choice(cidx, args.clips, replace=False)
        cidx = np.sort(cidx)
        H = args.horizon
        starts = clips[cidx, 0]
        actions = np.stack([AD[clips[cidx, h]] for h in range(H)], 1)  # [B,H,7]
        true_states = np.stack([S[clips[cidx, h]] for h in range(H)], 1)
        z0 = torch.from_numpy(np.asarray(feats[starts])).to(DEV)
        s0 = torch.from_numpy(S[starts]).to(DEV)
        targets = torch.from_numpy(np.asarray(feats[clips[cidx, H]])).to(DEV).float()
        targets = F.layer_norm(targets, (targets.size(-1),))
        acts_t = torch.from_numpy(actions).to(DEV)
        true_st_t = torch.from_numpy(true_states).to(DEV)
        persist = ((F.layer_norm(z0.float(), (z0.size(-1),)) - targets) ** 2).mean().item()

        encoder, predictor = load_encoder_predictor()
        t0 = time.time()
        pred = rollout(predictor, z0, s0, acts_t, state_mode=args.state_mode,
                       action_scale=args.action_scale,
                       state_true=true_st_t if args.teacher_states else None)
        mse = ((pred - targets) ** 2).mean().item()
        l1 = (pred - targets).abs().mean().item()
        cos = F.cosine_similarity(pred.reshape(len(pred), -1), targets.reshape(len(targets), -1)).mean().item()
        # zero-action baseline: same model, zero action, rolled state
        pred0 = rollout(predictor, z0, s0, torch.zeros_like(acts_t), state_mode=args.state_mode,
                        action_scale=args.action_scale)
        mse0 = ((pred0 - targets) ** 2).mean().item()
        l10 = (pred0 - targets).abs().mean().item()

        res = dict(
            split=name, clips=int(len(cidx)), horizon=H, state_mode=args.state_mode,
            action_scale=args.action_scale, teacher_states=bool(args.teacher_states),
            mse=mse, l1=l1, cos=cos, persist_mse=persist,
            deltaR2=1 - mse / persist, zero_action_mse=mse0, zero_action_l1=l10,
            zero_action_deltaR2=1 - mse0 / persist,
            action_effect=mse0 - mse, action_effect_rel=(mse0 - mse) / max(mse0, 1e-9),
            sec=round(time.time() - t0, 1),
        )
        print(json.dumps(res, indent=2), flush=True)

        if args.rank:
            k = 8
            rng = np.random.default_rng(1)
            cand = make_candidates(actions, rng, k=k)  # [B,K,H,7]
            B = len(cidx)
            losses = torch.zeros(B, k)
            for j in range(k):
                # evaluate all clips for this candidate; actions [B,H,7]
                pj = rollout(predictor, z0, s0, cand[:, j].to(DEV), state_mode=args.state_mode,
                             action_scale=args.action_scale)
                losses[:, j] = ((pj - targets) ** 2).mean((1, 2))
            rank = (losses.argsort(1) == 0).nonzero()[:, 1].float() + 1
            res.update(dict(
                rank_top1=float((losses.argmin(1) == 0).float().mean()),
                rank_mean=float(rank.mean()),
                rank_zero_better=float((losses[:, 1] < losses[:, 0]).float().mean()),
                rank_random_better=float((losses[:, 4:].min(1).values < losses[:, 0]).float().mean()),
            ))
            print("ranking", {k: res[k] for k in ["rank_top1", "rank_mean", "rank_zero_better", "rank_random_better"]}, flush=True)
        print("---", flush=True)
        out = Path(args.out) if args.out else DATA / f"zero_shot_{name}_{args.state_mode}_s{args.action_scale}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
        del encoder, predictor
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

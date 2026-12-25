#!/usr/bin/env python3
"""Train task-9 v3.1: pure-latent model + action discrimination fixes.

Adds to the v3 recipe:
  * decomposed latent loss (token mean + token deviation);
  * action ranking loss (opposite + random negatives), including a
    token-deviation ranking term;
  * auxiliary 7D-state readout loss (continuous roll sin/cos representation);
  * per-token action FiLM in the transition;
  * optional random-arm trajectories and true counterfactual branch samples.

The inference interface is unchanged: latent -> progress, latent+action ->
next latent.  No state is passed to the process head or transition.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

# Repository root: works for a local checkout and for the CPFS code snapshot
# used by the DLC container.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

OFFICIAL_CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
INIT_V3 = "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
DATA31 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
OUT = Path("/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31")
DEV = "cuda"
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
MIN_L, MAX_L = 10, 32
K_MAX = 6
STATE_SCALE = None

# torchrun (or DLC NPROC_PER_NODE) sets these; a plain `python ...` run has
# WORLD_SIZE=1 and keeps the original single-GPU behavior.
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_DIST = WORLD_SIZE > 1


def windows_by_k_l(episodes, lengths, offsets, K):
    out = {}
    for L in range(MIN_L, MAX_L + 1):
        rows = []
        for e in episodes:
            n = lengths[e] - K * L
            if n > 0:
                o = offsets[e]
                rows.extend(range(o, o + n))
        out[L] = np.asarray(rows, dtype=np.int64)
    return out


def select_samples(rng, sets, batch):
    starts, Ls = [], []
    for _ in range(batch):
        while True:
            L = int(rng.integers(MIN_L, MAX_L + 1))
            arr = sets[L]
            if len(arr):
                break
        starts.append(int(arr[rng.integers(len(arr))]))
        Ls.append(L)
    return np.asarray(starts, np.int64), np.asarray(Ls, np.int64)


def make_val_set(sets, per_l, rng):
    starts, Ls = [], []
    for L in range(MIN_L, MAX_L + 1):
        arr = sets[L]
        if len(arr) == 0:
            continue
        n = min(per_l, len(arr))
        idx = rng.choice(len(arr), size=n, replace=False)
        starts.extend(arr[idx].tolist())
        Ls.extend([L] * n)
    return np.asarray(starts, np.int64), np.asarray(Ls, np.int64)


def state_repr(s):
    return torch.cat([s[..., :3], torch.sin(s[..., 3:4]), torch.cos(s[..., 3:4]), s[..., 4:7]], dim=-1)


def state_loss(pred, target):
    return F.smooth_l1_loss(pred / STATE_SCALE, target / STATE_SCALE, beta=0.1)


def state_raw_from_repr(r):
    roll = torch.atan2(r[..., 3], r[..., 4])
    return torch.cat([r[..., :3], roll[..., None], r[..., 5:]], dim=-1)


def reg_metrics(pred, true):
    pred = np.asarray(pred, float); true = np.asarray(true, float)
    if pred.ndim > 1:
        pred = pred.reshape(len(pred), -1).mean(1); true = true.reshape(len(true), -1).mean(1)
    return {"mae": float(np.abs(pred - true).mean())}


def sync_gradients(model):
    """Average parameter gradients across ranks.

    The model is called through custom methods (encode/transition/process), so
    we do the all-reduce explicitly instead of wrapping it in DDP.  Source type
    and rollout length are broadcast each step, therefore every rank has the
    same set of used parameters and the same flattened gradient layout.
    """
    if not IS_DIST:
        return
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return
    grads = [p.grad for p in params]
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(WORLD_SIZE)
    synced = torch._utils._unflatten_dense_tensors(flat, grads)
    for p, g in zip(params, synced):
        p.grad = g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--val-per-l", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr-base", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="task9_vjepa_value_v31_seed0")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--init-v3", default=INIT_V3)
    ap.add_argument("--official-ckpt", default=OFFICIAL_CKPT)
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--data31-dir", default=str(DATA31))
    ap.add_argument("--resume", default="")
    ap.add_argument("--raw-action", action="store_true",
                    help="train with raw OSC action chunks instead of state-delta")
    ap.add_argument("--use-random", action="store_true")
    ap.add_argument("--use-branch", action="store_true")
    ap.add_argument("--random-prob", type=float, default=0.25)
    ap.add_argument("--branch-prob", type=float, default=0.0)
    ap.add_argument("--weights", type=float, nargs=3, default=[5.0, 5.0, 5.0],
                    help="weights for value, reward, cum")
    ap.add_argument("--latent-weight", type=float, default=1.0)
    ap.add_argument("--latent-mean-weight", type=float, default=1.0)
    ap.add_argument("--latent-dev-weight", type=float, default=1.0)
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--rank-dev-weight", type=float, default=1.0)
    ap.add_argument("--state-weight", type=float, default=0.5)
    ap.add_argument("--rank-margin", type=float, default=0.02)
    ap.add_argument("--rank-dev-margin", type=float, default=0.01)
    ap.add_argument("--no-token-film", action="store_true")
    ap.add_argument("--token-adapter", action="store_true",
                    help="enable the scalar-gate per-token action adapter (C3)")
    ap.add_argument("--channel-adapter", action="store_true",
                    help="enable the channel-wise per-token action adapter (C4)")
    ap.add_argument("--centered-adapter", action="store_true",
                    help="enable the zero-mean-gate channel adapter (C5)")
    ap.add_argument("--freeze-except-channel-adapter", action="store_true",
                    help="train only the channel adapter (C4b)")
    ap.add_argument("--freeze-except-centered-adapter", action="store_true",
                    help="train only the centered adapter (C5)")
    ap.add_argument("--no-official-action", action="store_true")
    ap.add_argument("--branch-batch", type=int, default=2)
    ap.add_argument("--skip-init-eval", action="store_true")
    ap.add_argument("--perf-source", choices=("demo", "branch", "random"), default="",
                    help="fixed source for throughput probes; empty keeps the training mixture")
    ap.add_argument("--perf-k", type=int, default=-1,
                    help="fixed rollout length K for throughput probes")
    ap.add_argument("--perf-stages", action="store_true",
                    help="record synchronized forward/backward/sync/optimizer times (probe only)")
    ap.add_argument("--gc-freeze", action="store_true",
                    help="gc.collect()+gc.freeze() before the training loop")
    args = ap.parse_args()

    global DEV, STATE_SCALE
    if IS_DIST:
        torch.cuda.set_device(LOCAL_RANK)
        dist.init_process_group(backend="nccl")
        DEV = f"cuda:{LOCAL_RANK}"
        if RANK == 0:
            print(f"distributed: world_size={WORLD_SIZE} local_rank={LOCAL_RANK}", flush=True)
    else:
        DEV = "cuda"
    STATE_SCALE = torch.tensor([0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5, 0.5], device=DEV)

    # Different ranks must draw different samples; rank 0 keeps the original
    # seed so a WORLD_SIZE=1 run is unchanged.
    rank_seed = args.seed + 1000 * RANK
    torch.manual_seed(rank_seed); np.random.seed(rank_seed)
    rng = np.random.default_rng(rank_seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---------- demo data ----------
    data_dir = Path(args.data_dir); data31_dir = Path(args.data31_dir)
    ep = np.load(data_dir / "episode.npy").astype(np.int64)
    state = np.load(data_dir / "state7.npy").astype(np.float32)
    action = np.load(
        data31_dir / "demo_raw_action_sim.npy" if args.raw_action else data_dir / "action_delta.npy"
    ).astype(np.float32)
    progress = np.load(data_dir / "progress.npy").astype(np.float32)
    feats = np.load(data_dir / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in np.unique(ep):
        ids = np.where(ep == e)[0]
        lengths[int(e)] = int(len(ids)); offsets[int(e)] = int(ids[0])
    # A few-shot task may use only a subset of the 383..432 slots.
    train_eps = [int(e) for e in np.unique(ep) if int(e) in TRAIN_EPS]
    val_eps = [int(e) for e in np.unique(ep) if int(e) in VAL_EPS]
    valid_next = np.zeros(len(ep), bool); valid_next[:-1] = ep[1:] == ep[:-1]
    tr_mask = np.isin(ep, train_eps)
    action_mean = action[tr_mask & valid_next].mean(0).astype(np.float32)
    action_std = np.maximum(action[tr_mask & valid_next].std(0).astype(np.float32), 1e-6)
    action_norm = (action - action_mean) / action_std
    train_sets = {K: windows_by_k_l(train_eps, lengths, offsets, K) for K in range(1, K_MAX + 1)}
    val_sets, val_rng = {}, np.random.default_rng(1234)
    for K in range(1, K_MAX + 1):
        v = windows_by_k_l(val_eps, lengths, offsets, K)
        val_sets[K] = make_val_set(v, args.val_per_l, val_rng)
    train_all_idx = np.where(tr_mask)[0]
    val_all_idx = np.where(np.isin(ep, val_eps))[0]

    # ---------- optional random-arm data ----------
    R = None
    if args.use_random:
        r_ep = np.load(data31_dir / "random_episode.npy").astype(np.int64)
        r_state = np.load(data31_dir / "random_state7.npy").astype(np.float32)
        r_action = np.load(
            data31_dir / "raw/random_actions_sim.npy" if args.raw_action else data31_dir / "random_action_delta.npy"
        ).astype(np.float32)
        r_feats = np.load(data31_dir / "random_features_ext_2ac.npy", mmap_mode="r")
        r_lengths, r_offsets, r_valid = {}, {}, {}
        for e in np.unique(r_ep):
            ids = np.where(r_ep == e)[0]
            r_lengths[int(e)] = int(len(ids)); r_offsets[int(e)] = int(ids[0])
        for e in np.unique(r_ep):
            ids = np.where(r_ep == e)[0]
            # the last step has no next state
            r_valid[int(e)] = ids[:-1]
        # 100-episode scale-up: 1000..1079 train / 1080..1099 val.
        # Old 50-episode data keeps 1000..1039 train / 1040..1049 val.
        r_eps = sorted(int(e) for e in np.unique(r_ep))
        if 1080 in set(r_eps):
            r_train_eps = [e for e in r_eps if e < 1080]
            r_val_eps = [e for e in r_eps if e >= 1080]
        else:
            r_train_eps = [e for e in r_eps if e < 1040]
            r_val_eps = [e for e in r_eps if e >= 1040]
        r_train = {K: windows_by_k_l(r_train_eps, r_lengths, r_offsets, K) for K in range(1, 4)}
        r_val = {K: windows_by_k_l(r_val_eps, r_lengths, r_offsets, K) for K in range(1, 3)}
        r_prog = None
        if (data31_dir / "random_progress.npy").exists():
            r_prog = np.load(data31_dir / "random_progress.npy").astype(np.float32)
        print("random train/val eps", len(r_train_eps), len(r_val_eps),
              "progress", bool(r_prog is not None), flush=True)
        R = {
            "ep": r_ep, "state": r_state, "action": r_action, "feats": r_feats,
            "action_norm": (r_action - action_mean) / action_std,
            "train": r_train, "val": r_val, "progress": r_prog,
        }

    # ---------- optional counterfactual branch data ----------
    Bdata = None
    if args.use_branch:
        b_ep = np.load(data31_dir / "branch_episode.npy").astype(np.int64)
        b_pt = np.load(data31_dir / "branch_point.npy").astype(np.int64)
        b_valid = np.load(data31_dir / "branch_valid.npy")
        b_L = np.load(data31_dir / "branch_L.npy").astype(np.int64)
        b_start_idx = np.load(data31_dir / "branch_start_feat_idx.npy").astype(np.int64)
        b_target_idx = np.load(data31_dir / "branch_target_feat_idx.npy").astype(np.int64)
        b_start_state = np.load(data31_dir / "branch_start_state7.npy").astype(np.float32)
        b_target_state = np.load(data31_dir / "branch_target_state7.npy").astype(np.float32)
        b_action = np.load(
            data31_dir / "raw/branch_actions_sim.npy" if args.raw_action else data31_dir / "branch_action_delta.npy"
        ).astype(np.float32)
        b_feats = np.load(data31_dir / "branch_features_ext_2ac.npy", mmap_mode="r")
        b_prog = None
        b_start_prog = None
        if (data31_dir / "branch_progress.npy").exists() and (data31_dir / "branch_start_progress.npy").exists():
            b_prog = np.load(data31_dir / "branch_progress.npy").astype(np.float32)
            b_start_prog = np.load(data31_dir / "branch_start_progress.npy").astype(np.float32)
        nb = len(b_ep)
        rows = []
        for bi in range(nb):
            for li, L in enumerate(b_L):
                if b_valid[bi, 0, li] and (b_valid[bi, 1, li] or b_valid[bi, 2, li]):
                    rows.append((bi, li))
        rows = np.asarray(rows, np.int64)
        split = {}
        for tag, eps_set in (("train", set(train_eps)), ("val", set(val_eps))):
            sel = np.asarray([r for r in rows if int(b_ep[r[0]]) in eps_set], np.int64)
            if len(sel) == 0:
                continue
            bi, li = sel[:, 0], sel[:, 1]
            split[tag] = {
                "start_idx": b_start_idx[bi],
                "target_idx": b_target_idx[bi, :, li],            # [N,3]
                "start_state": b_start_state[bi],                 # [N,7]
                "target_state": b_target_state[bi, :, li],        # [N,3,7]
                "valid": b_valid[bi, :, li],                      # [N,3]
                "L": b_L[li],
                "L_index": li,
                "branch_index": bi,
                "ep": b_ep[bi],
                "point": b_pt[bi],
            }
            # build action blocks correctly (previous fancy indexing is unreadable)
            acts = np.zeros((len(bi), 3, 32, 7), np.float32)
            for n_, (bp, lj) in enumerate(zip(bi, li)):
                L = int(b_L[lj])
                acts[n_, :, :L] = b_action[bp, :, :L]
            split[tag]["actions"] = acts
        Bdata = {"feats": b_feats, "split": split, "n": len(rows),
                 "progress": b_prog, "start_progress": b_start_prog}
        print("branch train/val triplets", {k: len(v["ep"]) for k, v in split.items()},
              "progress", bool(b_prog is not None), flush=True)

    # ---------- model ----------
    encoder, base = vjepa2_ac_vit_giant(pretrained=False)
    del encoder
    ck = torch.load(args.official_ckpt, map_location="cpu", weights_only=False)
    base.load_state_dict(_clean_backbone_key(ck["predictor"]), strict=True)
    del ck
    model = ACValuePredictorV31(
        base,
        use_official_action_residual=not args.no_official_action,
        use_token_film=not args.no_token_film,
        use_state_readout=True,
        use_token_adapter=args.token_adapter,
        use_channel_adapter=args.channel_adapter,
        use_centered_adapter=args.centered_adapter,
    ).to(DEV).train()
    if args.init_v3:
        init = torch.load(args.init_v3, map_location="cpu", weights_only=False)
        if isinstance(init, dict) and "state_dict" in init:
            init = init["state_dict"]
        missing, unexpected = model.load_state_dict(init, strict=False)
        print("init_v3", args.init_v3, "missing", len(missing), "unexpected", len(unexpected),
              "missing keys", missing[:8], flush=True)
    if args.resume:
        missing_r, unexpected_r = model.load_state_dict(
            torch.load(args.resume, map_location="cpu", weights_only=False), strict=False)
        print("resumed", args.resume, "missing", len(missing_r), "unexpected", len(unexpected_r), flush=True)
    if args.freeze_except_channel_adapter:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("channel_adapter.")
        print("trainable", sum(1 for p in model.parameters() if p.requires_grad), flush=True)
    if args.freeze_except_centered_adapter:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("centered_adapter.")
        print("trainable", sum(1 for p in model.parameters() if p.requires_grad), flush=True)

    base_params = [p for n, p in model.named_parameters() if n.startswith("predictor.") and p.requires_grad]
    new_params = [p for n, p in model.named_parameters() if not n.startswith("predictor.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr_base}, {"params": new_params, "lr": args.lr_new}],
        weight_decay=0.01, betas=(0.9, 0.95),
    )
    total = args.steps
    warm = min(args.warmup, max(1, total))

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / f"{args.name}_train.jsonl"
    val_log = out_dir / f"{args.name}_val.jsonl"
    if RANK == 0:
        train_log.write_text(""); val_log.write_text("")
        (out_dir / f"{args.name}_config.json").write_text(json.dumps({
            "args": vars(args), "world_size": WORLD_SIZE, "local_rank": LOCAL_RANK,
            "train_eps": train_eps, "val_eps": val_eps,
            "k_max": K_MAX, "k_values": list(range(K_MAX + 1)),
            "action_mean": action_mean.tolist(), "action_std": action_std.tolist(),
            "windows_train": {str(K): int(sum(len(train_sets[K][L]) for L in range(MIN_L, MAX_L + 1))) for K in range(1, K_MAX + 1)},
            "windows_val_fixed": {str(K): int(len(val_sets[K][0])) for K in range(1, K_MAX + 1)},
            "random_train_windows": {str(K): int(sum(len(R["train"][K][L]) for L in range(MIN_L, MAX_L + 1))) for K in range(1, 4)} if R else None,
            "branch_triplets": {k: int(len(v["ep"])) for k, v in Bdata["split"].items()} if Bdata else None,
            "official_init": args.official_ckpt, "init_v3": args.init_v3,
            "loss": "decomposed latent + 5*(value+reward+cum) + rank + rank_dev + state_readout",
            "action": ("20Hz raw OSC action; deployable interface" if args.raw_action
                       else "20Hz state delta; oracle-style interface"),
            "action_source": ("demo_raw_action_sim.npy / raw/*_actions_sim.npy" if args.raw_action
                              else "action_delta.npy / *_action_delta.npy"),
        }, indent=2))
    print("model params", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    if hasattr(model, "action_gate"):
        print("action gate init", float(model.action_gate.detach()), flush=True)
    with torch.no_grad():
        print("state gate init", float(model.state_gate), flush=True)

    def demo_loss(starts, Ls, K, train=True):
        B = len(starts)
        s0 = torch.from_numpy(state[starts]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats[starts])).to(DEV).float()
        p0_t = torch.from_numpy(progress[starts]).to(DEV).float()
        z0 = model.encode(v0, s0)
        p0_pred = model.process(z0).view(-1)
        p0_loss = F.smooth_l1_loss(p0_pred, p0_t, beta=0.1)
        l_state_cur = state_loss(model.read_state(z0), state_repr(s0))
        if K == 0:
            total_loss = args.weights[0] * p0_loss + args.state_weight * l_state_cur
            comp = {"latent": 0.0, "latent_full": 0.0, "latent_mean": 0.0, "latent_dev": 0.0,
                    "latent_rel": 0.0, "value": float(p0_loss.detach()), "reward": 0.0, "cum": 0.0,
                    "rank": 0.0, "rank_dev": 0.0, "state": float(l_state_cur.detach()),
                    "total": float(total_loss.detach()), "core_total": float((args.weights[0] * p0_loss).detach())}
            return comp, total_loss

        raw_blocks, norm_blocks = [], []
        for k in range(1, K + 1):
            raw = torch.zeros(B, 32, 7, dtype=torch.float32)
            nm = torch.zeros(B, 32, 7, dtype=torch.float32)
            for i, (st, L) in enumerate(zip(starts, Ls)):
                raw[i, :L] = torch.from_numpy(np.asarray(action[st + (k - 1) * L: st + k * L])).float()
                nm[i, :L] = torch.from_numpy(np.asarray(action_norm[st + (k - 1) * L: st + k * L])).float()
            raw_blocks.append(raw.to(DEV)); norm_blocks.append(nm.to(DEV))
        lengths = torch.from_numpy(Ls).to(DEV).long()

        z = z0; p_prev = p0_pred
        sums = {k: torch.zeros((), device=DEV) for k in
                ["lat", "full", "mean", "dev", "rel", "value", "reward", "cum", "state"]}
        z1 = None; zt1 = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(1, K + 1):
                z = model.transition(z, raw_blocks[k - 1], norm_blocks[k - 1], lengths)
                p_next = model.process(z).view(-1)
                target_idx = starts + k * Ls
                prev_idx = starts + (k - 1) * Ls
                v_target = F.layer_norm(torch.from_numpy(np.asarray(feats[target_idx])).to(DEV).float(), (1408,))
                s_target = torch.from_numpy(state[target_idx]).to(DEV).float()
                with torch.no_grad():
                    zt = model.encode(v_target, s_target).detach()
                p_target = torch.from_numpy(progress[target_idx]).to(DEV).float()
                diff = z.float() - zt.float()
                l_full = F.l1_loss(z.float(), zt.float())
                zm = z.float().mean(1); ztm = zt.float().mean(1)
                zd = z.float() - z.float().mean(1, keepdim=True)
                ztd = zt.float() - zt.float().mean(1, keepdim=True)
                l_mean = F.l1_loss(zm, ztm)
                l_dev = F.l1_loss(zd, ztd)
                sums["lat"] = sums["lat"] + (args.latent_mean_weight * l_mean + args.latent_dev_weight * l_dev)
                sums["full"] = sums["full"] + l_full
                sums["mean"] = sums["mean"] + l_mean
                sums["dev"] = sums["dev"] + l_dev
                sums["rel"] = sums["rel"] + l_full / (zt.float().abs().mean().detach() + 1e-6)
                sums["value"] = sums["value"] + F.smooth_l1_loss(p_next, p_target, beta=0.1)
                sums["reward"] = sums["reward"] + F.smooth_l1_loss(
                    p_next - p_prev, p_target - torch.from_numpy(progress[prev_idx]).to(DEV).float(), beta=0.1)
                sums["cum"] = sums["cum"] + F.smooth_l1_loss(
                    p_next - p0_pred, p_target - p0_t, beta=0.1)
                sums["state"] = sums["state"] + state_loss(model.read_state(z.float()), state_repr(s_target))
                p_prev = p_next
                if k == 1:
                    z1 = z; zt1 = zt
            # ranking at k=1; deterministic opposite, random only during training
            l_rank = torch.zeros((), device=DEV); l_rank_dev = torch.zeros((), device=DEV)
            if z1 is not None:
                raw1, norm1 = raw_blocks[0], norm_blocks[0]
                z0_neg = z0.detach()
                z_opp = model.transition(z0_neg, -raw1, -norm1, lengths)
                negs = [("opposite", z_opp, zt1)]
                if train:
                    raw_rand = torch.zeros_like(raw1); nm_rand = torch.zeros_like(norm1)
                    for i, (st, L) in enumerate(zip(starts, Ls)):
                        arr = train_sets[K][int(L)]
                        rr = int(arr[rng.integers(len(arr))])
                        if len(arr) > 1:
                            while rr == int(st):
                                rr = int(arr[rng.integers(len(arr))])
                        raw_rand[i, :L] = torch.from_numpy(np.asarray(action[rr:rr + L])).float()
                        nm_rand[i, :L] = torch.from_numpy(np.asarray(action_norm[rr:rr + L])).float()
                    z_rand = model.transition(z0_neg, raw_rand.to(DEV), nm_rand.to(DEV), lengths)
                    negs.append(("random", z_rand, zt1))
                d_corr = (z1.float() - zt1.float()).abs().mean(dim=(1, 2))
                dc_corr = (z1.float() - z1.float().mean(1, keepdim=True) -
                           (zt1.float() - zt1.float().mean(1, keepdim=True))).abs().mean(dim=(1, 2))
                for name, zneg, zt in negs:
                    d_neg = (zneg.float() - zt.float()).abs().mean(dim=(1, 2))
                    l_rank = l_rank + F.relu(args.rank_margin + d_corr - d_neg).mean()
                    dn = (zneg.float() - zneg.float().mean(1, keepdim=True) -
                          (zt.float() - zt.float().mean(1, keepdim=True))).abs().mean(dim=(1, 2))
                    l_rank_dev = l_rank_dev + F.relu(args.rank_dev_margin + dc_corr - dn).mean()
                l_rank = l_rank / len(negs); l_rank_dev = l_rank_dev / len(negs)

        l_latent = sums["lat"] / K; l_full = sums["full"] / K
        l_mean = sums["mean"] / K; l_dev = sums["dev"] / K
        l_latent_rel = sums["rel"] / K
        l_value = p0_loss + sums["value"] / K
        l_reward = sums["reward"] / K; l_cum = sums["cum"] / K
        l_state = l_state_cur + sums["state"] / K
        w = args.weights
        total_core = args.latent_weight * l_latent + w[0] * l_value + w[1] * l_reward + w[2] * l_cum
        total_loss = (total_core + args.rank_weight * l_rank + args.rank_dev_weight * l_rank_dev
                      + args.state_weight * l_state)
        comp = {
            "latent": float(l_latent.detach()), "latent_full": float(l_full.detach()),
            "latent_mean": float(l_mean.detach()), "latent_dev": float(l_dev.detach()),
            "latent_rel": float(l_latent_rel.detach()),
            "value": float(l_value.detach()), "reward": float(l_reward.detach()), "cum": float(l_cum.detach()),
            "rank": float(l_rank.detach()), "rank_dev": float(l_rank_dev.detach()),
            "state": float(l_state.detach()), "total": float(total_loss.detach()),
            "core_total": float(total_core.detach()),
        }
        return comp, total_loss

    def random_loss(starts, Ls, K, train=True):
        B = len(starts)
        s0 = torch.from_numpy(R["state"][starts]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(R["feats"][starts])).to(DEV).float()
        with torch.no_grad():
            z0 = model.encode(v0, s0)
        z = z0.detach()
        l_state_cur = state_loss(model.read_state(z).float(), state_repr(s0))
        r_prog = R.get("progress")
        p0_t = p0_pred = p_prev = p_prev_t = None
        if r_prog is not None:
            p0_t = torch.from_numpy(r_prog[starts]).to(DEV).float()
            p0_pred = model.process(z0).view(-1)
            p_prev = p0_pred
            p_prev_t = p0_t
        raw_blocks, norm_blocks = [], []
        for k in range(1, K + 1):
            raw = torch.zeros(B, 32, 7, dtype=torch.float32); nm = torch.zeros(B, 32, 7, dtype=torch.float32)
            for i, (st, L) in enumerate(zip(starts, Ls)):
                raw[i, :L] = torch.from_numpy(np.asarray(R["action"][st + (k - 1) * L: st + k * L])).float()
                nm[i, :L] = torch.from_numpy(np.asarray(R["action_norm"][st + (k - 1) * L: st + k * L])).float()
            raw_blocks.append(raw.to(DEV)); norm_blocks.append(nm.to(DEV))
        lengths = torch.from_numpy(Ls).to(DEV).long()
        sums = {k: torch.zeros((), device=DEV) for k in
                ["lat", "full", "mean", "dev", "state", "value", "reward", "cum"]}
        z1 = None; zt1 = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(1, K + 1):
                z = model.transition(z, raw_blocks[k - 1], norm_blocks[k - 1], lengths)
                target_idx = starts + k * Ls
                v_target = F.layer_norm(torch.from_numpy(np.asarray(R["feats"][target_idx])).to(DEV).float(), (1408,))
                s_target = torch.from_numpy(R["state"][target_idx]).to(DEV).float()
                with torch.no_grad():
                    zt = model.encode(v_target, s_target).detach()
                l_full = F.l1_loss(z.float(), zt.float())
                zm = z.float().mean(1); ztm = zt.float().mean(1)
                zd = z.float() - z.float().mean(1, keepdim=True); ztd = zt.float() - zt.float().mean(1, keepdim=True)
                sums["lat"] = sums["lat"] + args.latent_mean_weight * F.l1_loss(zm, ztm) + args.latent_dev_weight * F.l1_loss(zd, ztd)
                sums["full"] = sums["full"] + l_full
                sums["mean"] = sums["mean"] + F.l1_loss(zm, ztm)
                sums["dev"] = sums["dev"] + F.l1_loss(zd, ztd)
                sums["state"] = sums["state"] + state_loss(model.read_state(z.float()), state_repr(s_target))
                if r_prog is not None:
                    p_next = model.process(z.float()).view(-1)
                    p_t = torch.from_numpy(r_prog[target_idx]).to(DEV).float()
                    sums["value"] = sums["value"] + F.smooth_l1_loss(p_next, p_t, beta=0.1)
                    sums["reward"] = sums["reward"] + F.smooth_l1_loss(p_next - p_prev, p_t - p_prev_t, beta=0.1)
                    sums["cum"] = sums["cum"] + F.smooth_l1_loss(p_next - p0_pred, p_t - p0_t, beta=0.1)
                    p_prev = p_next
                    p_prev_t = p_t
                if k == 1:
                    z1 = z; zt1 = zt
            l_rank = torch.zeros((), device=DEV); l_rank_dev = torch.zeros((), device=DEV)
            if z1 is not None and train:
                raw1, norm1 = raw_blocks[0], norm_blocks[0]
                z_opp = model.transition(z0.detach(), -raw1, -norm1, lengths)
                raw_rand = torch.zeros_like(raw1); nm_rand = torch.zeros_like(norm1)
                for i, (st, L) in enumerate(zip(starts, Ls)):
                    arr = R["train"][min(K, 3)][int(L)] if int(L) in R["train"][min(K, 3)] else R["train"][1][int(L)]
                    rr = int(arr[rng.integers(len(arr))])
                    if len(arr) > 1:
                        while rr == int(st):
                            rr = int(arr[rng.integers(len(arr))])
                    raw_rand[i, :L] = torch.from_numpy(np.asarray(R["action"][rr:rr + L])).float()
                    nm_rand[i, :L] = torch.from_numpy(np.asarray(R["action_norm"][rr:rr + L])).float()
                z_rand = model.transition(z0.detach(), raw_rand.to(DEV), nm_rand.to(DEV), lengths)
                d_corr = (z1.float() - zt1.float()).abs().mean(dim=(1, 2))
                dc_corr = (z1.float() - z1.float().mean(1, keepdim=True) -
                           (zt1.float() - zt1.float().mean(1, keepdim=True))).abs().mean(dim=(1, 2))
                for zneg, zt in ((z_opp, zt1), (z_rand, zt1)):
                    d_neg = (zneg.float() - zt.float()).abs().mean(dim=(1, 2))
                    l_rank = l_rank + F.relu(args.rank_margin + d_corr - d_neg).mean() / 2
                    dn = (zneg.float() - zneg.float().mean(1, keepdim=True) -
                          (zt.float() - zt.float().mean(1, keepdim=True))).abs().mean(dim=(1, 2))
                    l_rank_dev = l_rank_dev + F.relu(args.rank_dev_margin + dc_corr - dn).mean() / 2
        l_latent = sums["lat"] / K; l_state = l_state_cur + sums["state"] / K
        if r_prog is not None:
            l_value = sums["value"] / K
            l_reward = sums["reward"] / K
            l_cum = sums["cum"] / K
        else:
            l_value = torch.zeros((), device=DEV)
            l_reward = torch.zeros((), device=DEV)
            l_cum = torch.zeros((), device=DEV)
        w = args.weights
        total_core = (args.latent_weight * l_latent + w[0] * l_value + w[1] * l_reward + w[2] * l_cum)
        total_loss = (total_core + args.rank_weight * l_rank
                      + args.rank_dev_weight * l_rank_dev + args.state_weight * l_state)
        comp = {"latent": float(l_latent.detach()), "latent_full": float((sums["full"] / K).detach()),
                "latent_mean": float((sums["mean"] / K).detach()), "latent_dev": float((sums["dev"] / K).detach()),
                "latent_rel": 0.0,
                "value": float(l_value.detach()), "reward": float(l_reward.detach()), "cum": float(l_cum.detach()),
                "rank": float(l_rank.detach()), "rank_dev": float(l_rank_dev.detach()),
                "state": float(l_state.detach()), "total": float(total_loss.detach()),
                "core_total": float(total_core.detach())}
        return comp, total_loss

    def branch_loss(idx, train=True):
        B = len(idx)
        d = Bdata["split"]["train" if train else "val"]
        feats_all = Bdata["feats"]
        s0 = torch.from_numpy(d["start_state"][idx]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats_all[d["start_idx"][idx]])).to(DEV).float()
        with torch.no_grad():
            z0 = model.encode(v0, s0).detach()
        l_state_cur = state_loss(model.read_state(z0), state_repr(s0))
        b_prog = Bdata.get("progress")
        b_start_prog = Bdata.get("start_progress")
        b_idx_np = d["branch_index"][idx] if "branch_index" in d else None
        li_np = d["L_index"][idx] if "L_index" in d else None
        p0_t = p0_pred = None
        if b_prog is not None:
            p0_t = torch.from_numpy(b_start_prog[b_idx_np]).to(DEV).float()
            p0_pred = model.process(z0).view(-1)
        Bn = B
        lengths = torch.from_numpy(d["L"][idx]).to(DEV).long()
        # targets / actions for three branches
        preds, targets = [], []
        lt = torch.zeros((), device=DEV); lf = torch.zeros((), device=DEV)
        lm = torch.zeros((), device=DEV); ld = torch.zeros((), device=DEV)
        lstate = torch.zeros((), device=DEV)
        lvalue = torch.zeros((), device=DEV); lreward = torch.zeros((), device=DEV); lcum = torch.zeros((), device=DEV)
        valid_mask = torch.from_numpy(d["valid"][idx].astype(np.float32)).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for bt in range(3):
                raw = torch.from_numpy(d["actions"][idx, bt]).to(DEV)
                act = torch.from_numpy(d["actions"][idx, bt]).to(DEV)
                # rebuild normalized actions for this branch
                norm = (act - torch.from_numpy(action_mean).to(DEV)) / torch.from_numpy(action_std).to(DEV)
                z = model.transition(z0, raw, norm, lengths)
                ti = torch.from_numpy(d["target_idx"][idx, bt]).to(DEV).long()
                vt = F.layer_norm(torch.from_numpy(np.asarray(feats_all[ti.cpu().numpy()])).to(DEV).float(), (1408,))
                st = torch.from_numpy(d["target_state"][idx, bt]).to(DEV).float()
                with torch.no_grad():
                    zt = model.encode(vt, st).detach()
                preds.append(z.float()); targets.append(zt.float())
                valid = valid_mask[:, bt]
                nvalid = valid.sum().clamp_min(1)
                l_full = (z.float() - zt.float()).abs().mean(dim=(1, 2))
                l_mean = (z.float().mean(1) - zt.float().mean(1)).abs().mean(1)
                zd = z.float() - z.float().mean(1, keepdim=True); ztd = zt.float() - zt.float().mean(1, keepdim=True)
                l_dev = (zd - ztd).abs().mean(dim=(1, 2))
                lf = lf + (l_full * valid).sum() / nvalid
                lm = lm + (l_mean * valid).sum() / nvalid
                ld = ld + (l_dev * valid).sum() / nvalid
                lstate = lstate + (state_loss(model.read_state(z.float()), state_repr(st)) * valid).sum() / nvalid
                if b_prog is not None:
                    p_next = model.process(z.float()).view(-1)
                    p_t = torch.from_numpy(b_prog[b_idx_np, bt, li_np]).to(DEV).float()
                    p_rew = p_t - p0_t
                    p_cum = p_t - p0_t
                    lvalue = lvalue + (F.smooth_l1_loss(p_next, p_t, beta=0.1, reduction="none") * valid).sum() / nvalid
                    lreward = lreward + (F.smooth_l1_loss(p_next - p0_pred, p_rew, beta=0.1, reduction="none") * valid).sum() / nvalid
                    lcum = lcum + (F.smooth_l1_loss(p_next - p0_pred, p_cum, beta=0.1, reduction="none") * valid).sum() / nvalid
        l_latent = args.latent_mean_weight * lm + args.latent_dev_weight * ld
        # rank correct vs negatives against the correct target
        zc, zt_c = preds[0], targets[0]
        d_corr = (zc - zt_c).abs().mean(dim=(1, 2))
        dc_corr = (zc - zc.mean(1, keepdim=True) - (zt_c - zt_c.mean(1, keepdim=True))).abs().mean(dim=(1, 2))
        l_rank = torch.zeros((), device=DEV); l_rank_dev = torch.zeros((), device=DEV)
        nneg = 0
        for bi in (1, 2):
            valid = valid_mask[:, bi]
            zn = preds[bi]
            d_neg = (zn - zt_c).abs().mean(dim=(1, 2))
            l_rank = l_rank + (F.relu(args.rank_margin + d_corr - d_neg) * valid).sum() / valid.sum().clamp_min(1)
            dn = (zn - zn.mean(1, keepdim=True) - (zt_c - zt_c.mean(1, keepdim=True))).abs().mean(dim=(1, 2))
            l_rank_dev = l_rank_dev + (F.relu(args.rank_dev_margin + dc_corr - dn) * valid).sum() / valid.sum().clamp_min(1)
            nneg += 1
        l_rank = l_rank / max(1, nneg); l_rank_dev = l_rank_dev / max(1, nneg)
        l_state = l_state_cur + lstate / 3
        if b_prog is not None:
            l_value = lvalue / 3
            l_reward = lreward / 3
            l_cum = lcum / 3
        else:
            l_value = torch.zeros((), device=DEV)
            l_reward = torch.zeros((), device=DEV)
            l_cum = torch.zeros((), device=DEV)
        w = args.weights
        total_core = (args.latent_weight * l_latent + w[0] * l_value + w[1] * l_reward + w[2] * l_cum)
        total_loss = (total_core + args.rank_weight * l_rank
                      + args.rank_dev_weight * l_rank_dev + args.state_weight * l_state)
        comp = {"latent": float(l_latent.detach()), "latent_full": float((lf / 3).detach()),
                "latent_mean": float((lm / 3).detach()), "latent_dev": float((ld / 3).detach()),
                "latent_rel": 0.0,
                "value": float(l_value.detach()), "reward": float(l_reward.detach()), "cum": float(l_cum.detach()),
                "rank": float(l_rank.detach()), "rank_dev": float(l_rank_dev.detach()),
                "state": float(l_state.detach()), "total": float(total_loss.detach()),
                "core_total": float(total_core.detach())}
        return comp, total_loss

    @torch.no_grad()
    def evaluate_branch():
        if Bdata is None or len(Bdata["split"].get("val", {}).get("ep", [])) == 0:
            return None
        d = Bdata["split"]["val"]; N = len(d["ep"])
        rec = {k: [] for k in ["corr_l1", "opp_l1", "rand_l1", "corr_dev", "opp_dev", "rand_dev",
                                "corr_mean", "opp_mean", "rand_mean", "match_full", "match_dev",
                                "state_mae"]}
        # detailed branch metrics
        for i in range(0, N, 8):
            idx = np.arange(i, min(N, i + 8))
            feats_all = Bdata["feats"]
            s0 = torch.from_numpy(d["start_state"][idx]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(feats_all[d["start_idx"][idx]])).to(DEV).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode(v0, s0).detach()
                for bi in range(3):
                    act = torch.from_numpy(d["actions"][idx, bi]).to(DEV)
                    norm = (act - torch.from_numpy(action_mean).to(DEV)) / torch.from_numpy(action_std).to(DEV)
                    z = model.transition(z0, act, norm, torch.from_numpy(d["L"][idx]).to(DEV).long()).float()
                    ti = torch.from_numpy(d["target_idx"][idx, bi]).to(DEV).long()
                    vt = F.layer_norm(torch.from_numpy(np.asarray(feats_all[ti.cpu().numpy()])).to(DEV).float(), (1408,))
                    st = torch.from_numpy(d["target_state"][idx, bi]).to(DEV).float()
                    zt = model.encode(vt, st).detach().float()
                    # own-target errors
                    l1 = (z - zt).abs().mean(dim=(1, 2)).cpu().numpy()
                    dev = (z - z.mean(1, keepdim=True) - (zt - zt.mean(1, keepdim=True))).abs().mean(dim=(1, 2)).cpu().numpy()
                    mean = (z.mean(1) - zt.mean(1)).abs().mean(1).cpu().numpy()
                    rec[f"{['corr','opp','rand'][bi]}_l1"].extend(l1.tolist())
                    rec[f"{['corr','opp','rand'][bi]}_dev"].extend(dev.tolist())
                    rec[f"{['corr','opp','rand'][bi]}_mean"].extend(mean.tolist())
                    # state readout raw error
                    pr = state_raw_from_repr(model.read_state(z).float()).cpu().numpy()
                    stt = d["target_state"][idx, bi]
                    err = np.abs(pr - stt)
                    err[:, 3] = np.minimum(err[:, 3], 2 * np.pi - err[:, 3])
                    vmask = d["valid"][idx, bi]
                    rec["state_mae"].extend(err.mean(1)[vmask].tolist())
            # matching accuracy matrix
            # compute all 3 preds/targets for this chunk and argmin own target
            preds, targs = [], []
            for bi in range(3):
                act = torch.from_numpy(d["actions"][idx, bi]).to(DEV)
                norm = (act - torch.from_numpy(action_mean).to(DEV)) / torch.from_numpy(action_std).to(DEV)
                z = model.transition(z0, act, norm, torch.from_numpy(d["L"][idx]).to(DEV).long()).float()
                ti = torch.from_numpy(d["target_idx"][idx, bi]).to(DEV).long()
                vt = F.layer_norm(torch.from_numpy(np.asarray(feats_all[ti.cpu().numpy()])).to(DEV).float(), (1408,))
                st = torch.from_numpy(d["target_state"][idx, bi]).to(DEV).float()
                zt = model.encode(vt, st).detach().float()
                preds.append(z); targs.append(zt)
            for i_match in range(len(idx)):
                D = np.zeros((3, 3)); Dd = np.zeros((3, 3))
                for bi in range(3):
                    for bj in range(3):
                        D[bi, bj] = float((preds[bi][i_match] - targs[bj][i_match]).abs().mean())
                        Dd[bi, bj] = float((preds[bi][i_match] - preds[bi][i_match].mean(0, keepdim=True)
                                            - (targs[bj][i_match] - targs[bj][i_match].mean(0, keepdim=True))).abs().mean())
                if d["valid"][idx[i_match]].all():
                    rec["match_full"].append(float(np.mean(np.argmin(D, 1) == np.arange(3))))
                    rec["match_dev"].append(float(np.mean(np.argmin(Dd, 1) == np.arange(3))))
        out = {k: float(np.mean(v)) for k, v in rec.items() if len(v)}
        out["n"] = int(N)
        return out

    @torch.no_grad()
    def evaluate_random():
        if R is None:
            return None
        out = {}
        for K in (1, 2):
            # sample a fixed small val set across L values
            rrng = np.random.default_rng(1234 + K)
            ss, ll = [], []
            for L in (10, 16, 24, 32):
                s = R["val"][K][L]
                if len(s):
                    n = min(4, len(s)); ss.append(s[rrng.choice(len(s), n, replace=False)]); ll.append(np.full(n, L))
            if not ss:
                continue
            starts = np.concatenate(ss); Ls = np.concatenate(ll)
            # actually evaluate with true per-sample L
            B = len(starts)
            s0 = torch.from_numpy(R["state"][starts]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(R["feats"][starts])).to(DEV).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode(v0, s0).detach()
                z = z0
                l1s = []; pers = []
                for k in range(1, K + 1):
                    raw = torch.zeros(B, 32, 7, device=DEV); nm = torch.zeros(B, 32, 7, device=DEV)
                    ok = True
                    for i, (st, L) in enumerate(zip(starts, Ls)):
                        a = R["action"][st + (k - 1) * L: st + k * L]
                        if len(a) < L:
                            ok = False; break
                        raw[i, :L] = torch.from_numpy(np.asarray(a)).float()
                        nm[i, :L] = torch.from_numpy(np.asarray(R["action_norm"][st + (k - 1) * L: st + k * L])).float()
                    if not ok:
                        break
                    z = model.transition(z, raw, nm, torch.from_numpy(Ls).to(DEV).long()).float()
                    ti = starts + k * Ls
                    vt = F.layer_norm(torch.from_numpy(np.asarray(R["feats"][ti])).to(DEV).float(), (1408,))
                    stt = torch.from_numpy(R["state"][ti]).to(DEV).float()
                    zt = model.encode(vt, stt).detach().float()
                    l1s.append((z - zt).abs().mean(dim=(1, 2)).mean().item())
                    pers.append((z0 - zt).abs().mean(dim=(1, 2)).mean().item())
            out[str(K)] = {"latent_l1": float(np.mean(l1s)), "persist_l1": float(np.mean(pers)), "n": B}
        return out

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        starts = val_all_idx; agg = {}; n = 0
        for i in range(0, len(starts), 16):
            st = starts[i:i + 16]
            c, _ = demo_loss(st, None, 0, train=False)
            for k, v in c.items():
                agg[k] = agg.get(k, 0.0) + v * len(st)
            n += len(st)
        out["0"] = {k: v / max(1, n) for k, v in agg.items()}
        for K in range(1, K_MAX + 1):
            starts, Ls = val_sets[K]; agg = {}; n = 0
            for i in range(0, len(starts), 8):
                st, ll = starts[i:i + 8], Ls[i:i + 8]
                c, _ = demo_loss(st, ll, K, train=False)
                for k, v in c.items():
                    agg[k] = agg.get(k, 0.0) + v * len(st)
                n += len(st)
            out[str(K)] = {k: v / max(1, n) for k, v in agg.items()}
        out["mean_total"] = float(np.mean([out[str(K)]["total"] for K in range(K_MAX + 1)]))
        out["mean_core"] = float(np.mean([out[str(K)]["core_total"] for K in range(K_MAX + 1)]))
        if hasattr(model, "action_gate"):
            out["action_gate"] = float(model.action_gate.detach())
        out["state_gate"] = float(model.state_gate.detach())
        br = evaluate_branch()
        if br is not None:
            out["branch"] = br
        rr = evaluate_random()
        if rr is not None:
            out["random"] = rr
        model.train()
        return out

    best_core = float("inf"); best_match = -1.0
    if args.steps > 0 and not args.skip_init_eval:
        if RANK == 0:
            val = evaluate()
            with val_log.open("a") as f:
                f.write(json.dumps({"step": 0, "elapsed": 0.0, "val": val}) + "\n")
            best_core = val["mean_core"]
            if "branch" in val:
                best_match = val["branch"].get("match_full", -1.0)
            print("step 0 val", json.dumps(val), flush=True)
        if IS_DIST:
            dist.barrier()

    if args.gc_freeze:
        gc.collect(); gc.freeze()
        if RANK == 0:
            print("gc freeze enabled", flush=True)
    t0 = time.time()
    for step in range(1, total + 1):
        t_step_start = time.time()
        # Source type and rollout length must be identical on all ranks so that
        # the same subset of parameters is used and gradients can be averaged.
        source_code, K = 0, 0
        if RANK == 0:
            if args.perf_source:
                source_code = {"demo": 0, "branch": 1, "random": 2}[args.perf_source]
                if source_code == 0:
                    K = args.perf_k if args.perf_k >= 0 else 0
                elif source_code == 2:
                    K = args.perf_k if args.perf_k >= 0 else 1
                else:
                    K = 1
                if source_code == 2 and K not in (1, 2, 3):
                    K = 1
                if source_code == 0 and not (0 <= K <= K_MAX):
                    K = 0
            else:
                u = rng.random()
                if Bdata is not None and u < args.branch_prob:
                    source_code = 1
                elif R is not None and u < args.branch_prob + args.random_prob:
                    source_code = 2
                else:
                    source_code = 0
                if source_code == 2:
                    K = int(rng.integers(1, 4))
                    if K not in R["train"] or sum(len(R["train"][K][L]) for L in range(MIN_L, MAX_L + 1)) == 0:
                        K = 1
                elif source_code == 0:
                    K = int(rng.integers(0, K_MAX + 1))
                else:
                    K = 1
        if IS_DIST:
            ctrl = torch.tensor([source_code, K], dtype=torch.long, device=DEV)
            dist.broadcast(ctrl, src=0)
            source_code, K = int(ctrl[0]), int(ctrl[1])
        source = ("demo", "branch", "random")[source_code]

        if source == "branch":
            idx = rng.choice(len(Bdata["split"]["train"]["ep"]), size=args.branch_batch, replace=True)
            comp, loss = branch_loss(idx, train=True)
            rec = {"step": step, "source": source, "K": 1, "batch": len(idx),
                   "world_size": WORLD_SIZE,
                   "branch_mean_L": float(Bdata["split"]["train"]["L"][idx].mean()), **comp,
                   "lr_base": sched.get_last_lr()[0], "lr_new": sched.get_last_lr()[1],
                   "elapsed": time.time() - t0}
        elif source == "random":
            starts, Ls = select_samples(rng, R["train"][K], args.batch)
            comp, loss = random_loss(starts, Ls, K, train=True)
            rec = {"step": step, "source": source, "K": K, "batch": len(starts),
                   "world_size": WORLD_SIZE, **comp,
                   "lr_base": sched.get_last_lr()[0], "lr_new": sched.get_last_lr()[1],
                   "elapsed": time.time() - t0}
        else:
            if K == 0:
                starts = rng.choice(train_all_idx, size=args.batch, replace=True); Ls = None
            else:
                starts, Ls = select_samples(rng, train_sets[K], args.batch)
            comp, loss = demo_loss(starts, Ls, K, train=True)
            rec = {"step": step, "source": source, "K": K, "batch": len(starts),
                   "world_size": WORLD_SIZE, **comp,
                   "lr_base": sched.get_last_lr()[0], "lr_new": sched.get_last_lr()[1],
                   "elapsed": time.time() - t0}
        if args.perf_stages:
            torch.cuda.synchronize()
            rec["fwd_sec"] = time.time() - t_step_start  # includes data + forward
        opt.zero_grad(set_to_none=True)
        t_bwd = time.time()
        loss.backward()
        if args.perf_stages:
            torch.cuda.synchronize()
            rec["bwd_sec"] = time.time() - t_bwd
        t_sync = time.time()
        sync_gradients(model)
        if args.perf_stages:
            torch.cuda.synchronize()
            rec["sync_sec"] = time.time() - t_sync
        t_opt = time.time()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if args.perf_stages:
            torch.cuda.synchronize()
            rec["opt_sec"] = time.time() - t_opt
        rec["step_sec"] = time.time() - t_step_start
        rec["peak_mem_gb"] = torch.cuda.max_memory_allocated(DEV) / 1e9 if DEV.startswith("cuda") else 0.0
        if RANK == 0:
            with train_log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if args.perf_source:
                # Machine-readable line for train-perf-tuning/steady_throughput.py.
                # Data loading is interleaved with model calls in this script, so
                # timing/data is 0 and timing/model is the full steady step time.
                print(f"Step {step} | source {source} K {K} | timing/data=0.000 "
                      f"timing/model={rec['step_sec']:.3f} | peak_mem_gb={rec['peak_mem_gb']:.2f}", flush=True)
            if step % 50 == 0:
                print(f"step {step} {rec['source']} K {rec['K']} total {rec['total']:.4f} latent {rec['latent']:.4f} "
                      f"rank {rec['rank']:.4f} rank_dev {rec['rank_dev']:.4f} state {rec['state']:.4f} "
                      f"value {rec['value']:.4f} sec {rec['elapsed']:.0f} step_sec {rec['step_sec']:.2f}", flush=True)
        if args.eval_every and step % args.eval_every == 0:
            if RANK == 0:
                val = evaluate()
                with val_log.open("a") as f:
                    f.write(json.dumps({"step": step, "elapsed": time.time() - t0, "val": val}) + "\n")
                print(f"VAL step {step} " + json.dumps(val), flush=True)
                if val["mean_core"] < best_core:
                    best_core = val["mean_core"]
                    torch.save(model.state_dict(), out_dir / f"{args.name}_best.pt")
                    print("saved best core", best_core, flush=True)
                if "branch" in val and val["branch"].get("match_full", -1.0) > best_match:
                    best_match = val["branch"].get("match_full", -1.0)
                    torch.save(model.state_dict(), out_dir / f"{args.name}_best_branch.pt")
                    print("saved best branch match", best_match, flush=True)
            if IS_DIST:
                dist.barrier()
        if args.save_every and step % args.save_every == 0 and RANK == 0:
            torch.save(model.state_dict(), out_dir / f"{args.name}_step{step}.pt")
            print(f"saved step {step}", flush=True)
    if RANK == 0:
        torch.save(model.state_dict(), out_dir / f"{args.name}_last.pt")
        print("done", args.name, "best_core", best_core, "best_branch_match", best_match,
              "sec", time.time() - t0, flush=True)
    if IS_DIST:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

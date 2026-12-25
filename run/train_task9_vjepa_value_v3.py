#!/usr/bin/env python3
"""Train task-9 v3: pure state-fused latent world model.

Model:
  z_t = FiLM(predictor_embed(layer_norm(v_t)), state_encoder(s_t))
  z_{t+L} = transition(z_t, action_block)       (no state argument)
  progress = process_head(z_t)                  (latent only)

The v2 checkpoint is used for the shared VJEPA/action weights; the new FiLM
fusion, latent head, process head, and action branch are trained end-to-end.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v3 import ACValuePredictorV3  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

OFFICIAL_CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
INIT_V2 = "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v2/task9_vjepa_value_v2_seed0_best.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
OUT = Path("/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3")
DEV = "cuda"
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
MIN_L, MAX_L = 10, 32
K_MAX = 6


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-per-l", type=int, default=8)
    ap.add_argument("--lr-base", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="task9_vjepa_value_v3_seed0")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--init-v2", default=INIT_V2)
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-official-action", action="store_true")
    ap.add_argument("--weights", type=float, nargs=3, default=[5.0, 5.0, 5.0],
                    help="weights for value, reward, cum")
    ap.add_argument("--latent-weight", type=float, default=1.0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        lengths[e] = int(len(ids))
        offsets[e] = int(ids[0])
    valid_next = np.zeros(len(ep), dtype=bool)
    valid_next[:-1] = ep[1:] == ep[:-1]
    tr_mask = np.isin(ep, TRAIN_EPS)
    action_mean = action[tr_mask & valid_next].mean(0).astype(np.float32)
    action_std = np.maximum(action[tr_mask & valid_next].std(0).astype(np.float32), 1e-6)
    action_norm = (action - action_mean) / action_std

    train_sets = {K: windows_by_k_l(TRAIN_EPS, lengths, offsets, K) for K in range(1, K_MAX + 1)}
    val_sets = {}
    val_rng = np.random.default_rng(1234)
    for K in range(1, K_MAX + 1):
        v = windows_by_k_l(VAL_EPS, lengths, offsets, K)
        s, l = make_val_set(v, args.val_per_l, val_rng)
        val_sets[K] = (s, l)
    train_all_idx = np.where(tr_mask)[0]
    val_all_idx = np.where(np.isin(ep, VAL_EPS))[0]

    encoder, base = vjepa2_ac_vit_giant(pretrained=False)
    del encoder
    ck = torch.load(OFFICIAL_CKPT, map_location="cpu", weights_only=False)
    base.load_state_dict(_clean_backbone_key(ck["predictor"]), strict=True)
    del ck
    model = ACValuePredictorV3(
        base,
        use_official_action_residual=not args.no_official_action,
    ).to(DEV).train()
    if args.init_v2:
        init = torch.load(args.init_v2, map_location="cpu", weights_only=False)
        if isinstance(init, dict) and "state_dict" in init:
            init = init["state_dict"]
        shared = {k: v for k, v in init.items() if not k.startswith("value_head.")}
        missing, unexpected = model.load_state_dict(shared, strict=False)
        print("init_v2", args.init_v2, "missing", len(missing), "unexpected", len(unexpected), flush=True)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=False))
        print("resumed", args.resume, flush=True)

    base_params = [p for n, p in model.named_parameters() if n.startswith("predictor.") and p.requires_grad]
    new_params = [p for n, p in model.named_parameters() if not n.startswith("predictor.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr_base},
         {"params": new_params, "lr": args.lr_new}],
        weight_decay=0.01, betas=(0.9, 0.95),
    )
    total = args.steps
    warm = min(200, max(1, total // 20))

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / f"{args.name}_train.jsonl"
    val_log = out_dir / f"{args.name}_val.jsonl"
    train_log.write_text("")
    val_log.write_text("")
    (out_dir / f"{args.name}_config.json").write_text(json.dumps({
        "args": vars(args),
        "train_eps": TRAIN_EPS, "val_eps": VAL_EPS,
        "k_max": K_MAX, "k_values": list(range(K_MAX + 1)),
        "action_mean": action_mean.tolist(), "action_std": action_std.tolist(),
        "windows_train": {str(K): int(sum(len(train_sets[K][L]) for L in range(MIN_L, MAX_L + 1))) for K in range(1, K_MAX + 1)},
        "windows_val_fixed": {str(K): int(len(val_sets[K][0])) for K in range(1, K_MAX + 1)},
        "k0_train_frames": int(len(train_all_idx)), "k0_val_frames": int(len(val_all_idx)),
        "official_init": OFFICIAL_CKPT, "init_v2": args.init_v2,
        "latent": "z_t = FiLM(predictor_embed(v_t), state_encoder(s_t)); process(z) only; transition(z, action) -> z",
        "action": "20Hz DROID state delta; action block encoder + official action residual",
        "official_action_residual": not args.no_official_action,
    }, indent=2))
    print("model params", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    if hasattr(model, "action_gate"):
        print("action gate init", float(model.action_gate.detach()), flush=True)
    with torch.no_grad():
        print("state gate init", float(model.state_gate), flush=True)

    def batch_losses(starts, Ls, K):
        B = len(starts)
        s0 = torch.from_numpy(state[starts]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats[starts])).to(DEV).float()
        p0_t = torch.from_numpy(progress[starts]).to(DEV).float()
        z0 = model.encode(v0, s0)
        p0_pred = model.process(z0).view(-1)
        p0_loss = F.smooth_l1_loss(p0_pred, p0_t, beta=0.1)
        if K == 0:
            total_loss = args.weights[0] * p0_loss
            comp = {"latent": 0.0, "latent_rel": 0.0, "value": float(p0_loss.detach()),
                    "reward": 0.0, "cum": 0.0, "total": float(total_loss.detach())}
            return comp, total_loss

        raw_blocks, norm_blocks = [], []
        for k in range(1, K + 1):
            raw = torch.zeros(B, 32, 7, dtype=torch.float32)
            nm = torch.zeros(B, 32, 7, dtype=torch.float32)
            for i, (st, L) in enumerate(zip(starts, Ls)):
                raw[i, :L] = torch.from_numpy(np.asarray(action[st + (k - 1) * L: st + k * L])).float()
                nm[i, :L] = torch.from_numpy(np.asarray(action_norm[st + (k - 1) * L: st + k * L])).float()
            raw_blocks.append(raw.to(DEV))
            norm_blocks.append(nm.to(DEV))
        lengths = torch.from_numpy(Ls).to(DEV).long()

        z = z0
        p_prev = p0_pred
        sum_latent = torch.zeros((), device=DEV)
        sum_latent_rel = torch.zeros((), device=DEV)
        sum_value = torch.zeros((), device=DEV)
        sum_reward = torch.zeros((), device=DEV)
        sum_cum = torch.zeros((), device=DEV)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(1, K + 1):
                z = model.transition(z, raw_blocks[k - 1], norm_blocks[k - 1], lengths)
                p_next = model.process(z).view(-1)
                target_idx = starts + k * Ls
                prev_idx = starts + (k - 1) * Ls
                v_target = F.layer_norm(torch.from_numpy(np.asarray(feats[target_idx])).to(DEV).float(), (1408,))
                s_target = torch.from_numpy(state[target_idx]).to(DEV).float()
                z_target = model.encode(v_target, s_target).detach()
                p_target = torch.from_numpy(progress[target_idx]).to(DEV).float()

                l_lat = F.l1_loss(z, z_target)
                sum_latent = sum_latent + l_lat
                sum_latent_rel = sum_latent_rel + l_lat / (z_target.abs().mean().detach() + 1e-6)
                sum_value = sum_value + F.smooth_l1_loss(p_next, p_target, beta=0.1)
                sum_reward = sum_reward + F.smooth_l1_loss(
                    p_next - p_prev,
                    p_target - torch.from_numpy(progress[prev_idx]).to(DEV).float(),
                    beta=0.1,
                )
                sum_cum = sum_cum + F.smooth_l1_loss(p_next - p0_pred, p_target - p0_t, beta=0.1)
                p_prev = p_next

        l_latent = sum_latent / K
        l_latent_rel = sum_latent_rel / K
        l_value = p0_loss + sum_value / K
        l_reward = sum_reward / K
        l_cum = sum_cum / K
        w = args.weights
        total_loss = args.latent_weight * l_latent + w[0] * l_value + w[1] * l_reward + w[2] * l_cum
        comp = {
            "latent": float(l_latent.detach()),
            "latent_rel": float(l_latent_rel.detach()),
            "value": float(l_value.detach()),
            "reward": float(l_reward.detach()),
            "cum": float(l_cum.detach()),
            "total": float(total_loss.detach()),
        }
        return comp, total_loss

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        starts = val_all_idx
        agg = {}
        n = 0
        for i in range(0, len(starts), 16):
            st = starts[i:i + 16]
            c, _ = batch_losses(st, None, 0)
            for k, v in c.items():
                agg[k] = agg.get(k, 0.0) + v * len(st)
            n += len(st)
        out["0"] = {k: v / max(1, n) for k, v in agg.items()}
        for K in range(1, K_MAX + 1):
            starts, Ls = val_sets[K]
            agg = {}
            n = 0
            for i in range(0, len(starts), 8):
                st, ll = starts[i:i + 8], Ls[i:i + 8]
                c, _ = batch_losses(st, ll, K)
                for k, v in c.items():
                    agg[k] = agg.get(k, 0.0) + v * len(st)
                n += len(st)
            out[str(K)] = {k: v / max(1, n) for k, v in agg.items()}
        out["mean_total"] = float(np.mean([out[str(K)]["total"] for K in range(K_MAX + 1)]))
        if hasattr(model, "action_gate"):
            out["action_gate"] = float(model.action_gate.detach())
        out["state_gate"] = float(model.state_gate.detach())
        model.train()
        return out

    best = float("inf")
    if args.steps > 0:
        val = evaluate()
        with val_log.open("a") as f:
            f.write(json.dumps({"step": 0, "elapsed": 0.0, "val": val}) + "\n")
        best = val["mean_total"]
        print("step 0 val", json.dumps(val), flush=True)

    t0 = time.time()
    for step in range(1, total + 1):
        K = int(rng.integers(0, K_MAX + 1))
        if K == 0:
            starts = rng.choice(train_all_idx, size=args.batch, replace=True)
            Ls = None
        else:
            starts, Ls = select_samples(rng, train_sets[K], args.batch)
        comp, loss = batch_losses(starts, Ls, K)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        rec = {"step": step, "K": K, "batch": int(len(starts)), **comp,
               "lr_base": sched.get_last_lr()[0], "lr_new": sched.get_last_lr()[1],
               "elapsed": time.time() - t0}
        with train_log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 50 == 0:
            print(f"step {step} K {K} total {rec['total']:.4f} latent {rec['latent']:.4f} "
                  f"latent_rel {rec['latent_rel']:.3f} value {rec['value']:.4f} "
                  f"reward {rec['reward']:.4f} cum {rec['cum']:.4f} sec {rec['elapsed']:.0f}", flush=True)
        if args.eval_every and step % args.eval_every == 0:
            val = evaluate()
            with val_log.open("a") as f:
                f.write(json.dumps({"step": step, "elapsed": time.time() - t0, "val": val}) + "\n")
            print(f"VAL step {step} " + json.dumps(val), flush=True)
            if val["mean_total"] < best:
                best = val["mean_total"]
                torch.save(model.state_dict(), out_dir / f"{args.name}_best.pt")
                print("saved best", best, flush=True)
    torch.save(model.state_dict(), out_dir / f"{args.name}_last.pt")
    print("done", args.name, "best", best, "sec", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()

"""H=1 vs H=6 reward-head transfer diagnostic.

Train a small progress/success head on REAL future latents at t+H, then
apply the SAME head to H-step latent predictions for 8 candidate action blocks.
No policy / VLA training; no simulator calls.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
WEIGHTS = Path("/mnt/data/wm_robust_vla_weights/jepa_ac_chunk_study")
OUT = DATA / "chunk_study"
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"


def euler_to_matrix(a):
    cx, cy, cz = np.cos(a[..., 0]), np.cos(a[..., 1]), np.cos(a[..., 2])
    sx, sy, sz = np.sin(a[..., 0]), np.sin(a[..., 1]), np.sin(a[..., 2])
    return np.stack([
        np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        np.stack([-sy, cy * sx, cy * cx], -1),
    ], -2)


def matrix_to_euler(R):
    return np.stack([
        np.arctan2(R[..., 2, 1], R[..., 2, 2]),
        np.arctan2(-R[..., 2, 0], np.sqrt(R[..., 2, 1] ** 2 + R[..., 2, 2] ** 2)),
        np.arctan2(R[..., 1, 0], R[..., 0, 0]),
    ], -1)


def macro_action(s0, s1):
    R0 = euler_to_matrix(s0[..., 3:6])
    R1 = euler_to_matrix(s1[..., 3:6])
    return np.concatenate([
        s1[..., :3] - s0[..., :3],
        matrix_to_euler(R1 @ np.swapaxes(R0, -1, -2)),
        s1[..., 6:7] - s0[..., 6:7],
    ], -1).astype(np.float32)


def build_macro(S, ep, H):
    N = len(S)
    AM = np.zeros((N, 7), dtype=np.float32)
    valid = np.zeros(N, dtype=bool)
    for j in range(0, N, 4096):
        k = min(j + 4096, N)
        i = np.arange(j, k)
        i = i[i + H < N]
        i = i[ep[i + H] == ep[i]]
        if len(i):
            AM[i] = macro_action(S[i], S[i + H])
            valid[i] = True
    return AM, valid


def glow_count(img):
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return int(((r > 0.45) & (g < 0.25) & (b < 0.25) & (r - g > 0.3)).sum())


def make_success(ep, task, frames):
    succ = np.zeros(len(ep), np.float32)
    for e in np.unique(ep[task == 9]):
        ids = np.where(ep == e)[0]
        counts = np.array([glow_count(np.asarray(frames[i])) for i in ids])
        hit = np.where(counts > 10)[0]
        tstar = int(hit[0]) if len(hit) else len(ids) - 1
        succ[ids[tstar:]] = 1.0
    return succ


class Head(nn.Module):
    def __init__(self, nin=2816, hidden=512, out=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(nin, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(hidden // 2, out),
        )

    def forward(self, x):
        return self.net(x)


def load_predictor(path):
    _, predictor = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "predictor" in state:
        state = state["predictor"]
    predictor.load_state_dict(_clean_backbone_key(state), strict=True)
    return predictor.cuda().to(torch.bfloat16).eval()


def pool_pred(z):
    z = z.float()
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
    return torch.cat([z.mean(1), z.max(1).values], 1)


@torch.no_grad()
def predict_chunk(predictor, z0, s0, action):
    p = predictor(
        z0.to(torch.bfloat16),
        action.to(torch.bfloat16),
        s0.to(torch.bfloat16),
    )[:, -256:].float()
    return F.layer_norm(p, (p.size(-1),))


def auc_score(y, p):
    y = np.asarray(y).astype(bool)
    p = np.asarray(p)
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def ece_binary(y, p, bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def ece_regression(y, p, bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def corr(a, b):
    if len(a) < 3:
        return None
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def train_heads(X, yprog, ysucc, tr, va, seeds, steps=1200, batch=128):
    models = []
    log = []
    Xtr = torch.tensor(X[tr], dtype=torch.float32, device=DEV)
    Str = torch.tensor(ysucc[tr], dtype=torch.float32, device=DEV)
    Ptr = torch.tensor(yprog[tr], dtype=torch.float32, device=DEV)
    Xva = torch.tensor(X[va], dtype=torch.float32, device=DEV)
    Sva = torch.tensor(ysucc[va], dtype=torch.float32, device=DEV)
    Pva = torch.tensor(yprog[va], dtype=torch.float32, device=DEV)
    posw = ((Str == 0).sum() / torch.clamp(Str.sum(), min=1.0)).detach()
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = Head(X.shape[1]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        best = 1e9
        best_state = None
        t0 = time.time()
        for step in range(1, steps + 1):
            idx = torch.randint(0, len(Xtr), (min(batch, len(Xtr)),), device=DEV)
            out = model(Xtr[idx])
            loss = F.binary_cross_entropy_with_logits(out[:, 0], Str[idx], pos_weight=posw) + F.mse_loss(out[:, 1], Ptr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps:
                model.eval()
                with torch.no_grad():
                    ov = model(Xva)
                    vloss = float((F.binary_cross_entropy_with_logits(ov[:, 0], Sva, pos_weight=posw) + F.mse_loss(ov[:, 1], Pva)).item())
                model.train()
                if vloss < best:
                    best = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step % 300 == 0:
                    print(f"seed {seed} step {step} train {loss.item():.3f} val {vloss:.3f} sec {time.time()-t0:.0f}", flush=True)
        model.load_state_dict(best_state)
        model.eval()
        models.append(model)
        log.append({"seed": seed, "val_loss": best})
        print("saved head seed", seed, "best val", best, flush=True)
    return models, log


@torch.no_grad()
def eval_real(models, X, yp, ys):
    preds = []
    for m in models:
        out = m(torch.tensor(X, dtype=torch.float32, device=DEV))
        preds.append(torch.stack([out[:, 0].sigmoid(), out[:, 1]], 1).cpu().numpy())
    preds = np.stack(preds, 0)  # [S,N,2]
    prob = preds[:, :, 0].mean(0)
    prog = preds[:, :, 1].mean(0)
    std = preds[:, :, 1].std(0)
    return {
        "n": int(len(yp)),
        "progress_mae": abs(prog - yp).mean(),
        "progress_corr": corr(prog, yp),
        "progress_spearman": float(spearmanr(prog, yp).statistic),
        "progress_ece": ece_regression(yp, prog),
        "success_auc": auc_score(ys, prob),
        "success_ece": ece_binary(ys, prob),
        "unc_mae_corr": corr(std, abs(prog - yp)),
        "progress_mean": float(prog.mean()),
        "progress_pred_mean": float(prog.mean()),
        "success_pos_mean": float(prob[ys > 0].mean()),
        "success_neg_mean": float(prob[ys == 0].mean()),
    }


@torch.no_grad()
def eval_imagined(models, predictor, z0, s0, action_candidates, yp, ys):
    # action_candidates: list of 8 tensors, each [B,1,7]
    preds = []
    for a in action_candidates:
        z = predict_chunk(predictor, z0, s0, a)  # [B,256,1408]
        preds.append(pool_pred(z).cpu())
    X = torch.stack(preds, 0)  # [8,B,2816]
    all_scores = []
    for m in models:
        outs = []
        for i in range(8):
            o = m(X[i].cuda())
            outs.append(torch.stack([o[:, 0].sigmoid(), o[:, 1]], 1))
        all_scores.append(torch.stack(outs, 0))
    best = torch.stack(all_scores, 0).cpu().numpy()  # [S,8,B,2]
    prob = best[:, :, :, 0].mean(0)  # [8,B]
    prog = best[:, :, :, 1].mean(0)
    pstd = best[:, :, :, 1].std(0)
    top1_prog = float((prog[1:] <= prog[0]).all(0).mean())
    top1_succ = float((prob[1:] <= prob[0]).all(0).mean())
    ranks = 1 + (prog[1:] > prog[0]).sum(0) + 0.5 * (prog[1:] == prog[0]).sum(0)
    return {
        "n": int(len(yp)),
        "top1_progress": float(top1_prog),
        "top1_success": float(top1_succ),
        "rank_mean_progress": float(ranks.mean()),
        "true_prog": prog[0],
        "true_prob": prob[0],
        "true_std": pstd[0],
    }

def make_candidates(AM, ids, pool, rng, H):
    # true, zero, neg, 5 random net-action blocks
    a_true = torch.from_numpy(AM[ids]).cuda()
    cands = [a_true.unsqueeze(1), torch.zeros_like(a_true).unsqueeze(1), (-a_true).unsqueeze(1)]
    for _ in range(5):
        other = rng.choice(pool, size=len(ids), replace=False)
        cands.append(torch.from_numpy(AM[other]).cuda().unsqueeze(1))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="1,6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    meta = np.load(DATA / "meta_arrays.npz")
    S, ep, task = meta["state"], meta["episode"], meta["task"]
    frames = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    pooled = np.load(DATA / "pooled_ext_ln_meanmax.npy", mmap_mode="r")
    yprog = np.load(DATA / "yuheng_progress_target.npz")["all"]
    ysucc = make_success(ep, task, frames)
    summary = {}
    for h_str in args.horizons.split(","):
        H = int(h_str)
        AM, valid = build_macro(S, ep, H)
        ids = {name: np.array([i for i in range(len(S) - H) if task[i] == 9 and ep[i + H] == ep[i] and a <= ep[i] <= b]) for name, a, b in [("train", 383, 402), ("val", 403, 412), ("test", 413, 432)]}
        X_real = np.asarray(pooled[ids["train"] + H], dtype=np.float32)
        Xv = np.asarray(pooled[ids["val"] + H], dtype=np.float32)
        Xt = np.asarray(pooled[ids["test"] + H], dtype=np.float32)
        yp = yprog[ids["train"] + H].astype(np.float32)
        yv = yprog[ids["val"] + H].astype(np.float32)
        yt = yprog[ids["test"] + H].astype(np.float32)
        ys = ysucc[ids["train"] + H].astype(np.float32)
        yvs = ysucc[ids["val"] + H].astype(np.float32)
        yts = ysucc[ids["test"] + H].astype(np.float32)
        print("H", H, "samples", {k: len(v) for k, v in ids.items()}, "pos", int(ys.sum()), flush=True)
        models, slog = train_heads(X_real, yp, ys, np.arange(len(ids["train"])), np.arange(len(ids["val"])), args.seeds, args.steps)
        # save heads
        for k, m in enumerate(models):
            torch.save(m.state_dict(), WEIGHTS / f"reward_h{H}_seed{k}.pt")
        real = eval_real(models, Xt, yt, yts)
        # imagined
        predictor = load_predictor(WEIGHTS / f"h{H}_macro_800.pt")
        feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
        rng = np.random.default_rng(0)
        pool = ids["train"]
        img_rows = []
        for j in range(0, len(ids["test"]), 16):
            jj = ids["test"][j:j + 16]
            z0 = torch.from_numpy(np.asarray(feats[jj])).cuda().float()
            z0n = F.layer_norm(z0, (z0.size(-1),)).reshape(len(jj), 256, z0.size(-1)).to(torch.bfloat16)
            s0 = torch.from_numpy(S[jj]).cuda().unsqueeze(1)
            cands = make_candidates(AM, jj, pool, rng, H)
            img_rows.append(eval_imagined(models, predictor, z0n, s0, cands, yprog[jj + H], ysucc[jj + H]))
        n_tot = sum(r["n"] for r in img_rows)
        true_prog = np.concatenate([r["true_prog"] for r in img_rows])
        true_prob = np.concatenate([r["true_prob"] for r in img_rows])
        true_std = np.concatenate([r["true_std"] for r in img_rows])
        img = {
            "n": int(n_tot),
            "top1_progress": float(sum(r["top1_progress"] * r["n"] for r in img_rows) / n_tot),
            "top1_success": float(sum(r["top1_success"] * r["n"] for r in img_rows) / n_tot),
            "rank_mean_progress": float(sum(r["rank_mean_progress"] * r["n"] for r in img_rows) / n_tot),
            "true_progress_mae": float(abs(true_prog - yt).mean()),
            "true_progress_corr": corr(true_prog, yt),
            "true_progress_spearman": float(spearmanr(true_prog, yt).statistic),
            "true_progress_ece": ece_regression(yt, true_prog),
            "true_success_auc": auc_score(yts, true_prob),
            "true_success_ece": ece_binary(yts, true_prob),
            "unc_mae_corr": corr(true_std, abs(true_prog - yt)),
            "true_progress_mean": float(true_prog.mean()),
        }
        summary[str(H)] = {"n_train": len(ids["train"]), "n_val": len(ids["val"]), "n_test": len(ids["test"]), "seconds": H * 0.25, "real_test": real, "imagined": img, "heads": slog}
        (OUT / f"reward_h{H}.json").write_text(json.dumps(summary[str(H)], indent=2, default=float))
        print("H", H, "real", json.dumps(real, default=float), "imagined", json.dumps(img, default=float), flush=True)
    (OUT / "reward_transfer_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("saved", OUT / "reward_transfer_summary.json")


if __name__ == "__main__":
    main()

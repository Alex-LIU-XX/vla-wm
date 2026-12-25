"""Bigger reward-head dataset + real/imagined joint training.

Comparisons (same test episodes 413..432):
  - train 383..412 (30 target episodes) vs prior 20 episodes (383..402)
  - real-only vs real + imagined true-action futures
  - H=4 and H=6
No simulator calls; reward heads only.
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
sys.path.insert(0, str(ROOT / "run"))
from reward_transfer_chunk import (  # noqa: E402
    DATA, WEIGHTS, OUT, DEV, Head, load_predictor, build_macro, make_success,
    pool_pred, predict_chunk, corr, auc_score, ece_binary, ece_regression,
    make_candidates, eval_real, eval_imagined,
)


def train_heads_fixed(X, yprog, ysucc, tr, seeds, steps=1200, batch=128):
    Xtr = torch.tensor(X[tr], dtype=torch.float32, device=DEV)
    Str = torch.tensor(ysucc[tr], dtype=torch.float32, device=DEV)
    Ptr = torch.tensor(yprog[tr], dtype=torch.float32, device=DEV)
    posw = ((Str == 0).sum() / torch.clamp(Str.sum(), min=1.0)).detach()
    models = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        m = Head(X.shape[1]).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
        t0 = time.time()
        for step in range(1, steps + 1):
            idx = torch.randint(0, len(Xtr), (min(batch, len(Xtr)),), device=DEV)
            o = m(Xtr[idx])
            loss = F.binary_cross_entropy_with_logits(o[:, 0], Str[idx], pos_weight=posw) + F.mse_loss(o[:, 1], Ptr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 300 == 0:
                print(f"seed {seed} step {step} train {loss.item():.4f} sec {time.time()-t0:.0f}", flush=True)
        m.eval(); models.append(m)
    return models


@torch.no_grad()
def imagined_train_features(predictor, ids, AM, S, feats, batch=32):
    rows = []
    for j in range(0, len(ids), batch):
        ii = ids[j:j + batch]
        z0 = torch.from_numpy(np.asarray(feats[ii])).cuda().float()
        z0n = F.layer_norm(z0, (z0.size(-1),)).reshape(len(ii), 256, z0.size(-1)).to(torch.bfloat16)
        s0 = torch.from_numpy(S[ii]).cuda().unsqueeze(1)
        a = torch.from_numpy(AM[ii]).cuda().unsqueeze(1)
        z = predict_chunk(predictor, z0n, s0, a)
        rows.append(pool_pred(z).cpu())
    return torch.cat(rows, 0).numpy()


@torch.no_grad()
def real_future_top1(heads, pooled, ids, pool, H, nrand=7, seed=0):
    rng = np.random.default_rng(seed)
    top = []
    for j in range(0, len(ids), 32):
        ii = ids[j:j + 32]
        true = torch.tensor(np.asarray(pooled[ii + H], dtype=np.float32)).cuda()
        cand = [true]
        for _ in range(nrand):
            other = rng.choice(pool, size=len(ii), replace=False)
            cand.append(torch.tensor(np.asarray(pooled[other + H], dtype=np.float32)).cuda())
        ps = []
        for x in cand:
            vals = []
            for m in heads:
                o = m(x)
                vals.append(torch.stack([o[:, 0].sigmoid(), o[:, 1]], 1))
            ps.append(torch.stack(vals, 0)[:, :, 1].mean(0))
        ps = torch.stack(ps, 0).cpu().numpy()
        top.append((ps[1:] <= ps[0]).all(0).mean())
    return float(np.mean(top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="4,6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--train_hi", type=int, default=412)
    ap.add_argument("--test_lo", type=int, default=413)
    ap.add_argument("--test_hi", type=int, default=432)
    ap.add_argument("--tag", default="big30")
    args = ap.parse_args()
    meta = np.load(DATA / "meta_arrays.npz")
    S, ep, task = meta["state"], meta["episode"], meta["task"]
    frames = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    pooled = np.load(DATA / "pooled_ext_ln_meanmax.npy", mmap_mode="r")
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    yprog = np.load(DATA / "yuheng_progress_target.npz")["all"]
    ysucc = make_success(ep, task, frames)
    summary = {}
    for h_str in args.horizons.split(","):
        H = int(h_str)
        AM, _ = build_macro(S, ep, H)
        train_ids = np.array([i for i in range(len(S) - H) if task[i] == 9 and ep[i + H] == ep[i] and 383 <= ep[i] <= args.train_hi])
        test_ids = np.array([i for i in range(len(S) - H) if task[i] == 9 and ep[i + H] == ep[i] and args.test_lo <= ep[i] <= args.test_hi])
        X_real = np.asarray(pooled[train_ids + H], dtype=np.float32)
        yp = yprog[train_ids + H].astype(np.float32)
        ys = ysucc[train_ids + H].astype(np.float32)
        test_real = np.asarray(pooled[test_ids + H], dtype=np.float32)
        yt = yprog[test_ids + H].astype(np.float32)
        yts = ysucc[test_ids + H].astype(np.float32)
        predictor = load_predictor(WEIGHTS / f"h{H}_macro_800.pt")
        X_img = imagined_train_features(predictor, train_ids, AM, S, feats)
        print("H", H, "train windows", len(train_ids), "test", len(test_ids), "pos", int(ys.sum()), flush=True)
        for mode in ["real", "both"]:
            if mode == "real":
                Xtr, yptr, ystr = X_real, yp, ys
            else:
                Xtr = np.concatenate([X_real, X_img], 0)
                yptr = np.concatenate([yp, yp], 0)
                ystr = np.concatenate([ys, ys], 0)
            models = train_heads_fixed(Xtr, yptr, ystr, np.arange(len(Xtr)), args.seeds, args.steps)
            for k, m in enumerate(models):
                torch.save(m.state_dict(), WEIGHTS / f"reward_h{H}_{mode}_{args.tag}_seed{k}.pt")
            real = eval_real(models, test_real, yt, yts)
            rng = np.random.default_rng(0)
            rows = []
            pool = train_ids
            for j in range(0, len(test_ids), 16):
                jj = test_ids[j:j + 16]
                z0 = torch.from_numpy(np.asarray(feats[jj])).cuda().float()
                z0n = F.layer_norm(z0, (z0.size(-1),)).reshape(len(jj), 256, z0.size(-1)).to(torch.bfloat16)
                s0 = torch.from_numpy(S[jj]).cuda().unsqueeze(1)
                cands = make_candidates(AM, jj, pool, rng, H)
                rows.append(eval_imagined(models, predictor, z0n, s0, cands, yprog[jj + H], ysucc[jj + H]))
            n_tot = sum(r["n"] for r in rows)
            true_prog = np.concatenate([r["true_prog"] for r in rows])
            true_prob = np.concatenate([r["true_prob"] for r in rows])
            true_std = np.concatenate([r["true_std"] for r in rows])
            img = {
                "n": int(n_tot),
                "top1_progress": float(sum(r["top1_progress"] * r["n"] for r in rows) / n_tot),
                "top1_success": float(sum(r["top1_success"] * r["n"] for r in rows) / n_tot),
                "rank_mean_progress": float(sum(r["rank_mean_progress"] * r["n"] for r in rows) / n_tot),
                "true_progress_mae": float(abs(true_prog - yt).mean()),
                "true_progress_corr": corr(true_prog, yt),
                "true_progress_ece": ece_regression(yt, true_prog),
                "true_success_auc": auc_score(yts, true_prob),
                "true_success_ece": ece_binary(yts, true_prob),
                "unc_mae_corr": corr(true_std, abs(true_prog - yt)),
            }
            rec = {
                "horizon": H, "mode": mode, "train_hi": args.train_hi,
                "n_train_windows": int(len(train_ids)), "n_train_examples": int(len(Xtr)),
                "n_test": int(len(test_ids)), "real_test": real, "imagined": img,
                "head_real_future_top1": real_future_top1(models, pooled, test_ids, train_ids, H),
            }
            key = f"{H}_{mode}"
            summary[key] = rec
            (OUT / f"reward_{mode}_{args.tag}_h{H}.json").write_text(json.dumps(rec, indent=2, default=float))
            print("H", H, mode, "real", json.dumps(real, default=float), "imag", json.dumps(img, default=float), flush=True)
    (OUT / f"reward_big_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("saved", OUT / f"reward_big_{args.tag}_summary.json")


if __name__ == "__main__":
    main()

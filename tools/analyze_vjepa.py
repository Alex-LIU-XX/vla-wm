"""State probes and action-conditioned latent predictors for V-JEPA 2.1 vs DINOv2.

Protocol mirrors the previous visual-WM experiments:
  * exclude task 9 (target task) from training;
  * last 20% of the remaining episodes form validation;
  * episode 383 is the 80-frame nominal demo of task 9.
New here: PCA features are standardized using training statistics, so every
latent dimension contributes equally. The same protocol is applied to DINOv2.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as Fn
from sklearn.decomposition import PCA

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)

DATA = Path("/mnt/data/wm_robust_vla_data")
WEIGHTS = Path("/mnt/data/wm_robust_vla_weights/vjepa2_1")
WEIGHTS.mkdir(parents=True, exist_ok=True)

PATHS = {
    "dinov2_global": DATA / "visual_feats_goal.npz",
    "dinov2_spatial": DATA / "visual_feats_spatial_goal.npz",
    "vjepa_global": DATA / "vjepa2_1_vitb_goal_global.npz",
    "vjepa_spatial": DATA / "vjepa2_1_vitb_goal_spatial.npz",
}


def load_npz(path, need_meta=True):
    z = np.load(path)
    meta = {}
    if need_meta:
        for k in ["proprio", "actions", "episode", "task"]:
            if k in z.files:
                meta[k] = z[k]
    return z, meta


def split_meta(ep, task):
    mask = task != 9
    eps = np.unique(ep[mask])
    val_eps = set(eps[-max(1, len(eps) // 5):].tolist())
    tr = mask & ~np.isin(ep, list(val_eps))
    va = mask & np.isin(ep, list(val_eps))
    te = task == 9
    return mask, tr, va, te, val_eps


def pca_global(F, fit_mask, k=256, device="cuda"):
    X = torch.tensor(F, dtype=torch.float32, device=device)
    mean = X[fit_mask].mean(0)
    Xc = X - mean
    n = int(fit_mask.sum())
    C = Xc[fit_mask].T @ Xc[fit_mask] / n
    evals, evecs = torch.linalg.eigh(C)
    order = torch.argsort(evals, descending=True)[:k]
    comp = evecs[:, order]
    Z = (Xc @ comp).cpu().numpy()
    return Z, mean.cpu().numpy(), comp.cpu().numpy(), evals[order].cpu().numpy()


def pca_spatial(fe, fw, fit_mask, k=128, n_sample=8000):
    rng = np.random.RandomState(0)
    ids = rng.choice(np.where(fit_mask)[0], size=min(n_sample, int(fit_mask.sum())), replace=False)
    ps = []
    for F in (fe, fw):
        Xs = F[ids].reshape(len(ids), -1).astype(np.float32)
        p = PCA(n_components=k, svd_solver="randomized", random_state=0).fit(Xs)
        ps.append(p)

    def transform(F, p):
        out = np.empty((len(F), k), dtype=np.float32)
        for i in range(0, len(F), 4096):
            out[i:i + 4096] = p.transform(F[i:i + 4096].reshape(len(F[i:i + 4096]), -1).astype(np.float32))
        return out

    Ze, Zw = transform(fe, ps[0]), transform(fw, ps[1])
    return np.concatenate([Ze, Zw], 1), ps


def get_global_features(kind):
    if kind == "dinov2_global":
        z, meta = load_npz(PATHS[kind])
        F = np.concatenate([z["feat_ext"], z["feat_wrist"]], 1).astype(np.float32)
        return F, meta
    if kind == "vjepa_global":
        z, meta = load_npz(PATHS[kind])
        F = np.concatenate([z["feat_ext"], z["feat_wrist"]], 1).astype(np.float32)
        return F, meta
    raise ValueError(kind)


def get_spatial_features(kind, k=128):
    z, meta = load_npz(PATHS[kind])
    fe = z["feat_ext"]
    fw = z["feat_wrist"]
    _, tr, _, _, _ = split_meta(meta["episode"], meta["task"])
    Z, _ = pca_spatial(fe, fw, tr, k=k)
    return Z, meta


def r2_per_dim(y, pred):
    ss_res = ((y - pred) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0)
    return (1 - ss_res / ss_tot).astype(np.float32)


def ridge_probe(X, y, tr, va, te, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    """Return best-alpha train/val/target R2 and per-dim target R2."""
    X = torch.tensor(X, dtype=torch.float32).cuda()
    y = torch.tensor(y, dtype=torch.float32).cuda()
    mu = X[tr].mean(0)
    sd = X[tr].std(0) + 1e-4
    Xn = (X - mu) / sd
    ym = y[tr].mean(0)
    Xtr, Ytr = Xn[tr], y[tr] - ym
    A0 = Xtr.T @ Xtr
    B = Xtr.T @ Ytr
    reg = torch.eye(A0.shape[0], device="cuda")
    best = None
    for a in alphas:
        W = torch.linalg.solve(A0 + a * reg, B)
        pred = lambda ids: Xn[ids] @ W + ym
        r2_va = r2_per_dim(y[va].cpu().numpy(), pred(va).cpu().numpy()).mean()
        if best is None or r2_va > best["val_r2"]:
            best = dict(alpha=a, val_r2=float(r2_va), W=W, pred=pred)
    out = dict(
        alpha=best["alpha"],
        train_r2=float(r2_per_dim(y[tr].cpu().numpy(), best["pred"](tr).cpu().numpy()).mean()),
        val_r2=best["val_r2"],
        target_r2=float(r2_per_dim(y[te].cpu().numpy(), best["pred"](te).cpu().numpy()).mean()),
        target_r2_per_dim=r2_per_dim(y[te].cpu().numpy(), best["pred"](te).cpu().numpy()).tolist(),
    )
    return out


def state_probe(kind, feature_type, k=256, spatial_k=128, use_pca=False):
    if feature_type == "global":
        F, meta = get_global_features(kind)
        if F.shape[0] != len(meta["proprio"]):
            raise RuntimeError((F.shape, meta["proprio"].shape))
        if use_pca:
            _, tr, _, _, _ = split_meta(meta["episode"], meta["task"])
            X, _, _, _ = pca_global(F, tr, k=k)
        else:
            X = F
    else:
        X, meta = get_spatial_features(kind, k=spatial_k)
    ep, task, sp = meta["episode"], meta["task"], meta["proprio"]
    _, tr, va, te, val_eps = split_meta(ep, task)
    print(kind, feature_type, "shapes", X.shape, "split", tr.sum(), va.sum(), te.sum(), flush=True)
    res = ridge_probe(X, sp, tr, va, te)
    res.update(dict(kind=kind, feature_type=feature_type, use_pca=use_pca, input_dim=int(X.shape[1]), val_episodes=sorted(val_eps)))
    return res


def predictor(kind, feature_type, k_global=256, k_spatial=128, steps=6000, hidden=512):
    t0 = time.time()
    if feature_type == "global":
        F, meta = get_global_features(kind)
        Z, _, _, _ = pca_global(F, split_meta(meta["episode"], meta["task"])[1], k=k_global)
        del F
        gc.collect()
    else:
        Z, meta = get_spatial_features(kind, k=k_spatial)
    ep, task, sp, ac = meta["episode"], meta["task"], meta["proprio"], meta["actions"]
    mask, tr, va, te, val_eps = split_meta(ep, task)
    N = len(ep)
    idx = np.arange(N - 1)
    ok = (ep[idx + 1] == ep[idx]) & mask[idx]
    s0 = idx[ok]
    s1 = s0 + 1
    val_trans = np.isin(ep[s0], list(val_eps))
    print(kind, feature_type, "Z", Z.shape, "transitions", len(s0), "train", (~val_trans).sum(), "val", val_trans.sum(), flush=True)

    # standardization fitted on non-target training frames
    zm = Z[tr].mean(0)
    zs = Z[tr].std(0) + 1e-4
    Zn = (Z - zm) / zs
    pm = sp[tr].mean(0)
    ps = sp[tr].std(0) + 1e-4
    pn = (sp - pm) / ps
    tr_act = tr[s0]
    am = ac[s0[tr_act]].mean(0)
    as_ = ac[s0[tr_act]].std(0) + 1e-4
    an = (ac - am) / as_

    X = torch.tensor(np.concatenate([Zn[s0], pn[s0], an[s0]], 1), dtype=torch.float32)
    Y = torch.tensor(Zn[s1] - Zn[s0], dtype=torch.float32)
    Xtr, Ytr = X[~val_trans].cuda(), Y[~val_trans].cuda()
    Xv, Yv = X[val_trans].cuda(), Y[val_trans].cuda()

    class M(nn.Module):
        def __init__(self, din, dout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(din, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(hidden, dout),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, x):
            return self.net(x)

    model = M(X.shape[1], Y.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = 1e9, None
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(Xtr), (256,), device="cuda")
        loss = Fn.mse_loss(model(Xtr[ix]), Ytr[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                vl = Fn.mse_loss(model(Xv), Yv).item()
            if vl < best:
                best = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xv)
        mse = Fn.mse_loss(pred, Yv).item()
        persist = Fn.mse_loss(torch.zeros_like(Yv), Yv).item()
        # action ablation: replace normalized action with training mean (0)
        X0 = Xv.clone()
        X0[:, -7:] = 0
        pred0 = model(X0)
        mse0 = Fn.mse_loss(pred0, Yv).item()
        ix = torch.randperm(len(Xv))[:2048]
        effect = (pred[ix] - pred0[ix]).pow(2).mean().item()
    print(kind, feature_type, "best", round(best, 6), "persist", round(persist, 6),
          "deltaR2", round(1 - best / persist, 4), "zeroact_deltaR2", round(1 - mse0 / persist, 4),
          "effect", round(effect, 6), flush=True)

    # multi-step rollouts in held-out episodes and the target demo
    def rollout(ep_ids, max_h=8):
        acc = {str(h): dict(feat=[], persist=[], cos=[]) for h in [1, 2, 4, 8] if h <= max_h}
        with torch.no_grad():
            for e in ep_ids:
                ids = np.where(ep == e)[0]
                if len(ids) < max_h + 2:
                    continue
                for t in ids[:-max_h]:
                    z = Zn[t].copy()
                    target = Zn[t]
                    for h in range(1, max_h + 1):
                        xx = torch.tensor(np.concatenate([z, pn[t], an[t + h - 1]]), dtype=torch.float32)[None].cuda()
                        z = z + model(xx)[0].cpu().numpy()
                        if str(h) in acc:
                            true = Zn[t + h]
                            acc[str(h)]["feat"].append(((z - true) ** 2).mean())
                            acc[str(h)]["persist"].append(((target - true) ** 2).mean())
                            acc[str(h)]["cos"].append(float(Fn.cosine_similarity(torch.tensor(z)[None], torch.tensor(true)[None])))
        out = {}
        for h, d in acc.items():
            out[h] = {k: float(np.mean(v)) for k, v in d.items()}
            out[h]["deltaR2"] = 1 - out[h]["feat"] / out[h]["persist"]
        return out

    vals = rollout(sorted(val_eps))
    target = rollout([383])
    out = dict(
        kind=kind, feature_type=feature_type, latent_dim=int(Z.shape[1]),
        steps=steps, hidden=hidden,
        best_val_mse=float(best), persist_mse=float(persist),
        deltaR2=float(1 - best / persist),
        zero_action_mse=float(mse0), zero_action_deltaR2=float(1 - mse0 / persist),
        action_effect=float(effect),
        action_effect_rel_var=float(effect / ((Yv ** 2).mean().item())),
        val_rollout=vals, target_demo_rollout=target,
        train_time_s=round(time.time() - t0, 1),
    )
    torch.save(dict(model=best_state, zm=zm, zs=zs, pm=pm, ps=ps, am=am, as_=as_), WEIGHTS / f"latent_wm_{kind}_{feature_type}.pt")
    print(json.dumps(out, indent=2), flush=True)
    del X, Y, Xtr, Ytr, Xv, Yv, model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["probe", "predictor", "all"], default="all")
    ap.add_argument("--out", default=str(DATA / "vjepa_analysis_metrics.json"))
    args = ap.parse_args()
    out = {"protocol": "task9 held out; last 20% non-target episodes val; standardized PCA latents"}
    if args.stage in ("probe", "all"):
        probes = {}
        for kind in ["dinov2_global", "vjepa_global"]:
            probes[f"{kind}_raw"] = state_probe(kind, "global")
            probes[f"{kind}_global_pca256"] = state_probe(kind, "global", use_pca=True)
        for kind in ["dinov2_spatial", "vjepa_spatial"]:
            probes[f"{kind}_pca128x2"] = state_probe(kind, "spatial")
        out["state_probes"] = probes
        json.dump(out, open(args.out, "w"), indent=2)
        print("saved", args.out, flush=True)
    if args.stage in ("predictor", "all"):
        if args.stage == "all" and "state_probes" not in out:
            out = json.load(open(args.out))
        preds = {}
        for kind in ["dinov2_global", "vjepa_global"]:
            preds[f"{kind}_pca256"] = predictor(kind, "global")
            json.dump({**out, "predictors": preds}, open(args.out, "w"), indent=2)
        for kind in ["dinov2_spatial", "vjepa_spatial"]:
            preds[f"{kind}_pca128x2"] = predictor(kind, "spatial")
            json.dump({**out, "predictors": preds}, open(args.out, "w"), indent=2)
        print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()

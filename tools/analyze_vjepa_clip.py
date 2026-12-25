"""Action-chunk prediction from V-JEPA 2.1 video-clip features (8 frames at 4 fps)."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

from analyze_vjepa import DATA, get_global_features, split_meta

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)

CLIP = DATA / "vjepa2_1_vitb_goal_clip.npz"
H = 10
WEIGHTS = Path("/mnt/data/wm_robust_vla_weights/vjepa2_1")


def load(cam="global"):
    z = np.load(CLIP)
    meta = np.load(DATA / "visual_feats_goal.npz")
    fe, fw = z["feat_ext_global"], z["feat_wrist_global"]
    if cam == "spatial":
        fe = z["feat_ext_spatial"].reshape(len(fe), -1)
        fw = z["feat_wrist_spatial"].reshape(len(fw), -1)
    F = np.concatenate([fe, fw], 1).astype(np.float32)
    idx = z["idx"]
    return F, idx, z, meta


def build_samples(meta, idx):
    ep = meta["episode"]
    # episode table
    table = []
    for e in np.unique(ep):
        ids = np.where(ep == e)[0]
        table.append((int(e), int(ids[0]), len(ids)))
    pos = np.full(len(ep), -1, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    cur, tgt, cur_pos, tgt_pos = [], [], [], []
    for e, start, L in table:
        for t in range(35, L - 10, 2):
            g = start + t
            gp, tp = pos[g], pos[g + 10]
            if gp >= 0 and tp >= 0:
                cur.append(g)
                tgt.append(g + 10)
                cur_pos.append(gp)
                tgt_pos.append(tp)
    return (np.array(cur), np.array(tgt), np.array(cur_pos), np.array(tgt_pos))


def main(cam="global", k=256, steps=6000, hidden=512):
    Feat, idx, zclip, meta = load(cam)
    ep, task, sp, ac = meta["episode"], meta["task"], meta["proprio"], meta["actions"]
    cur, tgt, cpos, tpos = build_samples(meta, idx)
    pos = np.full(len(ep), -1, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    mask = task[cur] != 9
    eps = np.unique(ep[task != 9])
    val_eps = set(eps[-max(1, len(eps) // 5):].tolist())
    val = (task[cur] != 9) & np.isin(ep[cur], list(val_eps))
    tr = (task[cur] != 9) & ~val
    print(cam, "F", Feat.shape, "clips", len(idx), "samples", len(cur),
          "train", int(tr.sum()), "val", int(val.sum()), flush=True)

    # PCA on all extracted clip features from non-target training episodes
    train_eps = np.unique(ep[cur[tr]])
    fit_mask = (task[idx] != 9) & (np.isin(ep[idx], list(train_eps)))
    fit_ids = np.where(fit_mask)[0][:8000]
    if cam == "global":
        # combined 1536 dims, fit exact covariance on all fitting clips
        X = torch.tensor(Feat[fit_ids], dtype=torch.float32).cuda()
        mean = X.mean(0)
        C = (X - mean).T @ (X - mean) / len(X)
        evals, evecs = torch.linalg.eigh(C)
        comp = evecs[:, torch.argsort(evals, descending=True)[:k]]
        Zall = ((torch.tensor(Feat, dtype=torch.float32).cuda() - mean) @ comp).cpu().numpy()
    else:
        p = PCA(n_components=k, svd_solver="randomized", random_state=0).fit(Feat[fit_ids])
        Zall = p.transform(Feat)
    print("pca done", Zall.shape, flush=True)

    # use only the transition endpoints' features (pos maps clip->feature)
    Z = Zall
    zm, zs = Zall[cpos[tr]].mean(0), Zall[cpos[tr]].std(0) + 1e-4
    Zn = (Zall - zm) / zs
    pm, ps = sp[cur[tr]].mean(0), sp[cur[tr]].std(0) + 1e-4
    pn = (sp - pm) / ps
    am, as_ = ac[cur[tr]].mean(0), ac[cur[tr]].std(0) + 1e-4
    an = (ac - am) / as_
    chunks = an[cur[:, None] + np.arange(H)[None, :]].reshape(len(cur), H * 7)
    X = torch.tensor(np.concatenate([Zn[cpos], pn[cur], chunks], 1), dtype=torch.float32)
    Y = torch.tensor(Zn[tpos] - Zn[cpos], dtype=torch.float32)
    Xtr, Ytr = X[tr].cuda(), Y[tr].cuda()
    Xv, Yv = X[val].cuda(), Y[val].cuda()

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
        loss = F.mse_loss(model(Xtr[ix]), Ytr[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                vl = F.mse_loss(model(Xv), Yv).item()
            if vl < best:
                best = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xv)
        mse = F.mse_loss(pred, Yv).item()
        persist = F.mse_loss(torch.zeros_like(Yv), Yv).item()
        X0 = Xv.clone()
        X0[:, -H * 7:] = 0
        mse0 = F.mse_loss(model(X0), Yv).item()
        effect = (pred - model(X0)).pow(2).mean().item()
    print(cam, "best", round(best, 6), "persist", round(persist, 6),
          "dR2", round(1 - best / persist, 4), "zero", round(1 - mse0 / persist, 4),
          "effect_rel", round(effect / (Yv ** 2).mean().item(), 4), flush=True)

    def rollout(ep_ids, max_chunks=2):
        acc = {str(h): dict(feat=[], persist=[], cos=[]) for h in range(1, max_chunks + 1)}
        with torch.no_grad():
            for e in ep_ids:
                ids = np.where(ep == e)[0]
                if len(ids) < 35 + H * max_chunks + 1:
                    continue
                for t in ids[35:-H * max_chunks]:
                    gp = t - ids[0]
                    if (gp - 35) % 2:
                        continue
                    z = Zn[pos[t]].copy()
                    base = Zn[pos[t]]
                    for h in range(1, max_chunks + 1):
                        ch = an[t + (h - 1) * H:t + h * H].reshape(-1)
                        xx = torch.tensor(np.concatenate([z, pn[t], ch]), dtype=torch.float32)[None].cuda()
                        z = z + model(xx)[0].cpu().numpy()
                        true = Zn[pos[t + h * H]]
                        acc[str(h)]["feat"].append(((z - true) ** 2).mean())
                        acc[str(h)]["persist"].append(((base - true) ** 2).mean())
                        acc[str(h)]["cos"].append(float(F.cosine_similarity(torch.tensor(z)[None], torch.tensor(true)[None])))
        out = {}
        for h, d in acc.items():
            out[h] = {k: float(np.mean(v)) for k, v in d.items()}
            out[h]["deltaR2"] = 1 - out[h]["feat"] / out[h]["persist"]
        return out

    res = dict(
        kind="vjepa_clip", camera_features=cam, latent_dim=k, samples=int(len(cur)),
        train=int(tr.sum()), val=int(val.sum()), best_val_mse=float(best), persist_mse=float(persist),
        deltaR2=float(1 - best / persist), zero_action_mse=float(mse0),
        zero_action_deltaR2=float(1 - mse0 / persist), action_effect=float(effect),
        action_effect_rel_var=float(effect / (Yv ** 2).mean().item()),
        val_rollout=rollout(sorted(val_eps)), target_demo_rollout=rollout([383]),
    )
    torch.save(dict(model=best_state, zm=zm, zs=zs, pm=pm, ps=ps, am=am, as_=as_),
               WEIGHTS / f"latent_wm_vjepa_clip_{cam}.pt")
    print(json.dumps(res, indent=2), flush=True)
    out_path = DATA / "vjepa_clip_metrics.json"
    out = json.load(open(out_path)) if out_path.exists() else {}
    out[cam] = res
    out_path.write_text(json.dumps(out, indent=2))
    return res


if __name__ == "__main__":
    main("global")
    main("spatial")

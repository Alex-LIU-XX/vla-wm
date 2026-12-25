"""Action-chunk (0.5 s) latent prediction: V-JEPA 2.1 vs DINOv2.

The 20 fps one-frame prediction task showed near-zero action sensitivity because
the visual change in 0.05 s is tiny. Here we predict the latent 10 frames (0.5 s)
ahead from the current image latent and the next 10 actions, matching the G0.5
action chunk / V-JEPA 2-AC planning horizon. Features are frozen image latents.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analyze_vjepa import DATA, PATHS, get_global_features, pca_global, split_meta

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)

H = 10
STRIDE = 5


def make_dataset(kind, k=256):
    Feat, meta = get_global_features(kind)
    ep, task, sp, ac = meta["episode"], meta["task"], meta["proprio"], meta["actions"]
    mask, tr, va, te, val_eps = split_meta(ep, task)
    Z, _, _, _ = pca_global(Feat, tr, k=k)
    del Feat
    N = len(ep)
    s0 = np.arange(0, N - H, STRIDE)
    ok = (ep[s0 + H] == ep[s0]) & mask[s0]
    s0 = s0[ok]
    s1 = s0 + H
    val = np.isin(ep[s0], list(val_eps))
    return Z, meta, s0, s1, val, tr, val_eps


def train_one(kind, k=256, steps=6000, hidden=512):
    Z, meta, s0, s1, val, tr, val_eps = make_dataset(kind, k)
    ep, task, sp, ac = meta["episode"], meta["task"], meta["proprio"], meta["actions"]
    print(kind, "Z", Z.shape, "samples", len(s0), "train", (~val).sum(), "val", val.sum(), flush=True)

    # allow per-frame standardization; actions are standardized per element
    zm, zs = Z[tr].mean(0), Z[tr].std(0) + 1e-4
    Zn = (Z - zm) / zs
    pm, ps = sp[tr].mean(0), sp[tr].std(0) + 1e-4
    pn = (sp - pm) / ps
    am, as_ = ac[tr].mean(0), ac[tr].std(0) + 1e-4
    an = (ac - am) / as_
    An = an[s0[:, None] + np.arange(H)[None, :]].reshape(len(s0), H * 7)
    X = torch.tensor(np.concatenate([Zn[s0], pn[s0], An], 1), dtype=torch.float32)
    Y = torch.tensor(Zn[s1] - Zn[s0], dtype=torch.float32)

    Xtr, Ytr = X[~val].cuda(), Y[~val].cuda()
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
        ix = torch.randperm(len(Xv))[:2048]
        effect = (pred[ix] - model(X0[ix])).pow(2).mean().item()
    print(kind, "best", round(best, 6), "persist", round(persist, 6),
          "deltaR2", round(1 - best / persist, 4), "zeroact", round(1 - mse0 / persist, 4),
          "effect_rel", round(effect / (Yv ** 2).mean().item(), 4), flush=True)

    def rollout(ep_ids, max_chunks=4):
        acc = {str(h): dict(feat=[], persist=[], cos=[]) for h in range(1, max_chunks + 1)}
        with torch.no_grad():
            for e in ep_ids:
                ids = np.where(ep == e)[0]
                if len(ids) < H * max_chunks + 1:
                    continue
                for t in ids[:-H * max_chunks]:
                    z = Zn[t].copy()
                    base = Zn[t]
                    for h in range(1, max_chunks + 1):
                        chunk = an[t + (h - 1) * H:t + h * H]
                        xx = torch.tensor(np.concatenate([z, pn[t], chunk.reshape(-1)]), dtype=torch.float32)[None].cuda()
                        z = z + model(xx)[0].cpu().numpy()
                        true = Zn[t + h * H]
                        acc[str(h)]["feat"].append(((z - true) ** 2).mean())
                        acc[str(h)]["persist"].append(((base - true) ** 2).mean())
                        acc[str(h)]["cos"].append(float(F.cosine_similarity(torch.tensor(z)[None], torch.tensor(true)[None])))
        out = {}
        for h, d in acc.items():
            out[h] = {k: float(np.mean(v)) for k, v in d.items()}
            out[h]["deltaR2"] = 1 - out[h]["feat"] / out[h]["persist"]
        return out

    target = rollout([383])
    vals = rollout(sorted(val_eps))
    return dict(
        kind=kind, H=H, stride=STRIDE, latent_dim=k, samples=int(len(s0)),
        train=int((~val).sum()), val=int(val.sum()), best_val_mse=float(best), persist_mse=float(persist),
        deltaR2=float(1 - best / persist), zero_action_mse=float(mse0),
        zero_action_deltaR2=float(1 - mse0 / persist), action_effect=float(effect),
        action_effect_rel_var=float(effect / (Yv ** 2).mean().item()),
        val_rollout=vals, target_demo_rollout=target,
    ), model, dict(zm=zm, zs=zs, pm=pm, ps=ps, am=am, as_=as_)


if __name__ == "__main__":
    out = {}
    for kind in ["dinov2_global", "vjepa_global"]:
        res, model, norm = train_one(kind)
        torch.save(dict(model=model.state_dict(), H=H, **norm),
                   Path("/mnt/data/wm_robust_vla_weights/vjepa2_1") / f"latent_wm_{kind}_h10.pt")
        out[kind] = res
        Path(DATA / "vjepa_horizon_metrics.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(res, indent=2), flush=True)

"""DINOv2 8-frame (4 fps) clip-mean baseline for the V-JEPA clip comparison."""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analyze_vjepa_clip import H, WEIGHTS, build_samples, load

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)


def main(k=256, steps=6000, hidden=512):
    # load only metadata from the V-JEPA clip index file, then DINO frame features
    zclip = np.load("/mnt/data/wm_robust_vla_data/vjepa2_1_vitb_goal_clip.npz")
    idx = zclip["idx"]
    meta = np.load("/mnt/data/wm_robust_vla_data/visual_feats_goal.npz")
    ep, task, sp, ac = meta["episode"], meta["task"], meta["proprio"], meta["actions"]
    Fframe = np.concatenate([meta["feat_ext"], meta["feat_wrist"]], 1).astype(np.float32)
    # mean over the 8 frames at 4 fps ending at each clip endpoint
    Fclip = np.mean(np.stack([Fframe[idx - s] for s in range(0, 36, 5)]), 0).astype(np.float32)
    cur, tgt, cpos, tpos = build_samples(meta, idx)
    val = (task[cur] != 9) & np.isin(ep[cur], list(np.unique(ep[task != 9])[-max(1, len(np.unique(ep[task != 9])) // 5):]))
    tr = (task[cur] != 9) & ~val
    train_eps = np.unique(ep[cur[tr]])
    fit_mask = (task[idx] != 9) & np.isin(ep[idx], train_eps)

    Xall = torch.tensor(Fclip, dtype=torch.float32).cuda()
    Xfit = Xall[torch.tensor(fit_mask, device="cuda")]
    mean = Xfit.mean(0)
    C = (Xfit - mean).T @ (Xfit - mean) / len(Xfit)
    evals, evecs = torch.linalg.eigh(C)
    comp = evecs[:, torch.argsort(evals, descending=True)[:k]]
    Z = ((Xall - mean) @ comp).cpu().numpy()
    zm, zs = Z[cpos[tr]].mean(0), Z[cpos[tr]].std(0) + 1e-4
    Zn = (Z - zm) / zs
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
                nn.Linear(hidden, dout))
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
    with torch.no_grad():
        pred = model(Xv)
        mse = F.mse_loss(pred, Yv).item()
        persist = F.mse_loss(torch.zeros_like(Yv), Yv).item()
        X0 = Xv.clone()
        X0[:, -H * 7:] = 0
        mse0 = F.mse_loss(model(X0), Yv).item()
        effect = (pred - model(X0)).pow(2).mean().item()
    res = dict(kind="dinov2_clip", latent_dim=k, samples=int(len(cur)), train=int(tr.sum()),
               val=int(val.sum()), best_val_mse=float(best), persist_mse=float(persist),
               deltaR2=float(1 - best / persist), zero_action_deltaR2=float(1 - mse0 / persist),
               action_effect_rel_var=float(effect / (Yv ** 2).mean().item()))
    print(json.dumps(res, indent=2), flush=True)
    torch.save(dict(model=best_state, zm=zm, zs=zs, pm=pm, ps=ps, am=am, as_=as_),
               WEIGHTS / "latent_wm_dinov2_clip.pt")
    out_path = "/mnt/data/wm_robust_vla_data/vjepa_clip_metrics.json"
    out = json.load(open(out_path)) if __import__("os").path.exists(out_path) else {}
    out["dinov2_clip"] = res
    open(out_path, "w").write(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the interactive validation viewer for the v3 pure-latent model.

Every validation frame t stores:
  p_k(t) = rollout from frame t-k*L for k action blocks of length L,
  k=0..6, L in {1,8,10,16,24,32}; p0 is the direct current score.
State is *not* an input/output of v3.  For visualization only, a Ridge probe
fit on train latents reads 7D state from z_t and predicted z_{t+kL}.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v3 import ACValuePredictorV3  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
VAL_EPS = list(range(428, 433))
TRAIN_EPS = list(range(383, 428))
L_LIST = [1, 8, 10, 16, 24, 32]
K_MAX = 6
DEV = "cuda"
OUT = ROOT / "results/task9_value_v3_viewer"
TEMPLATE = ROOT / "tools/task9_value_v3_viewer_template.html"


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV3(base).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def probe_features(model, idx, state, feats, batch=32):
    X, Y = [], []
    for i in range(0, len(idx), batch):
        ids = idx[i:i + batch]
        v = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        s = torch.from_numpy(state[ids]).to(DEV).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode(v, s)
            f = model.pool_latent(z).float()
        X.append(f.cpu().numpy()); Y.append(state[ids].astype(float))
    return np.concatenate(X), np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt")
    ap.add_argument("--eval-json", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/eval_seed0_best_all.json")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    valid_next = np.zeros(len(ep), dtype=bool); valid_next[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid_next
    mean = action[tr].mean(0).astype(np.float32)
    std = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    action_norm = (action - mean) / std
    offsets, lengths, ends = {}, {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        offsets[e] = int(ids[0]); lengths[e] = int(len(ids)); ends[e] = int(ids[-1]) + 1
    ends_arr = np.array([ends[int(e)] for e in ep], dtype=np.int64)

    model = load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    val_idx = np.where(np.isin(ep, VAL_EPS))[0]
    train_idx = np.where(np.isin(ep, TRAIN_EPS))[0]

    # State probe (diagnostic only; state is NOT used by the model).
    Xtr, Ytr = probe_features(model, train_idx, state, feats)
    Xva, Yva = probe_features(model, val_idx, state, feats)
    mu = Xtr.mean(0, keepdims=True); sd = np.maximum(Xtr.std(0, keepdims=True), 1e-6)
    ridge = Ridge(alpha=10.0).fit((Xtr - mu) / sd, Ytr)
    probe_pred = ridge.predict((Xva - mu) / sd)
    state_probe_mae = float(np.abs(probe_pred - Yva).mean())
    state_probe_r2 = float(np.mean(r2_score(Yva, probe_pred, multioutput="raw_values")))
    print(f"state probe MAE {state_probe_mae:.5f} R2 {state_probe_r2:.5f}", flush=True)

    def decode_state(z):
        f = model.pool_latent(z).float().cpu().numpy()
        return ridge.predict((f - mu) / sd)

    preds = {str(L): np.full((len(ep), K_MAX + 1), np.nan, np.float32) for L in L_LIST}
    state_preds = {str(L): np.full((len(ep), K_MAX + 1, 7), np.nan, np.float32) for L in L_LIST}

    with torch.no_grad():
        for L in L_LIST:
            for i in range(0, len(val_idx), 32):
                st = val_idx[i:i + 32]
                B = len(st)
                s0 = torch.from_numpy(state[st]).to(DEV).float()
                v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
                lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
                raw_blocks, norm_blocks = [], []
                for k in range(1, K_MAX + 1):
                    raw = torch.zeros(B, 32, 7, dtype=torch.float32)
                    nm = torch.zeros(B, 32, 7, dtype=torch.float32)
                    for j, s in enumerate(st):
                        target = int(s) + k * L
                        if target < ends_arr[s]:
                            lo = s + (k - 1) * L
                            raw[j, :L] = torch.from_numpy(action[lo:lo + L]).float()
                            nm[j, :L] = torch.from_numpy(action_norm[lo:lo + L]).float()
                    raw_blocks.append(raw.to(DEV)); norm_blocks.append(nm.to(DEV))
                with autocast():
                    z0 = model.encode(v0, s0)
                    p0, outs = model.rollout(z0, raw_blocks, norm_blocks, lengths_t)
                p0 = p0.view(-1).float().cpu().numpy()
                p0_state = decode_state(z0)
                out_states = [decode_state(o["latent"]) for o in outs]
                for j, s in enumerate(st):
                    preds[str(L)][s, 0] = p0[j]
                    state_preds[str(L)][s, 0] = p0_state[j]
                    for k in range(1, K_MAX + 1):
                        target = int(s) + k * L
                        if target < ends_arr[s]:
                            preds[str(L)][target, k] = float(outs[k - 1]["value_next"].view(-1)[j])
                            state_preds[str(L)][target, k] = out_states[k - 1][j]
            print("L", L, "done", flush=True)

    eval_json = json.loads(Path(args.eval_json).read_text())
    dense = eval_json["K0"]["dense_current"]
    mae_by_L = {}
    for L in L_LIST:
        rows = {}
        for k in range(K_MAX + 1):
            mask = np.isfinite(preds[str(L)][:, k]) & np.isin(ep, VAL_EPS)
            if mask.any():
                rows[str(k)] = float(np.mean(np.abs(preds[str(L)][mask, k] - progress[mask])))
        mae_by_L[str(L)] = rows

    # K=1 action / latent control and token heatmaps.
    AC_VARIANTS = ("correct", "opposite", "random")
    LATENT_VARIANTS = ("current", "correct", "opposite", "random")
    ac_values = {str(L): np.full((len(ep), len(AC_VARIANTS)), np.nan, np.float32) for L in L_LIST}
    latent_maps = {str(L): np.zeros((len(ep), len(LATENT_VARIANTS), 256), np.uint8) for L in L_LIST}
    latent_scales = {str(L): np.full(len(ep), np.nan, np.float32) for L in L_LIST}
    latent_gaps = {str(L): np.full((len(ep), len(LATENT_VARIANTS)), np.nan, np.float32) for L in L_LIST}
    ac_metrics = {}
    with torch.no_grad():
        for L in L_LIST:
            starts = val_idx[(val_idx + L) < ends_arr[val_idx]]
            n = len(starts)
            if n == 0:
                continue
            rng = np.random.default_rng(L)
            pool = starts
            rec = {v: {"p": [], "latent_l1": []} for v in AC_VARIANTS}
            true_rec = []
            latent_shift = {v: [] for v in AC_VARIANTS if v != "correct"}
            for i in range(0, n, 32):
                st = starts[i:i + 32]
                B = len(st)
                targets = st + L
                s0 = torch.from_numpy(state[st]).to(DEV).float()
                v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
                vt = torch.from_numpy(np.asarray(feats[targets])).to(DEV).float()
                st_true = torch.from_numpy(state[targets]).to(DEV).float()
                lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
                raw_true = torch.zeros(B, 32, 7, device=DEV); nm_true = torch.zeros(B, 32, 7, device=DEV)
                raw_rand = torch.zeros(B, 32, 7, device=DEV); nm_rand = torch.zeros(B, 32, 7, device=DEV)
                for j, s in enumerate(st):
                    raw_true[j, :L] = torch.from_numpy(action[s:s + L]).float().to(DEV)
                    nm_true[j, :L] = torch.from_numpy(action_norm[s:s + L]).float().to(DEV)
                    r = int(pool[rng.integers(0, len(pool))])
                    if len(pool) > 1:
                        while r == int(s):
                            r = int(pool[rng.integers(0, len(pool))])
                    raw_rand[j, :L] = torch.from_numpy(action[r:r + L]).float().to(DEV)
                    nm_rand[j, :L] = torch.from_numpy(action_norm[r:r + L]).float().to(DEV)
                blocks = {"correct": (raw_true, nm_true), "opposite": (-raw_true, -nm_true), "random": (raw_rand, nm_rand)}
                with autocast():
                    z0 = model.encode(v0, s0)
                    zt = model.encode(vt, st_true)
                    z0_cpu = z0.float().cpu()
                    zt_cpu = zt.float().cpu()
                    batch_z = {}
                    for v in AC_VARIANTS:
                        raw, nm = blocks[v]
                        _, outs = model.rollout(z0, [raw], [nm], lengths_t)
                        p1 = outs[0]["value_next"].view(-1).float().cpu().numpy()
                        z = outs[0]["latent"].float().cpu()
                        batch_z[v] = z
                        for j, target in enumerate(targets):
                            ac_values[str(L)][int(target), AC_VARIANTS.index(v)] = p1[j]
                        rec[v]["p"].extend(p1.tolist())
                        rec[v]["latent_l1"].extend((z - zt_cpu).abs().mean(dim=(1, 2)).numpy().tolist())
                true_rec.extend(progress[targets].astype(float).tolist())
                for v in latent_shift:
                    latent_shift[v].append((batch_z["correct"] - batch_z[v]).abs().mean(dim=(1, 2)).numpy())
                token_maps = {"current": (z0_cpu - zt_cpu).abs().mean(dim=2).numpy()}
                for v in AC_VARIANTS:
                    token_maps[v] = (batch_z[v] - zt_cpu).abs().mean(dim=2).numpy()
                for j, s in enumerate(st):
                    maps = np.stack([token_maps[v][j] for v in LATENT_VARIANTS]).astype(np.float32)
                    scale = float(maps.max())
                    if scale < 1e-8:
                        scale = 1e-8
                    q = np.rint(np.clip(maps / scale, 0.0, 1.0) * 255.0).astype(np.uint8)
                    latent_maps[str(L)][int(s)] = q
                    latent_scales[str(L)][int(s)] = scale
                    latent_gaps[str(L)][int(s)] = maps.mean(1)
            p = {v: np.asarray(rec[v]["p"]) for v in AC_VARIANTS}
            true = np.asarray(true_rec)
            acro = {"n": int(n), "variants": {}, "sensitivity": {}}
            for v in AC_VARIANTS:
                acro["variants"][v] = {
                    "p1_mae": float(np.mean(np.abs(p[v] - true))),
                    "p1_mean": float(np.mean(p[v])),
                    "latent_l1": float(np.mean(rec[v]["latent_l1"])),
                }
            for v in latent_shift:
                acro["sensitivity"][v] = {
                    "p_abs": float(np.mean(np.abs(p[v] - p["correct"]))),
                    "p_signed": float(np.mean(p[v] - p["correct"])),
                    "latent_shift": float(np.mean(np.concatenate(latent_shift[v]))),
                    "frac_correct_better": float(np.mean(np.abs(p["correct"] - true) < np.abs(p[v] - true))),
                }
            ac_metrics[str(L)] = acro
            mask = np.isfinite(ac_values[str(L)][:, 0]) & np.isfinite(preds[str(L)][:, 1])
            if mask.any():
                diff = float(np.abs(ac_values[str(L)][mask, 0] - preds[str(L)][mask, 1]).max())
                print(f"L {L} action-test correct p1 vs viewer p1 max diff {diff:.2e}", flush=True)
            print("action test L", L, "done", flush=True)

    episodes = []
    for e in VAL_EPS:
        o, n = offsets[e], lengths[e]
        episodes.append({"id": int(e), "offset": int(o), "length": int(n),
                         "video": f"episodes/ep{e}.mp4", "video_webm": f"episodes/ep{e}.webm"})
        for ext in ("mp4", "webm"):
            src = ROOT / "results/yuheng_reward_viewer/episodes" / f"ep{e}.{ext}"
            dst = out / "episodes" / f"ep{e}.{ext}"
            if src.exists() and (not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime):
                shutil.copy2(src, dst)

    fi = []
    for e in VAL_EPS:
        fi.extend(list(range(lengths[e])))

    data = {
        "title": "Task 9 v3 · 纯 latent 每帧多步转移预测",
        "task": "turn on the stove",
        "fps": 20,
        "K": K_MAX,
        "L_options": L_LIST,
        "default_L": 1,
        "episodes": episodes,
        "frame_episode": ep[val_idx].astype(int).tolist(),
        "frame_index": fi,
        "true_progress": progress[val_idx].astype(float).tolist(),
        "state_dim_names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        "state_true": state[val_idx].astype(float).tolist(),
        "state_pred": {str(L): [[[None if not np.isfinite(x) else float(x) for x in dim]
                                  for dim in row] for row in state_preds[str(L)][val_idx]]
                        for L in L_LIST},
        "preds": {str(L): [[None if not np.isfinite(x) else float(x) for x in row]
                           for row in preds[str(L)][val_idx]] for L in L_LIST},
        "metrics": {
            "dense_p0_mae": dense["mae"], "dense_p0_pearson": dense["pearson"],
            "dense_p0_spearman": dense["spearman"], "mae_by_L_k": mae_by_L,
            "state_probe_r2": state_probe_r2, "state_probe_mae": state_probe_mae,
        },
        "action_test": {
            "variants": list(AC_VARIANTS),
            "values": {str(L): [[None if not np.isfinite(x) else float(x) for x in row]
                                 for row in ac_values[str(L)][val_idx]] for L in L_LIST},
            "metrics": ac_metrics,
            "definition": {"correct": "true length-L DROID action block",
                           "opposite": "elementwise negation -a of the true block",
                           "random": "length-L block sampled from another validation window", "K": 1},
        },
        "latent_test": {
            "variants": list(LATENT_VARIANTS),
            "shape": [16, 16],
            "values": {str(L): [[None if not np.isfinite(x) else float(x) for x in row]
                                 for row in latent_gaps[str(L)][val_idx]] for L in L_LIST},
            "maps": {str(L): [None if not np.isfinite(latent_scales[str(L)][i]) else
                               base64.b64encode(latent_maps[str(L)][i].tobytes()).decode("ascii")
                               for i in val_idx] for L in L_LIST},
            "scale": {str(L): [None if not np.isfinite(latent_scales[str(L)][i]) else float(latent_scales[str(L)][i])
                               for i in val_idx] for L in L_LIST},
            "note": "start-aligned K=1: current latent z_s and action-conditioned z_{s+L}, compared with true z_{s+L}.",
        },
        "frame_global": val_idx.astype(int).tolist(),
        "note": "v3 pure latent: z_t fuses image+state; process head reads z only; transition is z+action->z. L=1 and L=8 are outside train range L=10..32.",
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (out / "data.json").write_text(payload)
    html = TEMPLATE.read_text().replace("__DATA_JSON__", payload)
    (out / "index.html").write_text(html)
    (out / "README.md").write_text(f"""# Task 9 v3 纯 latent viewer

直接打开 [`index.html`](index.html)；或使用支持 Range 的本地服务：

```bash
cd /root/workspace/wm_robust_vla
bash scripts/serve_task9_v3_viewer.sh 8766
# http://127.0.0.1:8766/
```

- 验证集：episode 428–432，共 445 帧。
- 曲线/表格：p0（当前 latent 直接打分）与 p1..p6（从 `t-k*L` 开始连续 k 段 action block 转移到当前）；
- state 坐标轴不是模型输入，而是从 latent 的线性 Ridge probe 读出（诊断用；v3 的 process/transition 不读显式 state）。
- 动作扰动和 latent 差距：correct / opposite / random 的 p1、latent L1、当前帧 16×16 token 误差热图。
- L 可选 1 / 8 / 10 / 16 / 24 / 32；L=1、L=8 均在 v3 训练范围 L=10..32 之外。
- 模型：`task9_vjepa_value_v3_seed0_best.pt`；源数据：`/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/`。
""")
    print("wrote", out / "index.html", flush=True)
    print("mae_by_L", json.dumps(mae_by_L, indent=2), flush=True)


if __name__ == "__main__":
    main()

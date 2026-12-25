#!/usr/bin/env python3
"""Build the interactive validation viewer for the v2 deterministic-state model.

For every validation frame t, store predictions:
  p_k(t) = rollout from frame t-k*L for k action blocks of length L,
  k = 0..6, L in {1,8,10,16,24,32}; p_0 is the direct current score.
L=1 and L=8 are outside the v2 training range L=10..32.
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

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.models.ac_value_predictor_v2 import ACValuePredictorV2  # noqa: E402
import evaluate_task9_vjepa_value_v2 as E2  # noqa: E402

DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
VAL_EPS = list(range(428, 433))
TRAIN_EPS = list(range(383, 428))
L_LIST = [1, 8, 10, 16, 24, 32]
K_MAX = 6
DEV = "cuda"
OUT = ROOT / "results/task9_value_v2_viewer"
TEMPLATE = ROOT / "tools/task9_value_v2_viewer_template.html"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v2/task9_vjepa_value_v2_seed0_best.pt")
    ap.add_argument("--eval-json", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v2/eval_seed0_best_all.json")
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

    model = E2.load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    preds = {str(L): np.full((len(ep), K_MAX + 1), np.nan, np.float32) for L in L_LIST}
    state_preds = {str(L): np.full((len(ep), K_MAX + 1, 7), np.nan, np.float32) for L in L_LIST}
    val_idx = np.where(np.isin(ep, VAL_EPS))[0]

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
                    p0, outs = model.rollout(v0, s0, raw_blocks, norm_blocks, lengths_t)
                p0 = p0.view(-1).float().cpu().numpy()
                for j, s in enumerate(st):
                    preds[str(L)][s, 0] = p0[j]
                    state_preds[str(L)][s, 0] = state[s]
                    for k in range(1, K_MAX + 1):
                        target = int(s) + k * L
                        if target < ends_arr[s]:
                            preds[str(L)][target, k] = float(outs[k - 1]["value_next"].view(-1)[j])
                            state_preds[str(L)][target, k] = outs[k - 1]["state"][j].float().cpu().numpy()
            print("L", L, "done", flush=True)

    # summary metrics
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

    state_closure_max = 0.0
    for L in L_LIST:
        a = state_preds[str(L)][val_idx]
        b = state[val_idx][:, None, :]
        ok = np.isfinite(a)
        if ok.any():
            state_closure_max = max(state_closure_max, float(np.abs(a[ok] - np.broadcast_to(b, a.shape)[ok]).max()))

    # ------------------------------------------------------------------
    # K=1 action-perturbation test: correct vs opposite vs random block.
    # The random block is a length-L block sampled from another validation
    # window.  Per-L RNG seeds keep this reproducible and aligned with
    # tools/eval_task9_action_perturbation_v2.py.
    # ------------------------------------------------------------------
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
            rec = {v: {"p": [], "visual_l1": [], "state_err": []} for v in AC_VARIANTS}
            true_rec = []
            visual_shift = {v: [] for v in AC_VARIANTS if v != "correct"}
            for i in range(0, n, 32):
                st = starts[i:i + 32]
                B = len(st)
                targets = st + L
                s0 = torch.from_numpy(state[st]).to(DEV).float()
                v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
                vt = F.layer_norm(torch.from_numpy(np.asarray(feats[targets])).to(DEV).float(), (1408,))
                vt_cpu = vt.cpu()
                v0_norm = F.layer_norm(v0, (1408,)).cpu()
                s1_true = torch.from_numpy(state[targets]).to(DEV).float()
                lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
                raw_true = torch.zeros(B, 32, 7, device=DEV)
                nm_true = torch.zeros(B, 32, 7, device=DEV)
                raw_rand = torch.zeros(B, 32, 7, device=DEV)
                nm_rand = torch.zeros(B, 32, 7, device=DEV)
                for j, s in enumerate(st):
                    raw_true[j, :L] = torch.from_numpy(action[s:s + L]).float().to(DEV)
                    nm_true[j, :L] = torch.from_numpy(action_norm[s:s + L]).float().to(DEV)
                    r = int(pool[rng.integers(0, len(pool))])
                    if len(pool) > 1:
                        while r == int(s):
                            r = int(pool[rng.integers(0, len(pool))])
                    raw_rand[j, :L] = torch.from_numpy(action[r:r + L]).float().to(DEV)
                    nm_rand[j, :L] = torch.from_numpy(action_norm[r:r + L]).float().to(DEV)
                blocks = {
                    "correct": (raw_true, nm_true),
                    "opposite": (-raw_true, -nm_true),
                    "random": (raw_rand, nm_rand),
                }
                batch_vis = {}
                for v in AC_VARIANTS:
                    raw, nm = blocks[v]
                    with autocast():
                        _, outs = model.rollout(v0, s0, [raw], [nm], lengths_t)
                    p1 = outs[0]["value_next"].view(-1).float().cpu().numpy()
                    visual = outs[0]["visual"].float().cpu()
                    state_pred = outs[0]["state"].float().cpu()
                    for j, target in enumerate(targets):
                        ac_values[str(L)][int(target), AC_VARIANTS.index(v)] = p1[j]
                    rec[v]["p"].extend(p1.tolist())
                    rec[v]["visual_l1"].extend((visual - vt_cpu).abs().mean(dim=(1, 2)).numpy().tolist())
                    rec[v]["state_err"].extend((state_pred - s1_true.cpu()).abs().mean(1).numpy().tolist())
                    batch_vis[v] = visual
                true_rec.extend(progress[targets].astype(float).tolist())
                for v in visual_shift:
                    visual_shift[v].append((batch_vis["correct"] - batch_vis[v]).abs().mean(dim=(1, 2)).numpy())
                # Start-aligned token maps: current latent (no action) and the
                # three action-conditioned next-latent predictions vs true s+L.
                token_maps = {"current": (v0_norm - vt_cpu).abs().mean(dim=2).numpy()}
                for v in AC_VARIANTS:
                    token_maps[v] = (batch_vis[v] - vt_cpu).abs().mean(dim=2).numpy()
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
                    "visual_l1": float(np.mean(rec[v]["visual_l1"])),
                    "state_err": float(np.mean(rec[v]["state_err"])),
                }
            for v in visual_shift:
                acro["sensitivity"][v] = {
                    "p_abs": float(np.mean(np.abs(p[v] - p["correct"]))),
                    "p_signed": float(np.mean(p[v] - p["correct"])),
                    "visual_shift": float(np.mean(np.concatenate(visual_shift[v]))),
                    "frac_correct_better": float(np.mean(np.abs(p["correct"] - true) < np.abs(p[v] - true))),
                }
            ac_metrics[str(L)] = acro
            # Consistency with the correct p1 in preds.
            mask = np.isfinite(ac_values[str(L)][:, 0]) & np.isfinite(preds[str(L)][:, 1])
            if mask.any():
                diff = float(np.abs(ac_values[str(L)][mask, 0] - preds[str(L)][mask, 1]).max())
                print(f"L {L} action-test correct p1 vs viewer p1 max diff {diff:.2e}", flush=True)
            print("action test L", L, "done", flush=True)

    episodes = []
    for e in VAL_EPS:
        o, n = offsets[e], lengths[e]
        episodes.append({
            "id": int(e), "offset": int(o), "length": int(n),
            "video": f"episodes/ep{e}.mp4", "video_webm": f"episodes/ep{e}.webm",
        })
        for ext in ("mp4", "webm"):
            src = ROOT / "results/yuheng_reward_viewer/episodes" / f"ep{e}.{ext}"
            dst = out / "episodes" / f"ep{e}.{ext}"
            if src.exists() and (not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime):
                shutil.copy2(src, dst)

    data = {
        "title": "Task 9 v2 · 每帧多步转移预测",
        "task": "turn on the stove",
        "fps": 20,
        "K": K_MAX,
        "L_options": L_LIST,
        "default_L": 1,
        "episodes": episodes,
        "frame_episode": ep[val_idx].astype(int).tolist(),
        "frame_index": (np.arange(len(val_idx)) - 0).astype(int).tolist(),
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
            "state_closure_max": state_closure_max,
        },
        "action_test": {
            "variants": list(AC_VARIANTS),
            "values": {str(L): [[None if not np.isfinite(x) else float(x) for x in row]
                                 for row in ac_values[str(L)][val_idx]] for L in L_LIST},
            "metrics": ac_metrics,
            "definition": {
                "correct": "true length-L DROID action block",
                "opposite": "elementwise negation -a of the true block",
                "random": "length-L block sampled from another validation window",
                "K": 1,
            },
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
            "note": "start-aligned K=1: current latent at s (no action) and predictions from s with action block length L, compared with true latent at s+L.",
        },
        "frame_global": val_idx.astype(int).tolist(),
        "note": "L=1 and L=8 are outside the v2 training range L=10..32; p_k(t) uses k blocks starting at t-kL.",
    }
    # frame_index should be within-episode; recompute from offsets
    fi = []
    for e in VAL_EPS:
        fi.extend(list(range(lengths[e])))
    data["frame_index"] = fi

    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (out / "data.json").write_text(payload)
    html = TEMPLATE.read_text().replace("__DATA_JSON__", payload)
    (out / "index.html").write_text(html)
    (out / "README.md").write_text(f"""# Task 9 v2 逐帧转移预测 viewer

直接打开 [`index.html`](index.html)；或使用支持 Range 的本地服务（视频拖动更可靠）：

```bash
cd /root/workspace/wm_robust_vla
bash scripts/serve_task9_v2_viewer.sh 8766
# 打开 http://127.0.0.1:8766/
```

- 验证集：episode 428–432，共 445 帧。
- 每帧显示 p0（当前帧直接打分）以及 p1..p6：从 `t-k*L` 开始，连续 k 个 action block 转移到 t 的预测。
- 页面下方有 **state 坐标轴**：7D state（x/y/z/roll/pitch/yaw/gripper）的真实值与 p0..p6 的确定性积分预测，可切换维度与线；state 是精确积分，没有独立预测 head，因此预测与真实重合（数值误差 < 4e-6）。
- 最下方有 **动作扰动测试**（K=1）：correct、逐元素取反 opposite、来自另一验证窗口的 random 动作块；显示 p1 曲线、p1 MAE / mean p1 / visual L1 / |Δp| / |Δv| 汇总表。完整 32 个 L 的结果和结论见 `../../docs/创新点/Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md`。
- 另有 **latent 差距** 区域：当前帧 s → 目标 s+L，比较 current（无动作）/ correct / opposite / random 的下一 latent 与真实 latent 的 L1；包含时间曲线和当前帧 16×16 token 误差热图（颜色越深误差越大，四图共用一个当前帧色标）。
- L 可选 1 / 8 / 10 / 16 / 24 / 32。**默认 L=1 是逐帧诊断；L=8 是短块诊断；v2 训练使用 L=10..32，所以 L=1 和 L=8 都是训练外分布。**
- 真实 progress 来自 `yuheng_progress_task9_20hz.npz`。
- 模型：`task9_vjepa_value_v2_seed0_best.pt`；源数据：`/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/`。
- 数据/预测快照：`data.json`；视频：`episodes/`。
""")
    print("wrote", out / "index.html")
    print("dense", dense)
    print("mae_by_L", json.dumps(mae_by_L, indent=2))


if __name__ == "__main__":
    main()

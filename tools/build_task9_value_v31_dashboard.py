#!/usr/bin/env python3
"""Build the Task-9 v3.1 HTML results dashboard (Plotly + branch gallery)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path("/root/workspace/vla-wm")
RES = ROOT / "results"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
RAW = DATA / "raw"
WEIGHTS = Path("/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31")
DOCS = ROOT / "docs/创新点"
OUT = RES / "task9_value_v31_dashboard"
ASSETS = OUT / "assets"
FIGS = ASSETS / "figs"
GAL = ASSETS / "branch_gallery"

MODELS = [
    {"id": "v3", "label": "v3 baseline", "tag": "v3", "eval": "task9_value_v3/eval_seed0_best_all.json",
     "action": "task9_value_v3/action_control_seed0_best.json", "branch": "task9_value_v31_branch_v3.json",
     "random": "task9_value_v31_random_v3.json", "color": "#98a2b3"},
    {"id": "A", "label": "A 算法修正", "tag": "algo", "eval": "task9_value_v31/eval_algo_all.json",
     "action": "task9_value_v31/action_control_algo.json", "branch": "task9_value_v31/branch_algo.json",
     "random": "task9_value_v31/random_algo.json", "color": "#2563eb"},
    {"id": "B", "label": "B 随机数据", "tag": "rand", "eval": "task9_value_v31/eval_rand_all.json",
     "action": "task9_value_v31/action_control_rand.json", "branch": "task9_value_v31/branch_rand.json",
     "random": "task9_value_v31/random_rand.json", "color": "#0e9384"},
    {"id": "C", "label": "C 反事实数据", "tag": "cf", "eval": "task9_value_v31/eval_cf_all.json",
     "action": "task9_value_v31/action_control_cf.json", "branch": "task9_value_v31/branch_cf.json",
     "random": "task9_value_v31/random_cf.json", "color": "#dc2626"},
    {"id": "C2", "label": "C2 dev-weight", "tag": "cfdev", "eval": "task9_value_v31/eval_cfdev_all.json",
     "action": "task9_value_v31/action_control_cfdev.json", "branch": "task9_value_v31/branch_cfdev.json",
     "random": "task9_value_v31/random_cfdev.json", "color": "#d97706"},
    {"id": "C3", "label": "C3 scalar adapter", "tag": "cfadapter", "eval": "task9_value_v31/eval_cfadapter_all.json",
     "action": "task9_value_v31/action_control_cfadapter.json", "branch": "task9_value_v31/branch_cfadapter.json",
     "random": "task9_value_v31/random_cfadapter.json", "color": "#7c3aed"},
    {"id": "C4", "label": "C4 channel adapter", "tag": "cfchannel", "eval": "task9_value_v31/eval_cfchannel_all.json",
     "action": "task9_value_v31/action_control_cfchannel.json", "branch": "task9_value_v31/branch_cfchannel.json",
     "random": "task9_value_v31/random_cfchannel.json", "color": "#16a34a"},
    {"id": "C6", "label": "C6 centered dev-only", "tag": "cfcentered", "eval": "task9_value_v31/eval_cfcentered_all.json",
     "action": "task9_value_v31/action_control_cfcentered.json", "branch": "task9_value_v31/branch_cfcentered.json",
     "random": "task9_value_v31/random_cfcentered.json", "color": "#b45309"},
]
MODEL_BY_ID = {m["id"]: m for m in MODELS}
TABLE_ORDER = ["v3", "A", "B", "C", "C2", "C3", "C4", "C6"]

RUNS = [
    {"id": "A", "label": "A 算法修正", "run": "task9_vjepa_value_v31_algo_seed0", "color": "#2563eb"},
    {"id": "B", "label": "B 随机数据", "run": "task9_vjepa_value_v31_rand_seed0", "color": "#0e9384"},
    {"id": "C", "label": "C 反事实数据", "run": "task9_vjepa_value_v31_cf_seed0", "color": "#dc2626"},
    {"id": "C2", "label": "C2 dev-weight", "run": "task9_vjepa_value_v31_cf_dev_seed0", "color": "#d97706"},
    {"id": "C3", "label": "C3 scalar adapter", "run": "task9_vjepa_value_v31_cf_adapter_seed0", "color": "#7c3aed"},
    {"id": "C4", "label": "C4 channel adapter", "run": "task9_vjepa_value_v31_cf_channel_seed0", "color": "#16a34a"},
    {"id": "C6", "label": "C6 centered dev-only", "run": "task9_vjepa_value_v31_cf_centered_dev_seed0", "color": "#b45309"},
]

LOSS_TAGS = [("A", "algo"), ("B", "rand"), ("C", "cf"), ("C2", "cfdev"), ("C3", "cfadapter"),
             ("C4", "cfchannel"), ("C6", "cfcentered")]
VAL_DETAIL_TAGS = [("B", "rand"), ("C", "cf"), ("C2", "cfdev"), ("C3", "cfadapter"),
                   ("C4", "cfchannel"), ("C6", "cfcentered")]
KEY_FINDINGS = [
    ("A · 算法修正", "在原始 45 条 demo 上，分解 latent + action ranking + state readout + token FiLM 把 dense p0 从 0.0559 降到 0.0511，K1 latent 从 0.1132 降到 0.0770；但 branch token-dev 匹配仍是 1/3。", "#2563eb"),
    ("B / C · 数据", "随机机械臂数据让 held-out 随机轨迹 K1 L32 从 v3 的 0.2242 降到 0.0842（persistence 0.1546）；真实反事实分支把 full/mean 匹配推到 0.941/0.962，correct latent L1 降到 0.062。", "#dc2626"),
    ("C6 · 剩余问题", "dev 加权、scalar/channel adapter 对 dev 只到 0.336–0.344；centered dev adapter 把它推到 0.365，同时保住 full/mean 0.970/0.978。token-deviation 动作区分仍是开放问题。", "#b45309"),
]


def load_json(p):
    return json.loads(Path(p).read_text())


def load_val(run):
    p = WEIGHTS / f"{run}_val.jsonl"
    return [json.loads(l) for l in open(p) if l.strip()]


def read_metric(mid, key, default=None):
    m = MODEL_BY_ID[mid]
    p = RES / m[key]
    if not p.exists():
        return default
    return load_json(p)


def fig_html(fig, height=360):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=20, t=42, b=45),
        font=dict(family='ui-sans-serif, system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif', size=11, color="#344054"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        legend=dict(font=dict(size=10), orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False, "responsive": True})


def k_metrics_fig():
    ids = TABLE_ORDER
    fig = make_subplots(rows=1, cols=2, subplot_titles=("K-step progress MAE", "K-step latent L1"))
    for mid in ids:
        m = MODEL_BY_ID[mid]
        ev = read_metric(mid, "eval")
        if not ev:
            continue
        Ks = list(range(1, 7))
        p = [ev["K"][str(k)]["steps"][str(k)]["progress"]["mae"] for k in Ks]
        l1 = [ev["K"][str(k)]["steps"][str(k)]["latent"]["l1"] for k in Ks]
        c = m["color"]
        fig.add_trace(go.Scatter(x=Ks, y=p, mode="lines+markers", name=m["label"], line=dict(color=c), marker=dict(size=4)), row=1, col=1)
        fig.add_trace(go.Scatter(x=Ks, y=l1, mode="lines+markers", name=m["label"], line=dict(color=c), showlegend=False, marker=dict(size=4)), row=1, col=2)
    ev = read_metric("v3", "eval")
    if ev:
        Ks = list(range(1, 7))
        pers = [ev["K"][str(k)]["steps"][str(k)]["latent"]["persist_l1"] for k in Ks]
        fig.add_trace(go.Scatter(x=Ks, y=pers, mode="lines+markers", name="persistence", line=dict(color="#98a2b3", dash="dash"), marker=dict(size=4)), row=1, col=2)
    fig.update_xaxes(dtick=1, title_text="K")
    fig.update_yaxes(title_text="MAE", row=1, col=1)
    fig.update_yaxes(title_text="L1", row=1, col=2)
    return fig_html(fig, height=380)


def random_fig():
    fig = go.Figure()
    for mid in TABLE_ORDER:
        m = MODEL_BY_ID[mid]
        r = read_metric(mid, "random")
        if not r:
            continue
        Ls = ["10", "16", "24", "32"]
        fig.add_trace(go.Scatter(x=[int(x) for x in Ls], y=[r["per_l"][x]["K1_l1"] for x in Ls],
                                 mode="lines+markers", name=m["label"], line=dict(color=m["color"]), marker=dict(size=5)))
    rv3 = read_metric("v3", "random")
    if rv3:
        Ls = ["10", "16", "24", "32"]
        fig.add_trace(go.Scatter(x=[int(x) for x in Ls], y=[rv3["per_l"][x]["persist_l1"] for x in Ls],
                                 mode="lines+markers", name="persistence", line=dict(color="#98a2b3", dash="dash"), marker=dict(size=4)))
    fig.update_xaxes(title_text="L", dtick=2)
    fig.update_yaxes(title_text="K=1 latent L1")
    return fig_html(fig, height=360)


def val_core_fig():
    fig = go.Figure()
    for rid in ["A", "B", "C"]:
        run = next(r for r in RUNS if r["id"] == rid)
        rs = load_val(run["run"])
        fig.add_trace(go.Scatter(x=[r["step"] for r in rs], y=[r["val"].get("mean_core") for r in rs],
                                 mode="lines+markers", name=run["label"], line=dict(color=run["color"]), marker=dict(size=3)))
    fig.update_xaxes(title_text="step")
    fig.update_yaxes(title_text="val mean core")
    return fig_html(fig, height=350)


def branch_track_fig():
    runs = [r for r in RUNS if r["id"] in ("B", "C", "C2", "C3", "C4", "C6")]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("branch full match", "branch token-dev match"))
    for run in runs:
        rs = load_val(run["run"])
        steps = [r["step"] for r in rs]
        full = [r["val"].get("branch", {}).get("match_full") for r in rs]
        dev = [r["val"].get("branch", {}).get("match_dev") for r in rs]
        fig.add_trace(go.Scatter(x=steps, y=full, mode="lines+markers", name=run["label"], line=dict(color=run["color"]), marker=dict(size=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=steps, y=dev, mode="lines+markers", name=run["label"], line=dict(color=run["color"]), showlegend=False, marker=dict(size=3)), row=1, col=2)
    fig.add_hline(y=1 / 3, line=dict(color="#98a2b3", dash="dash"), row=1, col=2)
    fig.update_xaxes(title_text="step")
    fig.update_yaxes(title_text="match", row=1, col=1)
    fig.update_yaxes(range=[0.30, 0.47], title_text="match", row=1, col=2)
    return fig_html(fig, height=360)


def action_fig(mid):
    m = MODEL_BY_ID[mid]
    a = read_metric(mid, "action")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("p1 MAE", "latent L1"))
    Ls = list(range(10, 33))
    colors = {"correct": "#2563eb", "opposite": "#dc2626", "random": "#d97706"}
    for v in ("correct", "opposite", "random"):
        p = [a["per_l"][str(L)]["variants"][v]["p1_mae"] for L in Ls]
        l1 = [a["per_l"][str(L)]["variants"][v]["latent_l1"] for L in Ls]
        fig.add_trace(go.Scatter(x=Ls, y=p, mode="lines+markers", name=v, line=dict(color=colors[v]), marker=dict(size=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=Ls, y=l1, mode="lines+markers", name=v, line=dict(color=colors[v]), showlegend=False, marker=dict(size=3)), row=1, col=2)
    fig.update_xaxes(title_text="L")
    fig.update_yaxes(title_text="MAE", row=1, col=1)
    fig.update_yaxes(title_text="L1", row=1, col=2)
    return fig_html(fig, height=340)


def branch_fig(mid):
    m = MODEL_BY_ID[mid]
    b = read_metric(mid, "branch")
    per = b["per_l"]
    Ls = sorted(int(k) for k in per)
    fig = make_subplots(rows=1, cols=3, subplot_titles=("target match", "latent L1 (own target)", "token-dev L1 (own target)"))
    fig.add_trace(go.Scatter(x=Ls, y=[per[str(L)]["match_full"] for L in Ls], mode="lines+markers", name="full", line=dict(color="#2563eb"), marker=dict(size=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=Ls, y=[per[str(L)]["match_dev"] for L in Ls], mode="lines+markers", name="dev", line=dict(color="#dc2626"), marker=dict(size=3)), row=1, col=1)
    fig.add_hline(y=1 / 3, line=dict(color="#98a2b3", dash="dash"), row=1, col=1)
    colors = {"correct": "#2563eb", "opposite": "#dc2626", "random": "#d97706"}
    for v in ("correct", "opposite", "random"):
        fig.add_trace(go.Scatter(x=Ls, y=[per[str(L)]["latent_l1"][v] for L in Ls], mode="lines+markers", name=v, line=dict(color=colors[v]), marker=dict(size=3)), row=1, col=2)
        fig.add_trace(go.Scatter(x=Ls, y=[per[str(L)]["latent_dev"][v] for L in Ls], mode="lines+markers", name=v, line=dict(color=colors[v]), showlegend=False, marker=dict(size=3)), row=1, col=3)
    fig.update_xaxes(title_text="L")
    fig.update_yaxes(title_text="match", row=1, col=1)
    fig.update_yaxes(title_text="L1", row=1, col=2)
    fig.update_yaxes(title_text="L1", row=1, col=3)
    return fig_html(fig, height=340)


def copy_assets():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    GAL.mkdir(parents=True, exist_ok=True)
    # plotly js
    js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    shutil.copy2(js, ASSETS / "plotly.min.js")
    # reports + their figures (self-contained links inside the dashboard)
    reports = OUT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for fn in [
        "Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md",
        "Task9_VJEPA_AR_Value_v31_算法修正实验.md",
        "Task9_VJEPA_AR_Value_v31_随机数据实验.md",
        "Task9_VJEPA_AR_Value_v31_反事实数据实验.md",
        "Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md",
        "Task9_VJEPA_AR_Value_v31_总结.md",
        "Task9_G05_动作打分实验.md",
        "Task9_G05_动作打分_500点扩展验证.md",
        "Task9_G05_动作接口实验.md",
        "Task9_G05_闭环MPC实验.md",
        "Task9_VJEPA_AR_Value_v32_raw_action实验.md",
        "Task9_VJEPA_AR_Value_v32_raw_scratch实验.md",
        "Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md",
        "Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md",
        "Task9_VJEPA_AR_Value_v33_scale实验报告.md",
    ]:
        src = DOCS / fn
        if src.exists():
            shutil.copy2(src, reports / fn)
    for src, name in [
        (ROOT / "docs/perf/task9_v33_8gpu_training_2026-12-26.md", "task9_v33_8gpu_training_2026-12-26.md"),
        (ROOT / "docs/guides/dlc-training/SKILL.md", "dlc-training-SKILL.md"),
    ]:
        if src.exists():
            shutil.copy2(src, reports / name)
    for src in DOCS.glob("fig_task9_*.png"):
        shutil.copy2(src, reports / src.name)
    # data figures
    for name in ["fig_task9_v31_data_coverage.png", "fig_task9_v31_branch_divergence.png",
                 "fig_task9_v31_branch_example.png", "fig_task9_v31_true_latent_action_effect.png",
                 "fig_task9_v31_dev_tracking.png", "fig_task9_v31_orientation_fix.png",
                 "fig_task9_v31_branch_dev_explained.png", "fig_task9_g05_action_scoring.png",
                 "fig_task9_g05_500_summary.png",
                 "fig_task9_g05_action_interface.png", "fig_task9_g05_mpc.png",
                 "fig_task9_g05_mpc_scores.png", "fig_task9_v32_raw_ranking.png",
                 "fig_task9_v32_raw_action_loss_total.png",
                 "fig_task9_v32_raw_action_loss_components.png",
                 "fig_task9_v32_raw_action_val_branch.png",
                 "fig_task9_v32_raw_action_val_random.png",
                 "fig_task9_v32_raw_scratch_ranking.png",
                 "fig_task9_v32_raw_scratch_mpc.png",
                 "fig_task9_v32_raw_scratch_loss_total.png",
                 "fig_task9_v32_raw_scratch_loss_components.png",
                 "fig_task9_v32_raw_scratch_val_branch.png",
                 "fig_task9_v32_raw_scratch_val_random.png",
                 "fig_task9_task0_fewshot_expanded.png",
                 "fig_task9_task0_fewshot_mpc.png",
                 "fig_task9_task0_fewshot_loss_total.png",
                 "fig_task9_task0_fewshot_loss_components.png",
                 "fig_task9_task0_fewshot_scratch_loss_total.png",
                 "fig_task9_task0_fewshot_scratch_loss_components.png",
                 "fig_task9_task0_fewshot_yuheng_loss_total.png",
                 "fig_task9_task0_fewshot_yuheng_loss_components.png",
                 "fig_task9_task0_progress_yuheng.png",
                 "fig_task9_task0_libero_demo_refs.png",
                 "fig_task9_v33_scale_loss_total.png",
                 "fig_task9_v33_scale_loss_components.png",
                 "fig_task9_v33_scale_val_branch.png",
                 "fig_task9_v33_scale_val_random.png",
                 "fig_task9_v33_scale_g05_ranking.png",
                 "fig_task9_v33_scale_mpc.png"]:
        src = DOCS / name
        if src.exists():
            shutil.copy2(src, FIGS / name)
    # loss / val figures
    for _, tag in LOSS_TAGS:
        for kind in ["loss_total", "loss_components"]:
            src = DOCS / f"fig_task9_v31_{tag}_{kind}.png"
            if src.exists():
                shutil.copy2(src, FIGS / src.name)
    for _, tag in VAL_DETAIL_TAGS:
        for kind in ["val_branch", "val_random"]:
            src = DOCS / f"fig_task9_v31_{tag}_{kind}.png"
            if src.exists():
                shutil.copy2(src, FIGS / src.name)


def build_gallery():
    frames = np.load(RAW / "branch_frames_256.npy", mmap_mode="r")
    bep = np.load(RAW / "branch_episode.npy").astype(np.int64)
    bpt = np.load(RAW / "branch_point.npy").astype(np.int64)
    bL = np.load(DATA / "branch_L.npy").astype(np.int64)
    bstart = np.load(DATA / "branch_start_state7.npy").astype(np.float32)
    btarget = np.load(DATA / "branch_target_state7.npy").astype(np.float32)
    # target frame layout per point: 1 start + 3*23 targets
    F = 1 + 3 * len(bL)
    gallery = {}
    Ls = [10, 16, 24, 32]
    for bi in np.where(np.isin(bep, list(range(428, 433))))[0]:
        ep = int(bep[bi]); b = int(bpt[bi])
        key = f"{ep}_{b}"
        item = {"label": f"ep{ep} · b={b}", "Ls": Ls, "L": {}}
        # start image once
        start_img = Image.fromarray(np.array(frames[bi * F + 0]))
        start_name = f"{key}_start.jpg"
        start_img.save(GAL / start_name, quality=88)
        for L in Ls:
            li = int(np.where(bL == L)[0][0])
            imgs = {}
            for k, name in enumerate(["correct", "opposite", "random"]):
                arr = np.array(frames[bi * F + 1 + k * len(bL) + li])
                fn = f"{key}_L{L}_{name}.jpg"
                Image.fromarray(arr).save(GAL / fn, quality=88)
                imgs[name] = f"assets/branch_gallery/{fn}"
            imgs["start"] = f"assets/branch_gallery/{start_name}"
            # distances of negative targets to correct target
            def dist(k):
                sc = btarget[bi, 0, li]
                sn = btarget[bi, k, li]
                pos = float(np.linalg.norm(sc[:3] - sn[:3]))
                Rc = Rotation.from_euler("xyz", sc[3:6]); Rn = Rotation.from_euler("xyz", sn[3:6])
                ori = float((Rc.inv() * Rn).magnitude())
                grip = float(abs(sc[6] - sn[6]))
                return {"pos": pos, "ori": ori, "grip": grip}
            imgs["dist"] = {"opposite": dist(1), "random": dist(2)}
            item["L"][str(L)] = imgs
        gallery[key] = item
    return gallery


def build_overview_table():
    rows = []
    for mid in TABLE_ORDER:
        m = MODEL_BY_ID[mid]
        ev = read_metric(mid, "eval"); br = read_metric(mid, "branch"); rn = read_metric(mid, "random")
        if not ev:
            continue
        dense = ev["K0"]["dense_current"]["mae"]
        k1 = ev["K"]["1"]["steps"]["1"]["latent"]["l1"]
        bf = br["overall"]["match_full"] if br else float("nan")
        bm = br["overall"]["match_mean"] if br else float("nan")
        bd = br["overall"]["match_dev"] if br else float("nan")
        r32 = rn["per_l"]["32"]["K1_l1"] if rn else float("nan")
        cls = ' class="highlight"' if mid == "C6" else ""
        rows.append(f"<tr{cls}><td><strong>{m['label']}</strong></td><td>{dense:.4f}</td><td>{k1:.4f}</td>"
                    f"<td>{bf:.3f}</td><td>{bm:.3f}</td><td>{bd:.3f}</td><td>{r32:.4f}</td></tr>")
    return ("<div class='table-wrap'><table><thead><tr><th>模型</th><th>dense p0</th><th>K1 latent</th>"
            "<th>branch full</th><th>branch mean</th><th>branch dev</th><th>random K1 L32</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def build_loss_maps():
    loss_json = {}
    for label, tag in LOSS_TAGS:
        loss_json[label] = {"label": label, "total": f"assets/figs/fig_task9_v31_{tag}_loss_total.png",
                            "components": f"assets/figs/fig_task9_v31_{tag}_loss_components.png"}
    val_json = {}
    for label, tag in VAL_DETAIL_TAGS:
        val_json[label] = {"branch": f"assets/figs/fig_task9_v31_{tag}_val_branch.png",
                           "random": f"assets/figs/fig_task9_v31_{tag}_val_random.png"}
    return loss_json, val_json


def build_data_stats_table():
    meta = load_json(DATA / "meta.json")
    mp = load_json(ROOT / "data/task9_demo_init_map.json")
    replay = float(np.mean([v["replay_mae20"] for v in mp.values()]))
    upper = load_json(RES / "task9_v31_branch_target_upper.json")["per_metric"]
    bep = np.load(DATA / "branch_episode.npy").astype(np.int64)
    bvalid = np.load(DATA / "branch_valid.npy")
    n_tr = n_va = 0
    for bi in range(len(bep)):
        for li in range(bvalid.shape[2]):
            if bvalid[bi, 0, li] and (bvalid[bi, 1, li] or bvalid[bi, 2, li]):
                if 383 <= int(bep[bi]) <= 427: n_tr += 1
                elif 428 <= int(bep[bi]) <= 432: n_va += 1
    rows = [
        ("随机机械臂帧数", f"{meta['random']['n_frames']:,}", "50 episodes × 80 steps"),
        ("反事实分支帧数", f"{meta['branch']['n_frames']:,}", "100 branch points × 70"),
        ("反事实 train / val triplets", f"{n_tr:,} / {n_va:,}", "90 / 10 branch points × 23 L"),
        ("分支 L 范围", "10..32", "23 个整数 L"),
        ("demo 回放前 20 步 MAE", f"{replay:.4f}", "50 条 demo 的初始状态匹配"),
        ("correct 分支 action delta vs demo", f"{meta['branch']['action_delta_correct_vs_demo_mae']:.4f}", "20 Hz state-delta"),
        ("真实 target dev matching 上限", f"{upper['match_dev']:.2f}", "target-target argmin 准确率"),
        ("数据构建耗时", "576 s", "采集 + 回放 + 渲染"),
    ]
    html = "<div class='table-wrap'><table><thead><tr><th>项目</th><th>数值</th><th>说明</th></tr></thead><tbody>"
    for a, b, c in rows:
        html += f"<tr><td>{a}</td><td><strong>{b}</strong></td><td>{c}</td></tr>"
    html += "</tbody></table></div>"
    return html


def main():
    copy_assets()
    scale_plan = (ROOT / "tools/scale_plan_section.html").read_text()
    gallery = build_gallery()
    loss_map, val_map = build_loss_maps()
    # true latent per L for gallery note
    true_latent = load_json(RES / "task9_v31_true_latent_branch.json")["per_l"]
    true_latent_small = {k: {"full": v["full"], "mean": v["mean"], "dev": v["dev"]} for k, v in true_latent.items() if k in ("10", "16", "24", "32")}

    # KPI cards/chips
    a_ev = read_metric("A", "eval"); c_ev = read_metric("C", "eval"); c6_br = read_metric("C6", "branch")
    a_dense = a_ev["K0"]["dense_current"]["mae"]
    c_br = read_metric("C", "branch")["overall"]
    c6_brv = c6_br["overall"]
    kpi_cards = f'''
    <div class="item"><span class="label">A · dense p0</span><span class="value" style="color:#2563eb">{a_dense:.4f}</span><span class="hint">v3 0.0559</span></div>
    <div class="item"><span class="label">C · branch full</span><span class="value" style="color:#dc2626">{c_br['match_full']:.3f}</span><span class="hint">v3 0.436</span></div>
    <div class="item"><span class="label">C · branch mean</span><span class="value" style="color:#dc2626">{c_br['match_mean']:.3f}</span><span class="hint">v3 0.474</span></div>
    <div class="item"><span class="label">C6 · branch dev</span><span class="value" style="color:#b45309">{c6_brv['match_dev']:.3f}</span><span class="hint">chance 0.333</span></div>
    '''
    kpi_chips = f'''
    <span class="chip">数据 <strong>11,000</strong> 帧</span>
    <span class="chip">随机轨迹 <strong>50</strong> 条</span>
    <span class="chip">反事实点 <strong>100</strong></span>
    <span class="chip">C6 dev <strong>{c6_brv['match_dev']:.3f}</strong></span>
    '''
    findings = "<div class='grid3'>" + "".join(
        f"<div class='card'><h3 style='color:{color}'>{title}</h3><p class='card-sub'>{text}</p></div>"
        for title, text, color in KEY_FINDINGS) + "</div>"

    report_links = [
        ("Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md", "数据采集：随机机械臂 4,000 帧 + 真实反事实分支 7,000 帧"),
        ("Task9_VJEPA_AR_Value_v31_算法修正实验.md", "A：分解 latent、action ranking、state readout、token FiLM"),
        ("Task9_VJEPA_AR_Value_v31_随机数据实验.md", "B：随机机械臂数据与 held-out 随机轨迹泛化"),
        ("Task9_VJEPA_AR_Value_v31_反事实数据实验.md", "C：真实反事实分支，full/mean 匹配 0.941/0.962"),
        ("Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md", "C2–C6：dev 加权、token adapter、centered adapter"),
        ("Task9_VJEPA_AR_Value_v31_总结.md", "v3.1 总结与资产索引"),
        ("Task9_G05_动作打分实验.md", "G0.5 动作打分 pilot：Top-1、Pairwise、Spearman Δp"),
        ("Task9_G05_动作打分_500点扩展验证.md", "500 点扩展验证：Top-1 67.4%、Pairwise 77.3%，低于 always-correct"),
        ("Task9_G05_动作接口实验.md", "raw action vs state-delta vs adapter 的对比"),
        ("Task9_G05_闭环MPC实验.md", "闭环 MPC vs G0.5 baseline vs 固定候选对照"),
        ("Task9_VJEPA_AR_Value_v32_raw_action实验.md", "v3.2 raw-action 世界模型：去掉 oracle，直接从 raw OSC 训练"),
        ("Task9_VJEPA_AR_Value_v32_raw_scratch实验.md", "raw-from-scratch：从官方 V-JEPA 开始，只用 raw action 训练并跑闭环 MPC"),
        ("Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md", "跨任务 few-shot：task9 预训练 → 3 条 task0 轨迹微调 → 优化 G0.5"),
        ("Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md", "task0 Yuheng progress 修正：LIBERO demo 参考帧 + raw-scratch 微调"),
        ("Task9_VJEPA_AR_Value_v33_scale实验报告.md", "v3.3 规模化 30k（82,454 帧、Yuheng 分支过程分、8×L20X DDP、G0.5/MPC）"),
        ("task9_v33_8gpu_training_2026-12-26.md", "v3.3 8×L20X 训练性能调优：batch/显存/利用率、阶段计时与结论"),
    ]
    links_html = "".join(f"<li><a href='reports/{fn}'>{fn}</a> — {desc}</li>" for fn, desc in report_links)

    # figures
    val_core = val_core_fig(); branch_track = branch_track_fig()
    k_metrics = k_metrics_fig(); rnd = random_fig()
    action_options = "".join(f"<option value='{m['id']}'{' selected' if m['id']=='A' else ''}>{m['label']}</option>" for m in MODELS)
    action_figs = "".join(f"<div class='model-figure action-figure{' active' if m['id']=='A' else ''}' data-model='{m['id']}'><div class='plotly-wrap'>{action_fig(m['id'])}</div></div>" for m in MODELS)
    branch_options = "".join(f"<option value='{m['id']}'{' selected' if m['id']=='C6' else ''}>{m['label']}</option>" for m in MODELS)
    branch_figs = "".join(f"<div class='model-figure branch-figure{' active' if m['id']=='C6' else ''}' data-model='{m['id']}'><div class='plotly-wrap'>{branch_fig(m['id'])}</div></div>" for m in MODELS)
    loss_options = "".join(f"<option value='{label}'>{label}</option>" for label, _ in LOSS_TAGS)
    val_options = "".join(f"<option value='{label}'>{label}</option>" for label, _ in VAL_DETAIL_TAGS)
    gallery_options = "".join(f"<option value='{k}'>{v['label']}</option>" for k, v in gallery.items())

    tpl = (ROOT / "tools/task9_value_v31_dashboard_template.html").read_text()
    repl = {
        "%%KPI_CHIPS%%": kpi_chips,
        "%%KPI_CARDS%%": kpi_cards,
        "%%OVERVIEW_TABLE%%": build_overview_table(),
        "%%KEY_FINDINGS%%": findings,
        "%%REPORT_LINKS%%": links_html,
        "%%VAL_CORE%%": f"<div class='plotly-wrap'>{val_core}</div>",
        "%%BRANCH_TRACK%%": f"<div class='plotly-wrap'>{branch_track}</div>",
        "%%LOSS_SELECT_OPTIONS%%": loss_options,
        "%%VAL_DETAIL_SELECT_OPTIONS%%": val_options,
        "%%K_METRICS%%": f"<div class='plotly-wrap'>{k_metrics}</div>",
        "%%RANDOM_FIG%%": f"<div class='plotly-wrap'>{rnd}</div>",
        "%%ACTION_SELECT_OPTIONS%%": action_options,
        "%%ACTION_FIGS%%": action_figs,
        "%%BRANCH_SELECT_OPTIONS%%": branch_options,
        "%%BRANCH_FIGS%%": branch_figs,
        "%%GALLERY_OPTIONS%%": gallery_options,
        "%%LOSS_JSON%%": json.dumps(loss_map, ensure_ascii=False),
        "%%VAL_DETAIL_JSON%%": json.dumps(val_map, ensure_ascii=False),
        "%%GALLERY_JSON%%": json.dumps(gallery, ensure_ascii=False),
        "%%TRUE_LATENT_JSON%%": json.dumps(true_latent_small, ensure_ascii=False),
        "%%DATA_STATS_TABLE%%": build_data_stats_table(),
        "%%SCALE_PLAN%%": scale_plan,
    }
    html = tpl
    for k, v in repl.items():
        html = html.replace(k, v)
    (OUT / "index.html").write_text(html)
    readme = f"""# Task 9 v3.1 结果仪表盘

自包含 HTML 仪表盘，包含：

- 总览：v3 / A / B / C / C2 / C3 / C4 / C6 对比表与关键结论；
- 训练现状单页：`training_status.html`，集中说明当前 raw-action 世界模型的训练路线、损失函数、task9 与 task0 结果；
- 指标图解：branch full/mean/dev 是什么、C6 的 3×3 dev 距离矩阵与匹配率；
- G0.5 打分：C2 世界模型给 G0.5 动作排序的 pilot 结果，以及 raw action vs adapter 对比；
- G0.5 闭环 MPC：C2 过程分数、G0.5 baseline、固定候选 2/4 对照与 qpos/分数曲线；
- v3.2 raw-action：不用 oracle state-delta，直接用 raw OSC 动作训练世界模型的试点、loss 与排序结果；
- raw scratch：从官方 V-JEPA predictor 开始、不用 C2/v3 state-delta 权重的 3000 步 raw-action 训练与闭环 MPC；
- few-shot：task9 预训练 → 3 条 task0 开抽屉轨迹微调 → 7 个 held-out 状态上优化 G0.5 的闭环结果（含 Yuheng progress 修正）；
- 规模化计划：task9 下一步 82,454 帧数据规划、batch 16 / 30k 步配置、Yuheng 过程分规范，以及当前 34.9 GB 存储拆解（feature 缓存 vs 原始帧）、旧 4fps 缓存归档和 int8/在线编码分析；
- 训练 / Loss：val mean core、branch match 跟踪、每个实验的 loss 曲线、val branch/random 曲线；
- 评测曲线：K=1..6 指标、随机轨迹、动作对照、真实反事实分支 per-L 指标；
- 反事实分支查图：验证集 10 个分支点 × L=10/16/24/32 的真实 start/correct/opposite/random 帧；
- 数据：覆盖、state 分叉、真实 latent 动作效应。

## 打开方式

```bash
cd /root/workspace/vla-wm
bash scripts/serve_task9_v31_dashboard.sh 8767
# http://127.0.0.1:8767/
```

也可以直接双击本目录的 `index.html`（Plotly 与图片都在 `assets/` 下）。

报告副本与对应图在 `reports/` 下；生成脚本：`tools/build_task9_value_v31_dashboard.py`。
"""
    (OUT / "README.md").write_text(readme)
    print("wrote", OUT / "index.html", "size", (OUT / "index.html").stat().st_size)
    print("gallery points", len(gallery), "figures", len(list(FIGS.glob("*.png"))))


if __name__ == "__main__":
    main()

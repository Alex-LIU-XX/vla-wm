#!/usr/bin/env python3
"""Build the interactive Yuheng-progress viewer for LIBERO-Goal task 9.

Outputs (all under results/yuheng_reward_viewer/):
  index.html                 interactive video + reward curve viewer
  episodes/ep383.mp4 ...     one 20 fps external-camera clip per task-9 episode
  labels.json                embedded labels/metadata snapshot
  README.md                  short usage / provenance note

Episode 383 is the in-context reference episode: its six keyframes
[0, 3, 6, 9, 12, 15] at 4 fps are passed to Yuheng-4B with anchors
[0, 0.2, 0.4, 0.6, 0.8, 1.0].  Its curve is therefore a reference/anchored
curve, not a held-out validation sample.

Run with the Galaxea venv (pandas/PIL available):
  /root/workspace/GalaxeaVLA/.venv/bin/python tools/build_yuheng_viewer.py
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "yuheng_reward_viewer"
EP_OUT = OUT / "episodes"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
DATASET = Path("/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot")
TEMPLATE = ROOT / "tools" / "yuheng_viewer_template.html"
FPS = 20
STRIDE = 5
REF_EP = 383
FORCE = "--force" in sys.argv


def data_uri(arr: np.ndarray, size: int = 180, quality: int = 86) -> str:
    img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def clip_one(ep: dict, ep_meta: pd.DataFrame) -> Path:
    out = EP_OUT / f"ep{ep['id']}.mp4"
    if out.exists() and not FORCE:
        return out
    row = ep_meta.loc[ep["id"]]
    fidx = int(row["videos/observation.images.image/file_index"])
    start = float(row["videos/observation.images.image/from_timestamp"])
    length = int(ep["length"])
    src = DATASET / f"videos/observation.images.image/chunk-000/file-{fidx:03d}.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(src),
        "-t", f"{length / FPS:.3f}",
        "-an", "-sn", "-c:v", "libx264", "-preset", "medium", "-crf", "26",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-frames:v", str(length), str(out),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"clip ep{ep['id']} {length} frames {time.time() - t0:.1f}s", flush=True)
    return out


def webm_one(ep: dict) -> Path:
    out = EP_OUT / f"ep{ep['id']}.webm"
    if out.exists() and not FORCE:
        return out
    mp4 = EP_OUT / f"ep{ep['id']}.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4),
        "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "33",
        "-row-mt", "1", "-pix_fmt", "yuv420p", str(out),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"webm ep{ep['id']} {time.time() - t0:.1f}s", flush=True)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    EP_OUT.mkdir(parents=True, exist_ok=True)

    meta = np.load(DATA / "meta_arrays.npz")
    ep_arr, task = meta["episode"], meta["task"]
    Y = np.load(DATA / "yuheng_progress_target.npz")
    keyframes = Y["keyframes"].astype(int)
    dense = np.load(DATA / "yuheng_progress_task9_20hz.npz")
    dense_summary = json.loads((DATA / "yuheng_progress_task9_20hz_summary.json").read_text())
    dense_stats = {int(r["episode"]): r for r in dense_summary["episodes"]}
    dep, dfi, dp, dsucc = dense["episode"], dense["frame_index"], dense["progress"], dense["success"]
    ep_meta = pd.read_parquet(
        DATASET / "meta/episodes/chunk-000/file-000.parquet"
    ).set_index("episode_index")

    frames = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    ref_ids = np.where(ep_arr == REF_EP)[0]
    ref_labels = np.linspace(0, 1, len(keyframes)).astype(float)

    ref_thumbs = []
    for k, label in zip(keyframes, ref_labels):
        arr = np.asarray(frames[ref_ids[int(k)]])
        ref_thumbs.append({
            "index": int(k),
            "raw_step": int(STRIDE * int(k)),
            "label": float(label),
            "output": float(dp[(dep == REF_EP) & (dfi == STRIDE * int(k))][0]),
            "image": data_uri(arr),
        })

    episodes = []
    for e in sorted(np.unique(ep_arr[task == 9]).tolist()):
        e = int(e)
        sel = dep == e
        vals = np.round(dp[sel].astype(np.float32), 5).tolist()
        st = dense_stats[e]
        hit = np.where(dsucc[sel] > 0.5)[0]
        glow = int(hit[0]) if len(hit) else len(vals) - 1
        episodes.append({
            "id": e,
            "length": int(ep_meta.loc[e, "length"]),
            "n": int(len(vals)),
            "values": vals,
            "glow": glow,
            "start": float(vals[0]),
            "end": float(vals[-1]),
            "rho": float(st["rho"]),
            "video": f"episodes/ep{e}.mp4",
            "video_webm": f"episodes/ep{e}.webm",
            "is_reference": e == REF_EP,
        })

    for ep in episodes:
        clip_one(ep, ep_meta)
    for ep in episodes:
        webm_one(ep)

    summary = {
        "n_episodes": len(episodes),
        "n_steps": int(sum(e["n"] for e in episodes)),
        "n_raw_steps": int(sum(e["length"] for e in episodes)),
        "n_4fps_frames": int(len(Y["progress"])),
        "mean_rho": float(dense_summary["mean_rho"]),
        "mean_start": float(dense_summary["mean_start"]),
        "mean_end": float(dense_summary["mean_end"]),
        "succ_auc": float(dense_summary["succ_auc"]),
        "reference_episode": REF_EP,
        "labels_per_step": True,
        "compare_4fps": dense_summary.get("compare_4fps"),
        "label_source": "yuheng_progress_task9_20hz.npz",
    }
    data = {
        "task": "turn on the stove",
        "fps": FPS,
        "sample_stride": STRIDE,
        "reference": {
            "episode": REF_EP,
            "keyframes": [int(k) for k in keyframes],
            "raw_steps": [int(STRIDE * int(k)) for k in keyframes],
            "labels": [float(x) for x in ref_labels],
            "outputs": [
                float(dp[(dep == REF_EP) & (dfi == STRIDE * int(k))][0]) for k in keyframes
            ],
            "thumbs": ref_thumbs,
        },
        "summary": summary,
        "episodes": episodes,
    }

    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (OUT / "labels.json").write_text(payload)
    html = TEMPLATE.read_text().replace("__DATA_JSON__", payload)
    (OUT / "index.html").write_text(html)

    readme = f"""# Yuheng progress viewer

Open [`index.html`](index.html) directly from disk (file://) in a browser. If you use a local server, it must support HTTP Range requests; Python's `python -m http.server` does not, so seeking would fail.

Range-enabled local server:

```bash
bash ../../scripts/serve_yuheng_viewer.sh 8765
# then open http://127.0.0.1:8765/
```

- 50 task-9 episodes, 4,454 per-step labels (one Yuheng score for every raw 20 Hz step).
- Top: external-camera raw 20 fps video (MP4 + WebM assets; the page picks one the browser supports). Bottom: Yuheng progress vs raw control step.
- Drag the playhead (vertical line / dot) on the curve to scrub the video; click anywhere on the chart to seek.
- Episode 383 is the reference demo; its six keyframes are in-context anchors, not a held-out sample.
- Dense labels and the old 4 fps labels agree to MAE 5.7e-7 at the 911 sampled positions (compare_4fps in labels.json).
- The old 4 fps labels (`yuheng_progress_target.npz`) are preserved for the WM/reward-head experiments; this 20 Hz file is the per-step rescoring.

Data: `yuheng_progress_task9_20hz.npz`, `meta_arrays.npz`, `yuheng_progress_target.npz` under
`/mnt/data/wm_robust_vla_data/jepa_ac/`. Videos are extracted from the G05 LIBERO-Goal
external-camera videos at 20 fps.

Rebuild with:

```bash
/root/workspace/GalaxeaVLA/.venv/bin/python tools/build_yuheng_viewer.py
```
"""
    (OUT / "README.md").write_text(readme)

    print("wrote", OUT / "index.html")
    print("labels", OUT / "labels.json")
    print("videos", len(list(EP_OUT.glob("ep*.mp4"))))
    print("summary", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

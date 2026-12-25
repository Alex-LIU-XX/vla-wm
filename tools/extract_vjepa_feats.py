"""Extract frozen V-JEPA 2.1 ViT-B/384 image-branch features for LIBERO goal data.

V-JEPA 2.1 natively supports image inputs via its image tokenizer (T=1), which
matches our 20 fps per-frame control granularity better than forcing 64-frame
4 fps clips. We save both global average-pooled features and 4x4 spatial tokens.
"""
import glob
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.nn.functional import interpolate

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/vjepa2_code"))

from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_base_384  # noqa: E402

REPO = Path("/root/workspace/wm_robust_vla/src/vjepa2_code")
ROOT = Path("/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot")
CKPT = Path("/mnt/data/wm_robust_vla_weights/vjepa2_1/vjepa2_1_vitb_384.pt")
OUT_DIR = Path("/mnt/data/wm_robust_vla_data")
BATCH = 128

d = pq.read_table(ROOT / "data/chunk-000/file-000.parquet").to_pandas()
N = len(d)
print("rows", N, flush=True)

encoder, _ = vjepa2_1_vit_base_384(pretrained=False)
state = torch.load(CKPT, map_location="cpu", weights_only=False)
missing, unexpected = encoder.load_state_dict(
    _clean_backbone_key(state["ema_encoder"]), strict=True
)
encoder = encoder.cuda().eval()
print("loaded encoder", sum(p.numel() for p in encoder.parameters()) / 1e6, "M", flush=True)

mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None].cuda()
std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None].cuda()


def extract(cam):
    files = sorted(glob.glob(str(ROOT / f"videos/observation.images.{cam}/chunk-000/*.mp4")))
    feats_global, feats_spatial = [], []
    buf = []
    total = 0
    t0 = time.time()

    def flush():
        nonlocal buf
        if not buf:
            return
        x = torch.stack(buf).cuda().float() / 255.0
        x = interpolate(x, size=(384, 384), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        x = x.unsqueeze(2)  # image mode: B,3,T=1,H,W
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = encoder(x)  # B,576,768
        y = y.float()
        g = y.mean(1)
        # 576 = 24x24 spatial tokens for 384px / patch16
        s = y.transpose(1, 2).reshape(y.shape[0], y.shape[2], 24, 24)
        s = F.adaptive_avg_pool2d(s, 4).flatten(2).transpose(1, 2)  # B,16,768
        feats_global.append(g.half().cpu())
        feats_spatial.append(s.half().cpu())
        buf = []

    for f in files:
        c = av.open(f)
        n = 0
        for fr in c.decode(video=0):
            buf.append(torch.from_numpy(fr.to_ndarray(format="rgb24")).permute(2, 0, 1))
            n += 1
            if len(buf) == BATCH:
                flush()
        flush()
        total += n
        print(cam, Path(f).name, n, "total", total, "sec", round(time.time() - t0, 1), flush=True)

    fg = torch.cat(feats_global, 0)
    fs = torch.cat(feats_spatial, 0)
    print(cam, "global", tuple(fg.shape), "spatial", tuple(fs.shape), "total", total, flush=True)
    return fg.numpy(), fs.numpy()


fe_g, fe_s = extract("image")
fw_g, fw_s = extract("wrist_image")
assert len(fe_g) == N and len(fw_g) == N, (len(fe_g), len(fw_g), N)

meta = dict(
    proprio=np.stack(d["observation.state"].values).astype(np.float32),
    actions=np.stack(d["action"].values).astype(np.float32),
    episode=d["episode_index"].values.astype(np.int64),
    task=d["task_index"].values.astype(np.int64),
)
print("saving global", flush=True)
np.savez(
    OUT_DIR / "vjepa2_1_vitb_goal_global.npz",
    feat_ext=fe_g,
    feat_wrist=fw_g,
    **meta,
)
print("saving spatial", flush=True)
np.savez(
    OUT_DIR / "vjepa2_1_vitb_goal_spatial.npz",
    feat_ext=fe_s,
    feat_wrist=fw_s,
    **meta,
)
print("done", flush=True)

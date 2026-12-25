"""Extract V-JEPA 2.1 video-clip features (8 frames at 4 fps, last temporal token).

For each episode we take clips ending at local offsets t = 35, 37, ... and
sample the last 8 frames at 4 fps (every 5th source frame). This matches the
V-JEPA 2.1 video pretraining rate. We save the final temporal token, both its
global average and a 4x4 spatial pooling, for both cameras.
"""
import glob
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as Fn
from torch.nn.functional import interpolate

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_base_384  # noqa: E402

ROOT = Path("/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot")
CKPT = Path("/mnt/data/wm_robust_vla_weights/vjepa2_1/vjepa2_1_vitb_384.pt")
OUT = Path("/mnt/data/wm_robust_vla_data/vjepa2_1_vitb_goal_clip.npz")
META = Path("/mnt/data/wm_robust_vla_data/visual_feats_goal.npz")
BATCH_CLIPS = 16
CLIP_LEN = 8
CLIP_STRIDE = 5
START_T = (CLIP_LEN - 1) * CLIP_STRIDE
END_STRIDE = 2

z = np.load(META)
ep_meta = z["episode"]
N = len(ep_meta)

encoder, _ = vjepa2_1_vit_base_384(pretrained=False)
state = torch.load(CKPT, map_location="cpu", weights_only=False)
encoder.load_state_dict(_clean_backbone_key(state["ema_encoder"]), strict=True)
encoder = encoder.cuda().eval()
mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None].cuda()
std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None].cuda()


def episode_table():
    out = []
    for e in np.unique(ep_meta):
        ids = np.where(ep_meta == e)[0]
        out.append((int(e), int(ids[0]), len(ids)))
    return out


def features(frames8):
    """frames8: list of B tensors, each 8x3x512x512 uint8 -> global / spatial."""
    b = len(frames8)
    x = torch.stack(frames8).cuda().float() / 255.0  # B,8,3,H,W
    x = x.reshape(b * 8, 3, x.shape[-2], x.shape[-1])
    x = interpolate(x, size=(384, 384), mode="bilinear", align_corners=False)
    x = (x - mean) / std
    x = x.reshape(b, 8, 3, 384, 384).permute(0, 2, 1, 3, 4)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = encoder(x).float()  # B, 4*576, 768
    y = y.reshape(b, 4, 24, 24, 768)
    y = y[:, -1]  # final temporal token
    g = y.mean((1, 2))
    s = Fn.adaptive_avg_pool2d(y.permute(0, 3, 1, 2), 4).flatten(2).permute(0, 2, 1)
    return g.half().cpu(), s.half().cpu()


def extract(cam):
    files = sorted(glob.glob(str(ROOT / f"videos/observation.images.{cam}/chunk-000/*.mp4")))

    def frame_stream():
        for f in files:
            c = av.open(f)
            for fr in c.decode(video=0):
                yield torch.from_numpy(fr.to_ndarray(format="rgb24")).permute(2, 0, 1)

    gen = frame_stream()
    feat_g, feat_s, idxs, local_ts, ep_ids = [], [], [], [], []
    t0 = time.time()
    for e, start, L in episode_table():
        frames = [next(gen) for _ in range(L)]
        clips, cidx = [], []
        for t in range(START_T, L, END_STRIDE):
            # t-35, t-30, ..., t
            clips.append(torch.stack([frames[t - k * CLIP_STRIDE] for k in range(CLIP_LEN - 1, -1, -1)]))
            cidx.append((start + t, t))
        for i in range(0, len(clips), BATCH_CLIPS):
            cb = clips[i:i + BATCH_CLIPS]
            g, s = features(cb)
            feat_g.append(g)
            feat_s.append(s)
            for gidx, lt in cidx[i:i + BATCH_CLIPS]:
                idxs.append(gidx)
                local_ts.append(lt)
                ep_ids.append(e)
        if e % 50 == 0:
            print(cam, "ep", e, "clips", len(idxs), "sec", round(time.time() - t0, 1), flush=True)
    return (torch.cat(feat_g).numpy(), torch.cat(feat_s).numpy(),
            np.array(idxs, np.int64), np.array(local_ts, np.int32), np.array(ep_ids, np.int64))


def main():
    feg, fes, idx_e, lt_e, ep_e = extract("image")
    fwg, fws, idx_w, lt_w, ep_w = extract("wrist_image")
    assert np.array_equal(idx_e, idx_w), "camera index mismatch"
    print("clips", len(idx_e), "global", feg.shape, "spatial", fes.shape, flush=True)
    np.savez(OUT, idx=idx_e, local_t=lt_e, episode=ep_e,
             feat_ext_global=feg, feat_wrist_global=fwg,
             feat_ext_spatial=fes, feat_wrist_spatial=fws)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()

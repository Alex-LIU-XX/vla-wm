"""Extract V-JEPA 2.1 clip features for the 22 successful recovery rollouts."""
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.nn.functional import interpolate

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_base_384  # noqa: E402

FILES = sorted(glob.glob("/root/workspace/wm_robust_vla/data/random_recovery/*.npz"))
FILES = [f for f in FILES if "images" in np.load(f).files]
print("valid recovery files", len(FILES), flush=True)
OUT = Path("/mnt/data/wm_robust_vla_data/vjepa2_1_vitb_recovery_clip.npz")
CKPT = Path("/mnt/data/wm_robust_vla_weights/vjepa2_1/vjepa2_1_vitb_384.pt")
BATCH = 16

enc, _ = vjepa2_1_vit_base_384(pretrained=False)
state = torch.load(CKPT, map_location="cpu", weights_only=False)
enc.load_state_dict(_clean_backbone_key(state["ema_encoder"]), strict=True)
enc = enc.cuda().eval()
mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None].cuda()
std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None].cuda()


def features(clips):
    b = len(clips)
    x = torch.stack(clips).cuda().float() / 255.0
    x = x.reshape(b * 8, 3, 512, 512)
    x = interpolate(x, size=(384, 384), mode="bilinear", align_corners=False)
    x = (x - mean) / std
    x = x.reshape(b, 8, 3, 384, 384).permute(0, 2, 1, 3, 4)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = enc(x).float()
    y = y.reshape(b, 4, 24, 24, 768)[:, -1]
    g = y.mean((1, 2))
    s = Fn.adaptive_avg_pool2d(y.permute(0, 3, 1, 2), 4).flatten(2).permute(0, 2, 1)
    return g.half().cpu(), s.half().cpu()


fg_ext, fg_wri, fs_ext, fs_wri, fep, flt = [], [], [], [], [], []
for ei, f in enumerate(FILES):
    z = np.load(f)
    imgs = z["images"]  # T,2,512,512,3
    L = len(imgs)
    for cam, fg, fsp in [(0, fg_ext, fs_ext), (1, fg_wri, fs_wri)]:
        clips, meta = [], []
        for t in range(35, L, 2):
            idx = [t - k * 5 for k in range(7, -1, -1)]
            clips.append(torch.stack([torch.from_numpy(imgs[i, cam]).permute(2, 0, 1) for i in idx]))
            meta.append(t)
        for i in range(0, len(clips), BATCH):
            g, s = features(clips[i:i + BATCH])
            fg.append(g)
            fsp.append(s)
            if cam == 0:
                flt.extend(meta[i:i + BATCH])
                fep.extend([ei] * len(meta[i:i + BATCH]))
    print(ei, f, L, "clips", len(flt), flush=True)

np.savez(OUT, paths=np.array(FILES, dtype=object), episode=np.array(fep, np.int64),
         local_t=np.array(flt, np.int32),
         feat_ext_global=torch.cat(fg_ext).numpy(), feat_wrist_global=torch.cat(fg_wri).numpy(),
         feat_ext_spatial=torch.cat(fs_ext).numpy(), feat_wrist_spatial=torch.cat(fs_wri).numpy())
print("saved", OUT, "clips", len(flt), flush=True)

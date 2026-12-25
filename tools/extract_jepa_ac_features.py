"""Extract V-JEPA 2-AC ViT-g frame tokens for the prepared 4 fps data.

Outputs fp16 [N, 256, 1408] tokens with ImageNet normalization and tubelet=2
(single frame repeated, matching the 2-AC image/planning interface).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402

CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="ext", choices=["ext", "wrist"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    frames_path = DATA / f"frames_{args.camera}_256.npy"
    out_path = DATA / f"features_{args.camera}_2ac.npy"
    frames = np.load(frames_path, mmap_mode="r")
    N = len(frames) if not args.limit else min(args.limit, len(frames))
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(N, 256, 1408))

    encoder, _ = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    print("ckpt keys", list(state.keys()), flush=True)
    enc_sd = _clean_backbone_key(state["encoder"])
    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
    print("encoder missing", len(missing), missing[:5], "unexpected", len(unexpected), unexpected[:5], flush=True)
    encoder = encoder.cuda().eval().to(torch.bfloat16)

    mean = MEAN.cuda().to(torch.bfloat16)
    std = STD.cuda().to(torch.bfloat16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, N, args.batch):
            b = min(args.batch, N - i)
            x = torch.from_numpy(np.array(frames[i:i + b])).cuda().float()  # B,H,W,C
            x = x.permute(0, 3, 1, 2) / 255.0
            x = (x - mean) / std
            x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # B,C,2,H,W (single frame repeated)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = encoder(x).float()
            if y.shape[1] != 256:
                raise RuntimeError(y.shape)
            out[i:i + b] = y.to(torch.float16).cpu().numpy()
            if i % (args.batch * 20) == 0:
                print(f"{args.camera} {i}/{N} {time.time()-t0:.1f}s", flush=True)
    out.flush()
    del out
    print("saved", out_path, "N", N, "sec", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

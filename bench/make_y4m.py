#!/usr/bin/env python3
"""Convert the scripted clip's JPEG frames to a .y4m file so Chrome can use it
as a fake camera (--use-file-for-fake-video-capture) in browser tests."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

src = Path(sys.argv[1] if len(sys.argv) > 1 else "bench/data/vision/frames")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "bench/data/vision/clip.y4m")
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
files = sorted(src.glob("*.jpg"))[: int(seconds * 5)]
with open(out, "wb") as f:
    f.write(b"YUV4MPEG2 W640 H480 F5:1 Ip A1:1 C420jpeg\n")
    for p in files:
        ycc = np.asarray(Image.open(p).convert("YCbCr"), dtype=np.uint8)
        y = ycc[..., 0]
        u = ycc[..., 1].reshape(240, 2, 320, 2).mean(axis=(1, 3)).astype(np.uint8)
        v = ycc[..., 2].reshape(240, 2, 320, 2).mean(axis=(1, 3)).astype(np.uint8)
        f.write(b"FRAME\n" + y.tobytes() + u.tobytes() + v.tobytes())
print(f"{len(files)} frames -> {out} ({out.stat().st_size / 1e6:.0f} MB)")

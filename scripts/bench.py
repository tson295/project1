"""Đo tốc độ chạy model trên máy hiện tại (frame/giây)."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tennis.model import load_tracknet, pick_device  # noqa: E402

device = pick_device()
print("device:", device)
for name, cin, cout, path in [
    ("ball", 9, 256, "weights/ball_tracknet.pt"),
    ("court", 3, 15, "weights/court_kps.pt"),
]:
    model = load_tracknet(path, cin, cout, device)
    for dtype in (torch.float32, torch.float16):
        m = model.to(dtype)
        x = torch.rand(1, cin, 360, 640, device=device, dtype=dtype)
        with torch.no_grad():
            for _ in range(3):
                m(x).argmax(1).cpu()
            n = 20
            t = time.time()
            for _ in range(n):
                m(x).argmax(1).cpu()
        print(f"{name:5s} {str(dtype):14s} {n / (time.time() - t):6.1f} fps")

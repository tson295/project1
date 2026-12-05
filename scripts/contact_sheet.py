"""Ảnh xem nhanh nhiều video: mỗi video 1 hàng, 4 frame rải đều + tên file.

  uv run python scripts/contact_sheet.py data/probe/cand/*.mp4 -o outputs/debug/sheet.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("videos", nargs="+")
ap.add_argument("-o", "--out", default="outputs/debug/sheet.jpg")
ap.add_argument("--cols", type=int, default=4)
args = ap.parse_args()

W, H = 320, 180
rows = []
for v in args.videos:
    cap = cv2.VideoCapture(v)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for k in range(args.cols):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / args.cols))
        ok, f = cap.read()
        tiles.append(cv2.resize(f, (W, H)) if ok else np.zeros((H, W, 3), np.uint8))
    row = np.hstack(tiles)
    label = f"{Path(v).stem}  {int(cap.get(3))}x{int(cap.get(4))} {cap.get(5):.0f}fps {n / max(cap.get(5), 1):.0f}s"
    cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    rows.append(row)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(args.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
print("->", args.out)

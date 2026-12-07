"""Ảnh soi lỗi: các frame mà 2 model trả lời khác nhau, để người xem tự phán ai đúng.

Mỗi ô là một vùng 240×160 quanh chỗ 2 model đoán (phóng to 2 lần).
Vòng XANH = model A, vòng ĐỎ = model B. Chữ dưới ô ghi video, frame, và loại bất đồng (only X = chỉ X thấy bóng, differ = đoán 2 chỗ khác nhau).

  python scripts/disagree_sheet.py outputs/eval_ball/real tracknetv2 wasb -n 24 -o outputs/eval_ball/real/sheet_v2_vs_wasb.jpg
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("-n", type=int, default=24)
ap.add_argument("--min-dist", type=float, default=10.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("-o", "--out", required=True)
args = ap.parse_args()

d = Path(args.dir)
A = json.loads((d / f"preds_{args.a}.json").read_text())
B = json.loads((d / f"preds_{args.b}.json").read_text())

cases = []
for path in sorted(set(A) | set(B)):
    pa, pb = A.get(path), B.get(path)
    if pa is None and pb is None:
        continue
    if pa is None or pb is None:
        kind = f"only {args.a if pb is None else args.b}"
    elif np.hypot(pa[0] - pb[0], pa[1] - pb[1]) >= args.min_dist:
        kind = "differ >= %dpx" % args.min_dist
    else:
        continue
    cases.append((path, pa, pb, kind))

counts = {}
for c in cases:
    counts[c[3]] = counts.get(c[3], 0) + 1
print(f"{len(cases)} frame bất đồng:", counts)

random.seed(args.seed)
pick = sorted(random.sample(cases, min(args.n, len(cases))))
W, H, Z = 240, 160, 2
tiles = []
for path, pa, pb, kind in pick:
    img = cv2.imread(path)
    pts = [p for p in (pa, pb) if p is not None]
    cx, cy = np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts])
    x0 = int(np.clip(cx - W / 2, 0, img.shape[1] - W))
    y0 = int(np.clip(cy - H / 2, 0, img.shape[0] - H))
    crop = cv2.resize(img[y0:y0 + H, x0:x0 + W], (W * Z, H * Z), interpolation=cv2.INTER_CUBIC)
    for p, col in ((pa, (255, 160, 0)), (pb, (40, 40, 255))):
        if p is not None:
            cv2.circle(crop, (int((p[0] - x0) * Z), int((p[1] - y0) * Z)), 16, col, 2, cv2.LINE_AA)
    parts = Path(path).parts
    label = f"{parts[-3]} f{Path(path).stem} | {kind}"
    bar = np.full((28, W * Z, 3), 20, np.uint8)
    cv2.putText(bar, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    tiles.append(np.vstack([crop, bar]))

cols = 4
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
cv2.imwrite(args.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved", args.out)

"""Tóm tắt kết quả nhiều video đã xử lý + ảnh chụp lúc có số tốc độ.

  uv run python scripts/batch_report.py wimbledon_grass barcelona_clay ...
  -> in bảng ra terminal, ảnh vào outputs/debug/report_<tên>.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--out-dir", default="outputs")
args = ap.parse_args()

print(f"{'video':18s} {'fps':>4s} {'giây':>5s} {'thấy sân':>8s} {'thấy bóng':>9s} "
      f"{'cắt cảnh':>8s} {'cú đánh':>7s} {'nảy':>4s} {'có tốc độ':>9s}  tốc độ lúc rời vợt (km/h)")
for name in args.names:
    a = json.loads((Path(args.out_dir) / f"{name}.json").read_text())
    n = a["n_frames"]
    court = np.mean(a["court_ok"]) * 100
    ball = sum(p is not None for p in a["raw_track"]) / n * 100
    speeds = ", ".join(f"{s['launch_kmh']:.0f}{'' if s['hitter_found'] else '*'}" for s in a["shots"])
    print(f"{name:18s} {a['fps']:4.0f} {n / a['fps']:5.1f} {court:7.0f}% {ball:8.0f}% "
          f"{len(a['cuts']):8d} {len(a['hits']):7d} {len(a['bounces']):4d} {len(a['shots']):9d}  {speeds}")

    # ảnh: mỗi cú có tốc độ lấy 1 frame (ngay sau điểm nảy) từ video đã highlight
    cap = cv2.VideoCapture(str(Path(args.out_dir) / f"{name}_highlight.mp4"))
    tiles = []
    for s in a["shots"][:6]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, s["bounce_frame"] + 4)
        ok, f = cap.read()
        if ok:
            tiles.append(cv2.resize(f, (640, 360)))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(Path(args.out_dir) / "debug" / f"report_{name}.jpg"), grid,
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
print("\n* = không thấy người đánh, dùng vị trí bóng chiếu xuống đất thay cho chân người")

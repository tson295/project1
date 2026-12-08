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
      f"{'cắt cảnh':>8s} {'cú đánh':>7s} {'nảy':>4s} {'có tốc độ':>9s} {'xử lý fps':>9s} {'trễ v (s)':>9s}"
      f"  tốc độ lúc rời vợt (km/h)")
for name in args.names:
    a = json.loads((Path(args.out_dir) / f"{name}.json").read_text())
    n = a["n_frames"]
    court = np.mean([r >= 0 for r in a["court_ref"]]) * 100
    ball = sum(p is not None for p in a["raw_track"]) / n * 100
    speeds = ", ".join(f"{s['launch_kmh']:.0f}{'' if s['kind'] == 'hit_bounce' else 'v'}" for s in a["shots"])
    lat = a.get("latency", {}).get("toc_do_sau_diem_cuoi") or {}
    print(f"{name:18s} {a['fps']:4.0f} {n / a['fps']:5.1f} {court:7.0f}% {ball:8.0f}% "
          f"{len(a['cuts']):8d} {len(a['hits']):7d} {len(a['bounces']):4d} {len(a['shots']):9d} "
          f"{a['timing'].get('end_to_end_fps', 0):9.1f} {lat.get('median_s', float('nan')):9.2f}  {speeds}")
    if a.get("skipped_pairs"):
        print(f"{'':18s} cặp bị bỏ, không ra số: {json.dumps(a['skipped_pairs'], ensure_ascii=False)}")

    # ảnh: mỗi cú có tốc độ lấy 1 frame (lúc số tốc độ vừa hiện lên) từ video đã highlight
    cap = cv2.VideoCapture(str(Path(args.out_dir) / f"{name}_highlight.mp4"))
    tiles = []
    for s in a["shots"][:6]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(s["to_frame"], s["known_at"] - a["delay_frames"]) + 2)
        ok, f = cap.read()
        if ok:
            tiles.append(cv2.resize(f, (640, 360)))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(Path(args.out_dir) / "debug" / f"report_{name}.jpg"), grid,
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
print("\nv = vợt→vợt (người kia đánh lại khi bóng chưa nảy), còn lại là vợt→nảy"
      "\ntrễ v = trung vị thời gian từ lúc bóng nảy (hoặc chạm vợt) tới lúc tính xong tốc độ"
      "\ncặp bị bỏ: khong_thay_nguoi_danh = YOLO không thấy người đánh | nay_ngoai_san = điểm nảy lố ra ngoài sân > 2 m"
      " | nay_cung_phia = bóng nảy cùng phía lưới"
      " với người đánh | vo_le_khong_tin = vợt→vợt nhưng không đủ điều kiện | loc_vat_ly = < 3 m hoặc ngoài 20–270 km/h")

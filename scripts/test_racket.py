"""Thử xem YOLO (COCO, có lớp 'tennis racket') có thấy vợt trong góc quay TV không.

Với mỗi frame lấy mẫu: tìm 2 tay vợt (người đứng trong sân, gần/xa camera), rồi xem
có hộp 'tennis racket' nào chạm vào hộp người đó không.

  uv run python scripts/test_racket.py sample wimbledon_grass --model yolo11n.pt --imgsz 640 1280
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tennis.ball import WORK_H, WORK_W  # noqa: E402
from tennis.court import Court  # noqa: E402
from tennis.model import pick_device  # noqa: E402

PERSON, RACKET = 0, 38
NET_Y = 23.77 / 2


def overlaps(a, b, pad=15):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def players(boxes, court):
    """Người gần nhất (theo chân) với mỗi nửa sân, chỉ tính người trong sân mở rộng 4 m."""
    best = {"gần": None, "xa": None}
    for b in boxes:
        feet = np.array([[(b[0] + b[2]) / 2, b[3]]])
        x, y = court.to_meters(feet)[0]
        if not (-4 < x < 10.97 + 4 and -6 < y < 23.77 + 6):
            continue
        side = "xa" if y < NET_Y else "gần"
        h = b[3] - b[1]
        if best[side] is None or h > best[side][3] - best[side][1]:
            best[side] = b
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--model", default="weights/yolo11n.pt")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280])
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.15)
    args = ap.parse_args()

    from ultralytics import YOLO
    model, device = YOLO(args.model), pick_device()
    out_dir = Path("outputs/debug/racket")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"model={Path(args.model).name}  (tỉ lệ frame thấy vợt của tay vợt | độ tin cậy trung vị)")
    for imgsz in args.imgsz:
        for name in args.names:
            a = json.loads(Path(f"outputs/{name}.json").read_text())
            cap = cv2.VideoCapture(a["video"])
            stat = {"gần": [0, 0, []], "xa": [0, 0, []]}  # [có người, có vợt, conf]
            saved = 0
            for i in range(0, a["n_frames"], args.every):
                ref = a["court_ref"][i]
                if ref < 0:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, raw = cap.read()
                if not ok:
                    break
                f = cv2.resize(raw, (WORK_W, WORK_H))
                court = Court(np.array(a["homographies"][str(ref)]))
                r = model.predict(f, classes=[PERSON, RACKET], conf=args.conf, imgsz=imgsz,
                                  device=device, verbose=False)[0]
                cls = r.boxes.cls.cpu().numpy().astype(int)
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                ppl = players([b for b, c, s in zip(xyxy, cls, conf) if c == PERSON and s >= 0.3], court)
                rackets = [(b, s) for b, c, s in zip(xyxy, cls, conf) if c == RACKET]
                for side, p in ppl.items():
                    if p is None:
                        continue
                    stat[side][0] += 1
                    hit = [s for b, s in rackets if overlaps(b, p)]
                    if hit:
                        stat[side][1] += 1
                        stat[side][2].append(max(hit))
                if saved < 2 and rackets and imgsz == max(args.imgsz) and i > 60:
                    vis = f.copy()
                    for b, s in rackets:
                        x1, y1, x2, y2 = map(int, b)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        cv2.putText(vis, f"vot {s:.2f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    cv2.imwrite(str(out_dir / f"{name}_{i}.jpg"), vis)
                    saved += 1
            cells = []
            for side in ("gần", "xa"):
                n, k, c = stat[side]
                cells.append(f"{side}: {k:3d}/{n:3d} = {k / max(n, 1) * 100:3.0f}% | "
                             f"{np.median(c) if c else 0:.2f}")
            print(f"imgsz={imgsz:4d} {name:18s} " + "    ".join(cells))


if __name__ == "__main__":
    main()

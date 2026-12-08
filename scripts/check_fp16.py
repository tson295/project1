"""Kiểm tra chế độ 16-bit (chỉ có trên GPU NVIDIA) không làm sai kết quả nhận diện sân.

Với mỗi video: lấy frame cách nhau 9 frame (gần đúng nhịp nhận diện sân trong pipeline),
chạy model sân 2 lần: 32-bit và 16-bit, rồi so:
  - số frame cả 2 cùng thấy sân / chỉ 1 bản thấy
  - 14 điểm mốc của sân (góc sân, giao điểm vạch) lệch nhau bao nhiêu pixel (ảnh 1280x720)

  python scripts/check_fp16.py data/videos/*.mp4 --out outputs/check_fp16.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tennis.model as tennis_model  # noqa: E402
from tennis.ball import WORK_H, WORK_W  # noqa: E402
from tennis.court import CourtDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--every", type=int, default=9)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "check_fp16.json"))
    args = ap.parse_args()

    device = tennis_model.pick_device()
    det = CourtDetector(str(ROOT / "weights" / "court_kps.pt"), device)
    res = {"device": device}
    for v in args.videos:
        cap = cv2.VideoCapture(v)
        both = only32 = only16 = none = 0
        diffs = []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                frame = cv2.resize(frame, (WORK_W, WORK_H))
                tennis_model.FP16 = False
                c32 = det.detect(frame)
                tennis_model.FP16 = True
                c16 = det.detect(frame)
                if c32 and c16:
                    both += 1
                    diffs.append(np.hypot(*(c32.keypoints_image() - c16.keypoints_image()).T))
                elif c32:
                    only32 += 1
                elif c16:
                    only16 += 1
                else:
                    none += 1
            i += 1
        d = np.concatenate(diffs) if diffs else np.zeros(1)
        res[Path(v).stem] = {"frames_checked": both + only32 + only16 + none, "both": both,
                             "only_fp32": only32, "only_fp16": only16, "neither": none,
                             "kp_diff_px_mean": round(float(d.mean()), 2),
                             "kp_diff_px_p95": round(float(np.percentile(d, 95)), 2),
                             "kp_diff_px_max": round(float(d.max()), 2)}
        print(Path(v).stem, json.dumps(res[Path(v).stem]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

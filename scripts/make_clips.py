"""Tìm và cắt đoạn ~20s "góc quay toàn sân" từ các video dài.

Ý tưởng: lấy 2 frame/giây, chạy model nhận diện sân. Giây nào tìm được sân
(homography khớp) thì coi là đang ở góc quay chính. Chọn cửa sổ 20s có nhiều
giây "thấy sân" nhất (ưu tiên liền mạch), rồi cắt ra file mới.

Video 50/60 fps được bỏ bớt frame về 25/30 fps vì model điểm nảy (CatBoost)
được huấn luyện trên video ~30 fps.

  uv run python scripts/make_clips.py --name wimbledon_grass data/probe/cand/3FrNVOfQVfU*.mp4
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tennis.ball import WORK_H, WORK_W  # noqa: E402
from tennis.court import CourtDetector  # noqa: E402
from tennis.model import pick_device  # noqa: E402
from tennis.pipeline import WEIGHTS  # noqa: E402

SAMPLES_PER_S = 2


def scan(path, det):
    """Trả về mảng bool: mỗi phần tử = 1/SAMPLES_PER_S giây, True nếu thấy sân."""
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = fps / SAMPLES_PER_S
    ok_list = []
    for k in range(int(n / step)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * step))
        ok, f = cap.read()
        ok_list.append(bool(ok) and det.detect(cv2.resize(f, (WORK_W, WORK_H))) is not None)
    cap.release()
    return np.array(ok_list), fps


def best_window(ok, win):
    """Cửa sổ dài `win` mẫu: điểm = số mẫu thấy sân, phạt nếu bị đứt quãng."""
    best, best_score = None, -1
    for s in range(0, len(ok) - win + 1):
        w = ok[s:s + win]
        breaks = int(np.sum(w[1:] != w[:-1]))
        score = w.sum() - 2 * breaks
        if score > best_score:
            best, best_score = s, score
    return best, best_score


def cut(src, dst, start_s, dur_s, max_fps=30):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    keep = 2 if fps > max_fps + 1 else 1
    out_fps = fps / keep
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_s * fps)))
    w, h = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), out_fps, (w, h))
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
    total = int(round(dur_s * fps))
    for i in range(total):
        ok, f = cap.read()
        if not ok:
            break
        if i % keep == 0:
            vw.write(f)
    vw.release()
    cap.release()
    return out_fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks", nargs="+", help="các đoạn của CÙNG 1 video")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--out-dir", default="data/videos")
    args = ap.parse_args()

    det = CourtDetector(str(WEIGHTS / "court_kps.pt"), pick_device())
    win = int(args.dur * SAMPLES_PER_S)
    cands = []
    for c in args.chunks:
        ok, fps = scan(c, det)
        timeline = "".join("#" if x else "." for x in ok)
        s, score = best_window(ok, win) if len(ok) >= win else (None, -1)
        print(f"{Path(c).name:28s} {fps:4.0f}fps |{timeline}| best={score}")
        if s is not None:
            cands.append((score, c, s / SAMPLES_PER_S))
    score, src, start = max(cands)
    dst = Path(args.out_dir) / f"{args.name}.mp4"
    out_fps = cut(src, dst, start, args.dur)
    print(f"-> {dst}  (từ {Path(src).name} giây {start:.1f}, điểm {score}/{win}, {out_fps:.0f} fps)")


if __name__ == "__main__":
    main()

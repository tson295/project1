"""Ghép toàn bộ hệ thống: video -> phân tích -> (lưu JSON) -> video đã vẽ highlight.

Luồng xử lý:
  [1] Đọc video, phát hiện chuyển cảnh (replay, cận cảnh...)
  [2] Mỗi frame: TrackNet tìm bóng.  Mỗi ~1 giây: tìm sân -> homography
  [3] Làm sạch quỹ đạo, tìm điểm nảy (CatBoost) và cú đánh (bóng đổi chiều)
  [4] Mỗi cú đánh: tìm chân người đánh (YOLO) + điểm nảy -> mét -> vận tốc
"""
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .ball import WORK_H, WORK_W, BallDetector
from .court import CourtDetector
from .events import BounceDetector, detect_hits, interpolate_gaps, remove_outliers
from .model import pick_device
from .players import PlayerLocator
from .speed import make_shot

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
COURT_EVERY = 30  # nhận diện lại sân mỗi 30 frame (~1s)


def _hist(small):
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def iter_frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield cv2.resize(f, (WORK_W, WORK_H))
    cap.release()


def read_frame(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    return cv2.resize(f, (WORK_W, WORK_H)) if ok else None


def analyze(video: str | Path, device: str | None = None, verbose: bool = True) -> dict:
    device = device or pick_device()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    ball = BallDetector(str(WEIGHTS / "ball_tracknet.pt"), device)
    court_det = CourtDetector(str(WEIGHTS / "court_kps.pt"), device)

    cuts = [0]
    homographies: dict[str, list] = {}   # frame phát hiện -> ma trận ảnh->mét
    court_ref: list[int] = []            # mỗi frame dùng homography của frame nào (-1 = không có)
    prev_hist, cur_ref, last_try = None, -1, -10**9

    # ---------------- [1]+[2] một lượt đọc video
    for i, frame in enumerate(tqdm(iter_frames(video), total=n_total, disable=not verbose, desc="Phân tích")):
        h = _hist(cv2.resize(frame, (160, 90)))
        if prev_hist is not None and cv2.compareHist(prev_hist, h, cv2.HISTCMP_CORREL) < 0.6:
            cuts.append(i)
            ball.reset()
            cur_ref, last_try = -1, -10**9
        prev_hist = h

        if i - last_try >= COURT_EVERY:
            last_try = i
            court = court_det.detect(frame)
            if court is not None:
                homographies[str(i)] = court.img_to_m.tolist()
                cur_ref = i
            elif cur_ref >= 0 and i - cur_ref > COURT_EVERY * 2:
                cur_ref = -1  # mất sân quá lâu -> có thể camera đã đổi góc
        court_ref.append(cur_ref)
        ball.feed(frame)
    raw_track = ball.finish()
    n = len(raw_track)
    court_ok = [r >= 0 for r in court_ref]

    # ---------------- [3] sự kiện, xử lý riêng từng cảnh
    bounce_det = BounceDetector(str(WEIGHTS / "bounce_catboost.cbm"))
    track: list = [None] * n
    bounces, hits = [], []
    bounds = cuts + [n]
    for s, e in zip(bounds, bounds[1:]):
        if not any(court_ok[s:e]):
            continue
        seg_raw = [p if court_ok[s + k] else None for k, p in enumerate(raw_track[s:e])]
        seg = interpolate_gaps(remove_outliers(seg_raw))
        track[s:e] = seg
        b = [s + f for f in bounce_det.detect(list(seg_raw))]
        bounces += b
        hits += [s + f for f in detect_hits(seg, [x - s for x in b])]

    # ---------------- [4] vận tốc từng cú đánh
    def court_at(i):
        r = court_ref[i]
        if r < 0:
            return None
        from .court import Court
        return Court(np.array(homographies[str(r)]))

    players = None
    shots = []
    bounce_points: dict[str, list] = {}
    for b in bounces:
        c = court_at(b)
        if c is not None and track[b] is not None:
            bounce_points[str(b)] = c.to_meters([track[b]])[0].tolist()

    seg_end = {c: e for c, e in zip(bounds, bounds[1:])}
    for k, h in enumerate(hits):
        seg_e = next(e for c, e in seg_end.items() if c <= h < e)
        nxt = min([x for x in hits[k + 1:] if x < seg_e] + [seg_e])
        bs = [b for b in bounces if h < b < nxt and str(b) in bounce_points]
        c = court_at(h)
        if not bs or c is None or track[h] is None:
            continue
        b = bs[0]
        if players is None:
            players = PlayerLocator(str(WEIGHTS / "yolo11n.pt"), device)
        found = players.hitter_feet(read_frame(video, h), track[h], c)
        if found is not None:
            hit_px, hit_m = found
        else:  # dự phòng: chiếu thẳng vị trí bóng xuống sân (kém chính xác hơn)
            hit_px, hit_m = track[h], c.to_meters([track[h]])[0]
        shot = make_shot(h, b, nxt, hit_px, hit_m, track[b], bounce_points[str(b)], fps, found is not None)
        if shot:
            shots.append(shot.to_dict())

    return {
        "video": str(video), "fps": fps, "n_frames": n, "size": [WORK_W, WORK_H],
        "raw_track": raw_track, "track": track, "cuts": cuts,
        "court_ok": court_ok, "court_ref": court_ref, "homographies": homographies,
        "bounces": sorted(bounces), "hits": sorted(hits), "bounce_points": bounce_points,
        "shots": shots,
    }


def save(analysis: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(analysis, f)


def load(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def render_video(video: str | Path, analysis: dict, out_path: str | Path, opts=None, verbose=True):
    from .render import Renderer

    r = Renderer(analysis, opts)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc), analysis["fps"], (WORK_W, WORK_H))
        if writer.isOpened():
            break
    for i, frame in enumerate(tqdm(iter_frames(video), total=analysis["n_frames"], disable=not verbose, desc="Vẽ")):
        writer.write(r.draw(frame, i))
    writer.release()

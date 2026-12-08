"""Pipeline THỜI GIAN THỰC (online): đọc frame nào xử lý frame đó, không bao giờ nhìn trước cả video.

Mỗi frame mới vào:
  [1] So màu với frame trước: khác hẳn -> chuyển cảnh (replay, cận cảnh...) -> chốt cảnh cũ, làm lại từ đầu.
  [2] Cứ 0,3 giây tìm lại sân một lần (camera hay lia; bóng nhanh nhất cần ~0,33–0,4 s để qua sân).
      Không thấy sân quá 0,6 s -> coi như không phải góc quay chính -> không tính gì.
  [3] WASB tìm bóng (trễ ≤ 2 frame) -> bỏ ứng viên đứng yên (icon bảng điểm) -> chọn 1 vị trí.
  [4] Làm sạch + lấp lỗ ngắn (trễ 1 + 6 frame) -> vị trí bóng "chốt".
  [5] Trên vị trí đã chốt: tìm lúc nảy (CatBoost) và lúc chạm vợt (bóng đổi chiều).
  [6] Có ngay cặp (chạm vợt -> nảy) hoặc (chạm vợt -> chạm vợt) liên tiếp là TÍNH TỐC ĐỘ LUÔN:
      chân người đánh (YOLO, chạy trên frame lúc đánh còn giữ trong bộ nhớ đệm) và điểm cuối -> mét -> km/h.
  [7] Frame i được vẽ và xuất ra khi frame i + delay vừa vào (delay = 9 frame = 0,3 s ở 30 fps),
      chỉ vẽ những gì đã biết tới lúc đó. Xem trực tiếp hay xem lại từ file JSON đều ra hình y hệt.

Mọi số "known_at" trong kết quả = frame đầu vào lúc thông tin đó được biết -> đo được độ trễ thật.
"""
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .ball import WORK_H, WORK_W, BallDetector
from .court import COURT_L, COURT_W, Court, CourtDetector
from .events import BounceStream, Cleaner, HitStream, StaticSpots
from . import model as tennis_model
from .model import pick_device
from .players import PlayerLocator
from .speed import make_shot
from .wasb import BallSelector, WASBDetector

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


# Điểm nảy dùng để tính tốc độ phải nằm trong sân, cho lố tối đa 2 m (bóng ra ngoài thường chỉ lố ~1 m)
BOUNCE_OUT_M = 2.0

@dataclass
class Config:
    ball: str = "wasb"            # "wasb" | "v1" (TrackNet v1 cũ, giữ lại để so sánh)
    court_every_s: float = 0.3    # tìm lại sân mỗi 0,3 s
    court_keep_s: float = 0.6     # tìm sân thất bại liên tục quá lâu -> coi như không phải góc quay chính
    cut_corr: float = 0.6         # độ giống màu 2 frame liên tiếp dưới ngưỡng -> chuyển cảnh
    fill_s: float = 0.2           # lấp lỗ mất bóng ≤ 0,2 s; cũng là phần trễ hiển thị thêm
    static_s: float = 0.5         # ứng viên nằm yên ≥ 0,5 s -> vật tĩnh, bỏ
    hit_swing_px: float = 25.0    # bóng phải quay ngược ≥ 25 px mới tính là đổi chiều
    hit_gap_s: float = 0.33       # 2 cú đánh cách nhau ít nhất ~10 frame
    bounce_guard_s: float = 0.13  # đổi chiều cách cú nảy ≤ ~4 frame là do nảy, không phải đánh
    max_flight_s: float = 3.0     # sau cú đánh 3 s chưa có điểm cuối -> bỏ
    yolo_buffer_s: float = 3.0    # giữ ảnh (thu nhỏ) 3 s gần nhất để chạy YOLO khi chốt cú đánh
    players: bool = True          # dùng YOLO tìm chân người đánh (tắt thì chiếu vị trí bóng xuống sân)

    def frames(self, fps):
        r = lambda s: max(1, int(round(s * fps)))  # noqa: E731
        return dict(court_every=r(self.court_every_s), court_keep=r(self.court_keep_s),
                    max_gap=int(round(self.fill_s * fps)),
                    hit_gap=r(self.hit_gap_s), guard=r(self.bounce_guard_s), max_flight=r(self.max_flight_s),
                    buffer=r(self.yolo_buffer_s))


# ------------------------------------------------------------------ nguồn bóng
class _V1Stream:
    """TrackNet v1 (code cũ) bọc lại cho cùng giao diện với WASBDetector. Không có độ trễ."""
    lag = 0

    def __init__(self, device):
        self.det = BallDetector(str(WEIGHTS / "ball_tracknet.pt"), device, batch_size=1)

    def push(self, frame):
        self.det.feed(frame)
        i = len(self.det.track) - 1
        p = self.det.track[i]
        return [(i, [] if p is None else [(p[0], p[1], 1.0)])]

    def flush(self):
        return []

    def reset(self):
        self.det.reset()
        return []

    def warmup(self, dummy):
        for _ in range(3):
            self.push(dummy)
        self.reset()
        self.det.track = []


def make_ball_source(name: str, device: str):
    if name == "v1":
        return _V1Stream(device)
    src = WASBDetector(str(WEIGHTS / "wasb" / "wasb_tennis_best.pth.tar"), device)
    src.lag = 2
    return src


# ------------------------------------------------------------------ sự kiện từ quỹ đạo
class TrackEvents:
    """Vị trí bóng thô từng frame -> vị trí đã chốt, lúc nảy, lúc chạm vợt. Không cần ảnh, không cần model ảnh
    (dùng chung cho pipeline và cho script chấm điểm)."""

    def __init__(self, fps: float, cfg: Config, bounce_weights: str | None = None):
        k = cfg.frames(fps)
        self.k = k
        self.cleaner = Cleaner(max_gap=k["max_gap"])
        self.bounce = BounceStream(bounce_weights or str(WEIGHTS / "bounce_catboost.cbm"))
        self.hit = HitStream(cfg.hit_swing_px, min_gap=k["hit_gap"], bounce_guard=k["guard"])
        self.track: list = []
        self.bounces: list[int] = []      # cả video
        self.hits: list[int] = []
        self.scene_bounces: list[int] = []
        self.new_events: list[tuple[int, str]] = []   # (frame, "hit"|"bounce") vừa chốt, bên ngoài lấy đi

    def push(self, j: int, p):
        for f, q in self.cleaner.push(j, p):
            self._final(f, q)

    def _final(self, f, q):
        assert f == len(self.track), (f, len(self.track))
        self.track.append(q)
        for b in self.bounce.push(f, q):
            self._bounce(b)
        self.hit.push(f, q)
        for h in self.hit.decide(self.bounce.frontier, self.scene_bounces):
            self._hit(h)

    def _bounce(self, b):
        self.bounces.append(b)
        self.scene_bounces.append(b)
        self.new_events.append((b, "bounce"))

    def _hit(self, h):
        self.hits.append(h)
        self.new_events.append((h, "hit"))

    def end_scene(self):
        for f, q in self.cleaner.flush():
            self._final(f, q)
        for b in self.bounce.flush():
            self._bounce(b)
        for h in self.hit.flush(self.scene_bounces):
            self._hit(h)
        self.scene_bounces = []

    @property
    def safe(self) -> int | None:
        """Mọi cú nảy / chạm vợt ở frame <= safe đều đã chốt (để xét theo đúng thứ tự thời gian)."""
        fb, fh = self.bounce.frontier, self.hit.frontier
        if fb is None or fh is None:
            return None
        if self.hit.pending_min is not None:
            fh = min(fh, self.hit.pending_min - 1)
        return min(fb, fh)


# ------------------------------------------------------------------ toàn bộ pipeline
class OnlineAnalyzer:
    def __init__(self, fps: float, cfg: Config | None = None, device: str | None = None, video: str = ""):
        self.cfg = cfg or Config()
        self.fps = fps
        self.device = device or pick_device()
        self.k = self.cfg.frames(fps)
        self.ball = make_ball_source(self.cfg.ball, self.device)
        self.court_det = CourtDetector(str(WEIGHTS / "court_kps.pt"), self.device)
        self.players = PlayerLocator(str(WEIGHTS / "yolo11n.pt"), self.device) if self.cfg.players else None
        self.static = StaticSpots(fps, min_s=self.cfg.static_s)
        self.selector = BallSelector()
        self.ev = TrackEvents(fps, self.cfg)
        self.delay = self.ball.lag + self.ev.cleaner.lag   # frame i được vẽ khi frame i+delay vào
        self._warmup()

        self.i = -1                       # frame đầu vào mới nhất
        self.prev_hist = None
        self.last_try, self.cur_ref = -10**9, -1
        self.frames: deque = deque()      # (i, ảnh gốc) chờ vẽ
        self.small: deque = deque(maxlen=self.k["buffer"])   # (i, ảnh 1/2) cho YOLO
        self.queue: list[tuple[int, str]] = []                 # sự kiện chờ xét theo thứ tự frame
        self.open_hit = None              # cú đánh đang chờ điểm cuối
        self.hitter: dict[int, tuple] = {}
        self.t = dict(cut=0.0, court=0.0, ball=0.0, events=0.0, yolo=0.0)
        self.n_calls = dict(court=0, yolo=0)
        self.n_static_removed = 0
        self.a = {
            "video": str(video), "fps": fps, "n_frames": 0, "size": [WORK_W, WORK_H], "delay_frames": self.delay,
            "config": asdict(self.cfg), "raw_track": [], "track": self.ev.track, "cuts": [0], "court_ref": [],
            "homographies": {}, "hits": [], "bounces": [], "bounce_points": {}, "shots": [],
            # cặp sự kiện liên tiếp nhưng KHÔNG ra số tốc độ, theo lý do (để biết luật nào đang chặn bao nhiêu)
            "skipped_pairs": {"khong_thay_nguoi_danh": 0, "nay_ngoai_san": 0, "nay_cung_phia": 0,
                              "vo_le_khong_tin": 0, "loc_vat_ly": 0},
        }

    def _warmup(self):
        """Chạy thử mỗi model một lần trên ảnh đen: lần chạy đầu luôn chậm (nạp, biên dịch), không tính giờ."""
        dummy = np.zeros((WORK_H, WORK_W, 3), np.uint8)
        self.court_det.detect(dummy)
        if self.players is not None:
            self.players.predict(dummy)
        self.ball.warmup(dummy)

    # -------------------------------------------------------------- đầu vào
    def push(self, frame: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Đưa 1 frame (đã resize về 1280×720). Trả các (chỉ_số, ảnh) tới lượt được vẽ."""
        self.i += 1
        i = self.i
        t0 = time.perf_counter()
        hist = cv2.calcHist([cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)], [0, 1], None,
                            [32, 32], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        is_cut = self.prev_hist is not None and cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL) < self.cfg.cut_corr
        self.prev_hist = hist
        self.t["cut"] += time.perf_counter() - t0
        if is_cut:
            self._end_scene()
            self.a["cuts"].append(i)
            self.last_try, self.cur_ref = -10**9, -1

        if i - self.last_try >= self.k["court_every"]:
            t0 = time.perf_counter()
            self.last_try = i
            court = self.court_det.detect(frame)
            self.n_calls["court"] += 1
            if court is not None:
                self.a["homographies"][str(i)] = court.img_to_m.tolist()
                self.cur_ref = i
            self.t["court"] += time.perf_counter() - t0
        if self.cur_ref >= 0 and i - self.cur_ref > self.k["court_keep"]:
            self.cur_ref = -1
        self.a["court_ref"].append(self.cur_ref)

        self.frames.append((i, frame))
        self.small.append((i, cv2.resize(frame, (WORK_W // 2, WORK_H // 2))))
        t0 = time.perf_counter()
        res = self.ball.push(frame)
        self.t["ball"] += time.perf_counter() - t0
        self._on_ball(res)
        self.a["n_frames"] = i + 1

        out = []
        while self.frames and self.frames[0][0] <= i - self.delay:
            out.append(self.frames.popleft())
        return out

    def finish(self) -> list[tuple[int, np.ndarray]]:
        """Hết video: chốt nốt mọi thứ, trả các frame còn chờ vẽ."""
        self._end_scene()
        out = list(self.frames)
        self.frames.clear()
        self.a["timing"] = self.timing()
        return out

    # -------------------------------------------------------------- bóng -> sự kiện
    def _on_ball(self, res):
        t0 = time.perf_counter()
        y0 = self.t["yolo"]
        for j, cands in res:
            kept = self.static.filter(j, cands)
            self.n_static_removed += len(cands) - len(kept)
            p = self.selector.update(kept)
            assert j == len(self.a["raw_track"])
            self.a["raw_track"].append(p)
            self.ev.push(j, p if self.a["court_ref"][j] >= 0 else None)
        self._handle_events()
        self.t["events"] += time.perf_counter() - t0 - (self.t["yolo"] - y0)

    def _end_scene(self):
        t0 = time.perf_counter()
        res = self.ball.reset()
        self.t["ball"] += time.perf_counter() - t0
        self._on_ball(res)
        t0 = time.perf_counter()
        y0 = self.t["yolo"]
        self.ev.end_scene()
        self._handle_events(final=True)
        self.static.reset()
        self.selector.reset()
        self.open_hit = None
        self.t["events"] += time.perf_counter() - t0 - (self.t["yolo"] - y0)

    def _court_at(self, f):
        r = self.a["court_ref"][f]
        return Court(np.array(self.a["homographies"][str(r)])) if r >= 0 else None

    def _handle_events(self, final=False):
        for f, kind in self.ev.new_events:
            if kind == "bounce":
                self._add_bounce(f)
            else:
                self._add_hit(f)
            self.queue.append((f, kind))
        self.ev.new_events = []
        self.queue.sort()
        safe = 10**12 if final else self.ev.safe
        if safe is None:
            return
        while self.queue and self.queue[0][0] <= safe:
            f, kind = self.queue.pop(0)
            self._step(f, kind)
        if self.open_hit is not None and min(safe, self.i) - self.open_hit > self.k["max_flight"]:
            self.open_hit = None

    def _add_bounce(self, b):
        self.a["bounces"].append({"frame": b, "known_at": self.i})
        c, p = self._court_at(b), self.ev.track[b]
        if c is not None and p is not None:
            self.a["bounce_points"][str(b)] = c.to_meters([p])[0].tolist()

    def _add_hit(self, h):
        self.a["hits"].append({"frame": h, "known_at": self.i})
        c, p = self._court_at(h), self.ev.track[h]
        if c is None or p is None:
            return
        found = None
        img = next((im for j, im in self.small if j == h), None)
        if self.players is not None and img is not None:
            t0 = time.perf_counter()
            found = self.players.hitter_feet(cv2.resize(img, (WORK_W, WORK_H)), p, c)
            self.t["yolo"] += time.perf_counter() - t0
            self.n_calls["yolo"] += 1
        if found is not None:
            self.hitter[h] = (found[0], found[1], True)
        else:   # không thấy người: chỉ giữ vị trí bóng chiếu xuống sân để biết cú đánh từ phía nào (không dùng tính tốc độ)
            self.hitter[h] = (p, c.to_meters([p])[0], False)
        self.a["hits"][-1].update(hitter_found=found is not None, hitter_m=[round(float(v), 2) for v in self.hitter[h][1]])

    def _step(self, f, kind):
        """Xét sự kiện theo đúng thứ tự frame. Có cặp liên tiếp hợp lệ là tính tốc độ ngay."""
        h0 = self.open_hit
        if kind == "bounce":
            bp = self.a["bounce_points"].get(str(f))
            if h0 is not None and f - h0 <= self.k["max_flight"] and bp is not None:
                hp, hm, ok = self.hitter[h0]
                if not ok:
                    # không thấy người đánh: vị trí dự phòng (bóng chiếu xuống đất) lệch tới ~10 m với người phía xa
                    # (challenger: chiếu ra 10–13 m sau biên cuối, số tốc độ bị đẩy lên 150–190 km/h) -> không ra số
                    self._skip("khong_thay_nguoi_danh")
                elif not (-BOUNCE_OUT_M < bp[0] < COURT_W + BOUNCE_OUT_M and -BOUNCE_OUT_M < bp[1] < COURT_L + BOUNCE_OUT_M):
                    # "điểm nảy" xa ngoài sân: thường là lúc người phía xa chạm vợt (bóng trên cao, chiếu xuống
                    # ra sau biên cuối). Đã gặp ở wimbledon_grass2: "nảy" 4,5 m sau biên -> 196 km/h
                    self._skip("nay_ngoai_san")
                elif (hm[1] - COURT_L / 2) * (bp[1] - COURT_L / 2) > 0:
                    # bóng đánh đi phải qua lưới: nảy cùng bên với người đánh nghĩa là một trong hai sự kiện sai
                    # (đã gặp ở barcelona / wimbledon: các số 22, 37, 44 km/h hay 138 km/h trên 9 m)
                    self._skip("nay_cung_phia")
                else:
                    self._shot("hit_bounce", h0, f, hp, hm, self.ev.track[f], bp, ok)
            self.open_hit = None
            return
        if h0 is not None and f - h0 <= self.k["max_flight"] and f in self.hitter:
            if self._volley_ok(h0, f):
                hp, hm, _ = self.hitter[h0]
                tp, tm, _ = self.hitter[f]
                self._shot("hit_hit", h0, f, hp, hm, tp, tm, True)
            else:
                self._skip("vo_le_khong_tin")
        self.open_hit = f if f in self.hitter else None

    def _volley_ok(self, h0, h1) -> bool:
        """Điều kiện để tin một cặp vợt -> vợt (bóng chưa chạm đất đã bị đánh lại).

        Cặp này dễ sai: một cú nảy bị bỏ sót cũng làm bóng đổi chiều, trông y như một cú đánh. Chỉ tin khi:
          - thấy bóng suốt đường bay (có đoạn mất bóng thì cú nảy có thể nằm trong đó; đã gặp ở video mẫu:
            mất 9 frame đúng lúc nảy -> tưởng vô-lê -> 73 km/h thay vì ~130 km/h)
          - YOLO thấy chân CẢ HAI người (dự phòng "chiếu vị trí bóng xuống đất" sai hàng mét khi bóng
            đang ở trên không; đã gặp ở barcelona: 7 cú, nhiều cú ra 200–245 km/h)
          - hai người ở hai bên lưới
          - người đánh lại đứng TRONG sân (trước biên cuối của mình): đứng sau biên cuối thì bóng chắc chắn đã nảy
            rồi mới tới, tức là hệ thống sót cú nảy. Đã gặp ở barcelona / challenger / wimbledon_grass2: 6 cặp "vô-lê"
            từ cuối sân này sang cuối sân kia, ra 111–260 km/h"""
        if not all(q is not None for q in self.ev.track[h0:h1 + 1]):
            return False
        (_, m0, ok0), (_, m1, ok1) = self.hitter[h0], self.hitter[h1]
        net = COURT_L / 2
        return ok0 and ok1 and (m0[1] - net) * (m1[1] - net) < 0 and 0 < m1[1] < COURT_L

    def _shot(self, kind, h, to, hp, hm, tp, tm, ok):
        s = make_shot(kind, h, to, hp, hm, tp, tm, self.fps, ok)
        if s is not None:
            s.known_at = self.i
            self.a["shots"].append(s.to_dict())
        else:
            self._skip("loc_vat_ly")   # quãng đường < 3 m hoặc tốc độ ngoài 20–270 km/h

    def _skip(self, reason):
        self.a["skipped_pairs"][reason] += 1

    # -------------------------------------------------------------- báo cáo
    def timing(self) -> dict:
        n = max(1, self.i + 1)
        ms = {k: round(1000 * v / n, 2) for k, v in self.t.items()}
        total = sum(self.t.values())
        return {
            "ms_per_frame": ms,
            "ms_per_call": {k: round(1000 * self.t[k] / max(1, c), 1) for k, c in self.n_calls.items()},
            "calls": dict(self.n_calls),
            "analysis_fps": round(n / max(total, 1e-9), 1),
            "delay_frames": self.delay,
            "delay_s": round(self.delay / self.fps, 3),
            "static_candidates_removed": self.n_static_removed,
            "device": self.device,
            "fp16": tennis_model.FP16 and str(self.device).startswith("cuda"),
        }


# ------------------------------------------------------------------ tiện ích
def iter_frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield cv2.resize(f, (WORK_W, WORK_H))
    cap.release()


def video_fps(path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def save(analysis: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(analysis, f)


def load(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def summarize_latency(a: dict) -> dict:
    """Độ trễ: sự kiện xảy ra ở frame f, hệ thống biết ở frame known_at -> trễ (known_at - f) / fps giây."""
    fps = a["fps"]

    def stat(xs):
        if not xs:
            return None
        xs = np.array(xs) / fps
        return {"n": len(xs), "median_s": round(float(np.median(xs)), 2), "max_s": round(float(xs.max()), 2)}

    return {
        "hien_thi_s": round(a["delay_frames"] / fps, 2),
        "cham_vot": stat([e["known_at"] - e["frame"] for e in a["hits"]]),
        "nay": stat([e["known_at"] - e["frame"] for e in a["bounces"]]),
        "toc_do_sau_diem_cuoi": stat([s["known_at"] - s["to_frame"] for s in a["shots"]]),
    }

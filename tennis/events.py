"""Các bước xử lý quỹ đạo bóng THEO DÒNG (online): chỉ dùng frame hiện tại và quá khứ, cộng một độ trễ cố định nhỏ.

Mỗi lớp nhận từng giá trị theo đúng thứ tự frame và trả ra kết quả ngay khi đã chắc chắn:
  StaticSpots   bỏ các "ứng viên bóng" đứng yên một chỗ (icon trên bảng điểm, bóng nằm dưới đất)
  Cleaner       bỏ điểm nhảy bậy + lấp lỗ mất bóng ngắn; trễ 1 + max_gap frame
  BounceStream  tìm lúc bóng NẢY (model CatBoost học sẵn); trễ thêm ~4 frame
  HitStream     tìm lúc CHẠM VỢT (luật: bóng đang đi một chiều trên ảnh thì quay ngược lại rõ rệt)

Track = list[(x, y) | None], toạ độ pixel hệ 1280×720.
"""
from collections import deque

import numpy as np
from scipy.interpolate import CubicSpline


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


# ------------------------------------------------------------------ điểm đứng yên
class StaticSpots:
    """Nhớ các chỗ trên ảnh có ứng viên xuất hiện lặp lại gần như cùng một vị trí.

    Bóng đang chơi không bao giờ đứng yên nửa giây. Chỗ nào có ứng viên nằm yên (lệch ≤ px)
    trong ≥ min_s giây thì coi là vật tĩnh (icon bảng điểm, logo, bóng nằm dưới sân) và bỏ mọi
    ứng viên ở đó, để bước chọn bóng có cơ hội chọn đúng quả bóng thật. Chỗ nào không còn
    ứng viên quá forget_s giây thì quên."""

    def __init__(self, fps: float, px: float = 6.0, min_s: float = 0.5, forget_s: float = 1.0):
        self.px, self.min_f, self.forget_f = px, round(min_s * fps), round(forget_s * fps)
        self.spots: list[dict] = []

    def reset(self):
        self.spots = []

    def filter(self, i: int, cands: list) -> list:
        keep = []
        for c in cands:
            near = min(self.spots, key=lambda s: _dist(s["xy"], c), default=None)
            if near is not None and _dist(near["xy"], c) <= self.px:
                near["last"], near["n"] = i, near["n"] + (near["last"] != i)
            else:
                near = dict(xy=(c[0], c[1]), first=i, last=i, n=1)
                self.spots.append(near)
            if not self.is_static(near):
                keep.append(c)
        self.spots = [s for s in self.spots if i - s["last"] <= self.forget_f]
        return keep

    def is_static(self, s) -> bool:
        span = s["last"] - s["first"] + 1
        return span >= self.min_f and s["n"] >= 0.7 * span

    def static_points(self):
        return [s["xy"] for s in self.spots if self.is_static(s)]


# ------------------------------------------------------------------ làm sạch + lấp lỗ
class Cleaner:
    """Nhận vị trí thô từng frame, trả vị trí "chốt" của frame cũ hơn max_gap + 1 frame.

    1) Điểm nhảy bậy: lệch > max_dev px so với trung điểm 2 frame kề bên, trong khi 2 frame kề
       bên lại gần nhau -> bỏ. Cần biết frame sau -> trễ 1 frame.
    2) Lấp lỗ: lỗ mất bóng dài ≤ max_gap frame, có bóng ở cả 2 đầu -> nối thẳng 2 đầu.
       Muốn biết đầu bên kia của lỗ thì phải chờ max_gap frame -> trễ thêm max_gap frame.
    Lỗ dài hơn thì để trống (không bịa ra bóng)."""

    def __init__(self, max_gap: int = 6, max_dev: float = 60.0):
        self.max_gap, self.max_dev = max_gap, max_dev
        self.lag = max_gap + 1
        self.reset()

    def reset(self):
        self.start = None        # frame đầu tiên của cảnh
        self.raw: dict[int, tuple | None] = {}
        self.clean: dict[int, tuple | None] = {}
        self.next_out = None     # frame kế tiếp sẽ chốt
        self.last_known = None   # (frame, xy) gần nhất có bóng, đã chốt

    def push(self, i: int, p) -> list:
        """Đưa vị trí thô của frame i (i tăng dần liên tục). Trả list[(frame, xy|None)] vừa chốt."""
        if self.start is None:
            self.start = self.next_out = i
        self.raw[i] = p
        if i - 1 >= self.start:
            self._clean(i - 1, has_next=True)
        out = []
        while self.next_out is not None and self.next_out + self.max_gap in self.clean:
            out.append(self._finalize(self.next_out))
        return out

    def flush(self) -> list:
        """Hết cảnh / hết video: chốt nốt mọi frame còn lại."""
        if self.start is None:
            return []
        last = max(self.raw)
        if last not in self.clean:
            self._clean(last, has_next=False)
        out = []
        while self.next_out <= last:
            out.append(self._finalize(self.next_out))
        self.reset()
        return out

    def _clean(self, j, has_next):
        p, a, b = self.raw[j], self.raw.get(j - 1), self.raw.get(j + 1) if has_next else None
        if p is not None and a is not None and b is not None:
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if _dist(p, mid) > self.max_dev and _dist(a, b) < self.max_dev:
                p = None
        self.clean[j] = p

    def _finalize(self, j):
        p = self.clean[j]
        if p is None and self.last_known is not None:
            a, pa = self.last_known
            b = next((k for k in range(j + 1, a + self.max_gap + 2) if self.clean.get(k) is not None), None)
            if b is not None:
                pb, t = self.clean[b], (j - a) / (b - a)
                p = (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t)
        if self.clean[j] is not None:
            self.last_known = (j, self.clean[j])
        for k in [k for k in self.raw if k < j - 2]:   # dọn bộ nhớ
            self.raw.pop(k)
        for k in [k for k in self.clean if k < j - self.max_gap - 2]:
            self.clean.pop(k)
        self.next_out = j + 1
        return j, p


# ------------------------------------------------------------------ bóng nảy
class BounceStream:
    """Tìm lúc bóng nảy, theo dòng. Model CatBoost + đặc trưng y hệt bản của yastrebksv/TennisProject:
    nhìn độ lệch toạ độ giữa frame f và 2 frame trước / 2 frame sau -> điểm "có phải vừa chạm đất".
    Điểm > threshold là nảy; nhiều frame liền nhau cùng vượt ngưỡng thì giữ frame điểm cao nhất.

    push(f, xy) phải gọi với f liên tục. Trả list frame nảy vừa chốt. Trễ: 4 frame
    (cần 2 frame sau để tính đặc trưng, 1 frame cho bước tự đoán điểm mất, 1 frame để gộp)."""

    INTERP = 5

    def __init__(self, weights: str, threshold: float = 0.45):
        import catboost as ctb

        self.model = ctb.CatBoostRegressor()
        self.model.load_model(weights)
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.f0 = None
        self.x: list = []
        self.y: list = []
        self.none: list = []
        self.counter = 0
        self.smoothed = 0        # số frame đã qua bước tự đoán
        self.evaluated = None    # frame cuối đã chấm điểm
        self.open = None         # (frame, điểm) đang chờ gộp

    @property
    def frontier(self) -> int | None:
        """Mọi cú nảy ở frame <= frontier đều đã được báo."""
        if self.evaluated is None:
            return None
        return self.open[0] - 1 if self.open else self.evaluated

    def push(self, f: int, p) -> list[int]:
        if self.f0 is None:
            self.f0 = f
        self.x.append(None if p is None else float(p[0]))
        self.y.append(None if p is None else float(p[1]))
        self.none.append(int(p is None))
        out = []
        n = len(self.x) - 2          # bước tự đoán cho frame n cần biết frame n+1
        while self.smoothed <= n:
            self._smooth(self.smoothed)
            self.smoothed += 1
        k = self.smoothed - 3        # đặc trưng của frame k cần k+2 đã qua bước tự đoán
        start = 0 if self.evaluated is None else self.evaluated - self.f0 + 1
        for kk in range(start, k + 1):
            out += self._evaluate(kk)
        return out

    def flush(self) -> list[int]:
        out = []
        start = 0 if self.evaluated is None else self.evaluated - self.f0 + 1
        for kk in range(start, len(self.x) - 2):    # frame gần cuối cảnh: dùng giá trị hiện có
            out += self._evaluate(kk)
        if self.open:
            out.append(self.open[0])
        self.reset()
        return out

    def _smooth(self, n):
        x, y, none = self.x, self.y, self.none
        if n < self.INTERP:
            return
        if x[n] is None and sum(none[n - self.INTERP:n]) == 0 and self.counter < 3:
            t = list(range(self.INTERP))
            fx = CubicSpline(t, x[n - self.INTERP:n], bc_type="natural")
            fy = CubicSpline(t, y[n - self.INTERP:n], bc_type="natural")
            x[n], y[n] = float(fx(self.INTERP)), float(fy(self.INTERP))
            none[n] = 0
            if x[n + 1] is not None and np.hypot(x[n] - x[n + 1], y[n] - y[n + 1]) > 80:
                x[n + 1], y[n + 1], none[n + 1] = None, None, 1
            self.counter += 1
        else:
            self.counter = 0

    def _evaluate(self, k) -> list[int]:
        f = self.f0 + k
        self.evaluated = f
        s = None
        if k >= 2 and all(self.x[j] is not None for j in range(k - 2, k + 3)):
            s = float(self.model.predict(np.array([self._features(k)]))[0])
        out = []
        if s is not None and s > self.threshold:
            if self.open and f - self.open[0] == 1:
                if s > self.open[1]:
                    self.open = (f, s)
                    return out
                out.append(self.open[0])   # frame này bị gộp vào cú nảy trước
                self.open = None
                return out
            if self.open:
                out.append(self.open[0])
            self.open = (f, s)
        elif self.open and self.open[0] < f:
            out.append(self.open[0])
            self.open = None
        return out

    def _features(self, k):
        x, y, eps = self.x, self.y, 1e-15
        fx, fy = {}, {}
        for i in (1, 2):
            fx[f"diff_{i}"] = abs(x[k - i] - x[k])
            fy[f"diff_{i}"] = y[k - i] - y[k]
            fx[f"diff_inv_{i}"] = abs(x[k + i] - x[k])
            fy[f"diff_inv_{i}"] = y[k + i] - y[k]
            fx[f"div_{i}"] = abs(fx[f"diff_{i}"] / (fx[f"diff_inv_{i}"] + eps))
            fy[f"div_{i}"] = fy[f"diff_{i}"] / (fy[f"diff_inv_{i}"] + eps)
        order = [f"{p}_{i}" for p in ("diff", "diff_inv", "div") for i in (1, 2)]
        return [fx[c] for c in order] + [fy[c] for c in order]


# ------------------------------------------------------------------ chạm vợt
class HitStream:
    """Tìm lúc chạm vợt, theo dòng.

    Trong video quay từ sau sân, bóng bay về phía xa thì đi LÊN trên ảnh (y giảm), bay về phía gần
    thì đi XUỐNG (y tăng). Bóng đổi chiều lên/xuống rõ rệt = vừa có người đánh.
    Cách làm "zigzag": nhớ điểm cao nhất (hoặc thấp nhất) từ lần đổi chiều trước; khi bóng đã quay
    ngược lại ≥ swing_px thì chốt điểm đó là một lần đổi chiều. Lần đổi chiều đầu tiên của mỗi cảnh
    chỉ dùng làm mốc (không biết bóng đã đi bao xa trước đó).
    Sau đó lọc như bản cũ: bỏ nếu cách một cú nảy ≤ bounce_guard frame (bóng nảy cũng làm đổi chiều),
    bỏ nếu cách cú đánh trước < min_gap frame. Trễ: tới lúc bóng quay ngược đủ swing_px
    (bóng phía gần camera đi nhanh trên ảnh nên chốt nhanh, phía xa chậm hơn)."""

    def __init__(self, swing_px: float = 25.0, min_gap: int = 10, bounce_guard: int = 4):
        self.swing, self.min_gap, self.guard = swing_px, min_gap, bounce_guard
        self.reset()

    def reset(self):
        self.lo = self.hi = None        # giai đoạn đầu: thấp nhất / cao nhất từ đầu cảnh
        self.trend = 0                  # +1: y đang tăng, -1: y đang giảm, 0: chưa rõ
        self.ext = None                 # (frame, y) cực trị đang theo dõi
        self.last_f = None
        self.waiting: deque = deque()   # đổi chiều đã chốt, chờ biết có cú nảy nào sát bên không
        self.last_hit = None

    def push(self, f: int, p):
        """Đưa vị trí bóng (đã chốt) của frame f. Lần đổi chiều chốt được thì vào hàng chờ decide()."""
        self.last_f = f
        if p is None:
            return []
        y = float(p[1])
        if self.trend == 0:
            self.lo = (f, y) if self.lo is None or y < self.lo[1] else self.lo
            self.hi = (f, y) if self.hi is None or y > self.hi[1] else self.hi
            if self.hi[1] - self.lo[1] >= self.swing:
                self.trend = 1 if self.lo[0] < self.hi[0] else -1   # cái nào đến trước chỉ là mốc
                self.ext = self.hi if self.trend == 1 else self.lo
        elif (y - self.ext[1]) * self.trend > 0:
            self.ext = (f, y)
        elif abs(self.ext[1] - y) >= self.swing:
            self.waiting.append(self.ext[0])     # chốt một lần đổi chiều, chờ xét cú nảy
            self.trend, self.ext = -self.trend, (f, y)

    @property
    def frontier(self) -> int | None:
        """Mọi lần đổi chiều ở frame < ext đều đã biết."""
        if self.last_f is None:
            return None
        lim = self.last_f if self.ext is None else self.ext[0] - 1
        if self.trend == 0 and self.lo is not None:
            lim = min(self.lo[0], self.hi[0]) - 1
        return lim

    def decide(self, bounce_frontier: int | None, bounces: list[int]) -> list[int]:
        """Chốt các lần đổi chiều đang chờ khi đã biết hết cú nảy quanh nó. Trả list frame chạm vợt."""
        out = []
        while self.waiting and bounce_frontier is not None and self.waiting[0] + self.guard <= bounce_frontier:
            h = self.waiting.popleft()
            if any(abs(h - b) <= self.guard for b in bounces):
                continue
            if self.last_hit is not None and h - self.last_hit < self.min_gap:
                continue
            self.last_hit = h
            out.append(h)
        return out

    def flush(self, bounces: list[int]) -> list[int]:
        out = self.decide(10**12, bounces)
        self.reset()
        return out

    @property
    def pending_min(self):
        return self.waiting[0] if self.waiting else None

"""Làm sạch quỹ đạo bóng + phát hiện cú đánh (hit) và điểm nảy (bounce).

- Điểm nảy: dùng model CatBoost train sẵn (học từ dữ liệu có gán nhãn: nhìn
  vào độ lệch toạ độ của bóng ở 2 frame trước/sau để đoán "có phải vừa chạm đất").
- Cú đánh: dùng quy luật đơn giản, không cần AI: khi bóng đang bay về phía
  một người rồi đột ngột bay ngược lại, tức là vừa có người đánh.
  Trong ảnh, chiều "xa/gần camera" chính là trục dọc (y), nên cú đánh
  là chỗ toạ độ y đổi chiều mạnh.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

Track = list  # list[(x, y) | None]


def interpolate_gaps(track: Track, max_gap: int = 6) -> Track:
    """Lấp các đoạn mất bóng ngắn (<= max_gap frame) bằng nội suy tuyến tính."""
    out = list(track)
    known = [i for i, p in enumerate(track) if p is not None]
    for a, b in zip(known, known[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            pa, pb = np.array(track[a]), np.array(track[b])
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                out[i] = tuple((pa + (pb - pa) * t).tolist())
    return out


def remove_outliers(track: Track, max_dev: float = 60.0) -> Track:
    """Bỏ các điểm lệch xa so với cả 2 điểm hàng xóm (thường là nhận nhầm)."""
    out = list(track)
    for i in range(1, len(track) - 1):
        p, a, b = track[i], track[i - 1], track[i + 1]
        if p is None or a is None or b is None:
            continue
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if np.hypot(p[0] - mid[0], p[1] - mid[1]) > max_dev and np.hypot(a[0] - b[0], a[1] - b[1]) < max_dev:
            out[i] = None
    return out


# ------------------------------------------------------------------ bounce
class BounceDetector:
    """Port từ yastrebksv/TennisProject (bounce_detector.py), giữ nguyên feature."""

    def __init__(self, weights: str, threshold: float = 0.45):
        import catboost as ctb

        self.model = ctb.CatBoostRegressor()
        self.model.load_model(weights)
        self.threshold = threshold

    @staticmethod
    def _extrapolate(xs, ys):
        t = list(range(len(xs)))
        fx = CubicSpline(t, xs, bc_type="natural")
        fy = CubicSpline(t, ys, bc_type="natural")
        return float(fx(len(xs))), float(fy(len(xs)))

    def _smooth(self, x, y):
        is_none = [int(v is None) for v in x]
        interp, counter = 5, 0
        for n in range(interp, len(x) - 1):
            if x[n] is None and sum(is_none[n - interp:n]) == 0 and counter < 3:
                x[n], y[n] = self._extrapolate(x[n - interp:n], y[n - interp:n])
                is_none[n] = 0
                if x[n + 1] is not None and np.hypot(x[n] - x[n + 1], y[n] - y[n + 1]) > 80:
                    x[n + 1], y[n + 1], is_none[n + 1] = None, None, 1
                counter += 1
            else:
                counter = 0
        return x, y

    def _features(self, x, y):
        df = pd.DataFrame({"frame": range(len(x)), "x": x, "y": y}, dtype=float)
        eps = 1e-15
        cols_x, cols_y = [], []
        for i in (1, 2):
            df[f"xl{i}"], df[f"xli{i}"] = df.x.shift(i), df.x.shift(-i)
            df[f"yl{i}"], df[f"yli{i}"] = df.y.shift(i), df.y.shift(-i)
            df[f"x_diff_{i}"] = (df[f"xl{i}"] - df.x).abs()
            df[f"y_diff_{i}"] = df[f"yl{i}"] - df.y
            df[f"x_diff_inv_{i}"] = (df[f"xli{i}"] - df.x).abs()
            df[f"y_diff_inv_{i}"] = df[f"yli{i}"] - df.y
            df[f"x_div_{i}"] = (df[f"x_diff_{i}"] / (df[f"x_diff_inv_{i}"] + eps)).abs()
            df[f"y_div_{i}"] = df[f"y_diff_{i}"] / (df[f"y_diff_inv_{i}"] + eps)
        for p in ("diff", "diff_inv", "div"):
            cols_x += [f"x_{p}_{i}" for i in (1, 2)]
            cols_y += [f"y_{p}_{i}" for i in (1, 2)]
        need = ["x", "xl1", "xl2", "xli1", "xli2"]
        df = df.dropna(subset=need)
        return df[cols_x + cols_y], df.frame.astype(int).tolist()

    def detect(self, track: Track) -> list[int]:
        x = [p[0] if p else None for p in track]
        y = [p[1] if p else None for p in track]
        x, y = self._smooth(x, y)
        feats, frames = self._features(x, y)
        if len(frames) == 0:
            return []
        preds = self.model.predict(feats)
        res: list[tuple[int, float]] = []
        for idx in np.where(preds > self.threshold)[0]:
            f, s = frames[idx], preds[idx]
            if res and f - res[-1][0] == 1:  # gộp các frame liền nhau, giữ frame điểm cao nhất
                if s > res[-1][1]:
                    res[-1] = (f, s)
            else:
                res.append((f, s))
        return [f for f, _ in res]


# ------------------------------------------------------------------ hits
def detect_hits(track: Track, bounces: list[int], min_swing_px: float = 25.0,
                min_gap: int = 10, bounce_guard: int = 4) -> list[int]:
    """Cú đánh = điểm cực trị (đổi chiều) rõ rệt của toạ độ y."""
    y = np.array([p[1] if p is not None else np.nan for p in track], dtype=float)
    valid = ~np.isnan(y)
    if valid.sum() < 5:
        return []
    idx = np.arange(len(y))
    y_f = np.interp(idx, idx[valid], y[valid])
    hits = []
    for sign in (1, -1):
        peaks, _ = find_peaks(sign * y_f, prominence=min_swing_px, distance=min_gap)
        hits += [int(p) for p in peaks if valid[p]]
    hits = sorted(h for h in hits if all(abs(h - b) > bounce_guard for b in bounces))
    # 2 cú đánh quá sát nhau: giữ cú đầu
    out: list[int] = []
    for h in hits:
        if not out or h - out[-1] >= min_gap:
            out.append(h)
    return out

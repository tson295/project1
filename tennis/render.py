"""Vẽ lớp hiển thị lên video: vệt sáng theo bóng, box vận tốc, sơ đồ sân nhìn từ trên."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .court import COURT_L, COURT_W, KEYPOINTS_M

_FONT_CANDIDATES = {
    True: ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"],
    False: ["/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"],
}

TRAIL_COLOR = (60, 255, 220)     # BGR: vàng chanh
GLOW_COLOR = (80, 230, 255)
ACCENT = (255, 200, 40)          # RGB cho PIL: vàng cam
PANEL_BG = (16, 20, 28, 215)


def _matplotlib_font(bold: bool):
    """Font DejaVu đi kèm matplotlib (có dấu tiếng Việt): dùng khi máy không có font hệ thống (vd. Kaggle)."""
    try:
        import matplotlib
        return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except ImportError:
        return ""


@lru_cache(maxsize=32)
def font(size: int, bold: bool = True):
    for p in _FONT_CANDIDATES[bold] + [_matplotlib_font(bold)]:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


@dataclass
class Options:
    highlight: bool = True   # vệt sáng + vòng sáng quanh bóng
    tag: bool = True         # box tốc độ đi theo bóng
    panel: bool = True       # bảng tốc độ cố định ở góc
    minimap: bool = True     # sơ đồ sân nhìn từ trên xuống
    trail_len: int = 14


def _blend_rgba(frame: np.ndarray, rgba: np.ndarray, x: int, y: int):
    """Dán ảnh RGBA (từ PIL) lên frame BGR tại (x, y), có xử lý tràn mép."""
    h, w = rgba.shape[:2]
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    sub = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
    bgr = sub[:, :, 2::-1].astype(np.float32)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - alpha) + bgr * alpha).astype(np.uint8)


@lru_cache(maxsize=256)
def _tag_image(kmh: int) -> np.ndarray:
    f = font(22)
    text = f"{kmh} km/h"
    tw = int(f.getlength(text))
    w, h = tw + 24, 36
    img = Image.new("RGBA", (w, h + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10, fill=(16, 20, 28, 225), outline=ACCENT + (255,), width=2)
    d.text((12, h // 2), text, font=f, fill=(255, 255, 255, 255), anchor="lm")
    d.polygon([(w // 2 - 7, h - 1), (w // 2 + 7, h - 1), (w // 2, h + 7)], fill=ACCENT + (255,))
    return np.array(img)


PANEL_W, PANEL_H = 280, 150

# Vùng sân vẽ trên sơ đồ: thêm lề vì người chơi hay đứng sau đường biên
MAP_MARGIN_X, MAP_MARGIN_Y, MAP_SCALE = 2.5, 5.0, 4.6   # m, m, px/m


@lru_cache(maxsize=1)
def _minimap_base():
    """Nền sơ đồ sân nhìn từ trên xuống + chú thích. Trả về (ảnh RGBA, hàm mét->pixel)."""
    court_w = int((COURT_W + 2 * MAP_MARGIN_X) * MAP_SCALE)
    court_h = int((COURT_L + 2 * MAP_MARGIN_Y) * MAP_SCALE)
    pad = 14
    w, h = PANEL_W, court_h + 2 * pad
    ox, oy = pad, pad

    def m2p(pm):
        return (ox + (pm[0] + MAP_MARGIN_X) * MAP_SCALE, oy + (pm[1] + MAP_MARGIN_Y) * MAP_SCALE)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=16, fill=PANEL_BG)
    d.rectangle([ox, oy, ox + court_w, oy + court_h], fill=(46, 84, 120, 255))
    k = KEYPOINTS_M
    for a, b in [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]:
        d.line([m2p(k[a]), m2p(k[b])], fill=(235, 235, 235, 255), width=1)
    d.line([m2p((-0.9, COURT_L / 2)), m2p((COURT_W + 0.9, COURT_L / 2))], fill=(200, 200, 200, 255), width=2)

    tx = ox + court_w + 14
    d.text((tx, 14), "SƠ ĐỒ SÂN", font=font(15), fill=(170, 180, 195, 255))
    d.text((tx, 34), "nhìn từ trên xuống", font=font(12, False), fill=(140, 150, 165, 255))
    d.text((tx, 49), "(camera ở cạnh dưới)", font=font(11, False), fill=(140, 150, 165, 255))
    y = 70
    d.ellipse([tx, y + 3, tx + 9, y + 12], fill=(255, 200, 40, 255))
    d.text((tx + 16, y), "chỗ bóng nảy", font=font(12, False), fill=(220, 225, 235, 255))
    y += 20
    d.ellipse([tx, y + 3, tx + 9, y + 12], outline=(255, 200, 40, 255), width=1)
    d.text((tx + 16, y), "đánh lại, chưa nảy", font=font(12, False), fill=(220, 225, 235, 255))
    y += 20
    d.line([(tx, y + 8), (tx + 10, y + 8)], fill=(255, 200, 40, 255), width=2)
    d.text((tx + 16, y), "đường bóng", font=font(12, False), fill=(220, 225, 235, 255))
    y += 24
    for line in ["Đổi video ra mét thật", "nhờ đường kẻ sân"]:
        d.text((tx, y), line, font=font(11, False), fill=(140, 150, 165, 255))
        y += 15
    return np.array(img), m2p


@lru_cache(maxsize=64)
def _panel_image(last: int | None, avg: int | None, best: int | None, n: int, measuring: bool) -> np.ndarray:
    w, h = PANEL_W, PANEL_H
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=16, fill=PANEL_BG)
    d.rounded_rectangle([0, 0, 6, h - 1], radius=3, fill=ACCENT + (255,))
    d.text((22, 16), "TỐC ĐỘ BÓNG (ước tính)", font=font(15), fill=(170, 180, 195, 255))
    if last is None:
        d.text((22, 44), "đang đo…" if measuring else "—", font=font(40), fill=(255, 255, 255, 255))
    else:
        d.text((22, 40), f"{last}", font=font(54), fill=(255, 255, 255, 255))
        d.text((22 + font(54).getlength(f"{last}") + 8, 72), "km/h", font=font(20), fill=ACCENT + (255,))
    d.text((22, 106), f"lúc rời vợt · TB đường bay {avg} km/h" if avg else "chờ bóng chạm đất để tính",
           font=font(13, bold=False), fill=(170, 180, 195, 255))
    if best:
        d.text((22, 125), f"Nhanh nhất: {best} km/h  ·  {n} cú", font=font(13, bold=False),
               fill=(170, 180, 195, 255))
    return np.array(img)


class Renderer:
    """Vẽ frame i chỉ bằng thông tin ĐÃ BIẾT khi frame i được xuất ra (lúc frame i + delay vừa vào).

    analysis: dict của OnlineAnalyzer (đang chạy, các list còn đang dài thêm) hoặc đọc lại từ file JSON.
    Mỗi sự kiện / cú đánh có known_at = frame đầu vào lúc nó được biết; chỉ vẽ khi known_at <= i + delay,
    nên xem trực tiếp hay xem lại đều ra hình giống nhau."""

    TAG_S = 1.5        # box tốc độ hiện tối đa 1,5 s sau điểm cuối
    RECENT_S = 2.0     # đường bóng trên sơ đồ sân sáng màu trong 2 s

    def __init__(self, analysis: dict, opts: Options | None = None):
        self.a = analysis
        self.opts = opts or Options()
        self.fps = analysis["fps"]
        self.delay = analysis["delay_frames"]
        self.max_flight = int(round(analysis.get("config", {}).get("max_flight_s", 3.0) * self.fps))

    # ------------------------------------------------------------ helpers
    def _known(self, items, i):
        return [e for e in items if e["known_at"] <= i + self.delay]

    def _pt(self, j):
        p = self.a["track"][j] if j < len(self.a["track"]) else None
        return None if p is None else (float(p[0]), float(p[1]))

    def _segment_start(self, i: int) -> int:
        return max([c for c in self.a["cuts"] if c <= i], default=0)

    # ------------------------------------------------------------ layers
    def _draw_highlight(self, frame, i):
        seg0 = self._segment_start(i)
        pts = [(j, self._pt(j)) for j in range(max(seg0, i - self.opts.trail_len), i + 1)]
        pts = [(j, p) for j, p in pts if p is not None]
        if not pts:
            return
        # chỉ xử lý vùng chữ nhật bao quanh vệt bóng (làm mờ cả khung hình 1280×720 tốn ~20 ms/frame)
        H, W = frame.shape[:2]
        xs, ys = [p[0] for _, p in pts], [p[1] for _, p in pts]
        x0, y0 = max(0, int(min(xs)) - 40), max(0, int(min(ys)) - 40)
        x1, y1 = min(W, int(max(xs)) + 41), min(H, int(max(ys)) + 41)
        if x0 >= x1 or y0 >= y1:
            return
        roi = frame[y0:y1, x0:x1]
        glow = np.zeros_like(roi)
        n = len(pts)
        for k in range(1, n):
            (_, p0), (_, p1) = pts[k - 1], pts[k]
            t = k / n
            thick = max(1, int(2 + 10 * t))
            col = tuple(int(c * (0.35 + 0.65 * t)) for c in TRAIL_COLOR)
            cv2.line(glow, (int(p0[0]) - x0, int(p0[1]) - y0), (int(p1[0]) - x0, int(p1[1]) - y0), col, thick,
                     cv2.LINE_AA)
        j_last, p = pts[-1]
        if j_last == i:  # bóng đang thấy ở frame này -> vòng sáng
            c = (int(p[0]) - x0, int(p[1]) - y0)
            cv2.circle(glow, c, 16, GLOW_COLOR, -1, cv2.LINE_AA)
        blurred = cv2.GaussianBlur(glow, (0, 0), 7)
        cv2.add(roi, blurred, dst=roi)
        cv2.add(roi, cv2.convertScaleAbs(glow, alpha=0.6), dst=roi)
        if j_last == i:
            cv2.circle(roi, c, 11, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_bounce_marks(self, frame, i, court_img):
        if court_img is None:
            return
        for e in self._known(self.a["bounces"], i):
            age, pm = i - e["frame"], self.a["bounce_points"].get(str(e["frame"]))
            if pm is not None and 0 <= age < 25:
                c = court_img(pm)
                r = int(8 + age * 1.2)
                a = 1 - age / 25
                col = tuple(int(255 * a) for _ in range(3))
                cv2.ellipse(frame, c, (r, max(3, r // 3)), 0, 0, 360, col, 2, cv2.LINE_AA)

    def _draw_tag(self, frame, i, shots, hits):
        """Box tốc độ bay theo bóng: từ lúc tính xong tới cú đánh kế tiếp (hoặc tối đa TAG_S giây)."""
        s = shots[-1] if shots else None
        if s is None:
            return
        end = s["to_frame"] + int(self.TAG_S * self.fps)
        nxt = [h["frame"] for h in hits if h["frame"] > s["to_frame"]]
        if nxt:
            end = min(end, nxt[0] + 10)
        p = self._pt(i)
        if not (s["to_frame"] <= i < end) or p is None:
            return
        img = _tag_image(int(round(s["launch_kmh"])))
        h, w = img.shape[:2]
        _blend_rgba(frame, img, int(p[0] - w / 2), int(p[1] - h - 18))

    def _draw_panel(self, frame, i, shots, hits):
        last = shots[-1] if shots else None
        open_hits = [h["frame"] for h in hits if h["frame"] <= i]
        measuring = bool(open_hits) and i - open_hits[-1] <= self.max_flight and \
            not any(s["hit_frame"] == open_hits[-1] for s in shots)
        img = _panel_image(
            int(round(last["launch_kmh"])) if last else None,
            int(round(last["avg_kmh"])) if last else None,
            int(round(max(s["launch_kmh"] for s in shots))) if shots else None,
            len(shots), measuring,
        )
        H, W = frame.shape[:2]
        _blend_rgba(frame, img, W - img.shape[1] - 24, H - img.shape[0] - 24)

    def _draw_minimap(self, frame, i, shots):
        base, m2p_local = _minimap_base()
        H, W = frame.shape[:2]
        x0 = W - base.shape[1] - 24
        y0 = H - PANEL_H - 24 - base.shape[0] - 10
        _blend_rgba(frame, base, x0, y0)

        def m2p(pm):
            px, py = m2p_local(pm)
            return int(x0 + px), int(y0 + py)

        for k, s in enumerate(shots):
            recent = k == len(shots) - 1 and i < s["to_frame"] + self.RECENT_S * self.fps
            col = (40, 200, 255) if recent else (130, 130, 130)
            cv2.line(frame, m2p(s["hit_m"]), m2p(s["to_m"]), col, 2 if recent else 1, cv2.LINE_AA)
            if s["kind"] == "hit_bounce":   # chấm đặc = chỗ nảy; vòng rỗng = người kia đánh lại khi bóng chưa nảy
                cv2.circle(frame, m2p(s["to_m"]), 5 if recent else 3, col, -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, m2p(s["to_m"]), 5 if recent else 3, col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------ main
    def draw(self, frame: np.ndarray, i: int) -> np.ndarray:
        out = frame.copy()
        refs = self.a["court_ref"]
        ref = refs[i] if i < len(refs) else -1
        if ref < 0:  # không phải góc quay chính (replay, cận cảnh) hoặc chưa thấy sân -> không vẽ gì
            return out
        shots = [s for s in self._known(self.a["shots"], i) if s["to_frame"] <= i]
        hits = self._known(self.a["hits"], i)
        Minv = np.linalg.inv(np.array(self.a["homographies"][str(ref)]))

        def court_img(pm):
            q = cv2.perspectiveTransform(np.float32([[pm]]), Minv)[0, 0]
            return int(q[0]), int(q[1])

        if self.opts.highlight:
            self._draw_bounce_marks(out, i, court_img)
            self._draw_highlight(out, i)
        if self.opts.tag:
            self._draw_tag(out, i, shots, hits)
        if self.opts.minimap:
            self._draw_minimap(out, i, shots)
        if self.opts.panel:
            self._draw_panel(out, i, shots, hits)
        return out

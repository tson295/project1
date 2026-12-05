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


@lru_cache(maxsize=32)
def font(size: int, bold: bool = True):
    for p in _FONT_CANDIDATES[bold]:
        if Path(p).exists():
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
    y += 22
    d.line([(tx, y + 8), (tx + 10, y + 8)], fill=(255, 200, 40, 255), width=2)
    d.text((tx + 16, y), "đường bóng", font=font(12, False), fill=(220, 225, 235, 255))
    y += 26
    for line in ["Quy đổi từ video ra", "mét thật nhờ các", "đường kẻ sân (homography)"]:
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
    def __init__(self, analysis: dict, opts: Options | None = None):
        self.a = analysis
        self.opts = opts or Options()
        self.track = [tuple(p) if p else None for p in analysis["track"]]
        self.shots = analysis["shots"]
        self.cut_set = set(analysis["cuts"])
        self.court_ok = analysis["court_ok"]
        self.bounce_pts = analysis["bounce_points"]  # {frame: [x_m, y_m]}

    # ------------------------------------------------------------ helpers
    def _current_shot(self, i: int):
        cur = None
        for s in self.shots:
            if s["hit_frame"] <= i:
                cur = s
        return cur

    def _segment_start(self, i: int) -> int:
        start = 0
        for c in self.a["cuts"]:
            if c <= i:
                start = c
        return start

    # ------------------------------------------------------------ layers
    def _draw_highlight(self, frame, i):
        seg0 = self._segment_start(i)
        pts = [(j, self.track[j]) for j in range(max(seg0, i - self.opts.trail_len), i + 1)
               if self.track[j] is not None]
        if not pts:
            return
        glow = np.zeros_like(frame)
        n = len(pts)
        for k in range(1, n):
            (_, p0), (_, p1) = pts[k - 1], pts[k]
            t = k / n
            thick = max(1, int(2 + 10 * t))
            col = tuple(int(c * (0.35 + 0.65 * t)) for c in TRAIL_COLOR)
            cv2.line(glow, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, thick, cv2.LINE_AA)
        j_last, p = pts[-1]
        if j_last == i:  # bóng đang thấy ở frame này -> vòng sáng
            c = (int(p[0]), int(p[1]))
            cv2.circle(glow, c, 16, GLOW_COLOR, -1, cv2.LINE_AA)
        blurred = cv2.GaussianBlur(glow, (0, 0), 7)
        cv2.add(frame, blurred, dst=frame)
        cv2.add(frame, (glow * 0.6).astype(np.uint8), dst=frame)
        if j_last == i:
            cv2.circle(frame, c, 11, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_bounce_marks(self, frame, i, court_img):
        if court_img is None:
            return
        for f_str, pm in self.bounce_pts.items():
            age = i - int(f_str)
            if 0 <= age < 25:
                c = court_img(pm)
                r = int(8 + age * 1.2)
                a = 1 - age / 25
                col = tuple(int(255 * a) for _ in range(3))
                cv2.ellipse(frame, c, (r, max(3, r // 3)), 0, 0, 360, col, 2, cv2.LINE_AA)

    def _draw_tag(self, frame, i, shot):
        if shot is None or not (shot["bounce_frame"] <= i < shot["end_frame"] + 10):
            return
        p = self.track[i]
        if p is None:
            return
        img = _tag_image(int(round(shot["launch_kmh"])))
        h, w = img.shape[:2]
        _blend_rgba(frame, img, int(p[0] - w / 2), int(p[1] - h - 18))

    def _draw_panel(self, frame, i, shot):
        done = [s for s in self.shots if s["bounce_frame"] <= i]
        last = done[-1] if done else None
        measuring = shot is not None and i < shot["bounce_frame"]
        img = _panel_image(
            int(round(last["launch_kmh"])) if last else None,
            int(round(last["avg_kmh"])) if last else None,
            int(round(max(s["launch_kmh"] for s in done))) if done else None,
            len(done), measuring,
        )
        H, W = frame.shape[:2]
        _blend_rgba(frame, img, W - img.shape[1] - 24, H - img.shape[0] - 24)

    def _draw_minimap(self, frame, i):
        base, m2p_local = _minimap_base()
        H, W = frame.shape[:2]
        x0 = W - base.shape[1] - 24
        y0 = H - PANEL_H - 24 - base.shape[0] - 10
        _blend_rgba(frame, base, x0, y0)

        def m2p(pm):
            px, py = m2p_local(pm)
            return int(x0 + px), int(y0 + py)

        for s in self.shots:
            if s["bounce_frame"] > i:
                continue
            recent = i < s["end_frame"] + 30
            col = (40, 200, 255) if recent else (130, 130, 130)
            cv2.line(frame, m2p(s["hit_m"]), m2p(s["bounce_m"]), col, 2 if recent else 1, cv2.LINE_AA)
            cv2.circle(frame, m2p(s["bounce_m"]), 5 if recent else 3, col, -1, cv2.LINE_AA)

    # ------------------------------------------------------------ main
    def draw(self, frame: np.ndarray, i: int) -> np.ndarray:
        out = frame.copy()
        ok = self.court_ok[i] if i < len(self.court_ok) else False
        if not ok:  # không phải góc quay chính (replay, cận cảnh) -> không vẽ gì
            return out
        shot = self._current_shot(i)
        H = self.a["homographies"].get(str(self.a["court_ref"][i]))
        court_img = None
        if H is not None:
            Minv = np.linalg.inv(np.array(H))

            def court_img(pm):
                q = cv2.perspectiveTransform(np.float32([[pm]]), Minv)[0, 0]
                return int(q[0]), int(q[1])
        if self.opts.highlight:
            self._draw_bounce_marks(out, i, court_img)
            self._draw_highlight(out, i)
        if self.opts.tag:
            self._draw_tag(out, i, shot)
        if self.opts.minimap:
            self._draw_minimap(out, i)
        if self.opts.panel:
            self._draw_panel(out, i, shot)
        return out

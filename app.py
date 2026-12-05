"""Trình phát video có highlight bóng + tốc độ.

  uv run python app.py data/videos/sample.mp4

Lần đầu mở 1 video, hệ thống phân tích trước (trên Mac M1 mất khoảng 3 lần
thời lượng video), kết quả lưu vào outputs/<tên>.json. Các lần sau mở lại là phát ngay.

Phím tắt:
  SPACE  tạm dừng / tiếp tục          H  bật/tắt highlight bóng
  T      bật/tắt box tốc độ theo bóng P  bật/tắt bảng tốc độ
  M      bật/tắt sơ đồ sân            A / D  tua lùi / tới 3 giây
  , / .  lùi / tới 1 frame (khi dừng) Q / ESC  thoát
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tennis.ball import WORK_H, WORK_W
from tennis.pipeline import analyze, load, save
from tennis.render import Options, Renderer, font


def draw_hud(frame, opts: Options, paused: bool, t: float, total: float):
    """Thanh trạng thái trên cùng: phím nào đang bật (vàng = bật, xám = tắt)."""
    img = Image.new("RGBA", (WORK_W, 30), (10, 12, 18, 170))
    d = ImageDraw.Draw(img)
    x = 12
    for key, name, on in [("H", "highlight", opts.highlight), ("T", "tag tốc độ", opts.tag),
                          ("P", "bảng", opts.panel), ("M", "sơ đồ", opts.minimap)]:
        txt = f"[{key}] {name}"
        d.text((x, 6), txt, font=font(14), fill=(255, 200, 40, 255) if on else (120, 120, 120, 255))
        x += int(font(14).getlength(txt)) + 18
    status = f"{'DỪNG' if paused else 'ĐANG PHÁT'}  {t:4.1f}s / {total:.1f}s    [SPACE] dừng  [A/D] tua  [Q] thoát"
    d.text((x + 16, 6), status, font=font(14, False), fill=(230, 230, 230, 255))
    arr = np.array(img).astype(np.float32)
    a = arr[:, :, 3:4] / 255.0
    frame[:30] = (frame[:30] * (1 - a) + arr[:, :, 2::-1] * a).astype(np.uint8)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--reanalyze", action="store_true")
    args = ap.parse_args()

    cache = Path("outputs") / f"{Path(args.video).stem}.json"
    if cache.exists() and not args.reanalyze:
        analysis = load(cache)
    else:
        print("Đang phân tích video lần đầu (chỉ cần làm 1 lần)...")
        analysis = analyze(args.video)
        save(analysis, cache)

    opts = Options()
    renderer = Renderer(analysis, opts)
    fps, n = analysis["fps"], analysis["n_frames"]
    cap = cv2.VideoCapture(args.video)

    def read_at(j):
        cap.set(cv2.CAP_PROP_POS_FRAMES, j)
        return read_next()

    def read_next():
        ok, raw = cap.read()
        return cv2.resize(raw, (WORK_W, WORK_H)) if ok else None

    win = "Tennis Highlight"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, WORK_W, WORK_H)

    i, paused = 0, False
    frame = read_at(0)
    toggles = {ord("h"): "highlight", ord("t"): "tag", ord("p"): "panel", ord("m"): "minimap"}
    while True:
        t0 = time.time()
        shown = draw_hud(renderer.draw(frame, i), opts, paused, i / fps, n / fps)
        cv2.imshow(win, shown)
        spent_ms = (time.time() - t0) * 1000
        key = cv2.waitKey(30 if paused else max(1, int(1000 / fps - spent_ms))) & 0xFF

        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in toggles:
            setattr(opts, toggles[key], not getattr(opts, toggles[key]))
        elif key in (ord("a"), ord("d")):
            i = int(np.clip(i + (3 * fps if key == ord("d") else -3 * fps), 0, n - 1))
            frame = read_at(i)
            continue
        elif paused and key in (ord(","), ord(".")):
            i = int(np.clip(i + (1 if key == ord(".") else -1), 0, n - 1))
            frame = read_at(i)
            continue

        if not paused:
            i += 1
            nxt = read_next() if i < n else None
            if nxt is None:  # hết video -> phát lại từ đầu
                i, nxt = 0, read_at(0)
            frame = nxt
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

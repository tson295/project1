"""Trình phát video có highlight bóng + tốc độ.

  uv run python app.py data/videos/sample.mp4          # chạy TRỰC TIẾP: xử lý tới đâu chiếu tới đó
  uv run python app.py data/videos/sample.mp4 --live   # bắt chạy trực tiếp lại dù đã có kết quả cũ

Chế độ trực tiếp: mỗi frame vừa đọc được đưa ngay vào pipeline online, hình hiện ra chậm hơn
đầu vào ~0,3 s (thời gian chờ để chốt vị trí bóng). Không tua được vì chưa có tương lai.
Hết video, kết quả lưu vào outputs/<tên>.json; từ đó (và các lần mở sau) là chế độ xem lại,
tua thoải mái, hình vẽ giống hệt lúc trực tiếp (chỉ vẽ những gì đã biết tại thời điểm đó).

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
from tennis.online import OnlineAnalyzer, iter_frames, load, save, summarize_latency, video_fps
from tennis.render import Options, Renderer, font


def draw_hud(frame, opts: Options, paused: bool, t: float, total: float, live: bool = False):
    """Thanh trạng thái trên cùng: phím nào đang bật (vàng = bật, xám = tắt)."""
    img = Image.new("RGBA", (WORK_W, 30), (10, 12, 18, 170))
    d = ImageDraw.Draw(img)
    x = 12
    for key, name, on in [("H", "highlight", opts.highlight), ("T", "tag tốc độ", opts.tag),
                          ("P", "bảng", opts.panel), ("M", "sơ đồ", opts.minimap)]:
        txt = f"[{key}] {name}"
        d.text((x, 6), txt, font=font(14), fill=(255, 200, 40, 255) if on else (120, 120, 120, 255))
        x += int(font(14).getlength(txt)) + 18
    if live:
        status = f"TRỰC TIẾP (trễ {total:.1f}s)  {t:4.1f}s    [SPACE] dừng  [Q] thoát"
    else:
        status = f"{'DỪNG' if paused else 'XEM LẠI'}  {t:4.1f}s / {total:.1f}s    [SPACE] dừng  [A/D] tua  [Q] thoát"
    d.text((x + 16, 6), status, font=font(14, False), fill=(230, 230, 230, 255))
    arr = np.array(img).astype(np.float32)
    a = arr[:, :, 3:4] / 255.0
    frame[:30] = (frame[:30] * (1 - a) + arr[:, :, 2::-1] * a).astype(np.uint8)
    return frame


TOGGLES = {ord("h"): "highlight", ord("t"): "tag", ord("p"): "panel", ord("m"): "minimap"}


def live(video, cache, opts, win) -> bool:
    """Chạy pipeline online và chiếu ngay. Trả False nếu người dùng thoát giữa chừng."""
    fps = video_fps(video)
    an = OnlineAnalyzer(fps, video=str(video))
    renderer = Renderer(an.a, opts)
    delay_s = an.delay / fps
    paused = False
    frames = iter_frames(video)
    while True:
        frame = None if paused else next(frames, None)
        ready = an.push(frame) if frame is not None else ([] if paused else an.finish())
        for j, img in ready:
            t0 = time.time()
            cv2.imshow(win, draw_hud(renderer.draw(img, j), opts, paused, j / fps, delay_s, live=True))
            key = cv2.waitKey(max(1, int(1000 / fps - (time.time() - t0) * 1000))) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key == ord(" "):
                paused = not paused
            elif key in TOGGLES:
                setattr(opts, TOGGLES[key], not getattr(opts, TOGGLES[key]))
        if paused:
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" "):
                paused = False
            elif key in (ord("q"), 27):
                return False
        if frame is None and not paused:
            break
    an.a["latency"] = summarize_latency(an.a)
    save(an.a, cache)
    print("Đã lưu kết quả:", cache, "| tốc độ xử lý:", an.a["timing"]["analysis_fps"], "fps")
    return True


def replay(video, analysis, opts, win):
    renderer = Renderer(analysis, opts)
    fps, n = analysis["fps"], analysis["n_frames"]
    cap = cv2.VideoCapture(str(video))

    def read_at(j):
        cap.set(cv2.CAP_PROP_POS_FRAMES, j)
        return read_next()

    def read_next():
        ok, raw = cap.read()
        return cv2.resize(raw, (WORK_W, WORK_H)) if ok else None

    i, paused = 0, False
    frame = read_at(0)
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
        elif key in TOGGLES:
            setattr(opts, TOGGLES[key], not getattr(opts, TOGGLES[key]))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--live", action="store_true", help="chạy trực tiếp lại dù đã có outputs/<tên>.json")
    args = ap.parse_args()

    cache = Path("outputs") / f"{Path(args.video).stem}.json"
    opts = Options()
    win = "Tennis Highlight"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, WORK_W, WORK_H)
    ok = True
    if args.live or not cache.exists() or "delay_frames" not in load(cache):   # file cũ của bản offline: chạy lại
        ok = live(args.video, cache, opts, win)
    if ok:
        replay(args.video, load(cache), opts, win)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

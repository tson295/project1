"""Xử lý 1 video theo kiểu THỜI GIAN THỰC: đọc frame nào xử lý frame đó, vẽ và ghi ra ngay
(chậm hơn đầu vào một khoảng cố định ~0,3 s). Không có bước "xem hết video rồi mới tính".

  uv run python process_video.py data/videos/sample.mp4
  -> outputs/sample.json            kết quả (quỹ đạo, sân, cú đánh, tốc độ, độ trễ, tốc độ xử lý)
  -> outputs/sample_highlight.mp4   video đã vẽ highlight

  --ball v1      dùng TrackNet v1 cũ thay cho WASB (để so sánh)
  --fill-s 0     không lấp lỗ mất bóng -> trễ hiển thị giảm còn ~0,1 s, vệt bóng đứt đoạn hơn
  --fp32         trên GPU NVIDIA: tắt chế độ tính 16-bit (chậm hơn ~3 lần trên T4)
"""
import argparse
import json
import time
from pathlib import Path

import cv2

import tennis.model as tennis_model
from tennis.ball import WORK_H, WORK_W
from tennis.online import Config, OnlineAnalyzer, iter_frames, save, summarize_latency, video_fps
from tennis.render import Options, Renderer


def open_writer(path, fps):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (WORK_W, WORK_H))
        if w.isOpened():
            return w
    raise RuntimeError("không mở được VideoWriter")


def run(video, out_dir="outputs", cfg: Config | None = None, device=None, minimap=True, write_video=True,
        verbose=True) -> dict:
    fps = video_fps(video)
    an = OnlineAnalyzer(fps, cfg, device, video=str(video))
    renderer = Renderer(an.a, Options(minimap=minimap))
    stem = Path(video).stem
    writer = open_writer(Path(out_dir) / f"{stem}_highlight.mp4", fps) if write_video else None
    t_read = t_render = 0.0
    t_start = time.perf_counter()

    def emit(ready):
        nonlocal t_render
        t0 = time.perf_counter()
        for j, frame in ready:
            img = renderer.draw(frame, j)
            if writer is not None:
                writer.write(img)
        t_render += time.perf_counter() - t0

    frames = iter_frames(video)
    while True:
        t0 = time.perf_counter()
        frame = next(frames, None)
        t_read += time.perf_counter() - t0
        if frame is None:
            break
        emit(an.push(frame))
        if verbose and an.i % 100 == 0:
            print(f"  frame {an.i}", flush=True)
    emit(an.finish())
    if writer is not None:
        writer.release()

    a = an.a
    n = a["n_frames"]
    wall = time.perf_counter() - t_start
    a["timing"]["ms_per_frame"]["read_video"] = round(1000 * t_read / n, 2)
    a["timing"]["ms_per_frame"]["render"] = round(1000 * t_render / n, 2)
    a["timing"]["end_to_end_fps"] = round(n / wall, 1)
    a["latency"] = summarize_latency(a)
    save(a, Path(out_dir) / f"{stem}.json")
    return a


def print_summary(a):
    n = a["n_frames"]
    print(f"\n{Path(a['video']).name}: bóng thấy ở {sum(p is not None for p in a['track'])}/{n} frame | "
          f"chạm vợt {len(a['hits'])} | nảy {len(a['bounces'])} | đo được {len(a['shots'])} cú")
    for s in a["shots"]:
        print(f"  {'vợt→nảy' if s['kind'] == 'hit_bounce' else 'vợt→vợt'} frame {s['hit_frame']:4d}→{s['to_frame']:4d}: "
              f"{s['dist_m']:5.1f} m trong {s['time_s']:.2f}s | lúc rời vợt ≈ {s['launch_kmh']:5.1f} km/h | "
              f"biết sau điểm cuối {(s['known_at'] - s['to_frame']) / a['fps']:.2f}s")
    print("cặp sự kiện bị bỏ (không ra số):", json.dumps(a.get("skipped_pairs", {}), ensure_ascii=False))
    print("thời gian (ms/frame):", json.dumps(a["timing"]["ms_per_frame"]), "| fps toàn bộ:", a["timing"]["end_to_end_fps"])
    print("độ trễ:", json.dumps(a["latency"], ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--ball", default="wasb", choices=["wasb", "v1"])
    ap.add_argument("--fill-s", type=float, default=Config.fill_s)
    ap.add_argument("--no-players", action="store_true", help="không chạy YOLO tìm chân người đánh")
    ap.add_argument("--no-minimap", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="chỉ ghi JSON (đo tốc độ xử lý)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fp32", action="store_true", help="GPU NVIDIA: tính 32-bit thay vì 16-bit")
    args = ap.parse_args()
    tennis_model.FP16 = not args.fp32
    cfg = Config(ball=args.ball, fill_s=args.fill_s, players=not args.no_players)
    a = run(args.video, args.out_dir, cfg, args.device, minimap=not args.no_minimap, write_video=not args.no_video)
    print_summary(a)
    if not args.no_video:
        print("Đã xuất:", Path(args.out_dir) / f"{Path(args.video).stem}_highlight.mp4")

"""Xử lý 1 video: phân tích + xuất video đã highlight.

  uv run python process_video.py data/videos/sample.mp4
  -> outputs/sample.json       (kết quả phân tích, dùng lại cho player)
  -> outputs/sample_highlight.mp4
"""
import argparse
from pathlib import Path

from tennis.pipeline import analyze, load, render_video, save
from tennis.render import Options

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--out-dir", default="outputs")
ap.add_argument("--reanalyze", action="store_true", help="bỏ qua cache JSON, phân tích lại")
ap.add_argument("--no-minimap", action="store_true")
args = ap.parse_args()

stem = Path(args.video).stem
json_path = Path(args.out_dir) / f"{stem}.json"
if json_path.exists() and not args.reanalyze:
    a = load(json_path)
else:
    a = analyze(args.video)
    save(a, json_path)

print(f"\nBóng thấy ở {sum(p is not None for p in a['raw_track'])}/{a['n_frames']} frame | "
      f"cú đánh: {a['hits']} | điểm nảy: {a['bounces']}")
for s in a["shots"]:
    print(f"  cú đánh frame {s['hit_frame']:4d} -> nảy {s['bounce_frame']:4d}: "
          f"{s['dist_m']:5.1f} m trong {s['time_s']:.2f}s | TB {s['avg_kmh']:5.1f} km/h "
          f"| lúc rời vợt ≈ {s['launch_kmh']:5.1f} km/h {'' if s['hitter_found'] else '(không thấy người đánh)'}")

render_video(args.video, a, Path(args.out_dir) / f"{stem}_highlight.mp4",
             Options(minimap=not args.no_minimap))
print("Đã xuất:", Path(args.out_dir) / f"{stem}_highlight.mp4")

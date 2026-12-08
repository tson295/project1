"""Chạy toàn bộ phần nặng trên Kaggle (GPU T4), không chạy trên Mac.

Kaggle notebook này đọc 2 dataset riêng tư:
  <user>/project1-tennis-data  videos/*.mp4, tennis/game8..10 (bộ test có đáp án), weights/
  <user>/project1-code         tennis/, scripts/, process_video.py (bản code hiện tại)
và làm:
  1. Chấm tìm bóng trên bộ test: WASB chạy theo dòng (như pipeline thật) và TrackNet v1 cũ.
  2. Chấm tìm lúc chạm vợt / lúc nảy (online) trên đường bay thật và đường bay của WASB.
  3. Chạy cả pipeline online trên 6 video, đo tốc độ xử lý + độ trễ; chạy lại với TrackNet v1 để so.
  4. Kiểm tra chế độ 16-bit (mặc định trên GPU NVIDIA) không làm sai: chạy lại bằng 32-bit rồi so
     (tìm bóng trên bộ test, chạm vợt/nảy, nhận diện sân, và các cú đo được trên 6 video).
Kết quả nằm trong /kaggle/working/out, tải về bằng:  kaggle kernels output <user>/project1-online-run -p <thư mục>
Chỉ cần chạy lại một phần thì bớt tên bước trong STEPS (Kaggle không truyền tham số dòng lệnh cho notebook).
"""
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

# eval: chấm bóng + sự kiện trên bộ test | videos: 6 video (WASB, có ghi video) | v1: 6 video bằng TrackNet v1
# fp32: 6 video + sân ở chế độ 32-bit để so với 16-bit | report: ảnh tổng hợp các cú đo được
STEPS = {"eval", "videos", "v1", "fp32", "report"}


def find(name):
    hits = [p for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if os.path.isdir(p)]
    if not hits:
        sys.exit(f"không thấy {name} trong /kaggle/input")
    return Path(hits[0])


def run(cmd):
    print("\n$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=PROJ)


DATA = find("weights").parent
CODE = Path(glob.glob("/kaggle/input/**/process_video.py", recursive=True)[0]).parent
PROJ = Path("/kaggle/working/proj")
OUT = Path("/kaggle/working/out")
print("data:", DATA, "| code:", CODE, flush=True)

shutil.copytree(CODE, PROJ, dirs_exist_ok=True)
(PROJ / "data").mkdir(exist_ok=True)
for src, dst in [(DATA / "weights", PROJ / "weights"), (DATA / "videos", PROJ / "data" / "videos"),
                 (DATA / "tennis", PROJ / "data" / "tennis")]:
    if not dst.exists():
        dst.symlink_to(src)
OUT.mkdir(exist_ok=True)

run(f"{sys.executable} -m pip install -q ultralytics catboost 2>&1 | tail -2")
run("nvidia-smi --query-gpu=name,memory.total --format=csv")

videos = sorted((PROJ / "data" / "videos").glob("*.mp4"))
if "eval" in STEPS:
    # 1. tìm bóng trên bộ test
    run(f"{sys.executable} scripts/eval_ball.py --data data/tennis --models wasb_online wasb_online_fp32 v1 "
        f"--out {OUT}/eval_ball")
    # 2. chạm vợt / nảy
    run(f"{sys.executable} scripts/eval_events.py --data data/tennis --models gt wasb_online wasb_online_fp32 "
        f"--preds-dir {OUT}/eval_ball --out {OUT}/eval_events.json")
# 3. pipeline online trên 6 video (WASB), rồi bản TrackNet v1 để so
if "videos" in STEPS:
    for v in videos:
        run(f"{sys.executable} process_video.py {v} --out-dir {OUT}/videos")
if "v1" in STEPS:
    for v in videos:
        run(f"{sys.executable} process_video.py {v} --out-dir {OUT}/videos_v1 --ball v1 --no-video")
# 4. 16-bit so với 32-bit
if "fp32" in STEPS:
    for v in videos:
        run(f"{sys.executable} process_video.py {v} --out-dir {OUT}/videos_fp32 --fp32 --no-video")
    run(f"{sys.executable} scripts/check_fp16.py {' '.join(map(str, videos))} --out {OUT}/check_fp16.json")
if "report" in STEPS:
    (OUT / "videos" / "debug").mkdir(parents=True, exist_ok=True)
    names = " ".join(v.stem for v in videos)
    run(f"{sys.executable} scripts/batch_report.py {names} --out-dir {OUT}/videos")
print("\nXONG", flush=True)

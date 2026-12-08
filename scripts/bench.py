"""Đo tốc độ từng model trên máy hiện tại (mili-giây cho 1 lần chạy, càng nhỏ càng tốt).

Đo riêng phần GPU (model) và phần CPU (chuẩn bị ảnh, hậu xử lý) để biết chỗ nào chậm.
Mỗi model đo ở float32 và float16 (nửa độ chính xác, GPU NVIDIA chạy nhanh hơn nhiều).

  uv run python scripts/bench.py            # chạy trên GPU nếu có
"""
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tennis.court import CourtDetector  # noqa: E402
from tennis.model import load_tracknet, pick_device  # noqa: E402
from tennis.wasb import WASBDetector, blobs, load_wasb  # noqa: E402

device = pick_device()
W = ROOT / "weights"


def sync():
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timeit(fn, n=30, warm=5):
    for _ in range(warm):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    sync()
    return round(1000 * (time.perf_counter() - t) / n, 2)


info = {"device": device, "torch": torch.__version__, "python": platform.python_version(), "cpu": platform.processor()}
if device == "cuda":
    info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                capability=torch.cuda.get_device_capability(0), arch_list=torch.cuda.get_arch_list())
    a = torch.randn(4096, 4096, device=device)
    ms = timeit(lambda: a @ a, n=20)
    info["matmul_fp32_tflops"] = round(2 * 4096 ** 3 / (ms / 1000) / 1e12, 2)
    a16 = a.half()
    ms = timeit(lambda: a16 @ a16, n=20)
    info["matmul_fp16_tflops"] = round(2 * 4096 ** 3 / (ms / 1000) / 1e12, 2)
print(json.dumps(info), flush=True)

res = {}
models = {
    "wasb (1 lần = 3 frame)": (load_wasb(str(W / "wasb" / "wasb_tennis_best.pth.tar"), device), (1, 9, 288, 512)),
    "court (1 frame)": (load_tracknet(str(W / "court_kps.pt"), 3, 15, device), (1, 3, 360, 640)),
    "tracknet v1 (1 frame)": (load_tracknet(str(W / "ball_tracknet.pt"), 9, 256, device), (1, 9, 360, 640)),
}
benchmarks = [False, True] if device == "cuda" else [False]
for name, (m, shape) in models.items():
    x = torch.rand(*shape, device=device)
    for bench in benchmarks:
        torch.backends.cudnn.benchmark = bench
        key = name + (" cudnn.benchmark" if bench else "")
        with torch.no_grad():
            r = {"fp32": timeit(lambda: m(x))}
            if device in ("cuda", "mps"):
                with torch.autocast(device_type=device, dtype=torch.float16):
                    r["fp16"] = timeit(lambda: m(x))
        res[key] = r
        print(key, r, flush=True)

# phần CPU của từng bước (không dính GPU)
frame = np.random.randint(0, 255, (720, 1280, 3), np.uint8)
det = WASBDetector(str(W / "wasb" / "wasb_tennis_best.pth.tar"), device)
det._prep(frame)
hm = np.zeros((288, 512), np.float32)
hm[100:106, 200:206] = 0.9
cpu = {
    "wasb_chuan_bi_anh (1 frame)": timeit(lambda: det._prep(frame), n=50),
    "wasb_tim_dom (1 frame)": timeit(lambda: blobs(hm, det.inv), n=50),
    "resize_1280x720": timeit(lambda: cv2.resize(frame, (1280, 720)), n=50),
}
court = CourtDetector(str(W / "court_kps.pt"), device)
cpu["court_toan_bo (1 lần, gồm model)"] = timeit(lambda: court.detect(frame), n=10, warm=2)
print("cpu", cpu, flush=True)
res["cpu_ms"] = cpu
res["info"] = info
out = ROOT / "outputs" / "bench.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))

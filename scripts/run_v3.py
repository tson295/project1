"""Chạy TrackNetV3 bằng đúng script predict.py của tác giả, trên các thư mục frame tennis.

Weights là bản công khai của tác giả, học trên CẦU LÔNG (quả cầu), chưa từng thấy bóng tennis.
predict.py vốn đọc file video. Ở đây t "giả" video: đưa thẳng các frame jpg vào để khỏi nén lại thành mp4
và làm thay đổi ảnh. Mọi bước còn lại giữ nguyên code gốc: ảnh nền trung vị, cửa sổ 8 frame,
cách gộp dự đoán, InpaintNet.

Ghi preds_<name>.json cùng định dạng với eval_ball.py: {đường_dẫn_frame: [x, y] hoặc null}.

  python scripts/run_v3.py --data data/tennis --games game8 game9 game10 --out outputs/eval_ball/test \
      --mode nonoverlap                   # -> preds_tracknetv3.json
  python scripts/run_v3.py ... --mode weight --inpaint   # -> preds_tracknetv3_full.json (đúng mặc định của tác giả)
"""
import argparse
import csv
import json
import runpy
import sys
import tempfile
import time
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "third_party" / "TrackNetV3"


def _setup():
    """Vá vài chỗ để predict.py gốc đọc frame có sẵn thay vì file video. Chạy trong tiến trình con."""
    sys.path.insert(0, str(V3))
    import numpy as np
    import utils.general as G
    import dataset as D

    frames = {}
    G.generate_frames = lambda f: frames[f]  # predict.py lấy frame qua hàm này

    class _FakeCap:  # predict.py chỉ mở video để hỏi kích thước
        def __init__(self, f):
            self.h, self.w = frames[f][0].shape[:2]

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_WIDTH: self.w, cv2.CAP_PROP_FRAME_HEIGHT: self.h}.get(prop, 0)

    real_cap = cv2.VideoCapture
    cv2.VideoCapture = lambda f, *a: _FakeCap(f) if f in frames else real_cap(f, *a)
    real_dl = torch.utils.data.DataLoader
    torch.utils.data.DataLoader = lambda *a, **k: real_dl(*a, **{**k, "num_workers": 0})  # frame nằm sẵn trong RAM

    # Ảnh nền: code gốc lấy trung vị trên frame cỡ gốc (np.median đổi sang float64: clip 586 frame 1280×720 cần
    # ~13 GB RAM) rồi mới thu về 512×288. Ở đây thu nhỏ trước rồi mới lấy trung vị: kết quả gần như y hệt.
    real_ds = D.Shuttlecock_Trajectory_Dataset

    def _ds(*a, **k):
        if k.get("frame_arr") is not None and k.get("median") is None and k.get("bg_mode") == "concat":
            small = np.stack([cv2.resize(np.ascontiguousarray(f), (G.WIDTH, G.HEIGHT), interpolation=cv2.INTER_AREA)
                              for f in k["frame_arr"]])
            k["median"] = np.median(small, 0).astype("uint8")  # (H, W, 3): dataset tự resize (giữ cỡ) rồi đảo trục
        return real_ds(*a, **k)

    D.Shuttlecock_Trajectory_Dataset = _ds
    return frames


def run_clip(cd, mode, inpaint, ckpt):
    """Một clip, chạy trong tiến trình con riêng: xong là trả hết RAM (chạy chung một tiến trình thì RAM dồn tới tràn)."""
    frames = _setup()
    cd = Path(cd)
    paths = sorted(p for p in cd.glob("*.jpg") if not p.name.startswith("._"))  # bỏ file rác "._" của macOS
    key = f"/fake/{cd.parent.name}__{cd.name}.mp4"
    frames[key] = [cv2.imread(str(p)) for p in paths]
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = ["predict.py", "--video_file", key, "--tracknet_file", f"{ckpt}/TrackNet_best.pt",
                    "--save_dir", tmp, "--eval_mode", mode, "--batch_size", "16"]
        if inpaint:
            sys.argv += ["--inpaintnet_file", f"{ckpt}/InpaintNet_best.pt"]
        t0 = time.time()
        runpy.run_path(str(V3 / "predict.py"), run_name="__main__")
        dt = time.time() - t0
        preds = {}
        with open(Path(tmp) / f"{cd.parent.name}__{cd.name}_ball.csv") as f:
            for r in csv.DictReader(f):
                i = int(r["Frame"])
                if i < len(paths):
                    preds[str(paths[i].resolve())] = [float(r["X"]), float(r["Y"])] if r["Visibility"] == "1" else None
    return preds, len(paths), dt


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="nonoverlap", choices=["nonoverlap", "weight"])
    ap.add_argument("--inpaint", action="store_true", help="thêm InpaintNet (bước sửa quỹ đạo của V3)")
    ap.add_argument("--ckpt", default=str(ROOT / "weights" / "tracknetv3"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N clip đầu (thử nhanh)")
    args = ap.parse_args()
    name = args.name or ("tracknetv3_full" if args.inpaint else "tracknetv3")

    clips = [cd for g in args.games for cd in sorted((Path(args.data) / g).iterdir()) if cd.is_dir()]
    if args.limit:
        clips = clips[:args.limit]
    ctx = mp.get_context("spawn")
    preds, n_frames, t_total = {}, 0, 0.0
    for cd in clips:
        with ctx.Pool(1) as pool:
            p, n, dt = pool.apply(run_clip, (str(cd), args.mode, args.inpaint, args.ckpt))
        preds.update(p)
        n_frames += n
        t_total += dt
        print(f"{cd.parent.name}/{cd.name}: {n} frame", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"preds_{name}.json").write_text(json.dumps(preds))
    # tốc độ này gồm cả nạp model mỗi clip và đọc ảnh, chỉ để tham khảo
    print(json.dumps({"model": name, "frames": n_frames, "fps_tham_khao": round(n_frames / t_total, 1)}))


if __name__ == "__main__":
    main()

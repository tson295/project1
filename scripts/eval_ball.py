"""So sánh các model tìm bóng trên phần test của bộ dữ liệu tennis TrackNet (game 8–10).

Chấm điểm giống hệt bài báo WASB (Bảng 2), áp dụng chung cho mọi model:
  - GT có bóng, model có đoán, lệch < τ pixel  -> TP (đúng)
  - GT có bóng, model có đoán, lệch >= τ       -> FP1 (đoán sai chỗ)
  - GT không có bóng, model vẫn đoán           -> FP2 (báo bóng ma)
  - GT có bóng, model không đoán               -> FN (bỏ sót)
  - GT không có bóng, model không đoán         -> TN
  Precision = TP / (TP + FP1 + FP2), Recall = TP / (TP + FN), F1 = trung bình điều hoà của hai số đó.
τ = 4 px như bài báo, kèm τ = 10 px (sát nhu cầu vẽ highlight hơn). Toạ độ tính ở độ phân giải gốc 1280×720.

Các model:
  v1        TrackNet v1 + luật chọn đốm hiện tại (tennis/ball.py), weights yastrebksv
  v1_clean  như v1, thêm bước làm sạch quỹ đạo (tennis/events.py)
  tracknetv2, wasb   code + weights của WASB-SBDT (nttcom), cách chạy theo GET_STARTED.md của họ

Chạy bằng môi trường của WASB (cần hydra, timm...):
  third_party/WASB-SBDT/.venv/bin/python scripts/eval_ball.py --data data/tennis --models v1 v1_clean tracknetv2 wasb
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WASB_SRC = ROOT / "third_party" / "WASB-SBDT" / "src"
TEST_GAMES = ["game8", "game9", "game10"]  # đổi bằng --games


# ------------------------------------------------------------------ GT
def load_gt(data: Path, games):
    """{(game, clip): [(frame_path, visible, x, y), ...]} theo thứ tự frame."""
    sys.path.insert(0, str(WASB_SRC))
    from utils import load_csv_tennis  # dùng đúng hàm đọc nhãn của WASB

    clips = {}
    for g in games:
        for clip_dir in sorted((data / g).iterdir()):
            if not clip_dir.is_dir():
                continue
            gt = load_csv_tennis(str(clip_dir / "Label.csv"), [1, 2])
            frames = sorted(p for p in clip_dir.glob("*.jpg"))
            rows = []
            for p in frames:
                c = gt[int(p.stem)]["center"]
                rows.append((str(p), bool(c.is_visible), float(c.x), float(c.y)))
            clips[(g, clip_dir.name)] = rows
    return clips


# ------------------------------------------------------------------ chấm điểm
def score(preds: dict, clips: dict, tau: float):
    tp = fp1 = fp2 = fn = tn = 0
    for rows in clips.values():
        for path, vis, x, y in rows:
            p = preds.get(path)
            if vis:
                if p is None:
                    fn += 1
                elif np.hypot(p[0] - x, p[1] - y) < tau:
                    tp += 1
                else:
                    fp1 += 1
            else:
                if p is None:
                    tn += 1
                else:
                    fp2 += 1
    prec = tp / max(1, tp + fp1 + fp2)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, tp + tn + fp1 + fp2 + fn)
    return dict(tau=tau, tp=tp, fp1=fp1, fp2=fp2, fn=fn, tn=tn,
                precision=round(100 * prec, 1), recall=round(100 * rec, 1),
                f1=round(100 * f1, 1), accuracy=round(100 * acc, 1))


# ------------------------------------------------------------------ v1 (code hiện tại)
def run_v1(clips, device, clean: bool):
    sys.path.insert(0, str(ROOT))
    from tennis.ball import WORK_H, WORK_W, BallDetector
    from tennis.events import interpolate_gaps, remove_outliers

    det = BallDetector(str(ROOT / "weights" / "ball_tracknet.pt"), device)
    preds, t_model, n = {}, 0.0, 0
    for rows in clips.values():
        det.reset()
        det.track = []
        h0 = w0 = None
        t0 = time.time()
        for path, *_ in rows:
            img = cv2.imread(path)
            h0, w0 = img.shape[:2]
            det.feed(cv2.resize(img, (WORK_W, WORK_H)))
        track = det.finish()
        t_model += time.time() - t0
        n += len(rows)
        if clean:
            track = interpolate_gaps(remove_outliers(track))
        sx, sy = w0 / WORK_W, h0 / WORK_H
        for (path, *_), p in zip(rows, track):
            preds[path] = None if p is None else (p[0] * sx, p[1] * sy)
    return preds, n / t_model


# ------------------------------------------------------------------ WASB / TrackNetV2
def run_wasb(name, data: Path, device: str, games):
    sys.path.insert(0, str(WASB_SRC))
    from hydra import compose, initialize_config_dir

    from dataloaders import build_dataloader
    from detectors import build_detector
    from trackers import build_tracker

    ov = [f"dataset=tennis", f"dataset.root_dir={data}", f"runner.device={device}",
          "dataloader.test_num_workers=0", "dataloader.inference_video_num_workers=0",
          "dataset.test.matches=[" + ",".join(games) + "]",
          f"+output_dir={ROOT / 'outputs' / 'eval_ball' / 'hydra'}"]
    if name == "wasb":
        ov += ["model=wasb", f"detector.model_path={ROOT / 'weights/wasb/wasb_tennis_best.pth.tar'}"]
    else:  # đúng lệnh trong GET_STARTED.md của WASB cho TrackNetV2
        ov += ["model=tracknetv2", "detector.postprocessor.use_hm_weight=False", "tracker=intra_frame_peak",
               f"detector.model_path={ROOT / 'weights/wasb/tracknetv2_tennis_best.pth.tar'}"]
    with initialize_config_dir(config_dir=str(WASB_SRC / "configs"), version_base=None):
        cfg = compose(config_name="eval", overrides=ov)
    _, _, _, loaders = build_dataloader(cfg)
    detector, tracker = build_detector(cfg), build_tracker(cfg)

    preds, t_model, n = {}, 0.0, 0
    with torch.no_grad():
        for key, lg in loaders.items():
            det_results = {}
            t0 = time.time()
            for imgs, hms, trans, xys_gt, visis_gt, img_paths in lg["clip_loader"]:
                res, _ = detector.run_tensor(imgs, trans)
                img_paths = [list(t) for t in img_paths]
                for ib in res:
                    for ie in res[ib]:
                        det_results.setdefault(img_paths[ie][ib], []).extend(res[ib][ie])
            tracker.refresh()
            for path in sorted(det_results):  # tên frame 0000.jpg... nên sort = đúng thứ tự thời gian
                r = tracker.update(det_results[path])
                preds[str(Path(path))] = (r["x"], r["y"]) if r["visi"] else None
            t_model += time.time() - t0
            n += len(det_results)
    return preds, n / t_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "tennis"))
    ap.add_argument("--models", nargs="+", default=["v1", "v1_clean", "tracknetv2", "wasb"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_ball"))
    ap.add_argument("--games", nargs="+", default=TEST_GAMES)
    ap.add_argument("--no-gt", action="store_true", help="video thật chưa gán nhãn: chỉ đếm %% frame có bóng")
    args = ap.parse_args()

    data = Path(args.data).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_gt(data, args.games)
    n_frames = sum(len(r) for r in clips.values())
    n_vis = sum(v for r in clips.values() for _, v, _, _ in r)
    print(f"{len(clips)} clip, {n_frames} frame, {n_vis} frame có bóng")

    results = {}
    for m in args.models:
        if m in ("v1", "v1_clean"):
            preds, fps = run_v1(clips, args.device, clean=(m == "v1_clean"))
        else:
            preds, fps = run_wasb(m, data, args.device, args.games)
        missing = sum(1 for r in clips.values() for p, *_ in r if p not in preds)
        results[m] = {"fps": round(fps, 1), "missing_frames": missing}
        if args.no_gt:  # không có đáp án: chỉ đếm tỉ lệ frame có đoán bóng, theo từng video
            results[m]["detect_rate"] = {g: round(100 * sum(preds.get(p) is not None for k, r in clips.items() if k[0] == g
                                                            for p, *_ in r) / sum(len(r) for k, r in clips.items() if k[0] == g), 1)
                                         for g in args.games}
        else:
            results[m]["tau4"] = score(preds, clips, 4)
            results[m]["tau10"] = score(preds, clips, 10)
        (out / f"preds_{m}.json").write_text(json.dumps(preds))
        print(m, json.dumps(results[m], ensure_ascii=False))
    (out / "results.json").write_text(json.dumps({"n_clips": len(clips), "n_frames": n_frames,
                                                  "n_visible": n_vis, "models": results}, indent=2))


if __name__ == "__main__":
    main()

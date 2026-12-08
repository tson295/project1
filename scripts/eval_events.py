"""Chấm bước tìm LÚC CHẠM VỢT (hit) và LÚC NẢY (bounce) của pipeline online, so với đáp án đánh dấu tay.

Bộ test tennis (game 8–10) có cột status: 1 = khung chạm vợt, 2 = khung bóng nảy.
Đưa từng vị trí bóng vào đúng như pipeline thật làm (tennis/online.py: TrackEvents = làm sạch + lấp lỗ
+ CatBoost tìm nảy + luật đổi chiều tìm cú đánh, tất cả chỉ nhìn quá khứ + độ trễ cố định), trên các loại đường bay:
  gt           vị trí bóng THẬT do người đánh dấu  -> lỗi còn lại là lỗi của chính bước tìm sự kiện
  wasb_online  vị trí do WASB tìm, chạy theo dòng (scripts/eval_ball.py --models wasb_online)
  wasb, tracknetv2, ...  file preds_<tên>.json có sẵn trong --preds-dir
Một sự kiện tìm ra được tính là ĐÚNG nếu cách sự kiện thật cùng loại không quá --tol khung (mỗi sự kiện thật chỉ khớp 1 lần).
Kèm độ trễ: sự kiện xảy ra ở frame f, hệ thống biết khi frame đầu vào thứ k vừa tới -> trễ (k - f) frame
(đường bay từ model cộng thêm 2 frame chờ WASB đủ nhóm 3 frame).

  .venv/bin/python scripts/eval_events.py --models gt wasb_online
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tennis.online import Config, TrackEvents  # noqa: E402

FPS = 30.0
MODEL_LAG = {"gt": 0, "v1": 0, "v1_clean": 0}   # còn lại: 2 frame (WASB / TrackNetV2 chạy nhóm 3 frame)


def load_clips(data, games):
    clips = []
    for g in games:
        for cd in sorted((data / g).iterdir()):
            if not cd.is_dir():
                continue
            rows = list(csv.DictReader(open(cd / "Label.csv")))
            clips.append(dict(
                name=f"{g}/{cd.name}",
                paths=[str((cd / r["file name"]).resolve()) for r in rows],
                gt=[(float(r["x-coordinate"]), float(r["y-coordinate"])) if r["visibility"] in ("1", "2") else None for r in rows],
                hits=[i for i, r in enumerate(rows) if r["status"].strip() == "1"],
                bounces=[i for i, r in enumerate(rows) if r["status"].strip() == "2"]))
    return clips


def match(pred, true, tol):
    """Ghép tham lam theo khoảng cách nhỏ nhất. Trả về số cặp khớp và danh sách độ lệch (khung)."""
    pairs = sorted((abs(p - t), p, t) for p in pred for t in true if abs(p - t) <= tol)
    used_p, used_t, offs = set(), set(), []
    for d, p, t in pairs:
        if p not in used_p and t not in used_t:
            used_p.add(p)
            used_t.add(t)
            offs.append(p - t)
    return len(offs), offs


def pr(n_match, n_pred, n_true):
    p = n_match / max(1, n_pred)
    r = n_match / max(1, n_true)
    return dict(tim_ra=n_pred, that=n_true, dung=n_match, bat_duoc_pct=round(100 * r, 1),
                bao_dung_pct=round(100 * p, 1), f1=round(100 * 2 * p * r / max(1e-9, p + r), 1))


def run_events(track, cfg):
    """Chạy TrackEvents trên 1 clip. Trả (hits, bounces, {frame: frame_đầu_vào_lúc_biết})."""
    ev = TrackEvents(FPS, cfg)
    known = {}
    for j, p in enumerate(track):
        ev.push(j, p)
        for f, kind in ev.new_events:
            known[(kind, f)] = j
        ev.new_events = []
    ev.end_scene()
    for f, kind in ev.new_events:
        known[(kind, f)] = len(track) - 1   # chỉ biết khi clip kết thúc
    return ev.hits, ev.bounces, known


def lat_stats(xs):
    if not xs:
        return None
    xs = np.array(xs, dtype=float)
    return dict(n=len(xs), trung_vi_khung=float(np.median(xs)), trung_vi_giay=round(float(np.median(xs)) / FPS, 2),
                p90_giay=round(float(np.percentile(xs, 90)) / FPS, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/tennis"))
    ap.add_argument("--games", nargs="+", default=["game8", "game9", "game10"])
    ap.add_argument("--preds-dir", default=str(ROOT / "outputs/eval_ball/test"))
    ap.add_argument("--models", nargs="+", default=["gt", "wasb_online"])
    ap.add_argument("--tol", type=int, nargs="+", default=[2, 5])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_events.json"))
    args = ap.parse_args()

    clips = load_clips(Path(args.data), args.games)
    cfg = Config()
    res = {}
    for m in args.models:
        if m != "gt":
            P = {str(Path(k).resolve()): v for k, v in json.loads((Path(args.preds_dir) / f"preds_{m}.json").read_text()).items()}
        lag = MODEL_LAG.get(m, 2)
        acc = {t: dict(h=[0, 0, 0], b=[0, 0, 0], h_as_b=0, b_as_h=0) for t in args.tol}
        lat_h, lat_b = [], []
        for c in clips:
            track = c["gt"] if m == "gt" else [None if P.get(p) is None else tuple(P[p]) for p in c["paths"]]
            h, b, known = run_events(track, cfg)
            lat_h += [known[("hit", f)] - f + lag for f in h]
            lat_b += [known[("bounce", f)] - f + lag for f in b]
            for t in args.tol:
                a = acc[t]
                mh, _ = match(h, c["hits"], t)
                mb, _ = match(b, c["bounces"], t)
                a["h"] = [a["h"][0] + mh, a["h"][1] + len(h), a["h"][2] + len(c["hits"])]
                a["b"] = [a["b"][0] + mb, a["b"][1] + len(b), a["b"][2] + len(c["bounces"])]
                a["h_as_b"] += match(h, c["bounces"], t)[0]  # "cú đánh" tìm ra thật ra nằm ở chỗ bóng nảy
                a["b_as_h"] += match(b, c["hits"], t)[0]
        res[m] = {f"lech_toi_da_{t}_khung": dict(
            cham_vot=pr(*acc[t]["h"]), nay=pr(*acc[t]["b"]),
            cham_vot_thuc_ra_la_nay=acc[t]["h_as_b"], nay_thuc_ra_la_cham_vot=acc[t]["b_as_h"])
            for t in args.tol}
        res[m]["do_tre"] = dict(cham_vot=lat_stats(lat_h), nay=lat_stats(lat_b))
        print(m, json.dumps(res[m], ensure_ascii=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

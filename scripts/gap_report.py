"""Đo lỗ NaN (frame model không thấy bóng) và thử các cách lấp lỗ hợp lệ cho real-time.

Real-time = không được nhìn cả video rồi mới lấp. Chỉ hai kiểu lấp hợp lệ:
  - "đoán tiếp" (không chờ): lấy 2 điểm cuối trước lỗ, cho bóng bay tiếp thẳng với vận tốc cũ.
  - "chờ rồi nối" (chờ đúng bằng độ dài lỗ): khi bóng hiện lại thì nối thẳng điểm trước lỗ với điểm sau lỗ.
    Chỉ chấp nhận khi lỗ ngắn (<= --max-gap giây), nên độ trễ có trần.

Phần A: bộ test tennis (game 8–10, có đáp án vị trí + nhãn chạm vợt/nảy) -> NaN thật sự là bỏ sót bao nhiêu, lấp sai bao nhiêu px.
Phần B: video thật (không có đáp án) -> cấu trúc lỗ, và các điểm đáng ngờ (đứng yên lâu, nhảy cóc).

  python3 scripts/gap_report.py --model tracknetv2
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OK_PX = 10  # lệch < 10 px coi là đúng chỗ (bóng rộng ~6–10 px ở 1280×720)
BUCKETS = [(1, 1), (2, 2), (3, 3), (4, 6), (7, 15), (16, 10**9)]
REAL_FPS = {"wimbledon_grass": 25, "wimbledon_grass2": 25, "barcelona_clay": 30,
            "challenger_clay": 30, "usopen_hard": 30, "sample": 30}


def bucket(g):
    for lo, hi in BUCKETS:
        if lo <= g <= hi:
            return f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f">={lo}")


def runs(mask):
    """Các đoạn liên tiếp True trong mask -> [(start, end_inclusive)]."""
    out, s = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i - 1))
            s = None
    return out


def fill_extrap(P, a, t):
    """Đoán tiếp (real-time, không chờ): bay thẳng từ 2 điểm có bóng gần nhất trước lỗ."""
    i1 = a - 1
    if i1 < 0 or P[i1] is None:
        return None
    i0 = i1 - 1
    while i0 >= 0 and P[i0] is None and i1 - i0 <= 3:
        i0 -= 1
    p1 = np.array(P[i1])
    if i0 < 0 or P[i0] is None or i1 - i0 > 3:
        return p1  # không đủ 2 điểm -> giữ chỗ cũ
    v = (p1 - np.array(P[i0])) / (i1 - i0)
    return p1 + v * (t - i1)


def fill_interp(P, a, b, t):
    """Chờ rồi nối: nối thẳng điểm ngay trước lỗ và ngay sau lỗ."""
    if a - 1 < 0 or b + 1 >= len(P) or P[a - 1] is None or P[b + 1] is None:
        return None
    w = (t - (a - 1)) / (b + 1 - (a - 1))
    return (1 - w) * np.array(P[a - 1]) + w * np.array(P[b + 1])


# ------------------------------------------------------------------ Phần A: bộ test có đáp án
def part_a(preds, data, games):
    clips = []
    for g in games:
        for cd in sorted((data / g).iterdir()):
            if not cd.is_dir():
                continue
            rows = list(csv.DictReader(open(cd / "Label.csv")))
            seq = []
            for r in rows:
                path = str((cd / r["file name"]).resolve())
                vis = r["visibility"] in ("1", "2")
                xy = (float(r["x-coordinate"]), float(r["y-coordinate"])) if vis else None
                seq.append(dict(vis=vis, xy=xy, ev=r["status"].strip(), evaluated=path in preds,
                                p=preds.get(path)))
            clips.append(seq)

    c = Counter()
    gaps = defaultdict(Counter)      # bucket -> số lỗ
    err = defaultdict(lambda: defaultdict(list))  # method -> bucket -> [px]
    err_ev = defaultdict(lambda: defaultdict(list))  # method -> "có sự kiện"/"không" -> [px]
    events = {"1": Counter(), "2": Counter()}
    zone_tot, zone_nan = Counter(), Counter()  # frame có bóng: sát chạm vợt / sát nảy (±5 frame) / giữa đường bay
    for seq in clips:
        P = [s["p"] for s in seq]
        hits = [i for i, s in enumerate(seq) if s["ev"] == "1"]
        bnc = [i for i, s in enumerate(seq) if s["ev"] == "2"]
        for i, s in enumerate(seq):
            if not s["evaluated"]:
                c["chưa chấm (cuối clip)"] += 1
                continue
            if s["vis"]:
                dh = min([abs(i - h) for h in hits] or [999])
                db = min([abs(i - b) for b in bnc] or [999])
                zone = "sát chạm vợt" if dh <= 5 and dh <= db else "sát nảy" if db <= 5 else "giữa đường bay"
                zone_tot[zone] += 1
                zone_nan[zone] += s["p"] is None
                c["có bóng"] += 1
                if s["p"] is None:
                    c["có bóng, model NaN"] += 1
                elif np.hypot(s["p"][0] - s["xy"][0], s["p"][1] - s["xy"][1]) < OK_PX:
                    c["có bóng, đúng chỗ"] += 1
                else:
                    c["có bóng, sai chỗ"] += 1
            else:
                c["không có bóng"] += 1
                c["không có bóng, model NaN" if s["p"] is None else "không có bóng, báo bóng ma"] += 1
            if s["ev"] in ("1", "2") and s["vis"]:
                win = [seq[j]["p"] is None for j in range(max(0, i - 3), min(len(seq), i + 4)) if seq[j]["evaluated"]]
                tag = "NaN" if s["p"] is None else ("đúng" if np.hypot(s["p"][0] - s["xy"][0], s["p"][1] - s["xy"][1]) < OK_PX else "sai")
                events[s["ev"]][tag] += 1
                events[s["ev"]]["NaN trong ±3 frame"] += sum(win)
                events[s["ev"]]["frame trong ±3"] += len(win)

        nan_mask = [s["evaluated"] and s["p"] is None for s in seq]
        for a, b in runs(nan_mask):
            vis_in = [seq[t]["vis"] for t in range(a, b + 1)]
            if not any(vis_in):
                c["lỗ đúng (bóng thật sự không có)"] += 1
                continue
            g = b - a + 1
            gaps[bucket(g)]["lỗ"] += 1
            gaps[bucket(g)]["frame"] += g
            has_ev = any(seq[t]["ev"] in ("1", "2") for t in range(max(0, a - 1), min(len(seq), b + 2)))
            for t in range(a, b + 1):
                if not seq[t]["vis"]:
                    continue
                gt = np.array(seq[t]["xy"])
                for name, f in (("đoán tiếp", lambda: fill_extrap(P, a, t)), ("chờ rồi nối", lambda: fill_interp(P, a, b, t))):
                    q = f()
                    if q is None:
                        err[name][bucket(g)].append(np.nan)  # không lấp được (không có điểm neo)
                        continue
                    e = float(np.hypot(*(q - gt)))
                    err[name][bucket(g)].append(e)
                    err_ev[name]["lỗ có chạm vợt/nảy" if has_ev else "lỗ giữa đường bay"].append(e)

    def summ(v):
        v = np.array(v, float)
        ok = v[~np.isnan(v)]
        return dict(n=len(v), lap_duoc=len(ok), median_px=round(float(np.median(ok)), 1) if len(ok) else None,
                    duoi_10px=round(100 * float(np.mean(ok < 10)), 1) if len(ok) else None,
                    duoi_20px=round(100 * float(np.mean(ok < 20)), 1) if len(ok) else None)

    order = [bucket(lo) for lo, _ in BUCKETS]
    return dict(
        counts=dict(c),
        miss_rate=round(100 * c["có bóng, model NaN"] / c["có bóng"], 1),
        wrong_rate=round(100 * c["có bóng, sai chỗ"] / c["có bóng"], 1),
        nan_by_zone={z: dict(frames=zone_tot[z], nan=zone_nan[z], nan_pct=round(100 * zone_nan[z] / zone_tot[z], 1),
                             share_of_all_nan=round(100 * zone_nan[z] / max(1, sum(zone_nan.values())), 1))
                     for z in ("sát chạm vợt", "sát nảy", "giữa đường bay")},
        gaps={k: dict(gaps[k]) for k in order if k in gaps},
        fill={m: {k: summ(err[m][k]) for k in order if k in err[m]} for m in err},
        fill_by_event={m: {k: summ(v) for k, v in err_ev[m].items()} for m in err_ev},
        events={("chạm vợt" if k == "1" else "nảy"): dict(v) for k, v in events.items()},
    )


# ------------------------------------------------------------------ Phần B: video thật
def part_b(preds_by_video, max_gap_s, static_s, static_px, jump_px):
    out = {}
    for vid, frames in preds_by_video.items():
        fps = REAL_FPS.get(vid, 30)
        P = [p for _, p in frames]
        n = len(P)
        nan = [p is None for p in P]
        gap_runs = runs(nan)
        hist = Counter()
        fillable = 0
        Gmax = round(max_gap_s * fps)
        for a, b in gap_runs:
            g = b - a + 1
            sec = g / fps
            hist["<=0.1s" if sec <= 0.1 else "0.1-0.2s" if sec <= 0.2 else "0.2-0.5s" if sec <= 0.5 else ">0.5s"] += g
            if g <= Gmax and a > 0 and b + 1 < n:
                d = np.hypot(P[b + 1][0] - P[a - 1][0], P[b + 1][1] - P[a - 1][1])
                if d / (g + 1) <= 80:  # bóng đi tối đa ~80 px/frame: hai đầu lỗ phải "nối được"
                    fillable += g

        # đứng yên lâu: >= static_s giây liên tục có bóng mà mọi điểm nằm trong bán kính static_px
        W = round(static_s * fps)
        static = np.zeros(n, bool)
        for i in range(n - W + 1):
            win = P[i:i + W]
            if any(p is None for p in win):
                continue
            a = np.array(win)
            if np.max(np.hypot(*(a - np.median(a, 0)).T)) <= static_px:
                static[i:i + W] = True
        spots = Counter()
        for a, b in runs(static):
            m = np.median(np.array(P[a:b + 1]), 0)
            spots[(int(m[0] // 20 * 20), int(m[1] // 20 * 20))] += b - a + 1

        # nhảy cóc: điểm cách cả frame trước và frame sau > jump_px
        jumps = []
        for i in range(1, n - 1):
            if P[i] is None or P[i - 1] is None or P[i + 1] is None:
                continue
            d0 = np.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1])
            d1 = np.hypot(P[i][0] - P[i + 1][0], P[i][1] - P[i + 1][1])
            if d0 > jump_px and d1 > jump_px:
                jumps.append(i)

        det = n - sum(nan)
        out[vid] = dict(
            fps=fps, frames=n, nan_pct=round(100 * sum(nan) / n, 1),
            nan_frames_by_gap_len={k: hist[k] for k in ("<=0.1s", "0.1-0.2s", "0.2-0.5s", ">0.5s")},
            nan_fillable_pct=round(100 * fillable / max(1, sum(nan)), 1),
            nan_after_fill_pct=round(100 * (sum(nan) - fillable) / n, 1),
            static_pct_of_detections=round(100 * static.sum() / max(1, det), 1),
            static_spots=[dict(xy=list(k), frames=v) for k, v in spots.most_common(5)],
            jumps=len(jumps),
            timeline=dict(nan=[int(x) for x in nan], static=[int(x) for x in static], jumps=jumps,
                          xy=[None if p is None else [round(p[0], 1), round(p[1], 1)] for p in P]),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tracknetv2")
    ap.add_argument("--test-dir", default=str(ROOT / "outputs/eval_ball/test"))
    ap.add_argument("--real-dirs", nargs="+", default=[str(ROOT / "outputs/eval_ball/real"), str(ROOT / "outputs/eval_ball/sample")])
    ap.add_argument("--data", default=str(ROOT / "data/tennis"))
    ap.add_argument("--games", nargs="+", default=["game8", "game9", "game10"])
    ap.add_argument("--max-gap", type=float, default=0.2, help="giây: lỗ dài hơn thì không chờ để nối")
    ap.add_argument("--static-s", type=float, default=0.5)
    ap.add_argument("--static-px", type=float, default=6)
    ap.add_argument("--jump-px", type=float, default=100)
    ap.add_argument("--out", default=str(ROOT / "outputs/gap_report"))
    args = ap.parse_args()

    res = {"model": args.model, "ok_px": OK_PX}
    tp = Path(args.test_dir) / f"preds_{args.model}.json"
    if tp.exists():
        preds = {str(Path(k).resolve()): v for k, v in json.loads(tp.read_text()).items()}
        res["test"] = part_a(preds, Path(args.data), args.games)

    by_video = defaultdict(list)
    for d in args.real_dirs:
        f = Path(d) / f"preds_{args.model}.json"
        if f.exists():
            for k, v in json.loads(f.read_text()).items():
                by_video[Path(k).parts[-3]].append((k, v))
    for v in by_video.values():
        v.sort()
    res["real"] = part_b(by_video, args.max_gap, args.static_s, args.static_px, args.jump_px)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.model}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    show = json.loads(json.dumps(res))
    for v in show["real"].values():
        v.pop("timeline")
    print(json.dumps(show, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

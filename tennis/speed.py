"""Ước tính vận tốc bóng.

Cách làm (giải thích cho người không học AI):
  1. Biết bóng rời vợt ở đâu (chân người đánh) và chạm đất ở đâu (điểm nảy),
     cả 2 đều nằm trên mặt sân -> đổi ra mét bằng homography.
     Nếu bóng chưa chạm đất đã có người đánh lại (hit -> hit) thì điểm cuối là chân người đánh lại.
  2. Biết mất bao nhiêu frame -> đổi ra giây (video 30 frame = 1 giây).
  3. Quãng đường / thời gian = vận tốc TRUNG BÌNH trên đường bay.
  4. Nhưng bóng bị không khí cản nên chậm dần; radar trên TV đo tốc độ NGAY LÚC
     RỜI VỢT (lớn hơn trung bình). Dùng công thức vật lý về lực cản không khí
     để suy ra tốc độ ban đầu đó -> đây là con số "dự đoán" hiển thị.

Vật lý: lực cản F = ½·ρ·Cd·A·v²  =>  v giảm theo quãng đường: v(s) = v0·e^(−k·s),
với k = ρ·Cd·A / (2m). Thời gian bay hết quãng d: t = (e^(kd) − 1) / (k·v0)
=> v0 = (d / t) · (e^(kd) − 1) / (kd) = v_trung_bình × hệ số hiệu chỉnh.
"""
import math
from dataclasses import asdict, dataclass

RHO_AIR = 1.2        # kg/m³
CD_BALL = 0.55       # hệ số cản của bóng tennis
BALL_D = 0.067       # m
BALL_M = 0.0577      # kg
K_DRAG = RHO_AIR * CD_BALL * (math.pi * (BALL_D / 2) ** 2) / (2 * BALL_M)  # ≈ 0.020 /m


def launch_speed(avg_speed: float, dist: float, k: float = K_DRAG) -> float:
    kd = k * dist
    return avg_speed * (math.expm1(kd) / kd) if kd > 1e-9 else avg_speed


@dataclass
class Shot:
    kind: str                   # "hit_bounce": vợt -> chỗ nảy | "hit_hit": vợt -> vợt (bóng chưa chạm đất, vd. vô-lê)
    hit_frame: int
    to_frame: int               # frame của điểm cuối (lúc nảy, hoặc lúc người kia chạm vợt)
    hit_m: tuple                # vị trí người đánh trên mặt sân (m)
    to_m: tuple                 # điểm cuối trên mặt sân (m): chỗ nảy, hoặc chân người đánh tiếp
    hit_px: tuple
    to_px: tuple
    dist_m: float
    time_s: float
    avg_kmh: float
    launch_kmh: float           # tốc độ lúc rời vợt (ước tính) -> số hiển thị
    hitter_found: bool          # False nếu không tìm thấy người -> độ tin cậy thấp
    known_at: int = -1          # tốc độ này tính xong khi video đang ở frame nào (đo độ trễ)

    def to_dict(self):
        return asdict(self)


def make_shot(kind, hit_frame, to_frame, hit_px, hit_m, to_px, to_m, fps, hitter_found) -> Shot | None:
    dist = math.dist(hit_m, to_m)
    t = (to_frame - hit_frame) / fps
    if t <= 0 or dist < 3.0:     # quá ngắn: không đáng tin (vd: tung bóng giao)
        return None
    avg = dist / t * 3.6
    v0 = launch_speed(dist / t, dist) * 3.6
    if not (20 <= v0 <= 270):    # ngoài khoảng vật lý hợp lý của tennis
        return None
    return Shot(kind, hit_frame, to_frame, tuple(map(float, hit_m)), tuple(map(float, to_m)),
                tuple(map(float, hit_px)), tuple(map(float, to_px)),
                round(dist, 2), round(t, 3), round(avg, 1), round(v0, 1), hitter_found)

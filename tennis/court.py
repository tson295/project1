"""Phát hiện sân tennis và tính phép quy đổi pixel -> mét (homography).

Giải thích đơn giản:
  Sân tennis ở giải nào cũng có kích thước chuẩn (dài 23.77m, rộng 10.97m).
  Model tìm 14 điểm giao của các đường kẻ sân trong ảnh. Biết vị trí các điểm đó
  ngoài đời thật, ta tính được một phép biến đổi (homography) để đổi bất kỳ
  điểm nào trên MẶT SÂN trong ảnh thành toạ độ mét thật, như nhìn từ trên xuống.
  Lưu ý: chỉ đúng cho điểm nằm trên mặt đất (chân người, chỗ bóng nảy),
  không đúng cho bóng đang bay trên không.
"""
import cv2
import numpy as np
import torch

from .ball import WORK_H, WORK_W
from .model import fast, load_tracknet

# ---- Sân chuẩn, đơn vị mét. Gốc toạ độ: góc trái đường biên cuối phía XA camera.
# x: chiều ngang sân (0 -> 10.97), y: chiều dọc (0 -> 23.77)
COURT_W, COURT_L = 10.97, 23.77
SINGLES_OFF = (10.97 - 8.23) / 2          # 1.37m: hành lang đánh đôi
SERVICE_Y = 23.77 / 2 - 6.40              # đường giao bóng cách lưới 6.40m
X_L, X_R = 0.0, COURT_W
XI_L, XI_R = SINGLES_OFF, COURT_W - SINGLES_OFF
XC = COURT_W / 2
Y_T, Y_B = 0.0, COURT_L
YS_T, YS_B = SERVICE_Y, COURT_L - SERVICE_Y

# 14 điểm, đúng thứ tự output của model court
KEYPOINTS_M = np.array([
    (X_L, Y_T), (X_R, Y_T),        # 0,1  biên cuối phía xa
    (X_L, Y_B), (X_R, Y_B),        # 2,3  biên cuối phía gần
    (XI_L, Y_T), (XI_L, Y_B),      # 4,5  biên dọc đánh đơn trái
    (XI_R, Y_T), (XI_R, Y_B),      # 6,7  biên dọc đánh đơn phải
    (XI_L, YS_T), (XI_R, YS_T),    # 8,9  đường giao bóng phía xa
    (XI_L, YS_B), (XI_R, YS_B),    # 10,11 đường giao bóng phía gần
    (XC, YS_T), (XC, YS_B),        # 12,13 vạch giữa sân
], dtype=np.float32)

# Các bộ 4 điểm dùng để thử tính homography (giống bản gốc)
_CONFIGS = [
    (0, 1, 2, 3), (4, 6, 5, 7), (4, 1, 5, 3), (0, 6, 2, 7), (8, 9, 10, 11),
    (8, 9, 5, 7), (4, 6, 10, 11), (6, 1, 7, 3), (0, 4, 2, 5), (8, 12, 10, 13),
    (12, 9, 13, 11), (10, 11, 5, 7),
]

NET_W, NET_H = 640, 360


def _line_intersection(l1, l2):
    x1, y1, x2, y2 = map(float, l1)
    x3, y3, x4, y4 = map(float, l2)
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-9:
        return None
    a = x1 * y2 - y1 * x2
    b = x3 * y4 - y3 * x4
    return ((a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d)


def _refine_point(img, x, y, crop=40):
    """Tinh chỉnh điểm: tìm 2 đường kẻ trắng quanh điểm và lấy giao điểm."""
    h, w = img.shape[:2]
    x0, x1 = max(int(x) - crop, 0), min(int(x) + crop, w)
    y0, y1 = max(int(y) - crop, 0), min(int(y) + crop, h)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return x, y
    gray = cv2.threshold(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 155, 255, cv2.THRESH_BINARY)[1]
    lines = cv2.HoughLinesP(gray, 1, np.pi / 180, 30, minLineLength=10, maxLineGap=30)
    if lines is None or len(lines) < 2:
        return x, y
    merged = []
    for ln in sorted(np.asarray(lines).reshape(-1, 4).tolist(), key=lambda l: l[0]):
        for m in merged:
            if np.hypot(ln[0] - m[0], ln[1] - m[1]) < 20 and np.hypot(ln[2] - m[2], ln[3] - m[3]) < 20:
                break
        else:
            merged.append(ln)
    if len(merged) != 2:
        return x, y
    p = _line_intersection(merged[0], merged[1])
    if p is None or not (0 < p[0] < patch.shape[1] and 0 < p[1] < patch.shape[0]):
        return x, y
    return x0 + p[0], y0 + p[1]


class Court:
    """Kết quả nhận diện sân trên 1 frame."""

    def __init__(self, img_to_m: np.ndarray):
        self.img_to_m = img_to_m
        self.m_to_img = np.linalg.inv(img_to_m)

    def to_meters(self, pts) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.img_to_m).reshape(-1, 2)

    def to_image(self, pts_m) -> np.ndarray:
        pts = np.asarray(pts_m, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.m_to_img).reshape(-1, 2)

    def keypoints_image(self) -> np.ndarray:
        return self.to_image(KEYPOINTS_M)


class CourtDetector:
    def __init__(self, weights: str, device: str):
        self.device = device
        self.model = load_tracknet(weights, 3, 15, device)

    @torch.no_grad()
    def detect(self, frame_work: np.ndarray) -> Court | None:
        img = cv2.resize(frame_work, (NET_W, NET_H)).astype(np.float32) / 255.0
        x = torch.from_numpy(np.transpose(img, (2, 0, 1)))[None].to(self.device)
        with fast(self.device):
            out = self.model(x)
        heat = torch.sigmoid(out[0].float()).cpu().numpy()
        sx, sy = WORK_W / NET_W, WORK_H / NET_H

        pts: list = []
        for k in range(14):
            # heatmap thường bão hoà thành cả một vùng sáng -> lấy tâm của vùng lớn nhất
            binary = ((heat[k] * 255) >= 170).astype(np.uint8)
            n, _, stats, cents = cv2.connectedComponentsWithStats(binary)
            if n < 2:
                pts.append(None)
                continue
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            px, py = cents[best][0] * sx, cents[best][1] * sy
            if k not in (8, 9, 12):
                px, py = _refine_point(frame_work, px, py)
            pts.append((px, py))
        return self._fit(pts)

    @staticmethod
    def _fit(pts) -> Court | None:
        """Thử các bộ 4 điểm, chọn homography khớp tốt nhất với các điểm còn lại."""
        best, best_err = None, np.inf
        for conf in _CONFIGS:
            if any(pts[i] is None for i in conf):
                continue
            src = KEYPOINTS_M[list(conf)]
            dst = np.float32([pts[i] for i in conf])
            H, _ = cv2.findHomography(src, dst, method=0)
            if H is None:
                continue
            proj = cv2.perspectiveTransform(KEYPOINTS_M.reshape(-1, 1, 2), H).reshape(-1, 2)
            errs = [np.hypot(*(proj[i] - pts[i])) for i in range(14)
                    if i not in conf and pts[i] is not None]
            if not errs:
                continue
            err = float(np.mean(errs))
            if err < best_err:
                best, best_err = H, err
        if best is None or best_err > 15:  # sai số trung bình > 15px: coi như không thấy sân
            return None
        return Court(np.linalg.inv(best))

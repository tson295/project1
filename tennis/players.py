"""Tìm vị trí chân người đánh bóng (để biết cú đánh xuất phát từ đâu trên mặt sân).

Dùng YOLO (model nhận diện vật thể phổ biến) để tìm người trong ảnh, rồi chỉ giữ
người đứng trong khu vực sân (loại khán giả, nhặt bóng, trọng tài), và chọn
người gần quả bóng nhất tại thời điểm đánh.
"""
import numpy as np

from .court import COURT_L, COURT_W, Court

# Kích thước ảnh đưa vào YOLO. Mặc định của YOLO là 640: người phía xa camera chỉ cao ~20 px, hay bị sót
# (thử trên 7 cú đánh của người phía xa ở challenger_clay: 640 thấy 1/7, 1280 thấy 5/7). Chỉ chạy khi có cú đánh (~1 lần/giây)
# nên chậm hơn một chút cũng không sao.
IMGSZ = 1280


class PlayerLocator:
    def __init__(self, weights: str = "yolo11n.pt", device: str = "cpu"):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device

    def predict(self, frame):
        return self.model.predict(frame, classes=[0], conf=0.3, imgsz=IMGSZ, device=self.device, verbose=False)[0]

    def hitter_feet(self, frame, ball_xy, court: Court, side_m: float = 4.0, back_m: float = 6.0):
        """Trả về (feet_px, feet_m) của người đánh, hoặc None nếu không tìm được.
        Chỉ nhận người đứng trong sân, cho lố ra 2 bên tối đa side_m và lùi sau biên cuối tối đa back_m
        (sân đất nện người chơi hay đứng sâu 3–5 m; trọng tài biên, nhặt bóng thường đứng sát tường, xa hơn)."""
        res = self.predict(frame)
        best, best_d = None, np.inf
        for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
            feet = ((x1 + x2) / 2, y2)
            fm = court.to_meters([feet])[0]
            inside = (-side_m < fm[0] < COURT_W + side_m) and (-back_m < fm[1] < COURT_L + back_m)
            if not inside:
                continue
            # khoảng cách từ bóng tới khung người (0 nếu bóng nằm trong khung)
            dx = max(x1 - ball_xy[0], 0, ball_xy[0] - x2)
            dy = max(y1 - ball_xy[1], 0, ball_xy[1] - y2)
            d = np.hypot(dx, dy)
            if d < best_d:
                best, best_d = (feet, tuple(fm)), d
        if best is None or best_d > 150:
            return None
        return best

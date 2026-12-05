"""Debug: nhận diện sân trên 1 frame, vẽ lại các đường sân từ homography."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tennis.ball import WORK_H, WORK_W  # noqa: E402
from tennis.court import COURT_L, COURT_W, CourtDetector  # noqa: E402
from tennis.model import pick_device  # noqa: E402

cap = cv2.VideoCapture(sys.argv[1])
cap.set(cv2.CAP_PROP_POS_FRAMES, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
_, frame = cap.read()
frame = cv2.resize(frame, (WORK_W, WORK_H))

court = CourtDetector("weights/court_kps.pt", pick_device()).detect(frame)
assert court is not None, "không thấy sân"
# vẽ lưới 1m x 1m của sân thật chiếu ngược lên ảnh
for x in np.arange(0, COURT_W + 0.01, 1.0):
    a, b = court.to_image([(x, 0), (x, COURT_L)]).astype(int)
    cv2.line(frame, tuple(a), tuple(b), (0, 200, 0), 1)
for y in np.arange(0, COURT_L + 0.01, 1.0):
    a, b = court.to_image([(0, y), (COURT_W, y)]).astype(int)
    cv2.line(frame, tuple(a), tuple(b), (0, 200, 0), 1)
for i, (x, y) in enumerate(court.keypoints_image()):
    cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)
    cv2.putText(frame, str(i), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
Path("outputs/debug").mkdir(parents=True, exist_ok=True)
cv2.imwrite("outputs/debug/court.jpg", frame)
print("ok")

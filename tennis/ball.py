"""Phát hiện bóng bằng TrackNet.

Ý tưởng (giải thích cho người không học AI):
  Model nhìn 3 frame liên tiếp cùng lúc, nên "thấy" được thứ gì đang chuyển động
  nhanh. Đầu ra là một tấm "bản đồ nhiệt": chỗ nào model tin có bóng thì sáng lên.
  Ta lấy tâm đốm sáng đó làm vị trí bóng.
"""
from collections import deque

import cv2
import numpy as np
import torch

from .model import fast, load_tracknet

NET_W, NET_H = 640, 360  # độ phân giải model được train
WORK_W, WORK_H = 1280, 720  # hệ toạ độ làm việc của toàn bộ pipeline


def _to_input(cur, prev, preprev) -> np.ndarray:
    # thứ tự kênh giống lúc train: frame hiện tại, frame trước, frame trước nữa
    stacked = np.concatenate([cur, prev, preprev], axis=2).astype(np.float32) / 255.0
    return np.transpose(stacked, (2, 0, 1))


class BallDetector:
    """Dùng: gọi feed(frame) cho từng frame theo thứ tự, cuối cùng gọi finish().
    Kết quả nằm trong self.track: list[(x, y) | None], toạ độ hệ WORK (1280x720)."""

    def __init__(self, weights: str, device: str, batch_size: int = 4, max_jump_px: float = 80.0):
        self.device = device
        self.model = load_tracknet(weights, 9, 256, device)
        self.batch_size = batch_size
        self.max_jump = max_jump_px
        self.window: deque = deque(maxlen=3)
        self.pending: list[tuple[int, np.ndarray]] = []
        self.track: list = []
        self.prev = None

    def reset(self):
        """Gọi khi chuyển cảnh: 3 frame trước không còn liên quan nữa."""
        self.flush()
        self.window.clear()
        self.prev = None

    def feed(self, frame_work: np.ndarray):
        idx = len(self.track)
        self.track.append(None)
        self.window.append(cv2.resize(frame_work, (NET_W, NET_H)))
        if len(self.window) == 3:
            self.pending.append((idx, _to_input(self.window[2], self.window[1], self.window[0])))
        if len(self.pending) >= self.batch_size:
            self.flush()

    def finish(self) -> list:
        self.flush()
        return self.track

    @torch.no_grad()
    def flush(self):
        if not self.pending:
            return
        x = torch.from_numpy(np.stack([p[1] for p in self.pending])).to(self.device)
        with fast(self.device):
            out = self.model(x)
        heats = out.argmax(dim=1).to(torch.uint8).cpu().numpy()  # (B,H,W) 0..255
        for (idx, _), heat in zip(self.pending, heats):
            pos = self._choose(self._candidates(heat), self.prev)
            self.track[idx] = pos
            self.prev = pos
        self.pending.clear()

    @staticmethod
    def _candidates(heat: np.ndarray):
        """Các đốm sáng trên heatmap -> list (x, y, diện_tích), toạ độ hệ WORK."""
        _, binary = cv2.threshold(heat, 127, 255, cv2.THRESH_BINARY)
        n, _, stats, cents = cv2.connectedComponentsWithStats(binary)
        sx, sy = WORK_W / NET_W, WORK_H / NET_H
        res = [(cents[i][0] * sx, cents[i][1] * sy, float(stats[i, cv2.CC_STAT_AREA]))
               for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 3]
        return sorted(res, key=lambda c: -c[2])

    def _choose(self, cands, prev):
        if not cands:
            return None
        if prev is None:
            return (float(cands[0][0]), float(cands[0][1]))
        # ưu tiên đốm gần vị trí trước đó (bóng không thể "nhảy cóc" quá xa giữa 2 frame)
        best = min(cands, key=lambda c: np.hypot(c[0] - prev[0], c[1] - prev[1]))
        if np.hypot(best[0] - prev[0], best[1] - prev[1]) < self.max_jump:
            return (float(best[0]), float(best[1]))
        return None

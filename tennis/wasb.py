"""Tìm bóng bằng WASB, chạy theo dòng (online): frame vào tới đâu xử lý tới đó.

Giải thích đơn giản:
  WASB là một mạng nhỏ (1,5 triệu tham số) nhìn 3 frame liên tiếp cùng lúc và vẽ ra 3 "bản đồ nhiệt",
  mỗi frame một tấm: chỗ nào sáng là chỗ model tin có bóng. Mỗi đốm sáng thành một "ứng viên" (x, y, điểm).
  Vì model cần đủ 3 frame mới chạy, frame đầu của mỗi nhóm phải chờ thêm 2 frame nữa:
  kết quả trễ tối đa 2 frame (≈ 0,07 giây ở video 30 fps).

Giữ đúng cách chạy của tác giả (nttcom/WASB-SBDT) để điểm trên bộ test không đổi:
  - ảnh thu về 512×288 bằng phép affine của họ, chuẩn hoá màu kiểu ImageNet
  - nhóm 3 frame không chồng nhau (frame 0-1-2, rồi 3-4-5, ...)
  - đốm sáng: ngưỡng 0,5 -> tách vùng liền nhau -> tâm có trọng số theo độ sáng, điểm = tổng độ sáng
  - chọn bóng (BallSelector): bỏ ứng viên cách vị trí frame trước quá 300 px, lấy ứng viên điểm cao nhất
"""
import cv2
import numpy as np
import torch

from .hrnet import HRNet
from .model import fast

INP_W, INP_H = 512, 288
SCORE_THRESHOLD = 0.5
MAX_DISP = 300.0
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _stage(n, block, blocks, chans):
    return dict(NUM_MODULES=1, NUM_BRANCHES=n, BLOCK=block, NUM_BLOCKS=blocks, NUM_CHANNELS=chans, FUSE_METHOD="SUM")


# = configs/model/wasb.yaml của tác giả
WASB_CFG = dict(
    name="hrnet", frames_in=3, frames_out=3, inp_height=INP_H, inp_width=INP_W, out_height=INP_H, out_width=INP_W,
    rgb_diff=False, out_scales=[0],
    MODEL=dict(INIT_WEIGHTS=True, EXTRA=dict(
        FINAL_CONV_KERNEL=1, PRETRAINED_LAYERS=["*"], STEM=dict(INPLANES=64, STRIDES=[1, 1]),
        STAGE1=_stage(1, "BOTTLENECK", [1], [32]),
        STAGE2=_stage(2, "BASIC", [2, 2], [16, 32]),
        STAGE3=_stage(3, "BASIC", [2, 2, 2], [16, 32, 64]),
        STAGE4=_stage(4, "BASIC", [2, 2, 2, 2], [16, 32, 64, 128]),
        DECONV=dict(NUM_DECONVS=0, KERNEL_SIZE=[], NUM_BASIC_BLOCKS=2))),
)


def _affine(w, h, out_w, out_h, inv=False):
    """Phép co ảnh giữ tỉ lệ, đặt giữa khung (giống get_transform của WASB)."""
    c = np.array([w / 2.0, h / 2.0], np.float32)
    s = float(max(w, h))
    src = np.array([c, c + [0, -s / 2]], np.float32)
    dst = np.array([[out_w / 2, out_h / 2], [out_w / 2, out_h / 2 - out_w / 2]], np.float32)

    def third(a, b):
        d = a - b
        return b + np.array([-d[1], d[0]], np.float32)

    src = np.vstack([src, third(src[0], src[1])])
    dst = np.vstack([dst, third(dst[0], dst[1])])
    return cv2.getAffineTransform(dst, src) if inv else cv2.getAffineTransform(src, dst)


def load_wasb(weights: str, device: str) -> torch.nn.Module:
    model = HRNet(WASB_CFG)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    return model.to(device).eval()


def blobs(hm: np.ndarray, inv: np.ndarray) -> list[tuple[float, float, float]]:
    """Một bản đồ nhiệt (đã qua sigmoid) -> các ứng viên (x, y, điểm) trong toạ độ ảnh gốc.
    Chỉ tính trong khung bao của từng vùng sáng (nhanh hơn ~10 lần so với duyệt cả ảnh)."""
    if hm.max() <= SCORE_THRESHOLD:
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats((hm > SCORE_THRESHOLD).astype(np.uint8))
    out = []
    for m in range(1, n):
        x0, y0, w, h = stats[m, :4]
        lab = labels[y0:y0 + h, x0:x0 + w] == m
        wts = np.where(lab, hm[y0:y0 + h, x0:x0 + w], 0).astype(np.float64)
        sw = wts.sum()
        ys, xs = np.mgrid[y0:y0 + h, x0:x0 + w]
        x, y = (wts * xs).sum() / sw, (wts * ys).sum() / sw
        px, py = inv @ np.array([x, y, 1.0])
        out.append((float(px), float(py), float(sw)))
    return out


class WASBDetector:
    """Đưa từng frame vào bằng push(frame); mỗi lần đủ nhóm 3 frame thì trả về ứng viên của cả 3 frame.

    push / flush trả về list[(chỉ_số_frame, [(x, y, điểm), ...])]. Gọi flush() khi chuyển cảnh
    hoặc hết video để xử lý nốt 1–2 frame còn lẻ (mượn lại frame trước đó cho đủ 3)."""

    def __init__(self, weights: str, device: str):
        self.device = device
        self.model = load_wasb(weights, device)
        self.n_seen = 0
        self.scene: list[tuple[int, np.ndarray]] = []   # 3 frame gần nhất của cảnh hiện tại (đã chuẩn hoá)
        self.pending: list[int] = []                    # frame chưa có kết quả
        self.fwd, self.inv = None, None

    def _prep(self, frame):
        h, w = frame.shape[:2]
        if self.fwd is None:
            self.fwd, self.inv = _affine(w, h, INP_W, INP_H), _affine(w, h, INP_W, INP_H, inv=True)
        img = cv2.warpAffine(frame, self.fwd, (INP_W, INP_H), flags=cv2.INTER_LINEAR)
        img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - _MEAN) / _STD
        return img.transpose(2, 0, 1)

    def push(self, frame: np.ndarray):
        idx = self.n_seen
        self.n_seen += 1
        self.scene = (self.scene + [(idx, self._prep(frame))])[-3:]
        self.pending.append(idx)
        if len(self.pending) == 3:
            return self._run(self.pending)
        return []

    def flush(self):
        """Xử lý nốt frame lẻ. Gọi trước khi đổi cảnh (reset) hoặc khi hết video."""
        if not self.pending:
            return []
        return self._run(self.pending)

    def reset(self):
        out = self.flush()
        self.scene = []
        return out

    def warmup(self, dummy):
        """Chạy thử vài lần (lần đầu luôn chậm), rồi xoá sạch như mới."""
        for _ in range(3):
            self.push(dummy)
        self.reset()
        self.n_seen = 0

    @torch.no_grad()
    def _run(self, want: list[int]):
        win = [img for _, img in self.scene]
        while len(win) < 3:              # cảnh mới chỉ có 1–2 frame: lặp frame đầu cho đủ
            win.insert(0, win[0])
        x = torch.from_numpy(np.concatenate(win, 0)[None]).to(self.device)
        with fast(self.device):
            out = self.model(x)[0]
        hms = torch.sigmoid(out.float())[0].cpu().numpy()   # (3, 288, 512)
        idxs = [i for i, _ in self.scene][-len(want):]
        res = [(i, blobs(hms[3 - len(want) + k], self.inv)) for k, i in enumerate(idxs)]
        self.pending = []
        return res


class BallSelector:
    """Chọn 1 vị trí bóng mỗi frame từ các ứng viên (giống OnlineTracker của WASB, chỉ nhìn quá khứ)."""

    def __init__(self, max_disp: float = MAX_DISP):
        self.max_disp = max_disp
        self.prev = None

    def reset(self):
        self.prev = None

    def update(self, cands):
        if self.prev is not None:
            cands = [c for c in cands if np.hypot(c[0] - self.prev[0], c[1] - self.prev[1]) < self.max_disp]
        best = max(cands, key=lambda c: c[2]) if cands else None
        self.prev = None if best is None else (best[0], best[1])
        return self.prev

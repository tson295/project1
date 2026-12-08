"""Kiến trúc TrackNet (encoder-decoder kiểu VGG, xuất heatmap).

Paper: Huang et al., "TrackNet: A Deep Learning Network for Tracking High-speed
and Tiny Objects in Sports Applications", 2019 (arXiv:1907.03698).
Tên layer giữ giống bản cài đặt của yastrebksv/TrackNet để load được
pretrained weights của họ (ball: 9 kênh vào / 256 kênh ra, court: 3 vào / 15 ra).
"""
import contextlib

import torch
from torch import nn

# Trên GPU NVIDIA (vd T4): tính bằng số thực 16-bit thay vì 32-bit.
# T4 tính 16-bit nhanh hơn nhiều (đo: WASB 52 -> 20 ms, court 130 -> 30 ms), kết quả gần như y hệt.
# Mac (mps) / CPU: không đổi gì. Tắt bằng --fp32.
FP16 = True


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(cout)
        )

    def forward(self, x):
        return self.block(x)


# (tên layer, kênh vào, kênh ra) hoặc "pool"/"up"
_LAYOUT = [
    ("conv1", None, 64), ("conv2", 64, 64), "pool",
    ("conv3", 64, 128), ("conv4", 128, 128), "pool",
    ("conv5", 128, 256), ("conv6", 256, 256), ("conv7", 256, 256), "pool",
    ("conv8", 256, 512), ("conv9", 512, 512), ("conv10", 512, 512), "up",
    ("conv11", 512, 256), ("conv12", 256, 256), ("conv13", 256, 256), "up",
    ("conv14", 256, 128), ("conv15", 128, 128), "up",
    ("conv16", 128, 64), ("conv17", 64, 64), ("conv18", 64, None),
]


class TrackNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self._ops: list[str] = []
        for item in _LAYOUT:
            if isinstance(item, str):
                self._ops.append(item)
                continue
            name, cin, cout = item
            setattr(self, name, ConvBlock(cin or in_channels, cout or out_channels))
            self._ops.append(name)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for op in self._ops:
            x = getattr(self, op)(x)
        return x


def load_tracknet(path: str, in_channels: int, out_channels: int, device: str) -> TrackNet:
    model = TrackNet(in_channels, out_channels)
    # weights_only=True: chỉ đọc tensor, không thực thi code trong file pickle
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def fast(device) -> contextlib.AbstractContextManager:
    """Bọc lời gọi model: bật 16-bit nếu đang chạy trên GPU NVIDIA và FP16 = True."""
    if FP16 and str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

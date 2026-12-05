# Tennis Ball Highlight & Speed Estimation

Hệ thống highlight bóng tennis trong video phát sóng và ước tính tốc độ mỗi cú đánh.

📄 **Tài liệu kỹ thuật chi tiết: [docs/TECHNICAL.md](docs/TECHNICAL.md)**

## Chạy

```bash
uv sync                                              # cài thư viện (lần đầu)
uv run python app.py data/videos/sample.mp4          # mở player, tự highlight
uv run python process_video.py data/videos/sample.mp4   # xuất video mp4 đã highlight
```

Phím tắt trong player: `SPACE` dừng · `H` highlight · `T` box tốc độ theo bóng · `P` bảng tốc độ ·
`M` sơ đồ sân · `A`/`D` tua 3s · `,`/`.` từng frame · `Q` thoát.

Video đầu vào: góc quay phát sóng (camera cao, sau đường biên cuối), 30 fps.

## Hệ thống hoạt động thế nào

```
Video ─► [1] Tìm bóng (TrackNet) ─► [3] Làm sạch quỹ đạo ─► [4] Vận tốc ─► [5] Vẽ lên video
     └─► [2] Tìm sân (14 điểm) ──► homography: pixel → mét ──┘
                                   [3b] Điểm nảy (CatBoost), cú đánh (bóng đổi chiều)
                                   [4b] Chân người đánh (YOLO)
```

| Bước | File | Làm gì |
|---|---|---|
| 1 | `tennis/ball.py` | TrackNet nhìn 3 frame liên tiếp, ra "bản đồ nhiệt" vị trí bóng |
| 2 | `tennis/court.py` | Tìm 14 điểm giao đường kẻ sân, tính homography (ảnh → mét) |
| 3 | `tennis/events.py` | Lấp frame mất bóng, tìm điểm nảy và cú đánh |
| 4 | `tennis/players.py`, `tennis/speed.py` | Quãng đường (chân người đánh → điểm nảy) / thời gian, hiệu chỉnh lực cản không khí → tốc độ lúc rời vợt |
| 5 | `tennis/render.py` | Vệt sáng, box tốc độ, bảng tốc độ, sơ đồ sân |

**Vì sao "ước tính lúc rời vợt"?** Bóng chậm dần do lực cản không khí. Radar trên TV đo tốc độ ngay
lúc rời vợt, còn ta đo được tốc độ trung bình trên cả đường bay. Công thức lực cản
(`v(s) = v0·e^(−ks)`) cho phép suy ngược ra `v0`; với cú bay ~20 m, `v0` ≈ 1.2–1.3 × tốc độ trung bình.

## Cấu trúc

```
tennis/            mã nguồn chính
app.py             player (xem video có highlight)
process_video.py   xuất video mp4 + JSON kết quả
scripts/bench.py   đo tốc độ model trên máy (fps)
scripts/debug_court.py  vẽ lưới 1m×1m lên sân để kiểm tra homography
scripts/make_clips.py   cắt khúc 20s góc toàn sân từ video dài (để test nhiều video)
scripts/batch_report.py bảng tóm tắt kết quả nhiều video
weights/           model pretrained (không commit)
third_party/       mã tham khảo gốc (chỉ đọc, không import)
```

## Nguồn tham khảo

- TrackNet: Huang et al., *TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects
  in Sports Applications*, 2019 — [arXiv:1907.03698](https://arxiv.org/abs/1907.03698)
- Pretrained weights (bóng, sân, điểm nảy) và thiết kế pipeline: [yastrebksv/TennisProject](https://github.com/yastrebksv/TennisProject),
  [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet), [yastrebksv/TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector)
- Nhận diện người: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- Video mẫu: [abdullahtarek/tennis_analysis](https://github.com/abdullahtarek/tennis_analysis) (chỉ dùng để test)

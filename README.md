# Tennis Ball Highlight & Speed Estimation

Hệ thống highlight bóng tennis trong video phát sóng và ước tính tốc độ mỗi cú đánh, chạy **thời gian thực**:
đọc frame nào xử lý frame đó, hình ra chậm hơn đầu vào 0,3 s, tốc độ tính xong ~0,4 s sau lúc bóng nảy.

📄 **Tài liệu kỹ thuật chi tiết: [docs/TECHNICAL.md](docs/TECHNICAL.md)**

## Chạy

```bash
uv sync                                              # cài thư viện (lần đầu)
uv run python app.py data/videos/sample.mp4          # player: chạy trực tiếp lần đầu, sau đó xem lại/tua
uv run python process_video.py data/videos/sample.mp4   # chạy online một lượt, xuất mp4 + JSON
uv run python process_video.py VIDEO --ball v1          # dùng TrackNet v1 cũ (mốc so sánh)
```

Trên GPU NVIDIA, các model tự tính bằng số 16-bit (trên T4 nhanh hơn ~3 lần, kết quả như 32-bit); tắt bằng `--fp32`.
Các lần chạy nặng (chấm điểm, nhiều video) chạy trên Kaggle T4: `scripts/kaggle_run.py`.

Phím tắt trong player: `SPACE` dừng · `H` highlight · `T` box tốc độ theo bóng · `P` bảng tốc độ ·
`M` sơ đồ sân · `A`/`D` tua 3s · `,`/`.` từng frame · `Q` thoát.

Video đầu vào: góc quay phát sóng (camera cao, sau đường biên cuối), 30 fps.

## Hệ thống hoạt động thế nào

```
mỗi frame ─► [1] Tìm bóng (WASB, trễ ≤2 frame) ─► [3] Làm sạch + lấp lỗ ngắn (trễ 7 frame) ─► [5] Vẽ frame i khi frame i+9 tới
         └─► [2] Tìm sân mỗi 0,3 s ──► homography: pixel → mét            │
                                   [3b] Điểm nảy (CatBoost), cú đánh (bóng đổi chiều)
                                   [4]  Có cặp vợt→nảy / vợt→vợt là tính tốc độ ngay
                                        (chân người đánh: YOLO trên ảnh lúc đánh giữ trong bộ đệm)
```

| Bước | File | Làm gì |
|---|---|---|
| 1 | `tennis/wasb.py` | WASB nhìn 3 frame liên tiếp, ra "bản đồ nhiệt" vị trí bóng (`tennis/ball.py`: TrackNet v1 cũ, để so sánh) |
| 2 | `tennis/court.py` | Tìm 14 điểm giao đường kẻ sân, tính homography (ảnh → mét) |
| 3 | `tennis/events.py` | Theo dòng: bỏ vật đứng yên, lấp lỗ mất bóng ngắn, tìm điểm nảy và cú đánh |
| – | `tennis/online.py` | Ghép tất cả thành 1 lượt chạy thời gian thực, đo độ trễ và tốc độ xử lý |
| 4 | `tennis/players.py`, `tennis/speed.py` | Quãng đường (chân người đánh → điểm nảy) / thời gian, hiệu chỉnh lực cản không khí → tốc độ lúc rời vợt |
| 5 | `tennis/render.py` | Vệt sáng, box tốc độ, bảng tốc độ, sơ đồ sân |

**Vì sao "ước tính lúc rời vợt"?** Bóng chậm dần do lực cản không khí. Radar trên TV đo tốc độ ngay
lúc rời vợt, còn ta đo được tốc độ trung bình trên cả đường bay. Công thức lực cản
(`v(s) = v0·e^(−ks)`) cho phép suy ngược ra `v0`; với cú bay ~20 m, `v0` ≈ 1.2–1.3 × tốc độ trung bình.

## Cấu trúc

```
tennis/            mã nguồn chính
app.py             player (xem video có highlight)
process_video.py   chạy online một lượt, xuất video mp4 + JSON kết quả
scripts/eval_ball.py    chấm tìm bóng trên bộ test TrackNet (game 8–10)
scripts/eval_events.py  chấm tìm chạm vợt / nảy + độ trễ
scripts/kaggle_run.py   chạy phần nặng trên Kaggle (GPU T4)
scripts/bench.py   đo tốc độ từng model trên máy (32-bit và 16-bit)
scripts/check_fp16.py   so kết quả tìm sân 16-bit với 32-bit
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
- Tìm bóng: WASB, Tarashima et al., BMVC 2023 — [nttcom/WASB-SBDT](https://github.com/nttcom/WASB-SBDT) (MIT)
- Nhận diện người: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- Video mẫu: [abdullahtarek/tennis_analysis](https://github.com/abdullahtarek/tennis_analysis) (chỉ dùng để test)

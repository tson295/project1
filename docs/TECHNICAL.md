# Tài liệu kỹ thuật: Tennis Ball Highlight & Speed Estimation

> Đồ án 1, cập nhật 08/12/2026, trạng thái **chạy thời gian thực (online), end-to-end**.
> Từ 07/12/2026 bài toán đổi sang **thời gian thực**: xem [mục 0](#0-cập-nhật-08122026-chuyển-sang-chạy-thời-gian-thực) trước.
> Tài liệu này mô tả hệ thống làm gì, làm thế nào, vì sao chọn cách đó, kết quả hiện tại,
> hạn chế và việc còn lại. Mỗi phần kỹ thuật có đoạn **"Nói đơn giản"** cho người không học AI.

---

## Mục lục

0. [Cập nhật 08/12/2026: chuyển sang chạy thời gian thực](#0-cập-nhật-08122026-chuyển-sang-chạy-thời-gian-thực)
1. [Bài toán và phạm vi](#1-bài-toán-và-phạm-vi)
2. [Kết quả hiện tại](#2-kết-quả-hiện-tại) · [2.1 Thử trên 5 video mới](#21-thử-trên-5-video-mới-hệ-thống-chưa-từng-thấy)
3. [Kiến trúc tổng thể](#3-kiến-trúc-tổng-thể)
4. [Chi tiết từng thành phần](#4-chi-tiết-từng-thành-phần)
5. [Định dạng dữ liệu (JSON kết quả)](#5-định-dạng-dữ-liệu-json-kết-quả)
6. [Bảng tham số](#6-bảng-tham-số)
7. [Hiệu năng và vấn đề real-time](#7-hiệu-năng-và-vấn-đề-real-time)
8. [Các lỗi đã gặp và cách sửa](#8-các-lỗi-đã-gặp-và-cách-sửa)
9. [Hạn chế đã biết](#9-hạn-chế-đã-biết)
10. [Kế hoạch đánh giá](#10-kế-hoạch-đánh-giá)
11. [Lộ trình](#11-lộ-trình)
12. [Cài đặt, chạy, cấu trúc thư mục](#12-cài-đặt-chạy-cấu-trúc-thư-mục)
13. [Tham khảo](#13-tham-khảo)

---

## 0. Cập nhật 08/12/2026: chuyển sang chạy thời gian thực

### 0.1 Bài toán đổi thế nào

| | Trước (offline, đã xoá) | Bây giờ (online, thời gian thực) |
|---|---|---|
| Cách chạy | Đọc **hết** video, tìm bóng ở mọi frame, rồi mới lấp lỗ, tìm sự kiện, tính tốc độ | Frame nào tới xử lý frame đó. Mỗi bước chỉ dùng frame hiện tại và quá khứ, cộng một khoảng chờ cố định nhỏ |
| Lúc có số tốc độ | Sau khi phân tích xong cả video | **Ngay khi có 2 sự kiện liên tiếp**: vợt → nảy, hoặc vợt → vợt |
| Hình ra | Vẽ sau, từ file kết quả | Frame i được vẽ khi frame i+9 vừa tới, tức **chậm 0,3 s** so với đầu vào (giống truyền hình trực tiếp chậm vài giây) |

Pipeline offline cũ (`tennis/pipeline.py`) đã bị xoá, vì nó giải sai bài toán. Những phần còn dùng được thì
giữ lại và cho chạy theo dòng: model điểm nảy CatBoost, luật chạm vợt, YOLO tìm người, công thức tốc độ.
TrackNet v1 giữ lại làm mốc so sánh (`--ball v1`).

### 0.2 Những gì đã đổi

| Phần | Trước | Bây giờ | Trễ thêm |
|---|---|---|---|
| Tìm bóng | TrackNet v1 | **WASB** ([mục 4.1](#41-tìm-bóng)), chạy theo nhóm 3 frame; bỏ ứng viên đứng yên ≥ 0,5 s | ≤ 2 frame |
| Lấp lỗ mất bóng | Nội suy trên cả video | Chỉ lấp lỗ ≤ 6 frame, giữa 2 điểm đã thấy | 7 frame |
| Tìm sân | Mỗi 1 s | **Mỗi 0,3 s** và ngay sau mỗi lần chuyển cảnh | 0 |
| Điểm nảy | CatBoost trên cả quỹ đạo | Cùng model, chạy theo dòng | 4 frame sau quỹ đạo |
| Chạm vợt | Luật đổi chiều trên cả quỹ đạo | Luật "zigzag" theo dòng ([mục 4.4](#44-làm-sạch-quỹ-đạo-và-tìm-sự-kiện-chạy-theo-dòng)) | ~0,5 s |
| Ra số tốc độ | Mọi cặp vợt → nảy | Thêm luật kiểm tra hợp lý: phải tìm được người đánh; bóng phải qua lưới; chỗ nảy phải trong sân; vô-lê phải thấy cả 2 người, ở 2 bên lưới, người đánh lại đứng trong sân ([mục 4.6](#46-ước-tính-tốc-độ)) | 0 |
| Tìm người đánh | YOLO trên ảnh 640 px | YOLO trên ảnh 1280 px, lề sau biên cuối 6 m ([mục 4.5](#45-tìm-chân-người-đánh)) | 0 |
| GPU NVIDIA | Tính bằng số 32-bit | Tính bằng số **16-bit** (nhanh hơn 2,6–4,3 lần trên T4, kết quả như nhau, xem 0.3) | 0 |

Phần nặng (chấm điểm trên bộ test, chạy 6 video) chạy trên **Kaggle, GPU T4** bằng `scripts/kaggle_run.py`,
không chạy trên Mac. Kết quả gốc lưu ở `docs/eval/*_2026-12-08.json`.

### 0.3 Đã kiểm tra gì, đo thế nào, kết quả

**(1) Tìm bóng có còn đúng khi chạy theo dòng không?**
- *Đo thế nào:* bộ test tennis có đáp án (game 8–10: 30 clip, 5 675 frame, người gán nhãn vị trí bóng
  từng frame). Chấm giống hệt bài báo WASB: đoán lệch đáp án < 4 px là đúng.
- *Con số:* F1 là điểm 0–100 gộp 2 ý. Ý thứ nhất: khi báo "có bóng ở đây" thì đúng bao nhiêu phần. Ý thứ hai:
  bóng thật có mặt thì tìm ra bao nhiêu phần. 100 là hoàn hảo.

| Model | F1 (lệch < 4 px) | F1 (lệch < 10 px) | Số frame xử lý / giây trên T4 |
|---|---|---|---|
| **WASB chạy theo dòng (đang dùng)** | **94,0** | **95,8** | 61,5 |
| WASB, code gốc của tác giả (đo 07/12) | 93,7 | | |
| TrackNet v1 (mốc so sánh) | 97,1¹ | 97,5¹ | 18,5 |

¹ **Không so được với WASB.** Weights của v1 được train trên 70% frame bốc ngẫu nhiên từ **cả 10 trận**, gồm
cả 3 trận dùng làm test. Tức là v1 đã "thấy" gần hết các frame giống hệt bài kiểm tra, nên điểm bị thổi cao.
Trên 6 video thật chưa từng thấy, v1 tìm ra ít cú đánh và điểm nảy hơn hẳn (xem [mục 2](#2-kết-quả-hiện-tại)).

**(2) Tìm lúc chạm vợt / lúc nảy theo dòng có đúng không?**
- *Đo thế nào:* cùng bộ test, đáp án là các frame chạm vợt và nảy do người gán nhãn. Một lần báo được tính là
  đúng nếu lệch đáp án ≤ 2 frame (0,07 s). Chạy 2 lần: một lần dùng **vị trí bóng đáp án** (để biết riêng luật
  tìm sự kiện giỏi tới đâu), một lần dùng **vị trí bóng WASB tìm** (đúng như khi chạy thật).
- *Con số:* "bắt được" = trong các lần chạm/nảy thật, tìm ra bao nhiêu %. "Báo đúng" = trong các lần hệ thống
  báo, đúng bao nhiêu %.

| Vị trí bóng lấy từ | Chạm vợt: bắt được / báo đúng | Nảy: bắt được / báo đúng |
|---|---|---|
| Đáp án | 76,8% / 76,8% | 91,6% / 94,6% |
| WASB (chạy thật) | 71,8% / 73,4% | 89,6% / 87,9% |

*Đọc bảng:* tìm điểm nảy tốt (~90%). Tìm chạm vợt yếu hơn (~72%), và vẫn yếu kể cả khi biết chính xác vị trí
bóng, nên lỗi nằm ở **luật** tìm chạm vợt chứ không phải ở model tìm bóng. Luật này đo bằng pixel (bóng phải
đổi chiều ≥ 25 px), mà người phía xa nhỏ hơn trong ảnh, nên hay bị sót ([mục 9](#9-hạn-chế-đã-biết), mục 4b).
Bản offline cũ, cũng dùng vị trí bóng đáp án, bắt được 77,5% chạm vợt. Chạy theo dòng chỉ kém 0,7 điểm.

**(3) Chậm bao lâu?** Đo bằng số frame từ lúc sự kiện xảy ra tới lúc hệ thống biết, đổi ra giây.

| | Trung vị (một nửa số lần nhanh hơn) | Chậm | Đo trên |
|---|---|---|---|
| Hình ra so với đầu vào | 0,3 s | luôn 0,3 s | |
| Biết bóng **nảy** | 0,43 s | 90% số lần ≤ 0,43 s | bộ test, 157 lần nảy |
| Biết bóng **chạm vợt** | 0,53 s | 90% số lần ≤ 0,6 s | bộ test, 139 lần chạm vợt |
| Có **số tốc độ**, tính từ lúc bóng nảy | 0,4–0,48 s (tuỳ video) | lâu nhất 0,77 s | 6 video |

Vì hình ra đã chậm 0,3 s, trên màn hình số tốc độ hiện ra chỉ khoảng **0,1–0,2 s sau khi người xem thấy bóng nảy**.

**(4) Chạy kịp 30 frame/giây không?** Đo trên Kaggle T4 (GPU NVIDIA tầm thấp, 2 nhân CPU), 6 video.
Chi tiết ở [mục 7](#7-hiệu-năng-và-vấn-đề-real-time).
- Riêng phần **phân tích** (tìm bóng, tìm sân, tìm sự kiện, YOLO): **33–42 frame/giây**, tức nhanh hơn tốc độ phát video.
- Cả vòng có vẽ và ghi video ra file: **20–26 frame/giây**, tức chậm hơn tốc độ phát một chút. Phần còn thiếu
  nằm ở việc vẽ và ghi video, chạy trên CPU yếu của Kaggle.

**(5) Tính bằng số 16-bit có làm sai kết quả không?** Chạy song song bản 16-bit và bản 32-bit trên T4 rồi so:

| Thứ được so | Khác nhau bao nhiêu |
|---|---|
| Vị trí bóng, 5 675 frame của bộ test | **Không khác frame nào** (cùng F1 94,0) |
| Chạm vợt / nảy trên bộ test | Không khác |
| 14 điểm mốc của sân, 337 frame ở 6 video | Lệch trung bình 0,3–1,3 px, 95% số điểm lệch ≤ 5,6 px |
| Số tốc độ, 29 cú ở 6 video | Cùng các cú; số lệch 0–3,4 km/h (≤ 2,5%), đa số dưới 1 km/h |

Sai số do 16-bit (≤ 2,5%) nhỏ hơn sai số vốn có do đếm frame (±4–5%, [mục 4.6](#46-ước-tính-tốc-độ)), nên dùng 16-bit.

---

## 1. Bài toán và phạm vi

### 1.1 Mục tiêu
Cho một video tennis, hệ thống phải:
1. **Highlight quả bóng**: vẽ vệt sáng bám theo bóng để người xem dễ theo dõi (bóng thật chỉ rộng 5–15 pixel và bị nhòe khi bay nhanh).
2. **Ước tính tốc độ** mỗi cú đánh (km/h), hiển thị bằng:
   - một **box nhỏ bay theo bóng**,
   - một **bảng cố định ở góc màn hình**.

### 1.2 Đầu vào / đầu ra

| | Mô tả |
|---|---|
| **Đầu vào** | Video tennis góc phát sóng: camera đặt cao, phía sau đường biên cuối, thấy toàn bộ sân. Khuyến nghị 30 fps, độ phân giải bất kỳ (hệ thống tự đưa về 1280×720). |
| **Đầu ra 1** | File JSON chứa toàn bộ kết quả phân tích: vị trí bóng từng frame, cú đánh, điểm nảy, tốc độ (xem [mục 5](#5-định-dạng-dữ-liệu-json-kết-quả)). |
| **Đầu ra 2** | Video MP4 (H.264, 1280×720) đã vẽ highlight. |
| **Đầu ra 3** | Player (cửa sổ xem video) có phím bật/tắt từng lớp hiển thị. |

### 1.3 Ngoài phạm vi (cố ý không làm)
- Video quay bằng điện thoại, góc ngang sân, camera di chuyển liên tục.
- Đo tốc độ chính xác như radar thật (chỉ **ước tính**, sai số sẽ được đo ở [mục 10](#10-kế-hoạch-đánh-giá)).
- Phân tích chiến thuật, nhận diện loại cú đánh, tính điểm.

### 1.4 Ràng buộc
- Làm 1 người, 2–3 tuần.
- Không bắt buộc tự train model, được phép dùng model pretrained hoặc fine-tune.
- Máy chính: MacBook M1 Pro 16 GB (GPU Apple qua MPS). Có Colab/Kaggle để train nếu cần.

---

## 2. Kết quả hiện tại

Chạy **online** (thời gian thực) trên Kaggle T4, 08/12/2026. File gốc: `docs/eval/videos_online_t4_2026-12-08.json`.

Video mẫu: trận Djokovic – Sonego, ATP Vienna, 7.1 giây, 1080p, 30 fps, 214 frame.

| Hạng mục | Kết quả |
|---|---|
| Tìm thấy bóng | **202/214 frame** (94%) từ WASB; 205/214 sau khi lấp các lỗ ngắn |
| Nhận diện sân | Thấy sân ở 100% frame, tìm lại mỗi 0,3 s. Lưới 1 m × 1 m chiếu ngược lên video khớp các đường kẻ sân ([ảnh](#42-nhận-diện-sân-và-homography)) |
| Cú đánh | **5/5** (frame 10, 56, 94, 129, 182), khớp với kiểm tra bằng mắt |
| Điểm nảy | **4/5** (frame 47, 81, 118, 203). Sót 1 cú nảy ở khoảng frame 168–172. Thêm 1 "điểm nảy" ở frame 2, trước cú đánh đầu tiên, nên không ảnh hưởng số tốc độ |
| Tốc độ ước tính | 4 cú: **92, 116, 135, 132 km/h**. Cú thứ 4 không có số vì thiếu điểm nảy |
| Độ trễ | Hình ra chậm 0,3 s; số tốc độ tính xong 0,33–0,47 s sau lúc bóng nảy |

Chi tiết từng cú đánh:

| Cú | Người đánh | Frame đánh → nảy | Quãng đường | Thời gian | TB đường bay | **Lúc rời vợt (hiển thị)** |
|---|---|---|---|---|---|---|
| 1 | gần camera | 10 → 47 | 24.4 m | 1.23 s | 71.4 km/h | **92 km/h** |
| 2 | xa camera | 56 → 81 | 21.4 m | 0.83 s | 92.6 km/h | **116 km/h** |
| 3 | gần camera | 94 → 118 | 23.4 m | 0.80 s | 105.4 km/h | **135 km/h** |
| 4 | xa camera | 129 → ? | – | – | – | *(không có, thiếu điểm nảy)* |
| 5 | gần camera | 182 → 203 | 20.7 m | 0.70 s | 106.4 km/h | **132 km/h** |

> **Cách đọc bảng:** "TB đường bay" là quãng đường chia thời gian. "Lúc rời vợt" là con số đã hiệu
> chỉnh lực cản không khí, cùng ý nghĩa với số radar trên TV ([mục 4.6](#46-ước-tính-tốc-độ)).
> Cú đánh từ cuối sân của tay vợt ATP thường đạt 100–140 km/h, nên các con số trên **hợp lý**.
> Tuy vậy, **chưa so với radar thật** vì clip mẫu không có cú giao bóng kèm số radar.
> Cú 4: hệ thống thấy cú đánh 129 rồi cú đánh 182, không có cú nảy ở giữa. Cặp vợt → vợt này không đủ
> điều kiện vô-lê ([mục 4.6](#46-ước-tính-tốc-độ)), nên không ra số. Bản offline cũ cũng không đo được cú này.

Kiểm tra thêm bằng vị trí người đánh: người gần camera đứng ở y = 23.9–26.3 m, tức 0–2.5 m sau đường biên cuối
(23.77 m). Người xa camera đứng ở y = −1.0 và −2.2 m, tức 1–2 m sau đường biên phía bên kia. Cả hai đều đúng vị
trí đánh từ cuối sân.

**Video đầu ra:**

![Frame 125: box tốc độ bay theo bóng, vòng tròn đánh dấu điểm nảy, sơ đồ sân và bảng tốc độ](images/output_frame125.jpg)

*Frame 125: bóng vừa nảy ở cuối sân phía xa. Vệt sáng màu vàng chanh là đường bóng ~14 frame gần nhất.
Box "135 km/h" bay theo bóng. Vòng elip trắng là chỗ bóng vừa nảy. Góc phải dưới là sơ đồ sân nhìn từ trên xuống
và bảng tốc độ. Frame này được vẽ lúc frame 134 vừa tới, chỉ với những gì hệ thống biết tới lúc đó.*

![Frame 75: bóng đang bay qua lưới, bảng hiện tốc độ cú trước](images/output_frame75.jpg)

*Frame 75: bóng đang bay qua lưới, chưa nảy nên chưa có số cho cú này. Bảng ở góc vẫn hiện tốc độ cú gần nhất đã đo xong (92 km/h).*

### 2.1 Thử trên 5 video mới (hệ thống chưa từng thấy)

Video mẫu ở trên là video các model pretrained "quen" (cùng nguồn với dữ liệu test của tác giả gốc).
Để biết hệ thống chạy thật ra sao, thử thêm 5 đoạn 20 giây từ 5 trận khác, 3 loại mặt sân:

![5 video thử: mỗi hàng 1 video, 4 frame rải đều trong 20 giây](images/multi_clips.jpg)

*Mỗi hàng là 1 video, 4 ảnh chụp ở các thời điểm khác nhau trong 20 giây. Cả 5 đều là góc quay
phát sóng chính (camera cao, sau đường biên cuối).*

**Nguồn và cách cắt.** Video lấy từ dataset công khai
[QimingLi/video_human_select_Tennis](https://huggingface.co/datasets/QimingLi/video_human_select_Tennis)
trên Hugging Face (720p, mỗi file 60 giây), **chỉ dùng để test, không phát tán lại**. Script
`scripts/make_clips.py` lấy 2 frame/giây, chạy model nhận diện sân, rồi chọn khúc 20 giây mà camera
giữ góc toàn sân lâu nhất. Video 50/60 fps được bỏ bớt frame còn 25/30 fps, vì model điểm nảy học
trên video ~30 fps.

| Video | Mặt sân | fps | Thấy sân | Thấy bóng¹ WASB / v1 | Cú đánh | Điểm nảy | Số đo tốc độ (km/h) | Cặp bị bỏ² |
|---|---|---|---|---|---|---|---|---|
| `sample` | cứng | 30 | 100% | 94% / 93% | 5 | 5 | 92, 116, 135, 132 | 1 |
| `barcelona_clay` | đất nện | 30 | 100% | 74% / 48% | 22 | 12 | 154, 132, 132, 112, 122, 113 | 16 |
| `challenger_clay` | đất nện | 30 | 100% | 94% / 76% | 12 | 12 | 108, 120, 120, 110, 113, 147, 112, 130 | 3 |
| `usopen_hard` | cứng | 30 | 100% | 49% / 33% | 14 | 13 | 74 | 13 |
| `wimbledon_grass` | cỏ | 25 | 100% | 56% / 49% | 10 | 15 | 86 | 9 |
| `wimbledon_grass2` | cỏ | 25 | 90% | 78% / 73% | 18 | 18 | 86, 126 | 15 |

¹ Tỉ lệ frame có bóng, tính trên cả 20 giây. Trong đó có những lúc không có bóng trong cuộc (giữa 2 điểm), nên
con số này thấp hơn độ chính xác thật của model. Dùng để so 2 model với nhau: WASB thấy bóng nhiều hơn v1 ở cả 6 video.
² Cặp sự kiện liên tiếp nhưng **không ra số** vì không qua được luật kiểm tra hợp lý ([mục 4.6](#46-ước-tính-tốc-độ)).
Tổng 57 cặp, chia theo lý do: 30 cặp vợt → vợt không đủ điều kiện vô-lê, 11 cặp nảy cùng phía lưới với người đánh,
10 cặp không tìm được người đánh, 4 cặp điểm nảy ở xa ngoài sân, 2 cặp có quãng đường < 3 m.

**Nói đơn giản:**
- **Highlight bóng chạy tốt trên cả 6 video.** WASB thấy bóng nhiều hơn TrackNet v1 cũ ở mọi video, rõ nhất ở
  `barcelona_clay` (74% so với 48%) và `challenger_clay` (94% so với 76%).
- **Có 22 số đo tốc độ, và cả 22 đều có độ lớn hợp lý:** 74–154 km/h, quãng đường 16–27 m. Các lần chạy trước
  trong ngày còn nhiều số vô lý: 196–262 km/h, 22–44 km/h, hay quãng đường 58 m (dài hơn gấp đôi sân). Các luật
  kiểm tra ở [mục 4.6](#46-ước-tính-tốc-độ) đã chặn hết những số này.
- **Đổi lại, số cú có tốc độ còn ít** ở `usopen_hard`, `wimbledon_grass` (1 cú / 20 s) và `wimbledon_grass2`
  (2 cú). Lý do chính là **luật tìm chạm vợt còn yếu** (chỉ bắt được ~72% trên bộ test, [mục 0.3](#03-đã-kiểm-tra-gì-đo-thế-nào-kết-quả)).
  Sót một cú chạm vợt thì cặp sự kiện xung quanh bị ghép sai, rồi bị luật kiểm tra loại. Hai video sân cỏ và
  US Open còn thấy bóng ít (49–56%).
- Hệ thống **thà không hiện số còn hơn hiện số sai**.
- **Vẫn chưa có radar để biết số đúng tới đâu.** Hai cú 154 và 132 km/h ở `barcelona_clay` nhiều khả năng là
  cú giao bóng (người đánh đứng sau biên cuối, bóng nảy trong ô giao bóng). Nếu tìm được số radar của 2 cú này
  thì có thể so.

![challenger_clay: 6 cú đầu đo được](images/online_challenger_clay.jpg)

*`challenger_clay`, mỗi ô là 1 cú, chụp ngay sau lúc số tốc độ hiện lên. Vệt vàng là đường bóng, box "km/h"
bay theo bóng, góc phải là sơ đồ sân và bảng tốc độ. Các cú qua lại từ cuối sân đều ở mức 108–147 km/h.
Ở lần chạy trước, 5 cú của người phía xa ra 141–188 km/h, vì không tìm được người đánh ([mục 4.5](#45-tìm-chân-người-đánh)).*

![barcelona_clay: 6 cú đo được](images/online_barcelona_clay.jpg)

*`barcelona_clay`: 2 ô đầu là cú giao bóng của người phía xa (154 và 132 km/h), bóng nảy trong ô giao bóng
phía gần. Các ô còn lại là cú đánh qua lại.*

Chạy lại: `uv run python process_video.py data/videos/<tên>.mp4`, rồi
`uv run python scripts/batch_report.py <tên> ...` để in bảng tóm tắt này (trên Kaggle: `scripts/kaggle_run.py`).

---

## 3. Kiến trúc tổng thể

```mermaid
flowchart LR
    V[Video] --> R[Đọc frame<br/>resize 1280×720]
    R --> SC[Phát hiện<br/>chuyển cảnh]
    R --> B[WASB<br/>tìm bóng mỗi frame]
    R --> C[Court net<br/>tìm sân mỗi 0,3 s]
    C --> H[Homography<br/>pixel → mét]
    B --> CL[Làm sạch quỹ đạo]
    SC --> CL
    CL --> BO[CatBoost<br/>điểm nảy]
    CL --> HI[Bóng đổi chiều<br/>= cú đánh]
    HI --> P[YOLO<br/>chân người đánh]
    BO --> S[Tính tốc độ]
    P --> S
    H --> S
    S --> RD[Vẽ frame i khi<br/>frame i+9 vừa tới]
    RD --> OUT1[Video MP4]
    RD --> OUT2[Player trực tiếp]
    S --> J[(JSON kết quả)]
```

*Sơ đồ đọc từ trái sang phải: mỗi frame vừa đọc đi qua 3 nhánh (bóng, sân, chuyển cảnh), gộp lại để tìm
sự kiện, có đủ 2 sự kiện liên tiếp là tính tốc độ ngay. Frame được vẽ và xuất ra chậm hơn đầu vào 9 frame
(0,3 s ở 30 fps); JSON chỉ là bản ghi lại, không cần cho việc vẽ.*

**Nói đơn giản:** hệ thống làm việc giống một người xem trận đấu có thước đo. Mắt dõi theo quả bóng (TrackNet),
nhìn đường kẻ sân để biết khoảng cách thật (homography), để ý lúc nào có người đánh và lúc nào bóng chạm đất,
rồi lấy quãng đường chia thời gian.

### 3.1 Quyết định thiết kế quan trọng

| Quyết định | Lý do |
|---|---|
| **Một lượt, trễ cố định (từ 08/12/2026)** | Bài toán là thời gian thực: không được xem hết video rồi mới tính. Mỗi bước chỉ dùng frame hiện tại và quá khứ, cộng một khoảng chờ cố định nhỏ (tổng 0,3 s). Frame i được vẽ đúng lúc frame i+9 vừa tới, chỉ với những gì đã biết lúc đó, nên xem trực tiếp hay xem lại từ JSON ra hình giống hệt. |
| **Hệ toạ độ làm việc 1280×720** | Các model pretrained được train ở độ phân giải này (đầu vào mạng 640×360 ×2). Model điểm nảy dùng đặc trưng là độ lệch pixel, nên phải đúng thang đo lúc train. |
| **Dùng model pretrained, không tự train** | Đề không bắt buộc train, thời gian 2–3 tuần. Model pretrained đã cho kết quả tốt trên video mẫu. Chỉ fine-tune nếu chạy kém trên video khác. |
| **Tự viết lại code thay vì import repo gốc** | Repo gốc không có license, viết cho thư viện cũ (torch 1.5, numpy 1.19). Tự viết thì hiểu rõ từng dòng, chạy được trên OpenCV 5 / torch 2.x, và load weights an toàn (`weights_only=True`). |
| **Phát hiện cú đánh bằng luật, không dùng AI** | Cú đánh có dấu hiệu rất rõ là bóng đổi chiều. Luật đơn giản thì dễ giải thích, không cần dữ liệu train, và trên video mẫu cho kết quả 5/5. |
| **Tốc độ tính bằng vật lý + hình học** | Giải thích được từng bước, không phải "hộp đen". Có thể kiểm chứng bằng tay. |

---

## 4. Chi tiết từng thành phần

### 4.1 Tìm bóng

**Từ 08/12/2026 pipeline dùng WASB** (`tennis/wasb.py`, kiến trúc HRNet chép từ nttcom/WASB-SBDT vào `tennis/hrnet.py`, MIT).
Lý do chọn và số liệu so sánh: `docs/eval/` (F1 trên bộ test tennis: WASB 93,7, TrackNetV2 89,1, TrackNetV3 79,0).

**WASB, nói đơn giản:** cũng nhìn 3 frame cùng lúc như TrackNet, nhưng là mạng nhỏ hơn nhiều (1,5 triệu
tham số so với ~10 triệu) và cho ra 3 bản đồ nhiệt một lúc, mỗi frame một tấm. Các frame được chia thành
nhóm 3 không chồng nhau (0-1-2, 3-4-5...), nên frame đầu nhóm phải chờ thêm 2 frame: **trễ tối đa 2 frame**.
Hậu xử lý giữ đúng cách của tác giả (ngưỡng 0,5, tâm vùng sáng có trọng số, chọn đốm điểm cao nhất trong
vòng 300 px quanh vị trí trước). Bản chạy theo dòng cho kết quả **trùng 100%** với bản chấm điểm gốc
(kiểm tra trên 2 clip, 303 frame), lại không bỏ sót mấy frame cuối clip như bản gốc.

**Thêm một bước lọc (mới):** ứng viên nằm yên một chỗ (lệch ≤ 6 px) suốt ≥ 0,5 s bị bỏ (`StaticSpots`
trong `tennis/events.py`). Bóng đang chơi không bao giờ đứng yên nửa giây; thứ đứng yên là icon trên bảng
điểm (gặp ở wimbledon_grass), logo, bóng nằm dưới sân.

TrackNet v1 bên dưới **giữ lại làm mốc so sánh** (`process_video.py --ball v1`).

#### TrackNet v1 (mốc so sánh)

**File:** `tennis/model.py` (kiến trúc), `tennis/ball.py` (chạy model và hậu xử lý)

**Nói đơn giản:** nhìn một tấm ảnh tĩnh thì rất khó thấy bóng tennis (nhỏ, nhòe, cùng màu với nhiều thứ).
Nhưng nhìn 3 ảnh liên tiếp thì thấy ngay có một chấm nhỏ đang di chuyển. TrackNet làm đúng như vậy:
nó nhận 3 frame cùng lúc và vẽ ra một "bản đồ nhiệt", chỗ nào sáng là chỗ có bóng.

**Kiến trúc:** encoder–decoder kiểu VGG16 (giống U-Net nhưng không có skip connection):
- Encoder: 10 lớp conv 3×3 (64→128→256→512 kênh) + 3 lớp max-pool, giảm kích thước 8 lần.
- Decoder: 3 lớp upsample ×2 + 8 lớp conv, về lại 640×360.
- Mỗi "lớp conv" = Conv2d → ReLU → BatchNorm.
- **Đầu vào:** 9 kênh = 3 frame RGB xếp chồng (frame hiện tại, frame trước, frame trước nữa), kích thước 640×360, giá trị chia 255.
- **Đầu ra:** 256 kênh. Mỗi pixel được phân loại vào 1 trong 256 mức sáng (0–255) của heatmap Gaussian. Lấy `argmax` theo kênh sẽ ra ảnh heatmap 640×360.

**Hậu xử lý** (`BallDetector._candidates`, `_choose`):
1. Ngưỡng heatmap > 127 ra ảnh nhị phân.
2. Tìm các vùng liên thông, bỏ vùng < 3 pixel (nhiễu). Tâm mỗi vùng là một ứng viên, nhân 2 để về hệ 1280×720.
3. Chọn ứng viên:
   - Nếu frame trước có bóng: chọn ứng viên **gần nhất**, nhưng chỉ nhận nếu cách < 80 px. Bóng không thể nhảy quá xa giữa 2 frame, nên ứng viên ở xa thường là nhận nhầm (đầu người, logo).
   - Nếu frame trước không có bóng: chọn vùng lớn nhất.

**Chạy theo luồng:** `feed(frame)` nhận từng frame và giữ cửa sổ 3 frame gần nhất. Cứ đủ 4 bộ thì
chạy model một lần (batch 4). Nhờ vậy video dài không bị tràn RAM vì không phải giữ toàn bộ frame.
Khi chuyển cảnh thì gọi `reset()` để xoá cửa sổ, vì 3 frame thuộc 2 cảnh khác nhau không có nghĩa.

**Weights:** `weights/ball_tracknet.pt` (43 MB), train bởi yastrebksv trên dataset TrackNet
(~20k frame từ 10 trận phát sóng, 1280×720, 30 fps).

![Quỹ đạo bóng phát hiện được trên toàn bộ video mẫu](images/ball_track.jpg)

*Mỗi chấm vàng là vị trí bóng ở 1 frame, số đỏ là số thứ tự frame (ghi mỗi 5 frame). Thấy rõ đường bóng
qua lại giữa 2 người chơi, cùng những chỗ bóng đổi hướng đột ngột (cú đánh) và gãy nhẹ (điểm nảy).*

### 4.2 Nhận diện sân và homography

**File:** `tennis/court.py`

**Nói đơn giản:** sân tennis ở giải nào cũng có kích thước giống hệt nhau (23.77 m × 10.97 m).
Nếu tìm được các góc và giao điểm đường kẻ trong ảnh, ta biết được "chỗ này trong ảnh ứng với chỗ nào
ngoài đời". Từ đó đo được khoảng cách bằng mét, như có một tấm bản đồ sân nhìn từ trên xuống.

**Bước 1: tìm 14 điểm sân.** Dùng một mạng cùng kiến trúc TrackNet, nhưng đầu vào 1 frame (3 kênh),
đầu ra 15 kênh (14 điểm + tâm sân). Mỗi kênh qua sigmoid thành heatmap của 1 điểm.

| Chỉ số | Điểm | Chỉ số | Điểm |
|---|---|---|---|
| 0, 1 | 2 góc biên cuối phía xa | 8, 9 | 2 đầu đường giao bóng phía xa |
| 2, 3 | 2 góc biên cuối phía gần | 10, 11 | 2 đầu đường giao bóng phía gần |
| 4, 6 | biên dọc đánh đơn × biên cuối xa | 12 | vạch giữa × giao bóng xa |
| 5, 7 | biên dọc đánh đơn × biên cuối gần | 13 | vạch giữa × giao bóng gần |

**Bước 2: lấy toạ độ từng điểm.** Ngưỡng heatmap ≥ 170/255, lấy **tâm của vùng sáng lớn nhất**.
(Xem [lỗi 8.1](#81-điểm-sân-bị-lệch-lên-góc-trên-trái): không được dùng điểm sáng nhất.)

**Bước 3: tinh chỉnh bằng xử lý ảnh cổ điển** (`_refine_point`, áp dụng cho mọi điểm trừ 8, 9, 12):
cắt vùng 80×80 quanh điểm, lọc pixel trắng (> 155), tìm đoạn thẳng bằng Hough, gộp các đoạn gần nhau.
Nếu còn đúng 2 đường thì lấy giao điểm của chúng làm vị trí mới. Nhờ vậy điểm chính xác tới từng pixel.

**Bước 4: tính homography.** Homography là ma trận 3×3 biến đổi phối cảnh giữa mặt phẳng sân thật
(mét) và mặt phẳng ảnh (pixel). Cần tối thiểu 4 điểm. Hệ thống thử 12 bộ 4 điểm khác nhau. Với mỗi bộ:
tính ma trận, chiếu 10 điểm còn lại lên ảnh, đo sai lệch trung bình so với điểm model tìm được.
Chọn bộ có sai lệch nhỏ nhất. Nếu sai lệch tốt nhất vẫn > 15 px thì coi như **không thấy sân**
(ví dụ cảnh cận mặt, replay).

**Hệ toạ độ sân (mét):** gốc ở góc trái biên cuối **phía xa camera**. Trục x chạy ngang sân (0 → 10.97),
trục y chạy dọc sân về phía camera (0 → 23.77). Lưới nằm ở y = 11.885.

**Tần suất (từ 08/12/2026):** chạy lại **mỗi 0,3 giây** (9 frame ở 30 fps) và ngay ở frame đầu mỗi cảnh mới.
Camera phát sóng lia khá thường xuyên (thấy rõ ở barcelona), mà cú đánh nhanh nhất cần ~0,33–0,4 s để qua sân,
nên 0,3 s là cận dưới hợp lý. Nếu tìm sân thất bại liên tục > 0,6 s thì coi như không phải góc quay chính:
các frame đó không tính và không vẽ gì.

![Lưới 1m × 1m vẽ từ homography chồng lên video](images/court_grid.jpg)

*Kiểm tra homography: lưới xanh là các ô 1 m × 1 m của sân thật, được chiếu ngược lên ảnh.
Chấm đỏ là 14 điểm sân. Lưới khớp đường kẻ trắng nghĩa là phép quy đổi pixel → mét đúng.*

> ⚠️ **Giới hạn cơ bản:** homography chỉ đúng cho điểm **nằm trên mặt sân**. Quả bóng đang bay ở độ cao
> 1–3 m, nên nếu đem vị trí bóng trên ảnh chiếu thẳng xuống sẽ sai vài mét. Vì vậy hệ thống chỉ đo khoảng
> cách giữa **2 điểm trên mặt đất**: chân người đánh và chỗ bóng nảy.

### 4.3 Phát hiện chuyển cảnh

**File:** `tennis/online.py` (đầu hàm `OnlineAnalyzer.push`)

Video phát sóng hay cắt sang replay, cận mặt, khán giả. Mỗi frame được thu nhỏ về 160×90 rồi tính
histogram màu HSV (32×32 ô theo Hue × Saturation). Nếu độ tương quan với frame trước < 0.6 thì coi là
**chuyển cảnh**: reset bộ tìm bóng, bắt buộc tìm lại sân, và các bước sau xử lý riêng từng cảnh.
Frame nào không thấy sân thì không vẽ gì lên.

### 4.4 Làm sạch quỹ đạo và tìm sự kiện (chạy theo dòng)

**File:** `tennis/events.py` (`Cleaner`, `BounceStream`, `HitStream`), ghép trong `tennis/online.py` (`TrackEvents`)

Mọi bước ở đây nhận từng vị trí bóng theo thứ tự frame và chỉ báo kết quả khi đã chắc chắn. Không bước nào
nhìn hết video. Độ trễ của từng bước được ghi rõ.

**Làm sạch** (`Cleaner`, trễ 1 + 6 frame):
1. Bỏ điểm lệch > 60 px so với trung điểm 2 điểm hàng xóm, khi 2 hàng xóm gần nhau (1 frame nhận nhầm
   rồi frame sau lại đúng). Cần biết frame sau, nên trễ 1 frame.
2. Lấp đoạn mất bóng ≤ 6 frame (0,2 s) bằng cách nối thẳng 2 đầu. Muốn biết đầu bên kia phải chờ tối đa
   6 frame. Đoạn dài hơn thì để trống, không bịa ra bóng. Đặt `--fill-s 0` để bỏ bước lấp: trễ giảm còn
   1 frame nhưng vệt bóng đứt đoạn hơn.

**Điểm nảy (bounce): model CatBoost** (`BounceStream`)

**Nói đơn giản:** khi bóng chạm đất, đường bay bị "gãy" một chút. Model đã học từ dữ liệu có người
gán nhãn: nhìn bóng di chuyển thế nào ở 2 frame trước và 2 frame sau, rồi đoán "frame này có phải
lúc chạm đất không".

- Đặc trưng (12 cái): với độ trễ i ∈ {1, 2}, tính `|x[t−i] − x[t]|`, `|x[t+i] − x[t]|` và tỉ số của chúng.
  Tương tự cho y, nhưng giữ dấu.
- Trước khi tính đặc trưng: ngoại suy tối đa 3 frame mất bóng bằng cubic spline từ 5 điểm trước.
- Model là CatBoostRegressor (gradient boosting trên cây quyết định). Điểm > 0.45 là nảy. Các frame
  liền nhau cùng vượt ngưỡng được gộp lại, giữ frame có điểm cao nhất.
- Code port nguyên đặc trưng từ repo gốc (đúng tên và thứ tự cột) để dùng được weights `bounce_catboost.cbm`.
- Bản theo dòng (`BounceStream`) chấm từng frame ngay khi có đủ 2 frame sau: **trễ 4 frame** sau vị trí đã chốt.
  Kết quả trên bộ test giống hệt bản cũ chấm cả video một lần.

**Cú đánh (hit): quy tắc "bóng đổi chiều"** (`HitStream`)

**Nói đơn giản:** camera đặt sau một đầu sân, nên bóng bay ra xa thì đi **lên** trong ảnh, bay lại gần
thì đi **xuống**. Lúc có người đánh, bóng đổi từ đi lên sang đi xuống (hoặc ngược lại). Chỉ cần tìm
những chỗ toạ độ y đổi chiều **mạnh**.

Cách làm theo dòng ("zigzag"):
1. Nhớ điểm cao nhất (hoặc thấp nhất) của bóng kể từ lần đổi chiều trước.
2. Khi bóng đã quay ngược lại **≥ 25 px** so với điểm đó thì chốt điểm đó là một lần đổi chiều.
   Bóng nảy ở phía xa cũng tạo một chỗ đổi chiều nhỏ (~10 px), ngưỡng này loại được nó.
   Lần đổi chiều đầu tiên mỗi cảnh chỉ dùng làm mốc (không biết bóng đã đi bao xa trước đó).
3. Chờ tới khi biết hết cú nảy quanh đó, rồi bỏ nếu cách một cú nảy ≤ 4 frame (bóng nảy cũng làm đổi chiều),
   bỏ nếu cách cú đánh trước < 10 frame (2 cú đánh không thể cách nhau < 0,33 s).

Bản cũ dùng `scipy.signal.find_peaks` trên cả video (cần nhìn tương lai). Bản zigzag cho kết quả gần như
bằng: trên bộ test với vị trí bóng thật, bắt được 76,8% cú đánh (bản cũ 77,5%).
Trễ: tới lúc bóng quay ngược đủ 25 px và biết hết cú nảy xung quanh, trung vị ~0,5 s. Cú đánh trễ không làm
chậm số tốc độ, vì tốc độ chỉ tính được khi có điểm cuối (cú nảy), lúc đó cú đánh đã biết từ lâu.

Ví dụ từ video mẫu (chuỗi y quanh cú đánh frame 56 của người phía xa):
```
frame:  41   44   47   50   53   56   59   62   65
y(px): 205  212  215  190  171  159  167  183  207
                 ↑ nảy (đỉnh nhỏ, ~10 px)   ↑ đánh (đáy, rồi tăng mạnh)
```

### 4.5 Tìm chân người đánh

**File:** `tennis/players.py`

Để biết cú đánh xuất phát từ đâu **trên mặt sân**, cần vị trí chân người đánh (chân chạm đất nên
homography đúng).

1. Chạy YOLO11n (model nhận diện vật thể phổ biến, đã train sẵn trên COCO) **chỉ ở các frame có cú đánh**
   để tiết kiệm thời gian. Lọc lớp "person", độ tin cậy ≥ 0.3. Vì cú đánh được chốt sau ~0,5 s, pipeline
   giữ ảnh (thu nhỏ 1/2) của 3 giây gần nhất trong bộ nhớ đệm để chạy YOLO trên đúng frame lúc đánh.
   Ảnh được phóng lên **1280 px** trước khi đưa vào YOLO (mặc định của YOLO là 640 px).
2. Lấy điểm giữa cạnh dưới mỗi khung người làm vị trí chân, đổi ra mét.
3. Chỉ giữ người đứng trong sân mở rộng thêm 4 m ra 2 bên và **6 m** ra sau biên cuối. Cách này loại được
   khán giả, trọng tài ghế, trọng tài biên và người nhặt bóng đứng sát tường.
4. Chọn người có khung **gần quả bóng nhất** (bằng 0 nếu bóng nằm trong khung). Nếu người gần nhất vẫn
   cách > 150 px thì coi như không tìm thấy.
5. **Không tìm thấy người thì cú đó không ra số** (từ 08/12/2026). Trước đây hệ thống dự phòng bằng cách chiếu
   vị trí bóng xuống sân, nhưng lúc chạm vợt bóng đang ở trên cao, nên điểm chiếu bị đẩy ra xa.

**Vì sao đổi (kiểm tra 08/12/2026 trên `challenger_clay`):** trong 7 cú đánh của người phía xa, cách cũ chỉ
tìm được người ở 1 cú. Xem lại từng frame thì thấy:
- Người phía xa chỉ cao ~40 px trong ảnh 1280×720, tức ~20 px trong ảnh YOLO nhìn ở 640 px. YOLO bản nhỏ
  nhất hay bỏ sót người nhỏ cỡ đó. Phóng lên 1280 px thì YOLO tìm được người ở 5/7 cú.
- Trên sân đất nện, người chơi đứng sâu 3–4 m sau biên cuối, chạm đúng giới hạn 4 m cũ.
- Vị trí dự phòng (bóng chiếu xuống đất) rơi vào **10–13 m sau biên cuối**, xa hơn chỗ người đứng thật khoảng
  8 m. Quãng đường vì thế dài ra, và tốc độ bị đẩy lên 150–190 km/h. Ở `wimbledon_grass` có cú còn ra quãng
  đường 58 m, trong khi cả sân chỉ dài 23,77 m.
- Một con số sai trên màn hình tệ hơn là không có số, nên bỏ hẳn phương án dự phòng.

### 4.6 Ước tính tốc độ

**File:** `tennis/speed.py`

**Nói đơn giản:**
1. Đo quãng đường từ chỗ người đánh đứng tới chỗ bóng nảy, tính bằng mét.
2. Đếm số frame giữa lúc đánh và lúc nảy. Video 30 frame/giây, nên 24 frame = 0.8 giây.
3. Quãng đường / thời gian = tốc độ **trung bình**.
4. Bóng chậm dần vì không khí cản, nên lúc vừa rời vợt nó nhanh hơn mức trung bình. Radar trên TV đo
   đúng lúc đó, nên ta dùng công thức vật lý để suy ra tốc độ ban đầu.

**Công thức.** Lực cản không khí tỉ lệ với bình phương vận tốc:

$$F = \tfrac12 \rho C_d A v^2 \quad\Rightarrow\quad \frac{dv}{ds} = -k v, \qquad k = \frac{\rho C_d A}{2m}$$

Giải ra vận tốc giảm theo hàm mũ của quãng đường: $v(s) = v_0 e^{-ks}$.
Thời gian bay hết quãng $d$ là $t = \dfrac{e^{kd} - 1}{k v_0}$. Suy ra:

$$\boxed{v_0 = \frac{d}{t} \cdot \frac{e^{kd} - 1}{kd}} = v_{\text{TB}} \times \text{hệ số hiệu chỉnh}$$

**Hằng số:** ρ = 1.2 kg/m³ (không khí), C_d = 0.55 (bóng tennis), đường kính 6.7 cm, khối lượng 57.7 g,
suy ra **k ≈ 0.0202 /m**.

| Quãng đường d | 12 m | 18 m | 20 m | 24 m |
|---|---|---|---|---|
| Hệ số hiệu chỉnh v₀ / v_TB | 1.13 | 1.21 | 1.23 | 1.29 |

*Bảng trên cho biết tốc độ lúc rời vợt lớn hơn tốc độ trung bình bao nhiêu lần. Bóng bay càng xa thì càng
bị cản lâu, nên hệ số càng lớn. Một cú bay 20 m mất khoảng 1/5 tốc độ ban đầu trước khi chạm đất.*

**Hai kiểu cặp sự kiện (từ 08/12/2026):** ngay khi có cặp liên tiếp là tính luôn, không chờ hết video.

| Cặp | Điểm đầu | Điểm cuối | Điều kiện để tính |
|---|---|---|---|
| vợt → nảy (`hit_bounce`) | chân người đánh | chỗ bóng nảy | Trường hợp thường gặp. Phải thoả **cả 3**: (1) YOLO tìm được người đánh, (2) chỗ nảy ở **nửa sân bên kia lưới** so với người đánh, (3) chỗ nảy **trong sân**, cho lố ra ngoài tối đa 2 m. |
| vợt → vợt (`hit_hit`) | chân người đánh | chân người đánh lại | Bóng chưa chạm đất đã bị đánh lại (vô-lê). Phải thoả **cả 4**: (1) thấy bóng suốt đường bay, (2) YOLO tìm được **cả 2** người đánh, (3) 2 người ở **2 bên lưới**, (4) người đánh lại đứng **trong sân**, trước biên cuối của mình. |

Cú đánh quá 3 giây chưa có điểm cuối thì bỏ.

**Vì sao thêm các điều kiện trên (sau lần chạy Kaggle đầu tiên, 08/12/2026):**
- *Phải qua lưới.* Một cú đánh hợp lệ luôn đưa bóng sang nửa sân bên kia. Nếu "điểm nảy" nằm cùng phía với
  người đánh thì gần như chắc chắn là ghép nhầm: thường là lúc người chơi tâng bóng trước khi giao, hoặc hệ
  thống bỏ sót một cú nảy và một cú đánh ở giữa. Lần chạy đầu có 4 số kiểu này (22, 37, 44 km/h, và một cú
  138 km/h nhưng chỉ bay 9 m).
- *Vô-lê phải thấy cả 2 người, ở 2 bên lưới.* Nếu không tìm được chân người, hệ thống phải lấy vị trí quả
  bóng chiếu xuống mặt sân. Lúc chạm vợt bóng đang ở độ cao ~1 m, nên điểm chiếu bị lệch xa, có khi vài mét.
  Với vô-lê, **cả 2 đầu** đều có thể lệch kiểu này nên sai số cộng dồn. Lần chạy đầu trên `barcelona_clay` có
  3 cú vô-lê 198–245 km/h, cả 3 đều không tìm được người nào. Con số đó gần bằng kỷ lục giao bóng thế giới,
  không thể là một pha đánh qua lại.
- *Thấy bóng suốt đường bay.* Nếu có đoạn mất bóng thì cú nảy có thể nằm trong đoạn đó. Đã gặp ở video mẫu:
  mất bóng 9 frame đúng lúc nảy, tưởng là vô-lê, ra 73 km/h thay vì ~130 km/h.
- *Phải tìm được người đánh* ([mục 4.5](#45-tìm-chân-người-đánh)). Vị trí dự phòng lệch tới ~10 m với người phía xa.

**Thêm 2 luật sau lần chạy Kaggle thứ ba (08/12/2026),** khi đã tìm người ở ảnh 1280 px:
- *Người đánh lại (vô-lê) phải đứng trong sân.* Người đứng sau biên cuối của mình thì bóng chắc chắn đã nảy
  trước khi tới, vì vô-lê là đánh khi bóng còn trên không, thường ở gần lưới. Trên 6 video có 6 cặp "vô-lê" từ cuối
  sân này sang cuối sân kia, người nhận đứng sau biên 0,8–4,4 m. Các cặp này ra 111–260 km/h. Thật ra đó đều là
  những cú nảy bị bỏ sót.
- *Chỗ nảy phải trong sân (lố tối đa 2 m).* Bóng đánh ra ngoài thường chỉ lố khoảng 1 m. "Điểm nảy" nằm 4,5 m
  sau biên cuối (gặp ở `wimbledon_grass2`, ra 196 km/h) thật ra là lúc người phía xa chạm vợt: bóng đang ở trên
  cao nên khi chiếu xuống sân rơi ra sau biên.

Mỗi lần một cặp sự kiện bị bỏ, lý do được đếm vào `skipped_pairs` trong JSON ([mục 5](#5-định-dạng-dữ-liệu-json-kết-quả)).

**Lọc kết quả vô lý:** bỏ cú có quãng đường < 3 m (ví dụ lúc tung bóng giao) hoặc tốc độ ngoài khoảng
20–270 km/h. Kỷ lục giao bóng thế giới là ~263 km/h.

**Bỏ qua (chấp nhận được):**
- Thành phần thẳng đứng của đường bay: giao bóng từ độ cao 2.8 m xuống trên quãng 18 m chỉ làm quãng đường dài thêm ~1%.
- Hiệu ứng xoáy (topspin làm bóng cắm xuống nhanh hơn), lực nâng Magnus.
- Sai số thời điểm ±1 frame. Với cú bay 20–25 frame, đây là nguồn sai số **lớn nhất** (±4–5%).

### 4.7 Hiển thị

**File:** `tennis/render.py`

| Lớp | Mô tả | Hiện khi nào |
|---|---|---|
| **Vệt sáng** | Đường nối 14 vị trí gần nhất của bóng, mỏng và mờ ở đuôi, dày và sáng ở đầu. Thêm lớp glow bằng Gaussian blur rồi cộng sáng (additive blend). Vòng trắng quanh bóng ở frame hiện tại. | Mọi frame có sân |
| **Dấu điểm nảy** | Elip trắng loang ra rồi mờ dần tại chỗ bóng nảy, theo phối cảnh mặt sân. | 25 frame sau mỗi lần nảy |
| **Box tốc độ theo bóng** | Nhãn "135 km/h" có mũi tên chỉ xuống quả bóng. | Từ lúc tính xong tới cú đánh kế tiếp (+10 frame), tối đa 1,5 s |
| **Bảng tốc độ** | Số lớn = tốc độ lúc rời vợt của cú gần nhất. Dòng phụ: TB đường bay, cú nhanh nhất, số cú đã đo. Khi chưa có cú nào thì ghi "đang đo…" hoặc "—". | Luôn hiện |
| **Sơ đồ sân** | Sân nhìn từ trên xuống, có chú thích ngay trên sơ đồ (chấm đặc = chỗ nảy, vòng rỗng = đánh lại khi bóng chưa nảy, đường = đường bóng, camera ở cạnh dưới). Cú gần nhất màu vàng, cú cũ màu xám. | Luôn hiện |

**Vì sao số tốc độ hiện sau khi bóng nảy?** Hệ thống cần biết điểm nảy mới tính được quãng đường. Số được
tính xong khoảng 0,4 s sau lúc nảy; video ra đã chậm 0,3 s so với đầu vào, nên trên màn hình số hiện ra chỉ
khoảng 0,1 s sau lúc thấy bóng nảy. Radar trên TV cũng hiện số sau cú đánh một chút.

**Quy tắc vẽ:** frame i được vẽ khi frame i+9 vừa vào, và chỉ dùng những gì có `known_at ≤ i + 9`
(mỗi sự kiện, mỗi cú đánh đều ghi lại lúc nó được biết). Vì vậy xem trực tiếp hay xem lại từ JSON ra hình giống hệt.

**Chữ tiếng Việt:** OpenCV không vẽ được dấu tiếng Việt, nên các box chữ được vẽ bằng Pillow (font Arial
trên macOS, DejaVu trên Linux/Colab) rồi dán lên frame. Máy không có font nào (vd. Kaggle) thì dùng font DejaVu
đi kèm thư viện matplotlib; nếu không thì chữ có dấu hiện thành ô vuông. Ảnh box được cache (`lru_cache`) theo nội dung,
nên chỉ vẽ lại khi số thay đổi.

### 4.8 Player: trực tiếp và xem lại

**File:** `app.py`

- **Trực tiếp** (mở video lần đầu, hoặc `--live`): đọc frame nào đưa ngay vào pipeline frame đó, hình hiện ra
  chậm hơn đầu vào 0,3 s. Không tua được (chưa có tương lai). Hết video thì lưu `outputs/<tên>.json`.
- **Xem lại** (đã có JSON): phát đúng fps gốc, tua thoải mái. Hình giống hệt lúc trực tiếp.
- Thanh trạng thái trên cùng: lớp nào đang bật (vàng) hoặc tắt (xám), thời gian, phím tắt.

| Phím | Chức năng |
|---|---|
| `SPACE` | Dừng / phát |
| `H` / `T` / `P` / `M` | Bật/tắt highlight / box theo bóng / bảng tốc độ / sơ đồ sân |
| `A` / `D` | Tua lùi / tới 3 giây |
| `,` / `.` | Lùi / tới 1 frame (khi đang dừng) |
| `Q` / `ESC` | Thoát |

---

## 5. Định dạng dữ liệu (JSON kết quả)

File `outputs/<tên video>.json`, do `OnlineAnalyzer` (`tennis/online.py`) ghi lại trong lúc chạy. Toạ độ pixel
ở hệ 1280×720, toạ độ mét ở hệ sân ([mục 4.2](#42-nhận-diện-sân-và-homography)). Frame tính từ 0.

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `video`, `fps`, `n_frames`, `size` | | Thông tin video |
| `delay_frames` | int | Frame i được vẽ khi frame i + delay vừa vào (9 ở 30 fps = 0,3 s) |
| `config` | dict | Tham số đã dùng (`Config` trong `tennis/online.py`) |
| `raw_track` | list[[x,y] \| null] | Vị trí bóng **thô** từ WASB (đã bỏ ứng viên đứng yên) |
| `track` | list[[x,y] \| null] | Vị trí bóng **đã chốt** (bỏ điểm bậy, lấp lỗ ≤ 0,2 s). Frame không thấy sân là null |
| `cuts` | list[int] | Frame bắt đầu mỗi cảnh (luôn có 0) |
| `court_ref` | list[int] | Frame đó dùng homography của frame nào (−1 = không thấy sân, không tính, không vẽ) |
| `homographies` | {frame: 3×3} | Ma trận **ảnh → mét** tại các frame tìm sân thành công |
| `hits`, `bounces` | list[{frame, known_at}] | Lúc chạm vợt / lúc nảy, và frame đầu vào lúc hệ thống biết. Mỗi phần tử `hits` có thêm `hitter_found` và `hitter_m` (chân người đánh, mét; nếu không thấy người thì là vị trí bóng chiếu xuống sân, chỉ để biết phía nào) |
| `bounce_points` | {frame: [x_m, y_m]} | Vị trí nảy trên sân (mét) |
| `shots` | list[Shot] | Các cú đã tính được tốc độ (bên dưới) |
| `skipped_pairs` | dict | Số cặp sự kiện liên tiếp **không** ra số, theo lý do: `khong_thay_nguoi_danh`, `nay_ngoai_san`, `nay_cung_phia`, `vo_le_khong_tin`, `loc_vat_ly` ([mục 4.6](#46-ước-tính-tốc-độ)) |
| `timing` | dict | ms/frame từng bước, fps xử lý, thiết bị |
| `latency` | dict | Độ trễ: hiển thị, chạm vợt, nảy, tốc độ sau điểm cuối (giây) |

Mỗi phần tử `shots`:

```json
{
  "kind": "hit_bounce", "hit_frame": 94, "to_frame": 118,
  "hit_m": [3.27, 26.58], "to_m": [1.82, 3.21],
  "hit_px": [469.2, 643.2], "to_px": [459.0, 235.0],
  "dist_m": 23.42, "time_s": 0.8,
  "avg_kmh": 105.4, "launch_kmh": 134.7,
  "hitter_found": true, "known_at": 131
}
```

`kind`: `hit_bounce` (điểm cuối là chỗ nảy) hoặc `hit_hit` (điểm cuối là chân người đánh lại).
`hitter_found` giờ luôn là `true`, vì cú không tìm được người đánh thì không ra số.
`known_at − to_frame` = tốc độ được tính xong bao lâu sau điểm cuối. `launch_kmh` là con số được hiển thị.

---

## 6. Bảng tham số

| Tham số | Giá trị | Ở đâu | Ý nghĩa / cách chọn |
|---|---|---|---|
| Kích thước làm việc | 1280×720 | `ball.py` | Khớp dữ liệu train của model |
| Đầu vào WASB | 512×288, nhóm 3 frame | `wasb.py` | Theo tác giả. Trễ tối đa 2 frame |
| Ngưỡng heatmap WASB | 0.5 | `wasb.py` | Theo tác giả |
| Bóng nhảy tối đa / frame (WASB) | 300 px | `wasb.py` | Theo tác giả |
| Ứng viên đứng yên | ≤ 6 px trong ≥ 0,5 s | `events.py` (`StaticSpots`) | Bóng đang chơi không đứng yên nửa giây |
| Đầu vào mạng (v1, sân) | 640×360 | `ball.py`, `court.py` | Khớp lúc train |
| Ngưỡng heatmap bóng | 127 | `ball.py` | Theo repo gốc |
| Diện tích đốm bóng tối thiểu | 3 px | `ball.py` | Loại nhiễu |
| Bóng nhảy tối đa / frame | 80 px | `ball.py` | Theo repo gốc. Ước tính: bóng giao 250 km/h (~2.3 m/frame) di chuyển ~50 px/frame ở vùng gần camera |
| Batch TrackNet | 4 | `ball.py` | Chưa tối ưu. Có thể thử batch lớn hơn hoặc float16 |
| Ngưỡng heatmap sân | 170 | `court.py` | Theo repo gốc |
| Sai lệch homography tối đa | 15 px | `court.py` | Trên mức này coi như không thấy sân |
| Chu kỳ tìm sân | 0,3 s (9 frame) | `online.py` | Camera hay lia; bóng nhanh nhất qua sân ~0,33–0,4 s |
| Mất sân tối đa | 0,6 s | `online.py` | Quá thì coi như không phải góc quay chính |
| Ngưỡng chuyển cảnh | tương quan < 0.6 | `online.py` | Chọn theo kinh nghiệm, **chưa kiểm chứng** trên video có replay |
| Outlier | 60 px | `events.py` | |
| Lấp gap tối đa | 6 frame (0,2 s) | `events.py` | Cũng là phần trễ chờ đầu kia của lỗ. Dài hơn thì nối thẳng không còn đúng |
| Ngưỡng điểm nảy | 0.45 | `events.py` | Theo repo gốc |
| Độ quay ngược cú đánh | 25 px | `events.py` | Điểm nảy phía xa ~10 px, cú đánh phía xa ~55 px |
| Khoảng cách 2 cú đánh | ≥ 10 frame | `events.py` | |
| Vùng loại quanh điểm nảy | ±4 frame | `events.py` | |
| YOLO | yolo11n, conf 0.3, ảnh 1280 px | `players.py` | Bản nhỏ nhất. Ảnh 1280 px để thấy người phía xa (~40 px) |
| Lề sân khi lọc người | 4 m ra 2 bên, 6 m ra sau biên cuối | `players.py` | Sân đất nện người chơi đứng sâu 3–4 m sau biên |
| Hằng số cản k | 0.0202 /m | `speed.py` | Tính từ thông số vật lý bóng |
| Quãng đường tối thiểu | 3 m | `speed.py` | |
| Khoảng tốc độ hợp lệ | 20–270 km/h | `speed.py` | |
| Điểm nảy lố ra ngoài sân tối đa | 2 m | `online.py` (`BOUNCE_OUT_M`) | Bóng ra ngoài thường chỉ lố ~1 m |
| Cú đánh chờ điểm cuối tối đa | 3 s | `online.py` | |
| Bộ đệm ảnh cho YOLO | 3 s, ảnh 640×360 | `online.py` | Cú đánh được chốt sau ~0,5 s |
| Trễ hiển thị | 9 frame (0,3 s) | `online.py` | = 2 (WASB) + 1 (điểm bậy) + 6 (lấp lỗ) |
| Độ dài vệt sáng | 14 frame | `render.py` | ~0.5 s |

---

## 7. Hiệu năng và vấn đề real-time

Muốn chạy **thời gian thực** thì mỗi frame phải xử lý xong trong thời gian một frame được phát: video 30 fps
cho 33 ms, video 25 fps cho 40 ms. Tức là số frame xử lý được mỗi giây phải ≥ fps của video.

### 7.1 Từng model chạy mất bao lâu

Đo bằng `scripts/bench.py`: chạy mỗi model 30 lần trên ảnh giả, lấy thời gian trung bình (ms, càng nhỏ càng tốt).
File gốc: `docs/eval/bench_t4_2026-12-08.json`, `docs/eval/bench_m1_2026-12-08.json`.

| Model | Mac M1 Pro | Kaggle T4, 32-bit | **Kaggle T4, 16-bit** |
|---|---|---|---|
| WASB tìm bóng (1 lần = 3 frame) | 50,6 | 52,4 | **19,7** |
| Tìm sân (1 frame) | 79,6 | 130,1 | **30,4** |
| TrackNet v1 (1 frame, mốc so sánh) | 93,2 | 161,9 | **40,3** |

*Đọc bảng:* ở chế độ 32-bit, GPU T4 còn **chậm hơn** Mac. Lý do: phần tính số 32-bit của T4 yếu (đo được
3,7 nghìn tỉ phép tính/giây), còn phần tính 16-bit mạnh gấp ~6 lần (22 nghìn tỉ). Chuyển sang 16-bit thì WASB
nhanh gấp 2,7 lần, model sân nhanh gấp 4,3 lần. Kết quả không đổi ([mục 0.3](#03-đã-kiểm-tra-gì-đo-thế-nào-kết-quả), phần 5).
Trên Mac, 16-bit không nhanh hơn nên để nguyên. Bật tuỳ chọn `cudnn.benchmark` của PyTorch cũng không nhanh hơn.

### 7.2 Cả pipeline trên 6 video (Kaggle T4, 16-bit)

Mili-giây trung bình cho **mỗi frame** (tìm sân chạy mỗi 9 frame, YOLO chỉ chạy khi có cú đánh, nên chia đều ra mỗi frame):

| Video | Tìm bóng | Tìm sân | Sự kiện | YOLO | Đọc video | Vẽ + ghi video | **Phân tích (fps)** | **Cả vòng (fps)** | v1: phân tích (fps) |
|---|---|---|---|---|---|---|---|---|---|
| `sample` | 15,8 | 8,8 | 1,2 | 0,7 | 6,7 | 13,4 | **37,3** | **21,0** | 18,8 |
| `barcelona_clay` | 15,7 | 8,5 | 1,2 | 1,0 | 2,2 | 17,4 | **37,5** | **21,3** | 18,3 |
| `challenger_clay` | 15,3 | 7,8 | 1,2 | 0,5 | 2,1 | 14,3 | **39,9** | **23,8** | 18,5 |
| `usopen_hard` | 14,2 | 7,8 | 0,8 | 0,5 | 2,1 | 12,6 | **42,4** | **25,7** | 18,4 |
| `wimbledon_grass` | 14,9 | 8,8 | 0,8 | 0,5 | 2,1 | 12,8 | **39,6** | **24,6** | 18,3 |
| `wimbledon_grass2` | 16,2 | 11,3 | 1,1 | 1,0 | 2,2 | 16,6 | **33,4** | **20,3** | 17,7 |

- **Phân tích** = tìm bóng + tìm sân + chuyển cảnh + sự kiện + YOLO: **33–42 frame/giây**, nhanh hơn tốc độ phát
  của cả 6 video (25–30 fps). Bản cũ dùng TrackNet v1 chỉ được ~18 fps.
- **Cả vòng** = phân tích + đọc video + vẽ + ghi file MP4: **20–26 frame/giây**, chưa kịp video 30 fps.
  Phần thiếu nằm ở việc vẽ và ghi video (13–17 ms mỗi frame), chạy trên CPU 2 nhân của Kaggle. Nếu chỉ vẽ mà không
  ghi file (giống khi xem trực tiếp) thì phần này còn ~6–9 ms.
- Trên Mac M1 Pro: video mẫu chạy **25 frame/giây** cả vòng (không ghi file). Bản offline cũ chỉ được 6,9.

### 7.3 Đã đủ thời gian thực chưa?

| | Trạng thái |
|---|---|
| Kết quả chỉ dùng quá khứ + trễ cố định 0,3 s | ✅ Đúng thiết kế. Xem trực tiếp hay xem lại ra hình giống hệt |
| Phân tích kịp tốc độ phát (T4) | ✅ 33–42 fps |
| Cả vòng có vẽ + ghi video kịp 30 fps (T4) | ⚠️ 20–26 fps. Hướng sửa: cho phần vẽ/ghi video chạy song song với phần phân tích (2 luồng), vì hiện tại CPU phải chờ GPU xong mới vẽ |
| Tìm sân mỗi 0,3 s | ✅ ~70 ms mỗi lần trên T4, chia ra ~8 ms mỗi frame |

Số tốc độ luôn hiện sau lúc bóng nảy ~0,4 s (trên màn hình ~0,1–0,2 s, vì hình đã chậm 0,3 s). Lý do là phải chờ
thấy bóng nảy mới có điểm cuối. Đây là giới hạn của cách đo bằng quãng đường / thời gian, không phải do máy chậm.

---

## 8. Các lỗi đã gặp và cách sửa

### 8.1 Điểm sân bị lệch lên góc trên-trái
**Triệu chứng:** lưới homography bị co lại, không khớp sân.
**Nguyên nhân:** heatmap sau sigmoid bị **bão hoà**, tức cả một vùng có giá trị 1.0. `cv2.minMaxLoc` trả về
pixel đầu tiên đạt max, chính là góc trên-trái của vùng, chứ không phải tâm. Kết quả lệch ~15–30 px.
**Sửa:** ngưỡng hoá rồi lấy **trọng tâm của vùng liên thông lớn nhất**.

### 8.2 OpenCV 5 đổi shape của `HoughLinesP`
**Triệu chứng:** `IndexError: too many indices for array`.
**Nguyên nhân:** OpenCV 4 trả về shape `(N, 1, 4)`, OpenCV 5 trả về `(N, 4)`.
**Sửa:** `np.asarray(lines).reshape(-1, 4)` chạy được với cả hai.

### 8.3 Load weights an toàn
File `.pt` là pickle, có thể chứa code chạy tự động khi load. Luôn dùng
`torch.load(..., weights_only=True)` để chỉ đọc tensor. Weights tải từ Google Drive của chính tác giả
(link trong README repo gốc), không dùng bản mirror không rõ nguồn.

---

## 9. Hạn chế đã biết

| # | Hạn chế | Ảnh hưởng | Hướng xử lý |
|---|---|---|---|
| 1 | Mất bóng đúng lúc nảy thì không có điểm nảy, nên cú đó không có tốc độ | Cú thứ 4 trong video mẫu | Ước lượng điểm nảy bằng cách khớp parabol 2 đoạn quỹ đạo trước/sau chỗ mất bóng |
| 2 | **Chưa so với radar thật** | Chưa biết sai số thực tế | Thu clip có số radar ([mục 10](#10-kế-hoạch-đánh-giá)) |
| 3 | Cú giao bóng chưa được xử lý riêng | Tung bóng có thể bị nhận là "cú đánh". Đã lọc bằng quãng đường < 3 m nhưng chưa kiểm chứng | Test trên clip có giao bóng |
| 4 | Vô-lê (vợt → vợt) dùng chân người đánh lại làm điểm cuối, bỏ qua độ cao lúc chạm vợt | Quãng đường hơi ngắn hơn thật | Ước lượng độ cao điểm chạm |
| 4b | Luật cú đánh dùng ngưỡng pixel (25 px) | Bỏ sót ~1/3 cú đánh của người phía xa (ảnh nhỏ hơn) | Đổi ngưỡng ra mét nhờ homography |
| 5 | Sai số thời điểm ±1 frame | ±4–5% tốc độ | Nội suy dưới mức frame (sub-frame) bằng cách khớp đường cong quỹ đạo |
| 6 | Hằng số cản C_d cố định, bỏ qua xoáy | Cú topspin nặng có thể bị đánh giá sai | Hiệu chỉnh bằng dữ liệu radar (hồi quy) |
| 7 | Ngưỡng chuyển cảnh chưa kiểm chứng | Video có replay có thể bị cắt sai | Test trên video highlight dài |
| 8 | Chỉ hỗ trợ góc quay phát sóng chuẩn | Video điện thoại, góc ngang sẽ không chạy | Ngoài phạm vi |
| 9 | Mới test trên 6 video (5 video 20 s + video mẫu) và bộ test 30 clip | Chưa biết độ ổn định trên video dài, có replay | Thu thêm video |
| 10 | Luật kiểm tra hợp lý chặn số sai nhưng cũng làm **ít cú có số**: 22 cú / 57 cặp bị bỏ trên 6 video; `usopen_hard`, `wimbledon_grass` chỉ 1 cú / 20 s | Người xem ít khi thấy số tốc độ ở các video khó | Gốc là luật tìm chạm vợt (4b): sửa nó thì bớt cặp ghép sai |
| 11 | YOLO không thấy người ở 15/81 cú đánh trên 6 video (một số là cú đánh giả, chỗ đó không có ai). Cú đánh thật mà không thấy người thì không có số | Mất số ở cú của người phía xa | Fine-tune YOLO cho người nhỏ, hoặc ước lượng độ cao bóng lúc chạm vợt |
| 12 | Cả vòng có vẽ + ghi video trên Kaggle T4 chỉ 20–26 fps | Chưa kịp video 30 fps khi phải ghi file | Vẽ/ghi video ở luồng riêng ([mục 7.3](#73-đã-đủ-thời-gian-thực-chưa)) |
| 13 | Điểm TrackNet v1 trên bộ test (97,1) bị thổi cao vì weights đã train trên cả các trận test | Không dùng con số này để so với WASB | So trên video thật chưa từng thấy |

---

## 10. Kế hoạch đánh giá

### 10.1 Độ chính xác tìm bóng
- **Dữ liệu:** dataset TrackNet có nhãn vị trí bóng từng frame.
- **Chỉ số:** Precision / Recall / F1, coi là đúng nếu cách nhãn < 5 px (ở 1280×720).
- **So sánh (tuỳ chọn):** TrackNet và YOLO fine-tune trên bóng tennis. Phần so sánh này đưa được vào báo cáo.

### 10.2 Độ chính xác tốc độ (quan trọng nhất)
- **Đáp án:** video phát sóng luôn hiện **tốc độ giao bóng đo bằng radar** trên màn hình.
- **Dữ liệu cần:** 20–50 clip giao bóng, góc camera chuẩn, ghi lại số radar của từng cú.
- **Chỉ số:**
  - MAE (sai số tuyệt đối trung bình, km/h) và MAPE (% sai số).
  - Biểu đồ phân tán *tốc độ ước tính* so với *tốc độ radar*. Điểm nằm trên đường chéo là đúng.
  - So sánh 3 cách: (a) tốc độ trung bình thô, (b) hiệu chỉnh lực cản, (c) hiệu chỉnh thêm bằng hồi quy tuyến tính học từ dữ liệu. Cách (c) dùng cross-validation vì dữ liệu ít.
- **Lưu ý:** radar chỉ có cho cú giao bóng. Cú đánh trong rally không có đáp án, chỉ kiểm tra được tính hợp lý.

### 10.3 Phát hiện cú đánh / điểm nảy
- Gán nhãn tay frame đánh và frame nảy trên vài clip (~200 sự kiện).
- Chỉ số: Precision / Recall với dung sai ±2 frame.

---

## 11. Lộ trình

| Tuần | Việc | Trạng thái |
|---|---|---|
| 1 | Dựng môi trường, tải weights, viết lại TrackNet và court net | ✅ |
| 1 | Pipeline phân tích: bóng, sân, chuyển cảnh, sự kiện, người, tốc độ | ✅ |
| 1 | Hiển thị: vệt sáng, box, bảng, sơ đồ sân. Player. Xuất video | ✅ |
| 2 | Thử trên 5 video mới, 3 mặt sân ([mục 2.1](#21-thử-trên-5-video-mới-hệ-thống-chưa-từng-thấy)) | ✅ |
| 2 | Sửa lỗi lộ ra từ 5 video mới: lọc số vô lý, xử lý không thấy người đánh | ✅ |
| 2 | Thu clip giao bóng có radar | ⏳ |
| 2 | Đánh giá tốc độ (MAE), hiệu chỉnh hồi quy | ⏳ |
| 2 | Xử lý giao bóng, ước lượng điểm nảy khi mất bóng | ⏳ |
| 2 | Đánh giá tìm bóng + chạm vợt / nảy trên bộ test TrackNet | ✅ |
| 3 | Báo cáo, slide, video demo | ⏳ |
| 2 | So sánh model tìm bóng (v1, TrackNetV2/V3, WASB), chọn WASB | ✅ |
| 2 | Đổi sang chạy thời gian thực (online), xoá pipeline offline | ✅ |
| 2 | Chạy trên GPU Kaggle T4, chế độ 16-bit (phân tích 33–42 fps) | ✅ |
| 3 | Sửa luật cú đánh cho người phía xa (ngưỡng theo mét thay vì pixel) | ⏳ |
| 3 | Vẽ/ghi video ở luồng riêng để cả vòng kịp 30 fps | ⏳ |

---

## 12. Cài đặt, chạy, cấu trúc thư mục

### Cài đặt
```bash
uv sync                      # tạo .venv và cài thư viện (Python 3.12)
```
Weights không nằm trong repo. Tải 3 file từ link trong README các repo gốc vào thư mục `weights/`:
`ball_tracknet.pt`, `court_kps.pt`, `bounce_catboost.cbm`, và `wasb_tennis_best.pth.tar` của WASB-SBDT
(MODEL_ZOO.md) vào `weights/wasb/`. `yolo11n.pt` sẽ tự tải.

### Chạy
```bash
uv run python app.py data/videos/sample.mp4              # player: trực tiếp lần đầu, sau đó xem lại
uv run python process_video.py data/videos/sample.mp4    # chạy online một lượt, xuất MP4 + JSON
uv run python process_video.py VIDEO --ball v1           # dùng TrackNet v1 cũ để so sánh
uv run python scripts/eval_ball.py --models wasb_online  # chấm tìm bóng trên bộ test (chạy trên GPU)
uv run python scripts/eval_events.py --models gt wasb_online   # chấm chạm vợt / nảy + độ trễ
# phần nặng chạy trên Kaggle T4: scripts/kaggle_run.py (xem docstring)
uv run python scripts/bench.py                           # đo tốc độ từng model, 32-bit và 16-bit
uv run python scripts/check_fp16.py data/videos/*.mp4    # so kết quả tìm sân 16-bit với 32-bit (GPU NVIDIA)
uv run python process_video.py VIDEO --fp32              # GPU NVIDIA: tắt chế độ 16-bit
uv run python scripts/debug_court.py VIDEO 60            # vẽ lưới sân ở frame 60 để kiểm tra
uv run python scripts/make_clips.py --name TEN CHUNK...  # cắt khúc 20s góc toàn sân từ video dài
uv run python scripts/contact_sheet.py VIDEO... -o X.jpg # ảnh xem nhanh nhiều video
uv run python scripts/batch_report.py TEN...             # bảng tóm tắt + ảnh các cú đo được
```

### Cấu trúc
```
Project_I/
├── app.py                 player xem video có highlight
├── process_video.py       chạy online một lượt + xuất video MP4
├── tennis/
│   ├── online.py          pipeline thời gian thực: OnlineAnalyzer, TrackEvents
│   ├── wasb.py, hrnet.py  tìm bóng bằng WASB, chạy theo dòng
│   ├── model.py           kiến trúc TrackNet, load weights an toàn
│   ├── ball.py            tìm bóng TrackNet v1 (mốc so sánh)
│   ├── court.py           tìm sân, homography, hệ toạ độ sân (mét)
│   ├── events.py          theo dòng: lọc vật tĩnh, làm sạch, điểm nảy (CatBoost), cú đánh (zigzag)
│   ├── players.py         chân người đánh (YOLO)
│   ├── speed.py           công thức tốc độ + hiệu chỉnh lực cản
│   └── render.py          vẽ vệt sáng, box, bảng, sơ đồ sân (chỉ dùng thông tin đã biết)
├── scripts/               công cụ đo và debug
├── docs/                  tài liệu này + ảnh minh hoạ
├── weights/               model pretrained (gitignore)
├── data/videos/           video đầu vào (gitignore)
├── outputs/               JSON + video kết quả (gitignore)
└── third_party/           mã gốc để tham khảo, KHÔNG import (gitignore)
```

### Thư viện chính
PyTorch 2.15 (MPS/CUDA) · OpenCV 5.1 · CatBoost 1.2 · Ultralytics 8.4 (YOLO11) · Pillow · SciPy · pandas · NumPy

---

## 13. Tham khảo

1. Y.-C. Huang et al., *TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in
   Sports Applications*, AVSS 2019. [arXiv:1907.03698](https://arxiv.org/abs/1907.03698)
2. yastrebksv, *TennisProject*: pipeline tham khảo, weights điểm nảy (CatBoost).
   https://github.com/yastrebksv/TennisProject
3. yastrebksv, *TrackNet* (bản cài đặt không chính thức, weights tìm bóng). https://github.com/yastrebksv/TrackNet
4. yastrebksv, *TennisCourtDetector* (weights tìm sân, 14 điểm, 8841 ảnh train). https://github.com/yastrebksv/TennisCourtDetector
5. Ultralytics YOLO11. https://github.com/ultralytics/ultralytics
8. S. Tarashima et al., *Widely Applicable Strong Baseline for Sports Ball Detection and Tracking* (WASB), BMVC 2023.
   Code + weights (MIT): https://github.com/nttcom/WASB-SBDT
6. Khí động học bóng tennis (C_d ≈ 0.5–0.6): R. Mehta, F. Alam, A. Subic, *Review of tennis ball
   aerodynamics*, Sports Technology 1(1), 2008.
7. Video mẫu (chỉ để test): https://github.com/abdullahtarek/tennis_analysis

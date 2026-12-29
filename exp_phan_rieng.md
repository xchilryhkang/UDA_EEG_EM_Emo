# Phần riêng của mỗi người có mang cảm xúc không?

Phân tích bằng logistic, không train mạng. Dùng nhãn thật và dùng nhóm ở cùng clip, nên **chỉ để phân tích, không phải phương pháp** và không đưa vào bảng so sánh.

## 1. Câu hỏi

Phần tín hiệu không chung với nhóm chiếm khoảng 80% ở EEG và 63% ở mắt. Phần đó là:

- **cách riêng** người đó thể hiện cảm xúc, lặp lại qua nhiều clip, hay
- nhiễu, hoặc phản ứng riêng với từng clip?

## 2. Dữ liệu

- SEED-IV, 15 người × 3 ngày × 24 clip. 310 đặc trưng EEG (de_LDS) + 31 đặc trưng mắt.
- Z-score theo từng người, từng ngày, như protocol.
- Lấy trung bình mọi cửa sổ trong một clip, được **1 vector cho mỗi (người, ngày, clip)**.
- Thiếu dữ liệu mắt ở clip nào của người nào thì bỏ mẫu đó khỏi phép đo có mắt, và bỏ người đó khi tính trung bình nhóm của clip đó.

## 3. Ba loại đầu vào

Với người k, clip c:

| Tên | Cách tính |
|---|---|
| **Gốc** | `x`: vector của người k |
| **Chung** | `g`: trung bình 14 người còn lại, cùng ngày, cùng clip |
| **Riêng** | `r = x − (a + b·g)` |

`a`, `b` là hồi quy tuyến tính một biến, tính riêng cho **từng đặc trưng** của người k, chỉ trên các clip train, rồi áp sang clip test. Bước này không dùng nhãn.

**Không dùng `r = x − g`.** Nếu người k phản ứng yếu hơn nhóm, phép trừ thẳng để lại phần chung bị đảo dấu. Trên dữ liệu giả không có cảm xúc riêng, trừ thẳng cho 20.9%, còn hồi quy cho 25.4%, đúng mức ngẫu nhiên 25%.

## 4. Hai phép đo

Mỗi người có bộ phân loại riêng, chỉ train và test trên chính người đó:
`LogisticRegression(C=1.0, max_iter=5000)`, không dò tham số.

**A. Trong cùng một ngày**
1. Chia 24 clip thành 6 phần, mỗi phần 4 clip, **mỗi cảm xúc đúng 1 clip**.
2. Train trên 20 clip, test trên 4 clip, lần lượt đủ 6 phần.
3. Lặp lại với 20 cách chia ngẫu nhiên, lấy trung bình.

**Không bỏ ra từng clip một.** Khi đó cảm xúc của clip test luôn thiếu một mẫu trong tập train, làm điểm tụt dưới mức ngẫu nhiên (20.3% trên cùng dữ liệu giả).

**B. Giữa các ngày**
Train trên 48 clip của hai ngày, test trên 24 clip của ngày còn lại. Lần lượt đủ 3 ngày.

Chạy cả A và B cho 3 đầu vào × 3 bộ đặc trưng (EEG, mắt, EEG + mắt).

## 5. Báo cáo

- **Độ đúng theo clip** (mức ngẫu nhiên 25%): trung bình trong từng người, rồi trung bình ± khoảng tin cậy 95% trên 15 người (bootstrap theo người, 10 000 lần).
- Số người trên 25%.
- Độ đúng theo từng cảm xúc.
- **p của đầu vào Riêng:** xáo nhãn clip trong từng ngày, 200 lần, **cùng một cách xáo cho cả 15 người**, rồi làm lại toàn bộ phép đo. Ở phép A, mỗi lần xáo chỉ cần 1 cách chia.

Bảng cần có, một bảng cho A và một bảng cho B:

| | Gốc | Chung | Riêng | p của Riêng |
|---|---|---|---|---|
| EEG | | | | |
| Mắt | | | | |
| EEG + mắt | | | | |

## 6. Cách đọc

Ngưỡng chốt trước khi chạy, xét trên EEG + mắt. Xem cột **Chung** trước:

| Kết quả | Kết luận |
|---|---|
| **Chung** dưới 50% | 20 clip là quá ít để đo, **không kết luận gì** về phần riêng |
| **Riêng** từ 35% trở lên và p < 0.05, ở **cả A và B** | Có cách riêng, ổn định qua các ngày. Idea dịch còn cơ sở |
| Chỉ đạt ở **A** | Có cách riêng nhưng đổi theo ngày. Phải dịch ngay trên ngày test |
| Không đạt ở A lẫn B | Không thấy cách riêng đủ rõ để học. Dừng idea dịch, chuyển sang chọn giữa EEG và mắt theo từng clip |
| Trường hợp khác | Chưa kết luận, báo số |

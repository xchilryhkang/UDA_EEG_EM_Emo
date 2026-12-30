# Protocol v3: UDA nhận diện cảm xúc EEG + EM, người lạ và clip lạ

Chốt ngày 2026-12-31. Dành cho agent viết code. Bản này **thay protocol v2**. `splits_v2.json` không còn dùng để chia người, chỉ còn dùng phần `nhan_clip` để đối chiếu nhãn.

Chỗ nào không ghi ở đây thì hỏi lại, không tự quyết.

## 1. Khác v2 ở đâu

| | v2 | v3 |
|---|---|---|
| Source | 12 người, 1 ngày (24 clip) | **14 người, 2 ngày (48 clip)** |
| Val | 2 người | **Không có** |
| Chọn epoch | Theo điểm val | **Số epoch cố định, lấy epoch cuối** |
| Chỉ số chính | Macro-F1 theo cửa sổ | **Macro-F1 theo clip** |
| Kiểm tra cuối | Không có | **SEED-V** |

## 2. Chia dữ liệu SEED-IV

15 người, 3 ngày, mỗi ngày 24 clip. 72 clip của ba ngày khác nhau hoàn toàn.

| Tập | Người | Ngày | Nhãn |
|---|---|---|---|
| Source | 14 người khác `k` | hai ngày khác `j` | Có |
| Target | người `k` | ngày `j` | **Không.** Dùng để thích nghi, rồi chấm |

- `k` chạy từ 1 đến 15, `j` chạy từ 1 đến 3: **45 tổ hợp**.
- Clip của target luôn là clip lạ với source.
- Mọi tập lấy đủ 24 clip của mỗi ngày.
- Không dùng dữ liệu của người `k` ở hai ngày source, trừ khi ghi rõ là để phân tích.

## 3. Không có val: luật thay thế

1. Mỗi phương pháp có **một số epoch cố định**, dùng chung cho mọi `k`, `j`, seed. Kết quả chính là **epoch cuối**.
2. Không dừng sớm, không chọn epoch theo điểm target dưới bất kỳ hình thức nào.
3. Lưu dự đoán mỗi 10 epoch để vẽ đường điểm theo epoch.
4. Bảng phụ báo thêm **epoch tốt nhất theo điểm target** của mọi phương pháp, ghi rõ "oracle". Số này không bao giờ vào bảng chính.

| Phương pháp | Số epoch | Nguồn |
|---|---|---|
| HADUA | 200 | Paper ghi cố định 200 |
| UF-AMA | 400 | Paper ghi 400 |
| CSMM | Căn chỉnh 100, fusion 200 | Theo code đã vá trong repo |
| Của mình, mạng A | Một số duy nhất, chốt trước khi chạy bảng chính | Ghi lại cách chọn |

**Siêu tham số của phương pháp đề xuất:** một bộ duy nhất cho mọi `k`, `j`, seed. Không chỉnh riêng theo người hay theo ngày. Ghi lại mọi cấu hình đã thử.

**Baseline:** kiến trúc, learning rate, batch, trọng số loss giữ theo code gốc. Paper và code mâu thuẫn thì theo code, và báo lại.

## 4. Chuẩn hóa

Z-score riêng cho từng **(người, ngày)**, trên mọi cửa sổ của người đó trong ngày đó, không dùng nhãn: `z = (x − μ) / (σ + 1e-6)`.

- Áp dụng y hệt cho source, target và mọi phương pháp, kể cả khi bài gốc chuẩn hóa kiểu khác.
- Trước chuẩn hóa, EM cột [19, 21, 26, 29] đổi thành `sign(x) · log1p(|x|)`.
- EM: μ, σ chỉ tính trên cửa sổ có `has_eye = True`. Sau chuẩn hóa, NaN thành 0.
- Vì target cũng được chuẩn hóa bằng thống kê của chính họ, bản không có loss căn phải gọi là **"không có loss căn"**, không gọi là "không thích nghi".

**Bảng phụ:** chuẩn hóa target bằng trung bình thống kê của 14 người source, không dùng thống kê của target.

## 5. Dữ liệu

| File | Nội dung |
|---|---|
| `data/seed4/seed4_features.npz` | `X_eeg` (37575 × 310), `X_eye` (37575 × 31), `y`, `has_eye` |
| `data/seed4/seed4_meta.csv` | `row, subject, session, date, trial, win_idx, label, has_eye, source_file` |

- Một mẫu là một cửa sổ 4 giây. Nhãn: 0 trung tính, 1 buồn, 2 sợ, 3 vui.
- EEG là `de_LDS`, cột = kênh × 5 + dải. EM có 31 đặc trưng.
- `data/` nằm trong `.gitignore`. Không commit dữ liệu SEED dưới bất kỳ dạng nào.

## 6. Chỉ số

- **Chính: macro-F1 theo clip.** Xác suất của clip = trung bình log xác suất các cửa sổ, rồi chuẩn hóa. Tính macro-F1 trên 24 clip của mỗi `(k, j, seed)`, trung bình qua `j` và seed ra một số cho mỗi người, rồi báo trung bình ± độ lệch chuẩn qua 15 người.
- **Phụ:** accuracy theo clip; accuracy và macro-F1 theo cửa sổ.
- **So sánh:** ghép cặp theo 15 người, Wilcoxon, khoảng tin cậy 95% bằng bootstrap theo người.
- Seed: 0, 1, 2, 3, 4. Mỗi phương pháp **45 × 5 = 225 lần chạy**. Logistic chỉ cần 1 seed.

## 7. Bảng chính

| Nhóm | Phương pháp |
|---|---|
| Không có loss căn | Logistic, mạng A |
| UDA | HADUA, CSMM, UF-AMA, **phương pháp đề xuất** |

Mọi baseline chạy lại theo tài liệu này. Không chép số từ paper vào bảng. Hướng dùng 4 clip có nhãn không nằm trong bảng này.

**Sửa HADUA so với code gốc** (github.com/XuanSuTrum/HADUA, commit 5118974): đầu vào EM 33 → 31; 3 lớp → 4 lớp; 12 → 15 người; thêm classifier vào optimizer với lr 0.005 (bằng encoder; 0.05 làm hỏng việc học ở 6/6 lần thử); sửa `np.savetxt` ở `main_.py` dòng 199; bỏ đường dẫn ghi cứng; bỏ mọi chỗ chọn epoch theo nhãn target. Ghi mọi thay đổi vào `DEVIATIONS.md`. Code gốc không có file license phải nằm trong repo **private**.

## 8. Phân tích dùng nhãn target

Các phép đo dùng nhãn thật của target (đọc cảm xúc trong từng người, gradient theo nhãn thật, độ đúng của nhãn giả) **chỉ để phân tích**, không được cập nhật mạng hay chọn cấu hình tự động.

**Clip quen** chỉ để phân tích, seed 0: theo setup gốc của các bài UDA, **trong cùng một ngày**. Source là 14 người khác `k` ở ngày `j` (24 clip, có nhãn), target là người `k` ở chính ngày `j`, không nhãn. Xoay hết 15 người × 3 ngày = 45 lần chạy. Không vào bảng chính. Source ở đây chỉ có 1 ngày, bảng chính có 2 ngày, nên chênh lệch giữa hai bên không chỉ do quen clip.

## 9. SEED-V: kiểm tra cuối

SEED-IV đã được dùng để thiết kế trên cả 15 người, nên kết quả SEED-IV **không độc lập với thiết kế**. SEED-V dùng để xác nhận:

1. Kiểm tra trước: clip của ba ngày có khác nhau hoàn toàn không. Nếu trùng thì dừng và báo lại.
2. Khóa kiến trúc, siêu tham số, số epoch từ SEED-IV. Chỉ đổi kích thước đầu vào và số cảm xúc.
3. Cùng cách chia: một người, một ngày làm target; những người còn lại, hai ngày kia làm source.
4. Chạy một lần cho mọi phương pháp. Không quay lại chỉnh gì sau khi xem kết quả.

## 10. Kiểm tra tự động, phải đạt trước khi chạy

1. Người `k` không có trong source. Ngày `j` không có trong source.
2. Source có đủ 14 người × 2 ngày × 24 clip. Target có đủ 24 clip.
3. Nhãn từng clip khớp `nhan_clip` trong `splits_v2.json`.
4. μ, σ của mỗi (người, ngày) chỉ tính từ đúng người và ngày đó.
5. Không hàm train hay thích nghi nào nhận nhãn target. Đổi ngẫu nhiên nhãn target thì trọng số và dự đoán không đổi.
6. Kết quả chính đọc từ epoch cuối, không từ epoch nào khác.
7. Cùng khóa, cùng seed thì ra cùng kết quả.

## 11. Phải ghi trong bài

- Phương pháp UDA được dùng dữ liệu không nhãn của ngày test (transductive).
- Z-score dùng cả ngày của target, nên đây không phải thiết lập thời gian thực.
- Không có tập val; số epoch cố định trước. Baseline theo paper hoặc code gốc.
- Thiết kế được phát triển trên SEED-IV; SEED-V là phép kiểm tra độc lập.
- Ở SEED-IV, target khác source cả về người, ngày và clip.
- Mọi kết quả trước ngày 2026-12-31 dùng cách chia khác (12 người, 1 ngày), không để chung bảng.

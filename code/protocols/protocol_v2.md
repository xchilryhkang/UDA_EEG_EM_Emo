# Protocol v2: nhận diện cảm xúc EEG + EM trên SEED-IV, người lạ và clip lạ

Dành cho agent viết code. Bản này **thay hoàn toàn** protocol v1. Bỏ qua `protocol_v1.md`, `folds_v1.json`, `val_clips_v1.json`, `splits_v1.json`: không còn fold A, B, C.

Chỗ nào không ghi ở đây thì hỏi lại, không tự quyết.

## 1. Cách chia dữ liệu

SEED-IV có 15 người, 3 ngày (session), mỗi ngày 24 clip. Ba ngày là **72 clip khác nhau**, nên chia theo ngày thì clip tự động là clip lạ.

| Tập | Người | Ngày | Nhãn |
|---|---|---|---|
| Train | 12 người còn lại | ngày `i` | dùng để train |
| Val | 2 người liền trước người test | ngày `h` | chỉ để chọn epoch, siêu tham số |
| Test | người `k` | ngày `j` | chỉ để chấm lần cuối |

**Người val:** với người test `k`, val là `k−2` và `k−1`, vòng lại từ cuối. Ví dụ `k = 15` thì val là 13, 14; `k = 2` thì val là 15, 1; `k = 1` thì val là 14, 15. Danh sách đầy đủ nằm trong `splits_v2.json`.

**Hai arm:**

| Arm | Ngày train `i` | Ngày test `j` | Ý nghĩa |
|---|---|---|---|
| **U** (kết quả chính) | `i ≠ j` | | Clip test chưa ai trong train xem |
| **S** (đo mức nhớ clip) | `i = j` | | 12 người train đã xem đúng clip test, có nhãn |

- **U:** ba ngày `i, h, j` khác nhau, có 3! = 6 cách xếp.
- **S:** 3 cách, `i = j`. Val dùng cả hai ngày còn lại.
- Mỗi tập luôn lấy đủ 24 clip của ngày đó.

## 2. Số lần chạy

3 seed: 0, 1, 2. Seed chỉ đổi khởi tạo, thứ tự batch, dropout và phép bốc ngẫu nhiên trong phương pháp.

| Loại phương pháp | Số lần train | Vì sao |
|---|---|---|
| **Không dùng dữ liệu người test lúc train** (logistic, mạng đề xuất) | 3 ngày train × 15 người × 3 seed = **135** | Train trên ngày `i` một lần, chấm được cả 3 ngày, ra đủ U và S |
| **UDA adapt ngay lúc train** (CSMM, HADUA) | 3 ngày train × 3 ngày test × 15 người × 3 seed = **405** | Mỗi ngày test phải adapt riêng |

Số kết quả thu được giống nhau: U có 6 × 15 × 3 = 270, S có 3 × 15 × 3 = 135. Logistic không có yếu tố ngẫu nhiên nên chỉ cần 1 seed.

## 3. Dữ liệu và chuẩn hóa

| File | Nội dung |
|---|---|
| `data/seed4/seed4_features.npz` | `X_eeg` (37575 × 310), `X_eye` (37575 × 31), `y`, `has_eye` |
| `data/seed4/seed4_meta.csv` | `row, subject, session, date, trial, win_idx, label, has_eye, source_file` |
| `protocol/splits_v2.json` | người val, người train, các cách xếp ngày, nhãn từng clip |

- Hàng i của mọi mảng ứng với hàng i của `seed4_meta.csv`. Một mẫu là một cửa sổ 4 giây. `trial` là số clip (1–24), chỉ có nghĩa trong một ngày.
- Nhãn: 0 trung tính, 1 buồn, 2 sợ, 3 vui.
- EEG là `de_LDS`, cột = kênh × 5 + dải. EM có 31 đặc trưng.
- Trước chuẩn hóa, EM cột [19, 21, 26, 29] đổi thành `sign(x) · log1p(|x|)`.
- Ngày 3, người 15, clip 6 có 26 cửa sổ thiếu EM (`has_eye = False`). EEG của chúng dùng bình thường.
- `data/` nằm trong `.gitignore`. Không commit dữ liệu SEED dưới bất kỳ dạng nào.

**Z-score:** tính riêng cho từng **(người, ngày)**, trên mọi cửa sổ của người đó trong ngày đó, không dùng nhãn: `z = (x − μ) / (σ + 1e-6)`.
- Áp dụng y hệt cho người train, val, test và cho mọi phương pháp, kể cả khi bài gốc chuẩn hóa kiểu khác.
- Không gộp thống kê giữa các người hay giữa các ngày.
- EM: μ, σ chỉ tính trên cửa sổ có `has_eye = True`. Sau chuẩn hóa, NaN thành 0, truyền kèm mask.

**Dữ liệu người test được phép dùng trước khi chấm:** chỉ dữ liệu **không nhãn**.
- Baseline UDA: ngày `j`.
- Phương pháp đề xuất: ngày `i` (để hiệu chỉnh ở giai đoạn 2) và ngày `j` (chỉ để tính z-score).

## 4. Chọn epoch và siêu tham số

Mỗi lần train chạy đến mốc lớn nhất của lưới epoch và lưu dự đoán ở mọi mốc. Không early stopping. Chọn mốc có **macro-F1 trung bình của 2 người val** cao nhất. Bằng nhau thì lấy mốc nhỏ hơn.

| Kết quả cần lấy | Chọn theo |
|---|---|
| U: train `i`, test `j` | điểm val ngày `h`, ngày còn lại |
| S: train `j`, test `j` | trung bình điểm val của hai ngày còn lại |

**Phương pháp không dùng dữ liệu người test lúc train:** chấm 2 người val ngay trong lần train đó, ở cả hai ngày khác ngày train. Một lần train vì vậy cho hai kết quả U, mỗi kết quả có mốc epoch riêng.

**Baseline UDA:** muốn chấm người val thì phải adapt cho họ. Không train thêm, mà lấy lại các lần chạy có sẵn:
- U của người `k`, train `i`, test `j`: lấy hai lần chạy cùng ngày train `i`, cùng seed, mà người test là 2 người val của `k` và ngày test là `h`. Trung bình macro-F1 của họ theo từng mốc, chọn mốc cao nhất, rồi áp vào lần chạy của `k`.
- S của người `k`, ngày `j`: làm như trên với ngày train `j` và cả hai ngày test còn lại.
- Vì vậy phải chạy xong U của mọi người trong cùng ngày train và seed rồi mới chọn mốc.

**Siêu tham số của phương pháp đề xuất** (ví dụ λ): chọn cùng lúc với epoch, theo đúng điểm val đó, riêng cho từng kết quả. Mỗi siêu tham số thử tối đa 3 giá trị.

**Kiến trúc:** chọn **một** bản chung cho mọi lần chạy, theo điểm val. Báo cáo mọi bản đã thử.

**Baseline:** chỉ chọn epoch. Kiến trúc, learning rate, batch, trọng số loss giữ theo code gốc. Paper và code mâu thuẫn thì theo code.

**Phương pháp nào thua logistic trên val:** dừng lại, kiểm tra lỗi code, rồi báo cáo. Không tự dò thêm.

## 5. Đầu ra

**Lưu lại**
- Dự đoán từng cửa sổ của người val và người test, ở mọi mốc epoch: `method, config, role (val/test), train_session, eval_session, target, eval_subject, seed, epoch, row, trial, label, p0, p1, p2, p3`.
- Metadata mỗi lần chạy: khóa, siêu tham số, thời gian chạy, git commit, phiên bản thư viện.
- Mạng đề xuất: trọng số và feature z trước lớp phân loại của mọi tập, kèm `row`, ở các mốc epoch được chọn.

**Chỉ số**
- Chính: macro-F1. Thêm accuracy, balanced accuracy, accuracy bỏ phiếu theo clip.
- Trung bình qua cách xếp ngày và seed ra một số cho mỗi người test, rồi báo cáo trung bình ± độ lệch chuẩn qua 15 người. Báo thêm theo từng ngày test.
- `inflation` tính trên cùng ngày test: với mỗi (người `k`, ngày `j`), lấy S của ngày `j` trừ trung bình hai kết quả U có ngày test `j`.
- So sánh ghép cặp theo 15 người: Wilcoxon, và khoảng tin cậy 95% bằng bootstrap theo người. **Chỉ tính trên test.** Val chỉ dùng để chọn epoch, siêu tham số và kiến trúc.

## 6. Kiểm tra tự động, phải đạt trước khi chạy

1. Người train, val, test khớp `splits_v2.json`, không trùng nhau, đủ 12 + 2 + 1.
2. U: ba ngày train, val, test khác nhau. S: ngày train bằng ngày test, val là hai ngày còn lại.
3. Mỗi (người, ngày) có đủ 24 clip. `nhan_clip` khớp cột `label`.
4. μ, σ của mỗi (người, ngày) chỉ tính từ đúng người và ngày đó.
5. Không hàm train hay adapt nào nhận nhãn của người test hoặc người val.
6. Hàm chọn epoch không đọc dự đoán của người test `k`.
7. Cùng khóa, cùng seed thì ra cùng kết quả.

## 7. Việc làm bây giờ: backbone và fusion

Chỉ train trên 12 người, chưa adapt, chưa trộn sample.

**EEG-1** (48.448 tham số)
```
310 → Dropout 0.2 → Linear 128 → LayerNorm → GELU → Dropout 0.5
    → Linear 64 → LayerNorm → GELU → h_eeg (64)
```
**EEG-2** (9.240 tham số)
```
310 → reshape (62 điện cực, 5 dải)
    → Linear 5→16, dùng chung cho mọi điện cực                    → (62, 16)
    → Linear 62→8 theo trục điện cực, dùng chung cho 16 đặc trưng → (8, 16)
    → flatten 128 → LayerNorm → GELU → Dropout 0.5
    → Linear 64 → LayerNorm → GELU → h_eeg (64)
```
**EM** (6.464 tham số)
```
31 → Linear 64 → LayerNorm → GELU → Dropout 0.5
   → Linear 64 → LayerNorm → GELU → h_em (64)
```
**Fusion** (8.644 tham số)
```
[h_eeg, h_em] (128) → Linear 64 → LayerNorm → GELU → z (64) → Dropout 0.5 → Linear 4
```

**Train, không dò:** cross-entropy, AdamW, lr 1e-3, weight decay 1e-2, batch 256, xáo trộn mỗi epoch, bỏ batch cuối nếu thiếu, không giảm lr. Lưới epoch: 5, 10, 20, 30, 40, 60, 80, 100.

**Mốc so sánh:** `LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5000, random_state=0)` trên EEG, EM, EEG+EM, cùng dữ liệu train.

**Thứ tự:**
1. Logistic trên EEG, EM, EEG+EM: 45 lần mỗi loại.
2. EEG-1, EEG-2, EM, mỗi nhánh gắn thêm `Dropout 0.5 → Linear 64→4`: seed 0, 45 lần mỗi bản. Chọn EEG-1 hay EEG-2 theo macro-F1 val trung bình ở mốc đã chọn. Lệch dưới 0.5 điểm thì chọn EEG-2 vì ít tham số hơn.
3. Fusion: nhánh EEG đã chọn cùng EM, train từ đầu cả mạng, đủ 3 seed, 135 lần.
4. **Báo cáo điểm val rồi dừng.** Dự đoán trên người test vẫn lưu, nhưng **chưa tính điểm test** cho đến khi có lệnh.

**Báo cáo gồm:**
- Đường macro-F1 val theo epoch của từng bản, và phân bố các mốc epoch được chọn.
- Bảng điểm val: logistic, từng nhánh, fusion; theo từng cặp ngày (train, val) và gộp.
- Chênh lệch điểm val trung bình so với logistic cùng modality, không tính khoảng tin cậy.
- Fusion cần không thua logistic EEG+EM và không thua nhánh đơn tốt nhất. Nếu thua thì nói rõ.
- Kết quả của 7 kiểm tra ở mục 6.

## 8. Baseline (chờ lệnh)

Thay phần nạp dữ liệu, chia dữ liệu và chuẩn hóa bằng tài liệu này. Bỏ mọi chỗ chọn theo nhãn người test. Ghi mọi thay đổi vào `DEVIATIONS.md`. Code gốc không có file license phải nằm trong repo **private**.

**CSMM.** Dùng bản đã vá trong repo.
- Căn chỉnh giữ 100 epoch. Lưới epoch của phần fusion: 10, 25, 50, 100, 150, 200.

**HADUA** (github.com/XuanSuTrum/HADUA, commit 5118974). Theo code, không theo bản arXiv.
- Giữ: MLP 256-128-64 cho mỗi modality, 3 khối attention 16 đầu, CE + 1.0 × MMD + 0.1 × CMMD, batch 128, learning rate gốc.
- Sửa: đầu vào EM 33 → 31; 3 lớp → 4 lớp; 12 → 15 người test; thêm classifier vào optimizer với lr 0.05 (code gốc bỏ quên nên nó không được train); sửa `np.savetxt` ở `main_.py` dòng 199; bỏ đường dẫn ghi cứng; dùng macro-F1 thay weighted-F1.
- Lưới epoch: 10, 25, 50, 100, 150, 200.

## 9. Chưa làm, chờ lệnh

Tính điểm test, CSMM, HADUA, trộn sample giữa người, loss prototype, phép xoay (giai đoạn 2), SEED-V.

## 10. Phải ghi trong bài

- Ở U, clip test lạ và ngày test cũng khác ngày train.
- Z-score dùng mọi cửa sổ không nhãn của ngày test, nên đây không phải thiết lập thời gian thực.
- Kiến trúc được chọn chung cho mọi lần chạy, nên ngày test của lần chạy này có thể là ngày val của lần chạy khác. Epoch và siêu tham số thì không bị như vậy.
- Khi chọn epoch cho baseline UDA, lần chạy của người val có người `k` nằm trong 12 người train.
- Mọi cấu hình đã thử của từng phương pháp.
- Điểm của baseline là chạy lại theo protocol này, không so trực tiếp với con số trong paper gốc.
- Kết quả trước 2026-12-25 (CSMM bản cũ, exp05) dùng cách chia khác: chỉ là kết quả sơ bộ, không để chung bảng.

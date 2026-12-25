# Exp05: Thống kê phần do kích thích trên SEED-IV (bản 2)

Tài liệu cho agent viết code. Thí nghiệm này chủ yếu **tính thống kê**: lấy trung bình, trừ, tương quan, so khớp mẫu và phép chiếu. Bộ phân loại có train duy nhất là **một hồi quy logistic với tham số cố định**, chỉ dùng như một thước đo (mục 5.5(b)). **Không dò tham số, không chọn mô hình, không xây kiến trúc.** Chỗ nào tài liệu không ghi thì hỏi lại, không tự quyết.

Dữ liệu, fold, biến đổi cố định và quy tắc chuẩn hóa theo `protocol/protocol_v1.md`. Tài liệu này chỉ ghi thêm phần riêng của exp05.

**Trạng thái:** bước 0 và bước 1 chạy được ngay. Bước 2 đã được sửa ở bản này (xem mục 11).

---

## 0. Mục đích

Kiểm tra ba câu hỏi trước khi xây bộ ước lượng phần do kích thích:

1. Trong mỗi đặc trưng, phần nào là phản ứng chung giữa các người khi xem cùng một đoạn phim (phần do kích thích), và phần nào là của riêng từng người?
2. Phần "riêng của clip" (khác biệt giữa các clip cùng cảm xúc) có lớn và có đồng bộ giữa các người không? Đây là nguyên liệu để mô hình cross-subject học thuộc clip.
3. Nếu gỡ phần chung giữa các người **nằm ngoài các hướng cảm xúc**, thì một bộ phân loại có train có **hết bị bơm điểm S − U** không, và có **tốt hơn trên clip chưa thấy** không?

---

## 1. Ký hiệu

- Session `s` ∈ {1, 2, 3}, người `i` ∈ {1..15}, clip `c` ∈ {1..24}, cửa sổ thứ `t` trong clip (`win_idx`), cảm xúc của clip `e(c)` ∈ {0, 1, 2, 3}.
- Đặc trưng `j`: 310 EEG (cột = kênh × 5 + dải; dải theo thứ tự delta, theta, alpha, beta, gamma) và 31 EM. Tổng 341.
- `x_i(c, t)`: vector 341 chiều của người i tại clip c, cửa sổ t, sau biến đổi cố định ở protocol mục 1.2 và chuẩn hóa ở mục 3 của tài liệu này.
- Mọi trung bình là **trung bình theo cửa sổ**: clip dài hơn đóng góp nhiều cửa sổ hơn.
- EM thiếu (`has_eye = False`): giá trị EM của cửa sổ đó là **thiếu**, không điền 0. Mọi phép tính trên EM bỏ qua giá trị thiếu. EEG của các cửa sổ đó dùng bình thường.
- Ba tập đặc trưng: **EEG** (310), **EM** (31), **EEG + EM** (341).

---

## 2. Bước 0: kiểm tra căn chỉnh cửa sổ

Phép tính prototype ghép cửa sổ thứ t của mọi người lại với nhau, nên phải chắc cửa sổ thứ t ứng với cùng một đoạn phim.

Với mỗi (s, c):
1. Đếm số cửa sổ của từng người.
2. Kiểm tra `win_idx` của mỗi người là dãy liên tục 0, 1, ..., n−1.

**Quy tắc:**
- Nếu mọi người có cùng số cửa sổ: dùng nguyên.
- Nếu lệch: cắt mọi người về số cửa sổ nhỏ nhất của (s, c) đó (giữ các `win_idx` đầu). Ghi lại (s, c), số cửa sổ của từng người và số cửa sổ bị bỏ.
- Nếu `win_idx` không liên tục: **dừng và báo lại**, không tự sửa.

**Đầu ra:** `step0_alignment.csv`, cột `session, trial, n_min, n_max, n_subjects_differ, windows_dropped`.

---

## 3. Chuẩn hóa

### 3.1 Bước 1 (phân tích mô tả)
Z-score theo từng người, từng session, trên **toàn bộ 24 clip** của người đó trong session đó:
`z = (x − μ) / (σ + 1e-6)`, μ và σ tính theo từng đặc trưng. EM: μ, σ chỉ tính trên cửa sổ có `has_eye = True`.

Bước 1 không chấm điểm giải mã nên dùng toàn bộ dữ liệu của người đó là hợp lệ.

### 3.2 Bước 2 (giải mã theo protocol)
Theo đúng protocol mục 4, cho từng lần chạy `(session, target, test_fold, arm)`:
- Người source: thống kê tính trên cửa sổ của chính họ trong `SRC_TRAIN`.
- Target: thống kê tính trên `TGT_UNL` (inductive: clip của hai fold còn lại), áp lên cả `TGT_UNL` và `TGT_TEST`.
- **Riêng cho prototype oracle (mục 5.2):** cửa sổ của người source ở các clip test được chuẩn hóa bằng thống kê `SRC_TRAIN` của chính người đó. Không tính thống kê mới trên clip test.

---

## 4. Bước 1: tách ba phần và đo từng đặc trưng

### 4.1 Tách ba phần
Làm riêng cho từng người i, session s, đặc trưng j:

| Phần | Công thức | Ý nghĩa |
|---|---|---|
| **E** (mức cảm xúc) | `E_i(c,t) = m_i(e(c))`, với `m_i(e)` = trung bình mọi cửa sổ của người i ở các clip có cảm xúc e | Mức chung của cả cảm xúc |
| **C** (mức riêng của clip) | `C_i(c,t) = μ_i(c) − m_i(e(c))`, với `μ_i(c)` = trung bình các cửa sổ của clip c | Clip c lệch so với các clip cùng cảm xúc. Không đổi trong cả clip |
| **T** (diễn biến trong clip) | `T_i(c,t) = x_i(c,t) − μ_i(c)` | Thời điểm t lệch so với phần còn lại của clip |

Kiểm tra bắt buộc: `E + C + T = x` tại mọi cửa sổ (sai số ≤ 1e-5). Với trung bình theo cửa sổ, ba phần trực giao với nhau, nên phương sai cộng lại đúng bằng phương sai của x.

### 4.2 Prototype
`P_i(c,t)` = trung bình `x_k(c,t)` trên mọi người k ≠ i có giá trị hợp lệ tại (c, t) (14 người, ít hơn nếu EM thiếu). Nếu chỉ còn dưới 10 người hợp lệ thì bỏ (c, t) đó cho đặc trưng đó.

Tách `P_i` thành `E^P, C^P, T^P` bằng cùng công thức 4.1, áp lên chuỗi `P_i`.

### 4.3 Chỉ số cho mỗi đặc trưng j và mỗi session

| Chỉ số | Cách tính |
|---|---|
| `share_E, share_C, share_T` | Phương sai của từng phần chia cho phương sai của x, tính trên các cửa sổ của từng người, rồi lấy trung bình qua 15 người. Ba số cộng lại bằng 1. |
| `isc_raw` | Tương quan Pearson giữa `x_i` và `P_i` trên mọi cửa sổ của session. Trung bình qua 15 người bằng biến đổi Fisher z, rồi đổi ngược. |
| `isc_E, isc_C, isc_T` | Như `isc_raw`, nhưng giữa phần tương ứng của `x_i` và của `P_i`. |
| `fuel_C = share_C × max(isc_C, 0)` | Phần phương sai vừa riêng của clip vừa chung giữa các người. Đây là chỉ số mô tả cho "nguyên liệu học thuộc clip", không phải ước lượng chính xác. |

**Lưu ý về `isc_E`:** phần E chỉ có 4 giá trị khác nhau trong mỗi session, nên tương quan rất nhiễu. Vẫn báo cáo, nhưng ghi rõ là chỉ để tham khảo. Khi đọc kết quả, dựa vào `share_E` là chính.

### 4.4 Kiểm định ý nghĩa (hoán vị)
Mỗi đặc trưng, mỗi session, 1000 lần hoán vị, seed cố định 20261224:
- **Cho `isc_C`:** hoán vị thứ tự clip của chuỗi prototype **trong cùng cảm xúc** (6 clip mỗi cảm xúc). Cách này giữ nguyên phần E.
- **Cho `isc_T`:** dịch vòng chuỗi prototype trong từng clip, mỗi clip một độ dịch ngẫu nhiên.
- `p` = (số lần null ≥ giá trị thật + 1) / 1001. Hiệu chỉnh FDR Benjamini–Hochberg trên 341 đặc trưng trong mỗi session.

### 4.5 Nhận diện clip bằng so khớp mẫu (nhiều đặc trưng cùng lúc)
Đo xem **cả vector** có đủ giống giữa các người để nhận ra clip không. Chạy riêng cho ba tập đặc trưng.

**(a) Mức clip, dùng phần C.** Phần C không đổi trong một clip, nên mỗi người có một vector C cho mỗi clip.
1. Với người i và clip c, mẫu của c = trung bình vector C của 14 người còn lại tại clip c.
2. Gán vector C của người i ở clip c cho clip có tương quan Pearson cao nhất (tính trên các đặc trưng) trong **6 clip cùng cảm xúc**.
3. Độ chính xác = tỷ lệ gán đúng trên 15 người × 24 clip, cho từng session. Mức ngẫu nhiên là 1/6.

**(b) Mức cửa sổ, dùng C + T** (tức x − E): như (a), nhưng gán từng cửa sổ. Mẫu của clip c là trung bình theo clip của C + T của 14 người còn lại (tức bằng phần C của họ). Đây là tình huống bộ phân loại thật gặp phải.

Nếu EM thiếu ở người hoặc cửa sổ nào thì bỏ người hoặc cửa sổ đó khỏi các phép đo có EM.

### 4.6 Đầu ra bước 1
- `step1_feature_stats.csv`: một dòng cho mỗi (session, feature). Cột: `session, feature, modality, channel, band, em_index, share_E, share_C, share_T, isc_raw, isc_E, isc_C, isc_T, p_C, p_T, q_C, q_T, fuel_C`.
- `step1_group_summary.csv`: trung bình theo nhóm (EEG theo từng dải tần, toàn bộ EEG, toàn bộ EM), cho từng session và gộp 3 session.
- `step1_clip_id.csv`: `session, featureset, level (clip/window), accuracy, chance`.
- Hình:
  - `fig_eeg_fuel.png`: heatmap 62 kênh × 5 dải của `fuel_C` (trung bình 3 session).
  - `fig_em_fuel.png`: cột theo 31 đặc trưng EM của `share_C`, `isc_C`, `fuel_C`.
  - `fig_shares.png`: cột chồng `share_E / share_C / share_T` cho các nhóm của `step1_group_summary`.
- Tên kênh EEG và tên đặc trưng EM: lấy từ tài liệu SEED-IV nếu có sẵn. Nếu không có, ghi chỉ số. **Không tự đặt tên.**

---

## 5. Bước 2: gỡ phần chung ngoài hướng cảm xúc, đo theo protocol

### 5.1 Phạm vi
Khóa lần chạy: `(session, target, test_fold, arm, variant, featureset, decoder)`, mode **inductive**.
- `arm` ∈ {U, S}, tập clip theo protocol mục 3.3. Arm S chạy hai lần (`{f, g1}` và `{f, g2}`) rồi lấy trung bình hai lần.
- Người source: 12 người `SRC_TRAIN` theo `val_subjects` trong `folds_v1.json`. Hai người validation **không dùng**, vì bước này không chọn mô hình.
- Gọi `CLIPS_TR` là tập clip train của arm đó, `CLIPS_TE = clips({f})`.

### 5.2 Prototype
- Người source i, mọi clip: `P_i(c,t)` = trung bình `x_k(c,t)` trên 11 người source k ≠ i.
- Target, mọi clip: `P_tgt(c,t)` = trung bình `x_k(c,t)` trên 12 người source.
- Quy tắc thiếu EM như mục 4.2.

**P tại các clip test là oracle.** Nó dùng EEG/EM của người source khi xem clip test. Phương pháp thật không được dùng điều này ở arm U. Mọi biến thể có P (V2, V3) **chỉ để chẩn đoán**, không đưa vào bảng so sánh phương pháp.

### 5.3 Không gian cảm xúc
Tính lại cho mỗi lần chạy, chỉ từ người source và `CLIPS_TR`:
1. Mẫu cảm xúc `M_e` (e = 0..3) = trung bình `x` của mọi cửa sổ thuộc cảm xúc e, của 12 người source, trên `CLIPS_TR`.
2. Trừ trung bình của 4 mẫu: `M̃_e = M_e − mean_e(M_e)`.
3. SVD của ma trận 4 × d gồm các `M̃_e` → 3 vector đơn vị `u_1, u_2, u_3` (d = số đặc trưng của tập đặc trưng). Gọi `U = [u_1 u_2 u_3]`.
4. Phép chiếu lên không gian cảm xúc: `Π(v) = U Uᵀ v`. Phần vuông góc: `v − Π(v)`.

Không gian này không dùng nhãn hay dữ liệu của target, và không dùng `CLIPS_TE` ở arm U.

### 5.4 Bốn biến thể đặc trưng

| Biến thể | Đặc trưng | Vai trò |
|---|---|---|
| **V1** gốc | `x` | Mốc so sánh |
| **V2** gỡ phần chung ngoài cảm xúc | `x − (P − Π(P))` | **Biến thể chính.** Gỡ phần mọi người cùng có nhưng không nằm trên hướng cảm xúc; giữ phần chung nằm trên hướng cảm xúc và toàn bộ phần riêng của từng người |
| **V3** prototype | `P` | Cho biết phần chung giữa các người mang bao nhiêu cảm xúc |
| **V4** chỉ giữ hướng cảm xúc | `Π(x)` | **Đối chứng.** Nếu V2 tốt lên chỉ vì bỏ bớt chiều thì V4 cũng tốt lên tương tự |

**V0 (bản cũ, không chạy):** `x − P`. Suy biến theo định nghĩa: tại mỗi (c, t), tổng `x_i − P_i` của 12 người source luôn bằng 0, nên mọi mẫu trung bình qua các người source đều bằng 0. Đồng thời trừ toàn bộ P là trừ luôn phản ứng cảm xúc chung. Chỉ ghi lại lý do trong `report.md`.

### 5.5 Hai bộ giải mã

**(a) So khớp mẫu (`decoder = template`), chỉ để mô tả.**
- Mẫu cảm xúc của biến thể = trung bình đặc trưng của biến thể đó trên cửa sổ của 12 người source, `CLIPS_TR`, theo từng cảm xúc.
- Mỗi cửa sổ trong `TGT_TEST` được gán cho cảm xúc có tương quan Pearson cao nhất với mẫu. Xác suất: `softmax(r / 0.1)`.
- Thiếu EM: bỏ đúng các cửa sổ mà `logreg` bỏ (mục 5.5(b)), để hai bộ giải mã chấm trên cùng tập cửa sổ.
- **Lưu ý cho người đọc:** mẫu của V1 nằm (sau khi trừ trung bình) trong không gian cảm xúc, nên so khớp mẫu gần như không thấy phần vuông góc. Vì vậy V2 ≈ V1 ở bộ giải mã này là hiển nhiên về toán, **không dùng để kết luận** G5 hay G6.

**(b) Hồi quy logistic cố định (`decoder = logreg`), phép đo chính.**
- `sklearn.linear_model.LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5000)`, đa lớp. Không chuẩn hóa thêm (đặc trưng đã z-score theo mục 3.2). Không `class_weight`.
- Train trên cửa sổ của 12 người source, `CLIPS_TR`, với đặc trưng của biến thể. Dự đoán `predict_proba` trên `TGT_TEST`.
- **Không dò C, không early stopping, không chọn gì theo bất kỳ dữ liệu nào.** Giá trị này cố định cho mọi session, target, fold, arm, biến thể và tập đặc trưng.
- Nếu lbfgs không hội tụ sau 5000 vòng: ghi cảnh báo vào `run_meta.json`, vẫn dùng kết quả, không đổi tham số.
- Thiếu EM: với tập EM và EEG + EM, bỏ các cửa sổ thiếu EM khỏi tập train và tập test, ghi số cửa sổ bị bỏ.

Seed: hồi quy logistic với lbfgs tất định, nhưng vẫn đặt `random_state=0` cho chắc.

### 5.6 Probe clip theo từng biến thể
Cho mỗi biến thể và mỗi tập đặc trưng, ở arm U, trên `CLIPS_TR`:
1. Với mỗi cửa sổ (của người source và của target), trừ mẫu cảm xúc của biến thể tương ứng với cảm xúc của clip.
2. Mẫu clip = trung bình kết quả ở bước 1 theo clip, trên 12 người source.
3. Mỗi cửa sổ của target trong `TGT_UNL` được gán cho clip có tương quan cao nhất trong các clip **cùng cảm xúc** (4 clip mỗi cảm xúc ở arm U). Mức ngẫu nhiên là 1/4.

### 5.7 Chỉ số
Tính từ file dự đoán, đúng protocol mục 7.3:
- Theo lần chạy: macro-F1 (chính), accuracy, balanced accuracy, accuracy bỏ phiếu theo clip.
- Gom: trung bình qua fold (và qua g1, g2 với arm S) → một số cho mỗi target → trung bình ± độ lệch chuẩn qua 15 target, cho từng session và gộp.
- `inflation = S − U` cho từng (biến thể, tập đặc trưng, bộ giải mã).
- So sánh cặp trên 15 target, bộ giải mã `logreg`, tập EEG + EM (và báo thêm EEG, EM riêng):
  - `U(V2) − U(V1)`, `U(V4) − U(V1)`, `U(V2) − U(V4)`
  - `inflation(V2) − inflation(V1)`
- Wilcoxon signed-rank và khoảng tin cậy 95% bằng bootstrap (resample target, 10 000 lần, seed 20261224).

### 5.8 Đầu ra bước 2
- `step2_predictions.parquet`: một dòng mỗi cửa sổ test. Cột `decoder, variant, featureset, arm, s_variant, session, target, test_fold, row, trial, label, p0, p1, p2, p3`.
- `step2_per_target.csv`, `step2_summary.csv`, `step2_inflation.csv`, `step2_paired.csv`, `step2_probe.csv`.

---

## 6. Kiểm tra bắt buộc (unit test, phải pass trước khi chạy thật)

1. `E + C + T = x` với mọi người, session, đặc trưng (sai số ≤ 1e-5); `share_E + share_C + share_T = 1` (sai số ≤ 1e-4).
2. Prototype của người i không bao giờ chứa dữ liệu của chính người i. Prototype của target ở bước 2 chỉ chứa người source.
3. Ở bước 2, target không có mặt trong mẫu cảm xúc, không gian cảm xúc, mẫu clip, prototype của người source hay dữ liệu train của hồi quy logistic.
4. Ở bước 2, `TGT_TEST` không bao giờ được dùng để tính thống kê chuẩn hóa.
5. Ở arm U, mẫu cảm xúc, không gian cảm xúc và dữ liệu train của hồi quy logistic không chứa cửa sổ nào thuộc `CLIPS_TE`.
6. Bước 0 chạy trước, và mọi phép ghép theo (c, t) dùng đúng các cửa sổ đã căn chỉnh.
7. `U` có 3 cột trực chuẩn: `‖UᵀU − I‖ ≤ 1e-8`. `Π` là phép chiếu: `‖Π(Π(v)) − Π(v)‖ ≤ 1e-8`.
8. Kiểm tra không suy biến: trên tập EEG (không có giá trị thiếu), mẫu cảm xúc của V2 bằng `Π(M_e)` (sai số ≤ 1e-6), và chuẩn của chúng khác 0. Với tập có EM, chỉ kiểm tra chuẩn khác 0, vì EM thiếu làm đẳng thức chỉ đúng gần đúng.
9. Chạy lại toàn bộ cho cùng kết quả (bao gồm kiểm định hoán vị và bootstrap, vì đã cố định seed).

---

## 7. Cài đặt

- Một notebook `notebooks/exp05-stimulus-stats.ipynb` (numpy, pandas, scipy, scikit-learn, matplotlib), chạy CPU. Không cần script riêng.
- Đọc dữ liệu và fold bằng `seed4_data.py` của repo nếu đã có (cùng biến đổi cố định và cùng `folds_v1.json`). Không sao chép logic chia dữ liệu.
- Bước 1 và bước 2 chạy được riêng (một biến cấu hình `STEPS` ở đầu notebook).
- Kết quả ghi vào `notebooks/outputs/exp05-stimulus-stats/` (gọi tắt là thư mục kết quả). Mỗi lần chạy ghi `run_meta.json`: git commit, tên file fold, seed, phiên bản thư viện, thời gian chạy, cảnh báo hội tụ.
- Cuối cùng sinh `report.md` trong thư mục kết quả: các bảng ở mục 8 và kết luận theo bảng quyết định ở mục 9.

---

## 8. Bảng kết quả cần có trong `report.md`

1. **Căn chỉnh:** số (session, clip) bị lệch và số cửa sổ bị bỏ.
2. **Tỷ lệ phương sai và ISC theo nhóm:** dòng = EEG delta, theta, alpha, beta, gamma, toàn bộ EEG, toàn bộ EM. Cột = `share_E, share_C, share_T, isc_C, isc_T, fuel_C`, và tỷ lệ đặc trưng có `q_C < 0.05`.
3. **10 đặc trưng có `fuel_C` cao nhất,** ghi rõ modality.
4. **Nhận diện clip bằng so khớp mẫu:** dòng = EEG, EM, EEG + EM. Cột = mức clip, mức cửa sổ, mức ngẫu nhiên.
5. **Giải mã cảm xúc, bộ giải mã `logreg`:** dòng = V1–V4 × (EEG, EM, EEG + EM). Cột = macro-F1 arm U, macro-F1 arm S, inflation S − U, probe clip.
6. **Giải mã cảm xúc, bộ giải mã `template`:** cùng dạng bảng 5, ghi chú rằng chỉ để mô tả.
7. **So sánh cặp (`logreg`, EEG + EM):** `U(V2) − U(V1)`, `U(V4) − U(V1)`, `U(V2) − U(V4)`, `inflation(V2) − inflation(V1)`. Mỗi dòng có trung bình, khoảng tin cậy và p.

---

## 9. Kết quả mong đợi và cách đọc

Đây là các **giả thuyết viết ra trước khi chạy**. Ngưỡng ở 9.3 phải được chốt trước khi xem kết quả, không chỉnh sau.

### 9.1 Giả thuyết
| # | Giả thuyết | Căn cứ | Nếu sai thì sao |
|---|---|---|---|
| G1 | Các người có cùng số cửa sổ trên mỗi clip | Video giống nhau | Phải căn lại; nếu lệch nhiều thì cách ghép theo (c, t) yếu đi |
| G2 | `fuel_C` của EM cao hơn EEG; nhận diện clip bằng EM cao hơn EEG, cả hai trên mức ngẫu nhiên | Exp01/02: EM bị bơm điểm 13–17, EEG khoảng 7 | Nếu EEG cao hơn EM mà vẫn bơm ít hơn, thì cách giải thích "học thuộc clip qua phần đồng bộ" sai, phải xem lại |
| G3 | Đặc trưng đồng tử có `isc_T` cao. **Chỉ mô tả:** báo thứ hạng `isc_T` của các cột đồng tử trong 341 đặc trưng, kèm `q_T`. Chỉ số cột đồng tử phải lấy từ tài liệu SEED-IV, không đoán | Phản xạ đồng tử với ánh sáng | Nếu thấp, EM không phải "cảm biến kích thích" tốt như dự đoán; bộ ước lượng dựa trên EM sẽ yếu |
| G4 | `logreg` trên V1 có inflation S − U > 0, và inflation của EM lớn hơn của EEG. Đúng khi cả hai hiệu đều dương và khoảng tin cậy 95% không chứa 0 | Lặp lại kết quả exp01 | Nếu không có inflation, hiện tượng phụ thuộc vào bộ phân loại, cần ghi chú |
| G5 | V2 có probe clip gần mức ngẫu nhiên và inflation S − U (`logreg`) nhỏ hơn rõ so với V1. Đo trên tập EEG + EM, gộp 3 session (báo thêm EEG, EM riêng) | Phần riêng của clip chung giữa các người chủ yếu nằm ngoài 3 hướng cảm xúc | Nếu V2 vẫn bơm điểm như V1, phần học thuộc nằm chồng lên hướng cảm xúc hoặc nằm ở phần riêng từng người; gỡ phần chung ngoài cảm xúc không giải quyết được |
| G6 (câu hỏi chính) | `U(V2) ≥ U(V1)` với `logreg`, và `U(V2) > U(V4)` | Bỏ đường tắt học thuộc thì bộ phân loại tổng quát tốt hơn; và lợi ích không chỉ đến từ việc bỏ bớt chiều | Xem 9.2 |

### 9.2 Bảng quyết định cho G6
Dùng `logreg`, tập EEG + EM, macro-F1 arm U, gộp 3 session. **Xét theo thứ tự, dừng ở dòng đầu tiên khớp:**

| Thứ tự | Kết quả | Kết luận | Bước tiếp |
|---|---|---|---|
| 1 | G5 sai | Gỡ phần chung ngoài cảm xúc không làm hết thuộc clip | Bỏ hướng này; xem lại bảng 8.2 để tìm phần học thuộc nằm ở đâu. Không xét các dòng sau |
| 2 | `U(V2) − U(V1)` vượt ±2 điểm nhưng khoảng tin cậy 95% chứa 0 | Chưa kết luận được | Báo cáo như vậy; không đưa ra quyết định |
| 3 | `U(V2) − U(V1)` ≤ −2 điểm (khoảng tin cậy không chứa 0) | Phần bị gỡ có mang cảm xúc hữu ích | Bỏ hướng này, hoặc xem theo từng modality (có thể chỉ nên gỡ ở EM) |
| 4 | `U(V2) − U(V1)` trong ±2 điểm | Gỡ được phần học thuộc nhưng không giúp tổng quát, giống Cui 2026 | Gỡ phần do kích thích chỉ làm sạch benchmark. Không đầu tư bộ ước lượng; tìm cơ chế khác để tăng U |
| 5 | `U(V2) − U(V1)` ≥ +2 điểm (khoảng tin cậy không chứa 0), nhưng `U(V2) − U(V4)` không dương hoặc khoảng tin cậy chứa 0 | Lợi ích có thể chỉ đến từ việc bỏ bớt chiều | Chưa đầu tư bộ ước lượng; ghi nhận giảm chiều theo hướng cảm xúc là một baseline mạnh |
| 6 | `U(V2) − U(V1)` ≥ +2 điểm và `U(V2) − U(V4)` > 0, cả hai có khoảng tin cậy không chứa 0 | Gỡ phần chung ngoài cảm xúc vừa hết thuộc clip vừa tổng quát tốt hơn, không phải nhờ bỏ bớt chiều | Làm bước 3: bộ ước lượng phần do kích thích (bản hợp lệ, không oracle) |

### 9.3 Ngưỡng cần chốt trước khi chạy
- "Tăng" hoặc "giảm": chênh từ 2 điểm macro-F1 trở lên, và khoảng tin cậy 95% không chứa 0.
- `U(V2) > U(V4)`: hiệu dương và khoảng tin cậy 95% không chứa 0 (không cần đạt 2 điểm).
- "Probe gần mức ngẫu nhiên": dưới 1/4 + 5 điểm (tức dưới 30%).
- "Inflation nhỏ hơn rõ": `inflation(V2) − inflation(V1)` ≤ −3 điểm và khoảng tin cậy 95% không chứa 0.

Các ngưỡng này là đề xuất. Phải được chốt trước khi chạy; mọi thay đổi sau khi đã xem kết quả phải ghi rõ trong `report.md`.

---

## 10. Không làm trong exp05

- Không dò tham số, không chọn mô hình. Hồi quy logistic ở 5.5(b) là thước đo cố định.
- Không xây bộ ước lượng phần do kích thích. Đó là bước 3, chỉ làm nếu bảng 9.2 cho phép.
- Không đưa V2, V3 vào bảng so sánh với CSMM hay baseline khác, vì đó là oracle. V1 và V4 không dùng P nên hợp lệ theo protocol, có thể báo cáo như baseline đơn giản.
- Không dùng chế độ transductive.

---

## 11. Thay đổi so với bản 1

| Mục | Bản 1 | Bản 2 | Lý do |
|---|---|---|---|
| Biến thể chính | V2 = `x − P` | V2 = `x − (P − Π(P))`; `x − P` thành V0, không chạy | `x − P` suy biến: tổng qua 12 người source luôn bằng 0, mẫu cảm xúc bằng 0. Trừ toàn bộ P cũng là trừ cảm xúc chung |
| Không gian cảm xúc | Không có | Mục 5.3 | Cần để chỉ gỡ phần chung nằm ngoài hướng cảm xúc, không dùng nhãn của clip test |
| Đối chứng | Không có | V4 = `Π(x)` | Tách lợi ích do gỡ phần do kích thích khỏi lợi ích do bỏ bớt chiều |
| Bộ giải mã | Chỉ so khớp mẫu | Thêm hồi quy logistic cố định, làm phép đo chính | So khớp mẫu gần như không thấy phần vuông góc với hướng cảm xúc, nên không kiểm tra được G5, G6. Học thuộc clip xảy ra ở bộ phân loại có train |
| Probe clip | Mẫu V2 bằng 0 | Theo từng biến thể đã sửa | Hệ quả của thay đổi V2 |
| Unit test | 7 | 9 (thêm 7, 8) | Kiểm tra phép chiếu và kiểm tra không suy biến |
| Bảng quyết định | Theo so khớp mẫu | Theo `logreg`, có V4, xét theo thứ tự, có trường hợp chưa kết luận | Như trên, và để các dòng không chồng nhau |
| Ngưỡng G3, G4, G5 | Chưa định nghĩa | Đã định nghĩa trong 9.1 | Để kết luận không phụ thuộc cách đọc |
| Nơi chạy | Script + `results/exp05/` | Notebook, kết quả trong `notebooks/outputs/exp05-stimulus-stats/` | Theo cách tổ chức repo |

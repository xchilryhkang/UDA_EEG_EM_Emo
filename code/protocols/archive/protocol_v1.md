# Protocol thực nghiệm v1: UDA cho nhận diện cảm xúc EEG + EM trên SEED-IV

Tài liệu này dành cho agent viết code. Mọi phương pháp (source-only, baseline cài lại, phương pháp đề xuất) phải chạy đúng theo tài liệu này. Chỗ nào không ghi ở đây thì hỏi lại, không tự quyết.

---

## 1. Dữ liệu

### 1.1 File
| File | Nội dung |
|---|---|
| `data/seed4/seed4_features.npz` | `X_eeg` float32 (37575 × 310), `X_eye` float32 (37575 × 31), `y` int8, `has_eye` bool |
| `data/seed4/seed4_meta.csv` | mỗi hàng một cửa sổ: `row, subject, session, date, trial, win_idx, label, has_eye, source_file` |
| `protocol/folds_v1.json` | fold cố định và người validation cố định (mục 2) |

- Hàng i của mọi mảng ứng với hàng i của `seed4_meta.csv`.
- Một mẫu = một cửa sổ 4 giây. `trial` = số thứ tự clip (1–24) trong session.
- Nhãn: 0 trung tính, 1 buồn, 2 sợ, 3 vui. Nhãn theo clip.
- EEG: `de_LDS`, cột = kênh × 5 + dải. EM: 31 feature.
- Dữ liệu là feature thô: chưa chuẩn hóa, còn NaN.

### 1.2 Biến đổi cố định (áp trước mọi thứ, giống nhau cho mọi phương pháp)
- EM, cột [19, 21, 26, 29]: `x ← sign(x) · log1p(|x|)`.
- Không biến đổi gì khác trước bước chuẩn hóa ở mục 4.

### 1.3 Lỗi dữ liệu đã biết
- Session 3, subject 15, clip 6: 26 cửa sổ có `has_eye = False`. EEG của các cửa sổ này dùng bình thường.

---

## 2. Fold và người validation

`protocol/folds_v1.json`:
```json
{
  "folds": {"1": {"A": [...8 clip...], "B": [...], "C": [...]}, "2": {...}, "3": {...}},
  "val_subjects": {"1": [7, 13], "2": [8, 9], ...}
}
```
- Mỗi fold có 8 clip, 2 clip mỗi cảm xúc. Dùng file này, **không sinh lại fold**.
- `val_subjects[k]` = 2 người validation khi target là k. 12 người còn lại (≠ k, ∉ val) là người source train.

---

## 3. Một lần chạy

### 3.1 Khóa của một lần chạy
`(method, session s, target k, test_fold f, arm, mode, seed)`
- `arm` ∈ {`U`, `S`}
- `mode` ∈ {`inductive`, `transductive`}
- `seed` ∈ {0, 1, 2}

### 3.2 Bốn tập dữ liệu
Gọi `clips(F)` là tập clip thuộc các fold trong F, trong session s.

| Tập | Người | Clip | Nhãn được dùng |
|---|---|---|---|
| `SRC_TRAIN` | 12 người source train | xem bảng 3.3 | có |
| `SRC_VAL` | 2 người validation | giống `SRC_TRAIN` | có (chỉ để chọn model, nếu phương pháp cần) |
| `TGT_UNL` | target k | xem bảng 3.3 | **không** |
| `TGT_TEST` | target k | `clips({f})` | chỉ để chấm điểm |

### 3.3 Clip theo arm và mode
Gọi hai fold còn lại là g1, g2 (khác f).

| | Clip của `SRC_TRAIN` / `SRC_VAL` | Clip của `TGT_UNL` |
|---|---|---|
| `U` | `clips({g1, g2})` | inductive: `clips({g1, g2})`; transductive: cả 24 clip |
| `S` | chạy **hai** lần: `clips({f, g1})` và `clips({f, g2})`, báo cáo trung bình hai lần | như arm U |

- `TGT_TEST` giống hệt nhau ở mọi arm và mode.
- Arm S có cùng số clip train (16) với arm U, chỉ khác là có chứa clip test.

### 3.4 Lặp
- 3 session × 15 target × 3 test fold × 3 seed, cho mỗi `(method, arm, mode)`.
- Seed chỉ điều khiển: khởi tạo tham số, thứ tự batch, dropout, sampling bên trong phương pháp. Seed **không** đổi fold hay người validation.

---

## 4. Chuẩn hóa

Z-score theo từng người, tính riêng trên tập của người đó trong lần chạy:

| Người | Thống kê (μ, σ) tính trên | Áp lên |
|---|---|---|
| mỗi người trong `SRC_TRAIN` | cửa sổ của chính họ trong `SRC_TRAIN` | cửa sổ của họ trong `SRC_TRAIN` |
| mỗi người trong `SRC_VAL` | cửa sổ của chính họ trong `SRC_VAL` | cửa sổ của họ trong `SRC_VAL` |
| target k | cửa sổ trong `TGT_UNL` | `TGT_UNL` **và** `TGT_TEST` |

- Không gộp thống kê giữa các người.
- Ở mode inductive, `TGT_TEST` không bao giờ được dùng để tính thống kê.
- EM: μ, σ chỉ tính trên cửa sổ `has_eye = True`. Sau khi chuẩn hóa, NaN → 0, và truyền kèm `eye_mask = has_eye`.
- `z = (x − μ) / (σ + 1e-6)`.
- **Mọi phương pháp dùng đúng hàm chuẩn hóa này**, kể cả khi bài gốc dùng cách khác (ví dụ MinMax). Source-only dùng cùng chuẩn hóa target, nên source-only là baseline "chỉ chuẩn hóa".

---

## 5. Giao diện của phương pháp

Mọi phương pháp cài theo một interface:

```python
class Method:
    def fit(self, src_train: Split, src_val: Split, tgt_unl: UnlabeledSplit, seed: int) -> None: ...
    def predict_proba(self, tgt_test: UnlabeledSplit) -> np.ndarray:  # (N, 4)
        ...

# Split          : X_eeg (N,310), X_eye (N,31), eye_mask (N,), y (N,), subject (N,), trial (N,)
# UnlabeledSplit : như Split nhưng KHÔNG có y
```

Quy tắc:
- UDA train **một giai đoạn**: dùng `src_train` (có nhãn) và `tgt_unl` (không nhãn) cùng lúc.
- Phương pháp **không bao giờ nhận** nhãn target. Ở mode inductive, phương pháp không nhận cửa sổ `TGT_TEST` trước lúc `predict_proba`.
- `trial` (ranh giới clip) được truyền vào. Phương pháp nào dùng nó phải khai báo `uses_clip_ids = True`.
- Phương pháp không xử lý được thiếu EM: dùng giá trị 0 đã điền, khai báo `handles_missing_eye = False`.

---

## 6. Siêu tham số, số epoch, chọn model

- Không dùng nhãn target để chọn bất cứ thứ gì.
- Dùng siêu tham số của bài gốc. Nếu bài chỉ cho lưới dò mà không cho giá trị cuối, dùng giá trị ghi trong mục 9 cho bài đó.
- Số epoch cố định. Không lưu "best epoch" theo bất kỳ chỉ số nào trên target.
- Nếu phương pháp bắt buộc phải chọn model (ví dụ early stopping): chỉ dùng `SRC_VAL`.
- Siêu tham số giống nhau ở mọi session, target, fold, arm, mode, seed.

---

## 7. Đầu ra của mỗi lần chạy

### 7.1 Dự đoán theo cửa sổ (bắt buộc)
Một file parquet cho mỗi `(method, arm, mode)`, mỗi hàng một cửa sổ test:

`method, arm, mode, s_variant, session, target, test_fold, seed, row, trial, label, p0, p1, p2, p3`

- `s_variant` ∈ {`-`, `g1`, `g2`} (chỉ arm S dùng `g1`/`g2`).
- `row` trỏ về `seed4_meta.csv`.

### 7.2 Metadata của lần chạy
Mỗi lần chạy ghi một dòng JSON: khóa lần chạy, siêu tham số, số epoch thật sự đã chạy, thời gian chạy, git commit, phiên bản thư viện.

### 7.3 Chỉ số (tính từ file dự đoán, không tính trong lúc train)
- Theo từng lần chạy: macro-F1 (chính), accuracy, balanced accuracy, accuracy bỏ phiếu theo clip (trung bình log-xác suất các cửa sổ của một clip, rồi lấy argmax).
- Gom: trung bình qua fold và seed → một số cho mỗi target → báo cáo trung bình ± độ lệch chuẩn qua 15 target, cho từng session và gộp 3 session.
- Với arm S: lấy trung bình `g1` và `g2` trước.
- Đại lượng dẫn xuất:
  - `inflation = S − U`
  - `adapt_gain_U = method_U − source_only_U`, `adapt_gain_S = method_S − source_only_S`
- Thống kê: Wilcoxon signed-rank theo cặp trên 15 target; khoảng tin cậy 95% bằng bootstrap (resample target, và resample clip trong từng lớp).

### 7.4 Probe đoán clip (cho mọi phương pháp UDA và source-only)
- Lấy feature tầng ngay trước bộ phân loại, của `SRC_TRAIN` và `TGT_UNL`, trước khi adapt (model source-only) và sau khi adapt.
- Hồi quy logistic đoán `trial` **trong cùng một cảm xúc** (6 clip), chia theo người (GroupKFold 5 phần).
- Báo cáo balanced accuracy, mức ngẫu nhiên 1/6.

---

## 8. Kiểm tra rò rỉ (unit test, phải pass trước khi chạy thật)

Với mọi khóa lần chạy:
1. `U`: không cửa sổ nào có `trial ∈ clips({f})` nằm trong `SRC_TRAIN` hoặc `SRC_VAL`.
2. `inductive`: không cửa sổ nào của `TGT_TEST` nằm trong `TGT_UNL`; thống kê chuẩn hóa của target tính đúng trên `TGT_UNL`.
3. Target k không nằm trong `SRC_TRAIN` hay `SRC_VAL`; người validation không nằm trong `SRC_TRAIN`.
4. `TGT_TEST` giống hệt nhau (cùng tập `row`) giữa các arm và mode.
5. `TGT_TEST` có đủ 4 lớp; `SRC_TRAIN` có đủ 4 lớp.
6. Hai lần chạy cùng khóa và cùng seed cho cùng kết quả (sai khác trong giới hạn của GPU).

---

## 9. Cài lại baseline ("vá code")

### 9.1 Quy tắc chung
- **Tự viết lại** theo paper, đặt trong `src/methods/<tên>.py`, theo interface ở mục 5. Được đọc code gốc để hiểu, **không chép** code từ repo không có LICENSE (CSMM, IDEAL, CMCRD). Repo có LICENSE thì tuân thủ license đó và ghi nguồn.
- Thay toàn bộ phần đọc dữ liệu, chia dữ liệu và chuẩn hóa của bài gốc bằng pipeline của tài liệu này.
- Bỏ mọi chỗ chọn model hoặc epoch theo nhãn target.
- Mỗi baseline có một mục trong `DEVIATIONS.md`:

| Mục | Ghi gì |
|---|---|
| Nguồn | paper, repo, commit đã đọc |
| Giữ nguyên | kiến trúc, loss, siêu tham số lấy từ đâu |
| Thay đổi | từng điểm khác bài gốc và lý do |
| Không xác định được | chỗ paper và code mâu thuẫn hoặc thiếu, và giá trị đã chọn |

### 9.2 CSMM (zhu2025-multimodal, TAFFC 2025)

**Cấu trúc cần cài:**
1. Căn chỉnh theo modality, kiểu DANN, riêng cho EEG và EM, có bước chọn source subject gần target nhất mỗi lượt (`Source_Select`: chọn người source có loss domain âm nhỏ nhất).
   - EEG: 310 → 256 (BN, ReLU, Dropout 0.5) → 128 (BN, ReLU) → 32 → 4; domain head 128 → 2.
   - EM: 31 → 128 → 256 → 128 → 4; domain head 256 → 32 → 2.
2. Ghép modality: mạng contrastive kiểu ALBEF với hàng đợi momentum trên feature đã căn chỉnh của hai modality, cộng loss phân loại.
3. Dự đoán cuối: chuẩn hóa L1 rồi cộng xác suất của ba đầu (ghép, EEG, EM).

**Quyết định cho các chỗ mơ hồ:**

| Chỗ mơ hồ | Paper | Code gốc | Dùng |
|---|---|---|---|
| Số clip | "all trials" | 19/24 clip (bỏ 5 clip mỗi session) | **24 clip**, theo fold của mục 2 |
| Cặp dương của contrastive | cặp EEG–EM ghi cùng lúc | cùng `idx` (số clip); gán sai, chỉ người đầu có số clip | **Chính:** theo paper (cặp cùng lúc). **Ablation:** cặp cùng clip, gán đúng số clip cho mọi người, khai báo `uses_clip_ids = True` |
| Chuẩn hóa | không nói | MinMax(−1, 1) fit trên source + target | z-score theo mục 4 |
| Chọn epoch | dò 100–1000 | lấy epoch có accuracy target cao nhất | epoch cố định (bên dưới) |
| Siêu tham số căn chỉnh | dò lr trong {1e-4 … 0.2} | Adam lr 0.002, wd 1e-3, batch 64; EEG 2 epoch, EM 2000 epoch | Adam lr 0.002, wd 1e-3, batch 64, **100 epoch** cho cả EEG và EM |
| Siêu tham số ghép | dò queue, momentum, temperature | config: queue 4096, momentum 0.9, temp 0.5, alpha 0.7, AdamW lr 1e-5, wd 1e-3; vòng lặp 200 epoch | đúng giá trị config, **200 epoch** |

**Lỗi kỹ thuật cần sửa khi đọc code gốc:** `iterator.next()` → `next(iterator)`; bỏ `cuda` ghi cứng, dùng `device`; không lưu/nạp model bằng `torch.save(model)` giữa các epoch.

### 9.3 Baseline khác
Thêm vào mục này khi bắt đầu cài, theo cùng khuôn: cấu trúc, bảng quyết định cho chỗ mơ hồ, lỗi kỹ thuật.

---

## 10. Repo và dữ liệu
- `data/` nằm trong `.gitignore`. Không commit dữ liệu SEED dưới bất kỳ dạng nào.
- Mã nguồn công bố ghi rõ các baseline là bản cài lại.
- Mỗi kết quả trong paper phải truy được về: file dự đoán, dòng metadata lần chạy, git commit.

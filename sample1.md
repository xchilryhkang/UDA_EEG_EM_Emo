# Thí nghiệm: trộn nhiều người cùng xem một cửa sổ

**Câu hỏi:** train với sample là trung bình của nhiều người có giúp đoán người lạ, clip lạ tốt hơn không?

**Lý do:** mỗi người có nét riêng. Trung bình nhiều người ở cùng một đoạn video làm nét riêng triệt tiêu bớt, phần còn lại là phản ứng chung, thứ mà người mới nhiều khả năng cũng có.

## 1. Hai bản cần so

| Bản | Dữ liệu train |
|---|---|
| **A. Không trộn** | Cửa sổ gốc của 12 người |
| **B. Có trộn** | Sample tạo theo mục 2 |

Mọi thứ khác giống hệt nhau.

## 2. Tạo sample cho bản B

Z-score từng người trước, rồi mới trộn. Trộn xong không z-score lại.

Đầu mỗi epoch, với mỗi cửa sổ (clip, vị trí) của ngày train, làm 12 lần:

1. Bốc số người `k` trong {1, 2, 4} với tỷ lệ 4 : 6 : 1.
2. Bốc `k` người khác nhau trong 12 người train.
3. Lấy tín hiệu của `k` người đó ở **đúng clip và đúng vị trí cửa sổ này**, tính trung bình. EEG và EM dùng cùng `k` người.
4. Nhãn là nhãn của clip.

```python
def tao_sample(clip, cua_so):
    k = rng.choices([1, 2, 4], weights=[4, 6, 1])[0]
    chon = rng.sample(nguoi_train, k)
    eeg = sum(X_eeg[a, clip, cua_so] for a in chon) / k
    eye = sum(X_eye[a, clip, cua_so] for a in chon) / k
    return eeg, eye, nhan[clip]
```

- `k = 1` là để nguyên.
- Số sample mỗi epoch bằng bản A (số cửa sổ × 12). Xáo trộn rồi chia batch.
- Epoch sau bốc lại từ đầu.
- Khi `k > 1`, không bốc người bị thiếu EM (`has_eye = False`) ở cửa sổ đó.
- Val và test **không trộn**.

## 3. Mạng

EEG-1 + EM MLP (31 → 64 → 64), nối hai đầu ra (128) → Linear 64 → Linear 4. Dropout 0.3. Hai bản A và B dùng cùng mạng này.

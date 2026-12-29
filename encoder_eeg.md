# Encoder EEG: ba kiến trúc

**Đầu vào:** một cửa sổ, 310 số đã z-score = 62 điện cực × 5 dải tần, cột = điện cực × 5 + dải.
**Đầu ra:** `h_eeg`, 64 số.
**Dropout `p`:** cố định 0.3 cho cả ba bản.

| Bản | Cách đọc 62 điện cực | Tham số |
|---|---|---|
| EEG-1 | Trộn hết, không biết vị trí | 48.448 |
| EEG-2 | Gộp thành 8 tổ hợp điện cực, trọng số cố định | 9.240 |
| EEG-3 | Attention, trọng số đổi theo từng mẫu | 12.960 |

## EEG-1: MLP

```
x (310)
→ Dropout p
→ Linear 310→128 → LayerNorm → GELU → Dropout p
→ Linear 128→64  → LayerNorm → GELU
→ h_eeg (64)
```

**Lý do**
- Cùng họ MLP với nhánh EEG của CSMM, HADUA, MACDB, nên là mốc để biết hai bản có cấu trúc bên dưới có ích không.
- Dropout p ở đầu vào để mạng không dựa vào vài cột riêng lẻ trong 310 cột.

## EEG-2: lọc không gian

```
x (310) → reshape (62, 5)
→ Linear 5→16 → GELU, dùng chung cho mọi điện cực              → (62, 16)
→ Linear 62→8 theo trục điện cực, dùng chung cho 16 đặc trưng  → (8, 16)
→ flatten (128) → LayerNorm → GELU → Dropout p
→ Linear 128→64 → LayerNorm → GELU
→ h_eeg (64)
```

**Lý do**
- `Linear 5→16` dùng chung: năm dải tần có cùng ý nghĩa ở mọi điện cực, nên không cần học riêng 62 lần.
- `GELU` sau lớp này: nếu thiếu, hai lớp Linear nối nhau chỉ còn 40 chiều độc lập (8 × 5), phần mở rộng lên 16 không có tác dụng.
- `Linear 62→8`: các điện cực gần nhau đo tín hiệu tương tự nhau, nên gộp thành 8 tổ hợp là một cách nén hợp lý.
- Ít tham số nhất, nên ít khả năng nhớ clip nhất.

## EEG-3: attention giữa các điện cực

```
x (310) → reshape (62, 5)
→ Linear 5→32, dùng chung cho mọi điện cực                     → (62, 32)
→ cộng embedding học được, riêng cho từng điện cực (62 × 32)
→ 1 TransformerEncoderLayer:
     d_model 32, 4 đầu, feedforward 64, dropout p, GELU, norm_first
→ trung bình 62 token (32) → Dropout p
→ Linear 32→64 → LayerNorm → GELU
→ h_eeg (64)
```

**Lý do**
- Mỗi điện cực là một token, nên attention học được quan hệ giữa các điện cực, và quan hệ đó thay đổi theo từng mẫu. EEG-2 không làm được điều này.
- Embedding riêng để mạng biết token nào là điện cực nào.
- Chỉ 1 lớp và rộng 32, vì mỗi lần train chỉ có 12 người × 24 clip = 288 lượt xem clip.

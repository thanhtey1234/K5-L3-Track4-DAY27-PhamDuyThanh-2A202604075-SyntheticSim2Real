# Thí nghiệm mở rộng · Phạm Duy Thành · 2A202604075

## ST1 — Ngưỡng lọc

Chạy python -m stretch.tune_trust từ thư mục gốc. Quét 169 cặp IoU và score từ 0,30 đến 0,90 cách 0,05. Với precision tối thiểu 98%, ưu tiên số giữ trong tập kiểm tay, tiếp đến tổng số giữ rồi đến ngưỡng lớn hơn. Cặp (0,70, 0,70) và mặc định (0,60, 0,55) đều giữ 43/60 với precision 100%, giữ 429/640 trước khử trùng. Cả hai chọn α = 0,30 và Recall đêm 96,67%, chênh 0 điểm. Giữ mặc định vì 60 mẫu dùng để chọn ngưỡng chưa chứng minh lợi ích trên dữ liệu mới.

## ST2 — Tuyển mẫu khó

Chạy python -m stretch.hard_mining. Từ 721 mẫu sau lọc và DR, lấy 360 mẫu mỗi nhánh. Khoảng cách trung bình tới 0,5 giảm từ 0,2902 với chọn ngẫu nhiên không hoàn lại (seed 42) xuống 0,1727 với mẫu khó. Tổng trọng số vẫn là 684 và ngưỡng là 0,50.

| α | Recall đêm ngẫu nhiên | Recall đêm mẫu khó | Recall ngày ngẫu nhiên | Recall ngày mẫu khó |
|---|---:|---:|---:|---:|
| 0 | 61,67% | 61,67% | 96,11% | 96,11% |
| 0,10 | 95% | 93,33% | 94,44% | 94,44% |
| 0,20 | 95% | 95% | 94,44% | 94,44% |
| 0,30 | 96,67% | 96,67% | 92,78% | 92,78% |
| 0,45 | 98,33% | 98,33% | 91,67% | 92,22% |
| 0,65 | 98,33% | 98,33% | 91,11% | 91,11% |
| 0,85 | 100% | 100% | 86,67% | 88,89% |

Tại 0,45 cả hai đạt sàn F1 ngày (92,70% và 92,74%), chỉ mẫu khó vượt sàn Recall ngày 92,11%. Do đó nhánh ngẫu nhiên chọn 0,30 và mẫu khó chọn 0,45, tăng 1,67 điểm Recall đêm, tương ứng thêm một ca dương tính. Cần lặp nhiều seed trước khi kết luận lợi ích ổn định.

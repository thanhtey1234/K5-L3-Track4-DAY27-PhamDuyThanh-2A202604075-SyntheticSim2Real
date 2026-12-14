# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604075
- **Họ và tên:** Phạm Duy Thành
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Các dự đoán được ghi trước khi chạy thí nghiệm.

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall tăng ảo vì các khung cùng cảnh có nền và vị trí vật gần giống nhau. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm tăng nhờ thêm ca hiếm nhưng nhiễu nhãn có thể làm giảm Recall ngày. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Chỉ có 24 khung độc lập tối đa dù có 360 lượt. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp log sẽ cho Recall đêm tốt hơn vì giữ được tín hiệu phân lớp. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | F1 ngày giảm nếu báo nhầm tăng khiến precision giảm. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

Ở ngưỡng 0,50, khi tách theo cảnh, Recall ngày quang đạt 96,11%, đêm mưa 61,67%, macro 87,78%. Recall chung 89,54% dễ gây chủ quan vì riêng ngày quang đã chiếm 360/612 khung. Đêm mưa chỉ phát hiện 37/60 ca dương tính.

Khi chia theo khung, 432/432 khung kiểm định thuộc 216 cảnh đã gặp trong huấn luyện. Các khung liền nhau có nền giống nhau nên mô hình có thể tận dụng dấu hiệu riêng của cảnh. Recall đêm lên 90,91%, chênh +29,24 điểm phần trăm. Hai tập kiểm định khác cả thành phần và kích thước nên đây là chênh lệch quan sát được. Cả bản chia chuẩn và hàm chia theo nhóm đều có 0 cảnh chung.

![So sánh hai cách chia](../results/fig_cp1_slices.png)

## 3. Phễu làm sạch và cỡ mẫu hiệu dụng (CP2–CP3)

| Bước | Loại | Còn |
|---|---:|---:|
| Ban đầu | 0 | 640 |
| Thiếu vật | 70 | 570 |
| IoU thấp | 70 | 500 |
| Vật ma | 71 | 429 |
| Gần trùng kiểm định | 23 | 406 |
| Gần trùng nội bộ | 92 | 314 |
| Chọn theo bất định và hạn mức lớp | 174 | 140 |

Trên 60 mẫu kiểm tay, cả 43 mẫu giữ lại đều sạch và cả 17 mẫu lỗi bị loại. Precision và Recall loại lỗi đều đạt 100% trên tập con này. CP5 dùng cả 314 mẫu sạch cùng 407 mẫu mô phỏng đã hiệu chỉnh. Hạn mức 140 thuộc thí nghiệm tuyển chọn riêng.

Dữ liệu thực có 672 khung khác và 12 khung đêm mưa. Lặp ×15 tạo 852 lượt nhưng trọng số lớn bị bình phương trong mẫu số Kish. ESS = 852² / (672 + 12 × 15²) = 215,27 so với 852 nếu các mẫu mới độc lập và đồng trọng số. Recall đêm khi lặp đạt 88,33%, vẫn dưới mức 96,67% của cách trộn đã lọc.

![Phễu tuyển chọn](../results/fig_cp3_funnel.png)

## 4. Khoảng cách Sim-to-Real (CP4)

Loại 9 khung có giá trị không hữu hạn và 4 khung có biên độ bất thường khỏi 420 khung. Log thật cho dropout_p = 0,172768 và mean_l2_gap = 9,292301. Chỉ dùng tín hiệu còn hoạt động để tính trung bình và độ lệch chuẩn từng kênh, tránh tính ảnh hưởng của dropout hai lần khi đặt lại phần tử về 0.

| Nguồn | Recall đêm mưa | Recall ngày | F1 ngày |
|---|---:|---:|---:|
| real_only | 61,67% | 96,11% | 95,84% |
| raw_sim | 75,00% | 61,11% | 62,15% |
| wide_dr | 80,00% | 94,44% | 94,97% |
| targeted_dr | 96,67% | 93,33% | 93,59% |

Mô phỏng thô lệch thang đo và thiếu mất tín hiệu, khiến biên quyết định dịch mạnh và làm hại nhóm ngày. Nhiễu rộng làm rớt 78% tín hiệu, hệ số co giãn có thể âm nên dấu hiệu phân lớp dễ mất. Căn chỉnh theo log tăng Recall đêm thêm 16,67 điểm so với nhiễu rộng, đổi lại mất 1,11 điểm Recall ngày.

![So sánh mô phỏng](../results/fig_cp4_sim_dr.png)

## 5. Quyết định trộn và bàn giao det-v2 (CP5)

Giữ tổng trọng số bằng 684. Tại ngưỡng 0,50, F1 ngày phải đạt ít nhất 0,918449 và Recall ngày ít nhất 0,921111. Chọn α* = 0,30 vì Recall đêm cao nhất trong các tỷ lệ hợp lệ. Ở α = 0,45, F1 ngày 0,921348 vẫn đạt nhưng Recall 0,911111 đã thấp hơn sàn. Hai tỷ lệ 0,65 và 0,85 vi phạm cả hai điều kiện.

| Phương án | Recall đêm | F1 ngày |
|---|---:|---:|
| v1 | 61,67% | 95,84% |
| Trộn thô 30% | 60,00% | 77,60% |
| Lọc và Targeted DR 30% | 96,67% | 92,74% |

Đường chấm trên tập lẫn ảnh sinh tăng từ 95,52% tại α = 0,30 lên 99,25% tại 0,85. Cùng nguồn sinh có thể lặp lại đặc trưng huấn luyện. Ngay cả Recall đêm thật cũng đạt 100% ở 0,85, nhưng F1 ngày chỉ còn 86,50%. Chọn theo một đường Recall sẽ bỏ qua tổn thất đó.

![Đường trộn](../results/fig_cp5_mixing.png)

Sau hiệu chuẩn, ngưỡng 0,60 cho FPR ngày 3,33%, precision ngày 96,43%, F1 ngày 93,10%, Recall đêm 95% và F1 đêm 97,44%. ECE của xác suất là 0,034552. Với ngưỡng này Recall ngày còn 90%, dưới sàn ban đầu vì bước hiệu chuẩn chỉ ràng buộc FPR. Chỉ bàn giao để thử nghiệm.

### Bốn lỗi đã sửa

- B1 trong optimism_gap đảo phép trừ khiến mức thổi phồng mang dấu âm.
- B2 trong box_area nhân trực tiếp hai cạnh có thể cho diện tích âm hoặc dương giả khi hộp đảo chiều. Chặn từng cạnh ở 0 trước khi nhân.
- B3 trong channel_mean_std dùng chung thống kê toàn ma trận khiến kênh mạnh lấn át kênh yếu. Tính theo trục 0 và chặn độ lệch chuẩn ở 1e-6.
- B4 trong expected_calibration_error lấy trung bình đều khiến khoảng ít mẫu có ảnh hưởng quá lớn. Mỗi khoảng được nhân với tỷ lệ mẫu của nó.

### Thử thách mở

build_v2_recipe cân bằng tổng trọng số hai lớp tổng hợp, quét tỷ lệ và ngưỡng trên kiểm định thật, giữ F1 ngày trong 2 điểm phần trăm so với v1. Hàm chọn theo F1 đêm + 0,4 × F1 ngày − 0,6 × ECE. Các hệ số là lựa chọn thực nghiệm. Kết quả trên P1 và P2 chưa xác nhận khả năng tổng quát trên E1–E5.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. Đúng chiều. Rò rỉ toàn bộ khung kiểm định đi kèm mức tăng 29,24 điểm Recall đêm.
2. Đúng một phần. Recall ngày giảm còn 82,78% và đêm cũng giảm 1,67 điểm. Đối chứng trộn cả gen chưa lọc và sim thô nên chưa thể quy hết tổn thất cho nhãn gen.
3. Đúng về cơ chế. Đề minh họa 24 khung, gói này có 12. Lặp lại chỉ tăng ảnh hưởng của cùng cảnh, ESS toàn tập còn 215,27.
4. Đúng. Giữ phân phối tín hiệu gần log thật cho Recall đêm 96,67% so với 80% khi nhiễu quá rộng.
5. Đúng. Ở 85%, F1 ngày mất 9,34 điểm. Recall còn 87,22% và precision suy ra từ F1 và Recall khoảng 85,79%, nên cả bỏ sót lẫn báo nhầm đều đáng chú ý.

Ngày 28 cần chọn lại ngưỡng thỏa đồng thời hai sàn ban ngày và FPR ≤ 5%, rồi khóa cấu hình trước khi phát lại log độc lập theo cảnh. So sánh v1 và v2 trên cùng tuyến đường, đo bỏ sót người đi bộ đêm mưa, phanh nhầm mỗi km và khoảng cách dừng trong mô phỏng vòng kín. Giữ v1 nếu v2 vi phạm sàn hoặc tăng số tình huống nguy hiểm.

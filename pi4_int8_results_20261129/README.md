# FP32, dynamic-range và INT8 toàn phần trên Raspberry Pi 4

## Kết quả trên 1.561 ảnh kiểm tra

| Mô hình | Biến thể | Tệp TFLite (byte) | IoU macro | Dice macro | Invoke TB (ms) | Invoke P95 (ms) | I/O + invoke TB (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Fast-SCNN | FP32 | 2.149.928 | 0,47094 | 0,59270 | 14,685 | 14,899 | 15,490 |
| Fast-SCNN | DR | 648.528 | 0,47049 | 0,59226 | 18,010 | 18,605 | 18,843 |
| Fast-SCNN | INT8 toàn phần | 722.408 | 0,46947 | 0,59109 | 8,145 | 8,236 | 10,899 |
| ENet | FP32 | 624.412 | 0,41947 | 0,54718 | 48,836 | 49,675 | 49,877 |
| ENet | DR | 203.912 | 0,41950 | 0,54720 | 48,997 | 49,389 | 50,043 |
| ENet | INT8 toàn phần | 217.392 | 0,34248 | 0,46795 | 95,523 | 96,526 | 98,613 |

- **Fast-SCNN**. So với FP32 cùng lần chạy, INT8 toàn phần giảm 66,40% dung lượng tệp. Độ trễ invoke trung bình giảm 44,53%. IoU macro giảm 0,147 điểm phần trăm.
- **ENet**. So với FP32 cùng lần chạy, INT8 toàn phần giảm 65,18% dung lượng tệp. Độ trễ invoke trung bình tăng 95,60%. IoU macro giảm 7,699 điểm phần trăm.

## Độ phân giải của đầu vào INT8

- **Fast-SCNN**: scale đầu vào 0,003922, zero point -128. Khoảng [0,1] ánh xạ vào các mã từ -128 đến 127 (256 mức có thể biểu diễn).
- **ENet**: scale đầu vào 0,152014, zero point -6. Khoảng [0,1] ánh xạ vào các mã từ -6 đến 1 (8 mức có thể biểu diễn).

Các mức trên tính từ tham số scale và zero point trong tệp TFLite và khoảng giá trị ảnh sau tiền xử lý. Để định lượng ảnh hưởng riêng của độ phân giải đầu vào lên IoU, cần thay đổi yếu tố này trong một thí nghiệm đối chứng riêng.

## Điều kiện đo

- Lượt đo bắt đầu 2026-11-29T02:29:42+07:00 trên Raspberry Pi 4 Model B Rev 1.5, CPU Cortex-A72, runtime ai-edge-litert 2.4.1, bốn luồng. Thứ tự chạy: fast_fp32, fast_dynamic, enet_fp32, enet_dynamic, fast_full_int8, enet_full_int8.
- Lượt đầu bị gián đoạn khi Pi khởi động lại. Toàn bộ sáu hàng trong bảng lấy từ lượt chạy lại sau đó.
- Hai checkpoint được xuất thành FP32, DR và INT8 toàn phần. Hai bản INT8 dùng cùng 200 ảnh train để hiệu chuẩn, seed chọn mẫu 42. Đầu vào và đầu ra INT8, đồ thị được kiểm tra sau khi xuất. Danh sách ảnh và hash có trong manifest.
- Ảnh RGB 256 × 256, ngưỡng foreground p > 0,5 sau khi đưa đầu ra INT8 về giá trị thực. IoU và Dice macro là trung bình đều theo ảnh trên toàn tập test.
- Đo riêng tốc độ trên cùng 50 ảnh cố định: 20 lượt làm nóng và 3 lượt đo mỗi ảnh, tổng 150 lần đo cho mỗi cấu hình. P95 tính trên các lần gọi invoke. Cột I/O + invoke bao gồm chuẩn bị và chép tensor, gọi mô hình, lấy và kiểm tra đầu ra. Dữ liệu đầu vào đã được giải mã và resize.
- Các chênh lệch mô tả lần chạy trên thiết bị này. Thứ tự chạy và nhiệt độ có thể ảnh hưởng thời gian. Chưa có phép đo riêng từng toán tử, camera/video, RAM hoặc năng lượng.

## Nhiệt độ và cờ hệ thống trên Pi

| Cấu hình | Nhiệt trước | Nhiệt sau | Cờ trước | Cờ sau |
|---|---|---|---|---|
| fast_fp32 | temp=36.5'C | temp=55.0'C | throttled=0x0 | throttled=0x0 |
| fast_dynamic | temp=53.5'C | temp=58.9'C | throttled=0x0 | throttled=0x0 |
| enet_fp32 | temp=58.4'C | temp=66.7'C | throttled=0x0 | throttled=0x0 |
| enet_dynamic | temp=64.7'C | temp=70.6'C | throttled=0x0 | throttled=0x0 |
| fast_full_int8 | temp=69.1'C | temp=69.1'C | throttled=0x0 | throttled=0x0 |
| enet_full_int8 | temp=67.6'C | temp=66.7'C | throttled=0x0 | throttled=0x0 |

## Tệp đối chiếu

- [Bảng sáu cấu hình, đủ độ chính xác](so_sanh_6_cau_hinh.csv) và [bảng gốc từ Pi](results_pi/summary.csv).
- [Điểm từng ảnh](results_pi/per_image.csv), [các lần đo độ trễ](results_pi/benchmark.csv) và [chênh lệch ghép cặp](results_pi/paired_delta.csv).
- [Thông tin thiết bị](results_pi/environment.json), [manifest mô hình và hiệu chuẩn](results_pi/manifest.json) và [kiểm tra đồ thị INT8](int8_audit.json).
- [Hình đối chiếu](results_pi/figures/) và [danh sách ảnh được chọn](results_pi/selected_samples.csv).
- [Sáu mô hình TFLite đã đo](models/), [danh mục 1.561 ảnh và hash](samples.csv), [nhật ký xuất mô hình](export.log) và [nhật ký chạy trên Pi](run.log).
- [Mã đo](methods/review_experiment.py) và [mã lập bảng](methods/summarize.py). Sau khi ghi xong các mô hình, tiến trình TensorFlow trên Windows kết thúc trước khi ghi manifest. [Mã phục hồi](methods/manifest_from_exports.py) đối chiếu checkpoint, bốn mô hình đối chứng, mẫu test và kết quả kiểm tra FP32, sau đó ghi danh sách hiệu chuẩn và hash của hai tệp INT8 đã kiểm tra.

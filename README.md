# Phân vùng bệnh cây trồng trên Raspberry Pi 4

Dự án so sánh Fast-SCNN và ENet trong bài toán khoanh vùng bệnh trên ảnh cây trồng. Với mỗi ảnh PlantSeg, mô hình tạo một mặt nạ đánh dấu các điểm ảnh dự đoán là vùng bệnh. Nhóm dùng cùng một tập kiểm tra để đo độ khớp giữa mặt nạ dự đoán và nhãn, dung lượng mô hình và thời gian suy luận trên CPU của Raspberry Pi 4.

Trong sáu cấu hình đã đo, **Fast-SCNN INT8 toàn phần** chạy nhanh nhất trên Pi 4. So với FP32 của cùng mô hình, độ trễ gọi mô hình giảm 44,53% (14,685 → 8,145 ms/ảnh), dung lượng tệp giảm 66,40% và IoU macro giảm 0,147 điểm phần trăm. Với **ENet**, INT8 toàn phần làm độ trễ tăng 95,60% và IoU macro giảm 7,699 điểm phần trăm. ENet dạng dynamic-range giữ IoU gần FP32 và có tệp nhỏ nhất trong sáu cấu hình.

## Kết quả đánh giá Raspberry Pi 4

Ngày 29/11/2026, nhóm chạy cả sáu cấu hình trên CPU của cùng một Raspberry Pi 4 Model B Rev 1.5 với Debian 13.7, Python 3.13.5 và `ai-edge-litert` 2.4.1. IoU và Dice là trung bình theo ảnh cho vùng bệnh trên **1.561 ảnh test**, với ảnh đầu vào 256 × 256 và ngưỡng dự đoán `p > 0,5`.

| Mô hình | Biến thể | Tệp TFLite (byte) | IoU macro | Dice macro | Invoke TB (ms) | Invoke P95 (ms) | I/O + invoke TB (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Fast-SCNN | FP32 | 2.149.928 | 0,47094 | 0,59270 | 14,685 | 14,899 | 15,490 |
| Fast-SCNN | DR | 648.528 | 0,47049 | 0,59226 | 18,010 | 18,605 | 18,843 |
| Fast-SCNN | INT8 toàn phần | 722.408 | 0,46947 | 0,59109 | 8,145 | 8,236 | 10,899 |
| ENet | FP32 | 624.412 | 0,41947 | 0,54718 | 48,836 | 49,675 | 49,877 |
| ENet | DR | 203.912 | 0,41950 | 0,54720 | 48,997 | 49,389 | 50,043 |
| ENet | INT8 toàn phần | 217.392 | 0,34248 | 0,46795 | 95,523 | 96,526 | 98,613 |

DR (lượng tử hóa dải động) giữ đầu vào và đầu ra `float32`. Hai bản INT8 toàn phần dùng cùng **200 ảnh từ tập train** để hiệu chuẩn (seed chọn mẫu 42). Tệp TFLite của cả hai có đầu vào/ra INT8 và chỉ chứa tensor INT8 hoặc INT32. [Kết quả kiểm tra đồ thị](pi4_int8_results_20261129/int8_audit.json).

Mỗi cấu hình dùng bốn luồng, làm nóng 20 lượt rồi đo ba lần trên cùng 50 ảnh cố định. TB và P95 lần lượt là trung bình và phân vị 95 của 150 lần gọi `invoke()`. Cột cuối tính thêm thời gian chuẩn bị, chép và đọc tensor. Ảnh đã được giải mã và đổi kích thước trước khi bấm giờ. Phạm vi đo là suy luận ảnh tĩnh trên một thiết bị.

**Đối chiếu số liệu:** [bảng CSV đầy đủ](pi4_int8_results_20261129/so_sanh_6_cau_hinh.csv) · [9.366 kết quả theo ảnh](pi4_int8_results_20261129/results_pi/per_image.csv) · [900 lượt đo độ trễ](pi4_int8_results_20261129/results_pi/benchmark.csv) · [báo cáo, môi trường và sáu tệp mô hình](pi4_int8_results_20261129/).

## Nội dung repository

- [models/](models/): mã kiến trúc và checkpoint Keras của Fast-SCNN và ENet
- splits/: danh sách train/validation/test dùng trong dự án
- prepare_plantseg_binary.py, tf_dataset.py, train.py: chuẩn bị dữ liệu và mã huấn luyện
- evaluate.py, infer_image.py, infer_folder.py: đánh giá và suy luận hiện có
- [review_experiment.py](review_experiment.py): xuất các mô hình và đánh giá FP32, DR, INT8 toàn phần trên cùng dữ liệu.
- [pi4_int8_results_20261129/](pi4_int8_results_20261129/): kết quả sáu cấu hình trong bảng trên.
- [revision_results/](revision_results/): kết quả lần đo trước với bốn cấu hình FP32 và DR.

Lệnh `prepare` đọc hai checkpoint có sẵn trong repo, `models/final_model_fast.keras` và `models/final_model_enet.keras`, rồi xuất các bản TFLite dùng để so sánh. Mã SHA-256 của từng checkpoint, từng bản TFLite và danh sách ảnh hiệu chuẩn có trong [manifest của lần đo sáu cấu hình](pi4_int8_results_20261129/results_pi/manifest.json).

## Dataset và giấy phép

Dùng PlantSeg v7 từ [Zenodo](https://zenodo.org/records/17719108), DOI 10.5281/zenodo.17719108. Bộ dữ liệu có 7.774 ảnh và mask. Split trong bản sao được đánh giá gồm 5.367 train, 846 validation và 1.561 test. Hãy kiểm tra license và attribution theo từng dòng trong Metadata.csv; các ảnh/mask dataset không thuộc giấy phép MIT của mã nguồn.

Cấu trúc sau khi giải nén archive:

    raw/plantseg_raw/
      images/
      annotations/
      Metadata.csv

Tiền xử lý:

    python prepare_plantseg_binary.py

## Môi trường và chạy đánh giá

Môi trường export trên máy tính đã dùng Python 3.11.18 và TensorFlow 2.16.2. Pi dùng Debian 13.7, Python 3.13.5, NumPy 2.5.5 và ai-edge-litert 2.4.1. Đây là cấu hình của lần đánh giá này; không phải bằng chứng về môi trường huấn luyện ban đầu.

Sau bước tiền xử lý, chạy từ thư mục gốc của repo trong PowerShell:

    $env:TF_USE_LEGACY_KERAS = "1"
    python review_experiment.py prepare --repo . --data-root processed_binary --bundle bundle_6_configs --full-int8 --calibration 200 --seed 42

Chuyển script và bundle vào Pi, cài runtime trong virtual environment:

    python3 -m venv ~/seg-env
    source ~/seg-env/bin/activate
    python -m pip install ai-edge-litert==2.4.1 numpy==2.5.5 Pillow==13.0

Chạy kiểm tra khói 10 ảnh (không dùng số này trong báo cáo):

    python review_experiment.py eval --bundle bundle_6_configs --output smoke_6_configs --include-full-int8 --limit 10

Chạy đánh giá đầy đủ:

    python review_experiment.py eval --bundle bundle_6_configs --output results_6_configs --include-full-int8 --threads 4 --warmup 20 --repeats 3 --bench-images 50

Script lưu điểm theo ảnh, thời gian từng lượt đo, manifest, thông tin thiết bị và hình minh họa trong thư mục kết quả. Để đối chiếu trực tiếp các tệp TFLite đã dùng trong bài, xem [sáu mô hình đã đo](pi4_int8_results_20261129/models/).

## Huấn luyện mô hình

Theo xác nhận của nhóm, Fast-SCNN và ENet được huấn luyện trên GPU **NVIDIA RTX 3090**. Bảng dưới dùng cột `val_iou_score` trong nhật ký từng mô hình để xác định epoch có IoU cao nhất trên tập xác thực.

| Mô hình | Tổng số epoch | IoU xác thực cao nhất | Epoch đạt đỉnh (đếm từ 1) | Nhật ký gốc |
|---|---:|---:|---:|---|
| Fast-SCNN | 58 | 0,4668 | 48 | [CSV Fast-SCNN](training_logs/fast_scnn/train_log.csv) |
| ENet | 26 | 0,4105 | 16 | [CSV ENet](training_logs/enet/train_log.csv) |

Cột `epoch` trong CSV bắt đầu từ 0. Để đối chiếu hai giá trị trong bảng, xem dòng có `epoch=47` của Fast-SCNN và `epoch=15` của ENet. Các chỉ số IoU ở mục Raspberry Pi 4 được đo riêng trên tập kiểm tra.

Khi đối chiếu trọng số của hai checkpoint dùng để xuất TFLite với tệp `best.keras` tương ứng, toàn bộ 152 tensor trọng số của Fast-SCNN và 200 tensor của ENet đều trùng khớp. Hồ sơ hiện có chưa xác định được seed huấn luyện của hai mô hình.

Xem [điều kiện đo và hướng dẫn đọc kết quả](pi4_int8_results_20261129/README.md) để đối chiếu IoU, Dice và độ trễ.

## Tác giả

| MSSV | Họ và tên | GitHub |
|---|---|---|
| A50757 | Phạm Thùy Dương | [@pduonng29](https://github.com/pduonng29) |
| A51067 | Đỗ Đình Vinh | [@ddinhvinh](https://github.com/ddinhvinh) |
| A49612 | Hà Phạm Mai Linh | [@hpmlinh26](https://github.com/hpmlinh26) |

GVHD: ThS. Ngô Mạnh Cường — Khoa Công nghệ Thông tin, Trường Đại học Thăng Long.

## License

Mã nguồn được phát hành theo [MIT License](LICENSE). Với bốn hình minh họa từ PlantSeg, xem [nguồn và giấy phép theo từng ảnh](revision_results/image_credits.csv).

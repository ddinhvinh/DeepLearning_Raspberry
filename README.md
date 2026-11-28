# Phân vùng bệnh cây trồng trên Raspberry Pi 4

Dự án so sánh Fast-SCNN và ENet trong bài toán khoanh vùng bệnh trên ảnh cây trồng. Với mỗi ảnh PlantSeg, mô hình tạo một mặt nạ đánh dấu các điểm ảnh dự đoán là vùng bệnh. Nhóm dùng cùng một tập kiểm tra để đo độ khớp giữa mặt nạ dự đoán và nhãn, dung lượng mô hình và thời gian suy luận trên CPU của Raspberry Pi 4.

Trong bốn cấu hình đã đo, Fast-SCNN FP32 đạt IoU cao nhất (0,4709) và thời gian suy luận trung bình ngắn nhất (14,48 ms/ảnh). Bản Fast-SCNN dynamic-range giảm 69,83% dung lượng tệp, đạt IoU 0,4705 và mất 17,86 ms/ảnh.

## Kết quả đánh giá Raspberry Pi 4

Đánh giá mới chạy trên Raspberry Pi 4 Model B Rev 1.5, Debian 13.7, Python 3.13.5 và ai-edge-litert 2.4.1. Chất lượng được tính trên toàn bộ 1.561 ảnh test. Bảng dưới báo cáo IoU/Dice macro theo ảnh; thời gian là invoke của mô hình, không phải tốc độ video đầu-cuối.

| Mô hình | Biến thể | IoU macro | Dice macro | Kích thước (byte) | Mean invoke (ms) | P95 (ms) | Invoke FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| Fast-SCNN | FP32 | 0.470941 | 0.592699 | 2,149,928 | 14.483 | 14.705 | 69.05 |
| Fast-SCNN | Dynamic-range | 0.470489 | 0.592262 | 648,528 | 17.859 | 18.624 | 55.99 |
| ENet | FP32 | 0.419470 | 0.547181 | 624,412 | 51.595 | 51.962 | 19.38 |
| ENet | Dynamic-range | 0.419498 | 0.547200 | 203,912 | 51.560 | 51.909 | 19.39 |

Dynamic-range giảm dung lượng file 69.83% với Fast-SCNN và 67.34% với ENet. Bốn biến thể dùng cùng split, tiền xử lý và ngưỡng p > 0.5. Dynamic-range vẫn dùng input/output float32; đây không phải full-integer INT8. FPS được tính từ mean invoke latency; benchmark dùng 50 ảnh cố định, 20 lượt warm-up, 3 lần lặp và 4 luồng. Đo thời gian không gồm giải mã ảnh, resize ảnh gốc, camera, hiển thị hoặc xử lý video.

Đây là một lần chạy trên một Pi. Thí nghiệm không đo RAM, công suất hay năng lượng, và không xác nhận FPS video hoặc hoạt động camera thời gian thực. Nhiệt độ ghi nhận 54.0°C trước và 76.9°C sau; cờ throttling là 0x0.

Bảng số liệu, thông tin môi trường và bốn hình so sánh dự đoán với nhãn nằm trong [thư mục kết quả](revision_results/).

## Nội dung repository

- [models/](models/): mã kiến trúc và checkpoint Keras của Fast-SCNN và ENet
- splits/: danh sách train/validation/test dùng trong dự án
- prepare_plantseg_binary.py, tf_dataset.py, train.py: chuẩn bị dữ liệu và mã huấn luyện
- evaluate.py, infer_image.py, infer_folder.py: đánh giá và suy luận hiện có
- review_experiment.py: đóng gói test cache/checkpoint và đánh giá paired FP32/dynamic-range
- revision_results/: CSV, JSON và hình của đánh giá mới

Lệnh `prepare` đọc hai checkpoint có sẵn trong repo, `models/final_model_fast.keras` và `models/final_model_enet.keras`, rồi xuất các bản TFLite dùng để so sánh. Mã SHA-256 của từng checkpoint và mô hình đã xuất có trong [manifest.json](revision_results/manifest.json).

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
    python review_experiment.py prepare --repo . --data-root processed_binary --bundle revision_bundle_v10

Chuyển script và bundle vào Pi, cài runtime trong virtual environment:

    python3 -m venv ~/seg-env
    source ~/seg-env/bin/activate
    python -m pip install ai-edge-litert==2.4.1 numpy==2.5.5 Pillow==13.0

Chạy kiểm tra khói 10 ảnh (không dùng số này trong báo cáo):

    python review_experiment.py eval --bundle revision_bundle_v10 --output smoke --limit 10

Chạy đánh giá đầy đủ:

    python review_experiment.py eval --bundle revision_bundle_v10 --output results_pi --threads 4 --warmup 20 --repeats 3 --bench-images 50

Script xuất summary.csv, paired_delta.csv, per_image.csv, benchmark.csv, selected_samples.csv, environment.json, manifest.json và các hình mẫu. Không đưa bundle 1 GB hoặc toàn bộ dataset lên GitHub; dùng Zenodo cho dataset và giữ bundle/checkpoint ngoài source repository.

## Huấn luyện mô hình

Theo xác nhận của nhóm, Fast-SCNN và ENet được huấn luyện trên GPU **NVIDIA RTX 3090**. Bảng dưới dùng cột `val_iou_score` trong nhật ký từng mô hình để xác định epoch có IoU cao nhất trên tập xác thực.

| Mô hình | Tổng số epoch | IoU xác thực cao nhất | Epoch đạt đỉnh (đếm từ 1) | Nhật ký gốc |
|---|---:|---:|---:|---|
| Fast-SCNN | 58 | 0,4668 | 48 | [CSV Fast-SCNN](training_logs/fast_scnn/train_log.csv) |
| ENet | 26 | 0,4105 | 16 | [CSV ENet](training_logs/enet/train_log.csv) |

Cột `epoch` trong CSV bắt đầu từ 0. Để đối chiếu hai giá trị trong bảng, xem dòng có `epoch=47` của Fast-SCNN và `epoch=15` của ENet. Các chỉ số IoU ở mục Raspberry Pi 4 được đo riêng trên tập kiểm tra.

Khi đối chiếu trọng số của hai checkpoint dùng để xuất TFLite với tệp `best.keras` tương ứng, toàn bộ 152 tensor trọng số của Fast-SCNN và 200 tensor của ENet đều trùng khớp. Hồ sơ hiện có chưa xác định được seed huấn luyện của hai mô hình.

Xem [hướng dẫn đọc kết quả](revision_results/README.md) để biết cách tính IoU, Dice và độ trễ.

## Tác giả

| MSSV | Họ và tên | GitHub |
|---|---|---|
| A50757 | Phạm Thùy Dương | [@pduonng29](https://github.com/pduonng29) |
| A51067 | Đỗ Đình Vinh | [@ddinhvinh](https://github.com/ddinhvinh) |
| A49612 | Hà Phạm Mai Linh | [@hpmlinh26](https://github.com/hpmlinh26) |

GVHD: ThS. Ngô Mạnh Cường — Khoa Công nghệ Thông tin, Trường Đại học Thăng Long.

## License

Mã nguồn được phát hành theo [MIT License](LICENSE). PlantSeg và các hình dựa trên ảnh PlantSeg có license/attribution riêng.

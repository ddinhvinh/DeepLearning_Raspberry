# Phân vùng bệnh cây trồng trên Raspberry Pi 4

Repository chứa mã nguồn Fast-SCNN và ENet cho phân vùng nhị phân vùng bệnh cây trồng, cùng một quy trình đánh giá TFLite trên Raspberry Pi 4. Nghiên cứu này đánh giá các checkpoint hiện có; không đề xuất kiến trúc mạng mới.

> **Lưu ý về bản thảo:** `paper.tex` và `references.bib` được giữ nguyên theo yêu cầu. Bản thảo vẫn có số liệu và mô tả cũ; chưa được đồng bộ với lần đánh giá mới. Xem [AMENDMENTS.md](revision_results/AMENDMENTS.md) và [DOI_REVIEW.md](revision_results/DOI_REVIEW.md) trước khi sử dụng nội dung trong bài báo.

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

CSV, manifest, thông tin môi trường và bốn mẫu trực quan nằm trong [revision_results/](revision_results/). Checkpoint gốc và dữ liệu PlantSeg không được lưu trong Git.

## Nội dung repository

- models/: mã định nghĩa kiến trúc Fast-SCNN và ENet
- splits/: danh sách train/validation/test dùng trong dự án
- prepare_plantseg_binary.py, tf_dataset.py, train.py: chuẩn bị dữ liệu và mã huấn luyện
- evaluate.py, infer_image.py, infer_folder.py: đánh giá và suy luận hiện có
- review_experiment.py: đóng gói test cache/checkpoint và đánh giá paired FP32/dynamic-range
- paper.tex, references.bib: bản thảo/bibliography gốc được giữ nguyên; tài liệu đề xuất sửa nằm trong revision_results/
- revision_results/: CSV, JSON và hình của đánh giá mới

Các file checkpoint cần để chạy prepare không được lưu trong Git. Tên mong đợi: models/final_model_fast.keras và models/final_model_enet.keras. Kết quả đã công bố trong revision_results/ chỉ áp dụng cho checkpoint hashes ghi ở manifest.json.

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

Trên máy tính, sau khi đặt checkpoint và processed_binary vào các đường dẫn nêu trên:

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

Các lệnh train.py trong repository là cấu hình mã nguồn, không phải log chứng minh checkpoint đã dùng đúng các tham số đó. Log huấn luyện gốc không có trong repository, vì vậy số epoch thực tế, seed, môi trường và phần cứng huấn luyện chưa được xác minh. Không dùng seed 42 của script đánh giá làm seed huấn luyện.

Xem paper.tex và revision_results/README.md để biết phạm vi, định nghĩa metric và các giới hạn của kết quả.

## Tác giả

| MSSV | Họ và tên | GitHub |
|---|---|---|
| A50757 | Phạm Thùy Dương | [@pduonng29](https://github.com/pduonng29) |
| A51067 | Đỗ Đình Vinh | [@ddinhvinh](https://github.com/ddinhvinh) |
| A49612 | Hà Phạm Mai Linh | [@hpmlinh26](https://github.com/hpmlinh26) |

GVHD: ThS. Ngô Mạnh Cường — Khoa Công nghệ Thông tin, Trường Đại học Thăng Long.

## License

Mã nguồn được phát hành theo [MIT License](LICENSE). PlantSeg và các hình dựa trên ảnh PlantSeg có license/attribution riêng.

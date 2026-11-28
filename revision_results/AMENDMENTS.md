# AMENDMENTS — bản đề xuất hoàn chỉnh theo kết quả thí nghiệm Raspberry Pi 4

**Phạm vi:** Đây là nội dung đề xuất riêng để tác giả dùng khi sửa bản thảo và chuẩn bị thư phản hồi. Không sửa paper.tex hoặc file bài báo. Số liệu lấy từ lần chạy toàn bộ tập test trên Pi và hồ sơ trong thư mục results_pi/. Những dữ kiện không có bằng chứng gốc được đánh dấu để nhóm xác minh, không điền bằng suy đoán.

## 1. Tóm tắt cấu hình và bằng chứng

| Hạng mục | Đã xác nhận |
|---|---|
| Mã nguồn | DeepLearning_Raspberry, commit 7da261e5e64a35f8cd7aa04527d9e4da3cf61b52 |
| Tập đánh giá | 1.561 ảnh test; SHA-256 danh sách split cbc670ce86dc2667b277d181092e3c4bdb42f6de4102cfaedd6f625f4bcd273 |
| Số tham số | Fast-SCNN: 552.113 tổng, 539.569 trainable, 12.544 non-trainable; ENet: 152.128 tổng, 149.696 trainable |
| Thiết bị | Raspberry Pi 4 Model B Rev 1.5; Cortex-A72, ARM64, 4 nhân |
| Hệ điều hành/runtime | Debian GNU/Linux 13.7; Python 3.13.5; ai-edge-litert 2.4.1; NumPy 2.5.5 |
| Benchmark | 4 luồng, 20 warm-up, 50 ảnh × 3 lượt cho mỗi mô hình/biến thể (150 mẫu thời gian mỗi hàng) |
| Biến thể | 4 TFLite hiện tại: Fast-SCNN FP32/dynamic-range và ENet FP32/dynamic-range |
| Kiểu lượng tử | Dynamic-range PTQ; input/output float32. Không phải full-integer INT8 |
| Nhiệt/throttling | Manifest ghi 54,0°C trước và 76,9°C sau; throttled=0x0. Không thấy throttling trong lần chạy này |
| Đối chiếu xuất mô hình | Spot-check FP32 trên Windows so với Keras: sai khác tuyệt đối tối đa 1,70e-6 (Fast-SCNN) và 2,98e-6 (ENet) |
| Phạm vi thời gian | Chất lượng chạy trên đủ 1.561 ảnh. Benchmark chỉ đo 50 ảnh × 3 lượt sau warm-up; không gồm đọc/giải mã ảnh gốc, resize từ ảnh gốc, camera/video hay hiển thị |
| Không đo | RAM, công suất, năng lượng, FPS video đầu-cuối. Không xuất full-integer INT8 cho bảng chính |
| Nguồn dữ liệu | Dùng cache test đã tiền xử lý; nhãn PlantSeg v7 là khai báo của dự án, chưa xác minh lại archive gốc và log huấn luyện trong lần chạy này |

Manifest, metric từng ảnh, benchmark, environment và hình phân tích nằm trong [results_pi/](results_pi/). Không dùng số smoke-test 10 ảnh. Hai mô hình TFLite legacy không đưa vào bảng chính vì provenance checkpoint chưa được xác minh.

## 2. Nội dung thay thế đề xuất cho Abstract

> Nghiên cứu này đánh giá triển khai hai mô hình phân vùng nhị phân Fast-SCNN và ENet trên Raspberry Pi 4 Model B bằng các checkpoint hiện có, không đề xuất kiến trúc mới. Trên cùng tập kiểm tra gồm 1.561 ảnh, kích thước đầu vào 256 × 256 và ngưỡng nhị phân hóa p > 0,5, chúng tôi so sánh TFLite FP32 với lượng tử hóa sau huấn luyện kiểu dynamic-range. IoU foreground trung bình theo ảnh của Fast-SCNN là 0,4709 ở FP32 và 0,4705 ở dynamic-range; ENet lần lượt là 0,4195 và 0,4195. Dung lượng mô hình giảm từ 2.149.928 xuống 648.528 byte đối với Fast-SCNN (69,83%) và từ 624.412 xuống 203.912 byte đối với ENet (67,34%). Trên Pi 4 chạy Debian 13.7 với runtime ai-edge-litert 2.4.1, độ trễ gọi mô hình trung bình là 14,48/17,86 ms cho Fast-SCNN FP32/dynamic-range và 51,59/51,56 ms cho ENet. Đây là thời gian suy luận mô hình trên ảnh tĩnh, không phải FPS video đầu-cuối. Thí nghiệm không đo RAM hoặc công suất; vì vậy chưa xác nhận xử lý camera thời gian thực, tiết kiệm năng lượng hay mức sử dụng bộ nhớ.

Có thể rút gọn cấu hình runtime nếu abstract bị giới hạn từ, nhưng giữ số ảnh, phân biệt latency với video FPS và nêu rõ đại lượng chưa đo.

## 3. Nội dung thay thế đề xuất cho Phương pháp

### 3.1. Mô hình và nhiệm vụ

> Bài toán được biểu diễn bằng mask nhị phân: pixel thuộc vùng bệnh có nhãn 1, các pixel còn lại có nhãn 0. Cả hai mô hình được đánh giá từ checkpoint hiện có. Manifest ghi nhận Fast-SCNN có 552.113 tham số, trong đó 539.569 trainable và 12.544 non-trainable; ENet có 152.128 tham số. Đây là kích thước các mô hình trong repository, không phải số tham số chuẩn của kiến trúc tham chiếu trong bài báo gốc. Bản đồ xác suất được nhị phân hóa bằng điều kiện nghiêm ngặt p > 0,5.

Chỉ mô tả classifier, bottleneck và cấu hình lớp nếu chi tiết đó khớp mã nguồn/checkpoint cụ thể; không bê nguyên mô tả kiến trúc tham chiếu sang mô hình đã sửa đổi.

### 3.2. Huấn luyện và tái lập

> Mã nguồn hiện hành đặt mặc định đầu vào 256 × 256 × 3, batch size 8, Adam với learning rate 0,001, tối đa 50 epoch và loss kết hợp BCE/Dice theo tỷ lệ 0,5/0,5. EarlyStopping và ModelCheckpoint theo dõi val_iou_score ở chế độ cực đại với patience 10; ReduceLROnPlateau theo dõi cùng chỉ số với patience 4, factor 0,5 và min learning rate 10⁻⁶. Mã tiền xử lý resize ảnh bilinear, resize mask nearest, đưa ảnh về [0,1], nhị phân hóa mask theo pixel >127 và tăng cường lật ngang/dọc cùng thay đổi độ sáng trên tập train. Đây là cấu hình mặc định trong mã, không chứng minh chính xác cấu hình đã dùng để tạo checkpoint đang đánh giá.

Repository không có log huấn luyện gốc đủ để xác nhận số epoch thực chạy, seed huấn luyện, phiên bản môi trường huấn luyện hoặc máy/GPU. Xóa khẳng định về RTX 3090 và thông số lịch sử nếu nhóm không cung cấp log có thể kiểm tra. Seed 42 của script đánh giá chỉ dùng để chọn ảnh benchmark/calibration, không phải seed huấn luyện cũ. Đối chiếu archive PlantSeg và split gốc trước khi khẳng định provenance dữ liệu.

### 3.3. Chuyển đổi và đo lường

> Mỗi checkpoint được xuất thành một mô hình TFLite FP32 và một mô hình TFLite dynamic-range. Input/output tensor của các mô hình dynamic-range trong lần chạy này vẫn là float32; không gọi chúng là full-integer INT8. Đánh giá chất lượng dùng 1.561 ảnh test, cùng tiền xử lý, ngưỡng p > 0,5 và cùng split. IoU/Dice macro là trung bình đều theo ảnh cho foreground; IoU/Dice micro được tính gộp pixel. Kích thước là số byte của file TFLite. FPS invoke bằng 1.000 chia độ trễ invoke trung bình và chỉ mô tả suy luận mô hình. Script cũng báo thời gian chuyển đổi input/output tensor; không gồm đọc/giải mã ảnh gốc, resize ảnh gốc, camera hoặc hiển thị. Không đo RAM hay công suất.

## 4. Bảng kết quả thay thế

### 4.1. Chất lượng và tốc độ suy luận

| Mô hình | Biến thể | Kích thước (byte) | IoU macro | Dice macro | ΔIoU (điểm %) | ΔDice (điểm %) | Invoke mean (ms) | P95 (ms) | FPS invoke |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast-SCNN | FP32 | 2.149.928 | 0,470941 | 0,592699 | — | — | 14,483 | 14,705 | 69,05 |
| Fast-SCNN | Dynamic-range | 648.528 | 0,470489 | 0,592262 | −0,0453 | −0,0437 | 17,859 | 18,624 | 55,99 |
| ENet | FP32 | 624.412 | 0,419470 | 0,547181 | — | — | 51,595 | 51,962 | 19,38 |
| ENet | Dynamic-range | 203.912 | 0,419498 | 0,547200 | +0,0028 | +0,0019 | 51,560 | 51,909 | 19,39 |

Giảm dung lượng file dynamic-range so với FP32 là 69,83% với Fast-SCNN và 67,34% với ENet. Δ = (dynamic-range − FP32) × 100, đơn vị điểm phần trăm, không phải phần trăm thay đổi tương đối. FPS trong bảng là FPS invoke, không phải FPS video.

### 4.2. Thời gian có chuyển đổi tensor

| Mô hình | Biến thể | Mean có chuyển đổi input/output (ms) | Tốc độ tương ứng (ảnh/s) |
|---|---|---:|---:|
| Fast-SCNN | FP32 | 15,269 | 65,49 |
| Fast-SCNN | Dynamic-range | 18,649 | 53,62 |
| ENet | FP32 | 52,665 | 18,99 |
| ENet | Dynamic-range | 52,629 | 19,00 |

Đây vẫn không phải pipeline video đầu-cuối; không dùng những tốc độ này để khẳng định camera chạy liên tục ở FPS tương ứng.

### 4.3. Đoạn diễn giải kết quả

> Dynamic-range giảm kích thước file 69,83% với Fast-SCNN và 67,34% với ENet. Trên 1.561 ảnh test, chênh lệch IoU macro của Fast-SCNN là −0,0453 điểm phần trăm, còn ENet là +0,0028 điểm phần trăm. Trong benchmark 50 ảnh × 3 lượt, Fast-SCNN dynamic-range có invoke mean 17,86 ms so với 14,48 ms ở FP32; ENet có 51,56 ms so với 51,59 ms ở FP32. Đây là kết quả của đúng cấu hình runtime và thiết bị trong lần đo này, không chứng minh dynamic-range luôn tăng/giảm tốc độ trên phần cứng khác. Lần chạy ghi nhận throttled=0x0; chưa có lượt benchmark lặp lại sau làm mát để kiểm tra ổn định nhiệt.

Không dùng “không suy giảm đáng kể” theo nghĩa kiểm định thống kê vì không tính khoảng tin cậy/kiểm định. Có thể viết “chênh lệch số học nhỏ trong lần đánh giá này”.

## 5. Phân tích định tính các mẫu

Hình là ảnh RGB đã resize trong bundle, không phải ảnh gốc nguyên độ phân giải. Overlay: xanh lá TP, đỏ FP, xanh dương FN.

| Mẫu | Fast-SCNN FP32 | Fast-SCNN dynamic | ENet dynamic | Nhận xét quan sát được |
|---|---:|---:|---:|---|
| Tệ nhất — plum_pocket_disease_google_0028.jpg | IoU ≈ 0; Dice ≈ 0 | IoU ≈ 0; Dice ≈ 0 | IoU ≈ 0; Dice ≈ 0 | Cả ba dự đoán không giao với vùng mask chuẩn; có pixel dự đoán thừa và vùng chuẩn bị bỏ sót |
| Trung vị — raspberry_gray_mold_Bing_0001.jpg | IoU 0,4801; Dice 0,6487 | IoU 0,4799; Dice 0,6485 | IoU 0,3277; Dice 0,4936 | Hai biến thể Fast-SCNN gần nhau ở mẫu này; ENet có phần giao với mask chuẩn thấp hơn và các vùng FP/FN khác nhau |
| Tốt nhất — plum_rust_Bing_0024.jpg | IoU 0,9886; Dice 0,9943 | IoU 0,9886; Dice 0,9943 | IoU 0,9180; Dice 0,9568 | Fast-SCNN gần như khớp mask chuẩn; ENet vẫn có độ chồng lấp cao nhưng sai khác rõ hơn ở một số vùng |
| Giảm IoU lớn nhất — grape_downy_mildew_82.jpg | IoU 0,3818; Dice 0,5526 | IoU 0,2342; Dice 0,3795 | IoU 0,2244; Dice 0,3665 | Riêng ảnh này IoU Fast-SCNN giảm 0,1476 tuyệt đối; overlay cho thấy mask dynamic nhỏ hơn và bỏ sót nhiều vùng chuẩn hơn |

Không suy ra nguyên nhân bệnh lý, ánh sáng hay texture từ các hình này. Tệp hình và danh sách mẫu nằm tại [results_pi/figures/](results_pi/figures/) và [results_pi/selected_samples.csv](results_pi/selected_samples.csv).

## 6. Nội dung thay thế đề xuất cho Kết luận và giới hạn

> Thí nghiệm xác nhận hai mô hình TFLite chạy được trên CPU của Raspberry Pi 4 Model B trong cấu hình đã ghi. Fast-SCNN đạt IoU macro 0,4709 ở FP32 và 0,4705 ở dynamic-range; ENet lần lượt đạt 0,4195 và 0,4195 trên 1.561 ảnh test. Dynamic-range giảm dung lượng file mô hình khoảng 69,83% và 67,34%; tác động đo được đến chất lượng và thời gian chạy khác nhau giữa hai mô hình. Latency chỉ gồm invoke hoặc chuyển đổi tensor theo định nghĩa của script. Chưa đo camera/video đầu-cuối, RAM hoặc năng lượng; vì vậy kết quả chưa xác nhận thời gian thực video, tiết kiệm năng lượng hay mức sử dụng RAM. Đánh giá dùng một Pi 4, một runtime, một cấu hình luồng và một lần chạy; cần lặp lại trong điều kiện nhiệt/nguồn kiểm soát và đánh giá camera riêng trước khi mở rộng kết luận.

Pi 4 có chức năng đồ họa VideoCore. Lần chạy này suy luận trên CPU thông qua XNNPACK CPU delegate của LiteRT; không dùng GPU/NPU hay bộ tăng tốc AI. Viết “suy luận CPU-only trong thí nghiệm này”, không viết “Pi 4 không có GPU”. Giá Pi 4 thay đổi theo dung lượng RAM, thị trường và thời điểm.

## 7. Danh sách sửa đồng bộ trong bài

Thay hoặc xóa các tuyên bố sau nếu không có thí nghiệm/bằng chứng độc lập:

- IoU 0,667; test 1.552 ảnh; giảm kích thước 75%; 2,5 MB xuống 636 KB.
- 24,79 FPS, latency 40,33 ms, ENet 7,94 FPS/125,94 ms và các kết luận suy ra từ chúng.
- RAM tăng 14,8 MB; công suất/năng lượng; video/camera liên tục; “near real-time”.
- “Pi 4 không có GPU”, giá dưới 50 USD hoặc bảo đảm chạy 24/7.
- So sánh mIoU/FPS từ Cityscapes/GPU khác như thể là kết quả trên bộ dữ liệu và Pi của nghiên cứu.
- Khẳng định XNNPACK, fallback toán tử hoặc cache/băng thông là nguyên nhân tạo ra chênh lệch hiệu năng nếu chưa có profiler; log chỉ xác nhận XNNPACK CPU delegate được tạo.
- Khẳng định train trên RTX 3090, số epoch, seed cũ hoặc khả năng tái lập nếu log gốc không còn.
- Mô tả classifier/số tham số theo kiến trúc Fast-SCNN tham chiếu nếu không khớp checkpoint; dùng số 552.113 của mô hình trong repo.

Cập nhật đồng nhất Abstract, Introduction/Contributions, Dataset/Split, Methods, Results, Discussion, Conclusion, bảng/hình, caption và README. Nếu không chạy thêm thí nghiệm, xóa claim video, RAM và năng lượng thay vì thay bằng số ước tính.

## 8. Thư trả lời phản biện — dự thảo sau khi tích hợp sửa đổi

> Kính gửi Ban Tổ chức và các phản biện,
>
> Nhóm tác giả xin cảm ơn các góp ý. Sau khi hoàn tất các sửa đổi trong bản thảo, nhóm dự kiến phản hồi như sau:
>
> 1. **So sánh lượng tử hóa:** Chúng tôi bổ sung so sánh TFLite FP32 và dynamic-range từ cùng checkpoint trên cùng 1.561 ảnh test. Bảng báo cáo IoU/Dice macro, kích thước file, invoke latency và P95; dynamic-range không được gọi là full-integer INT8.
> 2. **Phân tích mẫu:** Chúng tôi bổ sung bốn trường hợp được chọn theo kết quả thấp nhất, trung vị, cao nhất và giảm IoU lớn nhất, gồm mask chuẩn và overlay TP/FP/FN.
> 3. **Video:** Thí nghiệm hiện tại đo suy luận ảnh tĩnh, không đo capture/decode, tiền xử lý camera, hậu xử lý và hiển thị. Chúng tôi giới hạn kết luận ở suy luận ảnh tĩnh và nêu video đầu-cuối là phép đo riêng cần thực hiện.
> 4. **RAM và năng lượng:** Bộ kết quả không có phép đo RAM/công suất; chúng tôi loại bỏ các tuyên bố định lượng này và nêu đó là giới hạn.
> 5. **Đóng góp/tính mới:** Chúng tôi mô tả nghiên cứu là đánh giá triển khai có kiểm soát Fast-SCNN/ENet và dynamic-range trên một Raspberry Pi 4 cụ thể; không nhận là kiến trúc mới hoặc công trình đầu tiên.
> 6. **Classifier/tham số:** Chúng tôi sửa mô tả theo checkpoint thực tế, phân biệt nhiệm vụ mask nhị phân với kiến trúc tham chiếu, và báo 552.113 tham số Fast-SCNN, 152.128 tham số ENet theo manifest.
> 7. **Tái lập:** Chúng tôi công bố commit, hash split, runtime, số ảnh, warm-up, số luồng và script đánh giá. Log gốc chưa đủ để xác minh lịch sử huấn luyện; giới hạn này được nêu rõ, không gán seed đánh giá cho quá trình train.
> 8. **Tài liệu tham khảo:** Chúng tôi sửa metadata/DOI theo nguồn nhà xuất bản và sửa DOI gắn nhầm với tiêu đề.
> 9. **Tình trạng công bố trước:** [Chỉ điền sau khi nhóm đối chiếu lịch sử nộp/công bố và nhận xác nhận từ Ban Tổ chức. Ghi trạng thái, URL/DOI nếu có, phần trùng và phần mới. Không suy đoán phản biện đánh dấu nhầm.]
>
> Trân trọng,
> Nhóm tác giả

Không gửi nguyên văn thư trước khi các sửa đổi thực sự được áp dụng vào bài và nhóm xác nhận thông tin công bố. Mục 9 không thể được xác minh từ repository hay thí nghiệm Pi.

## 9. Thông tin nhóm cần bổ sung trước khi nộp

1. Log/checkpoint provenance: epoch thực chạy, seed train, lệnh train, môi trường và phần cứng huấn luyện.
2. Xác nhận archive/version và split PlantSeg gốc khớp; nêu rõ giới hạn bản quyền/license nếu dùng ảnh từ web.
3. Xác nhận publication history với nhóm và Ban Tổ chức.
4. Nếu giữ claim camera/video: đo riêng end-to-end, ghi resolution, decode/capture, tiền/hậu xử lý, hiển thị, latency distribution, FPS, dropped frames và thời lượng.
5. Nếu giữ RAM/năng lượng: đo bằng công cụ phù hợp, mô tả baseline/idle, nguồn, workload, thời lượng và đơn vị.
6. Nếu muốn tuyên bố ổn định: lặp lại benchmark sau khi thiết bị nguội, giữ cùng nguồn/tản nhiệt/runtime/luồng, báo từng lượt; không gộp dữ liệu khác cấu hình.

Các mục này là dữ kiện ngoài kết quả đã chạy, không thể điền bằng giả định.
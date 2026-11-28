# DOI_REVIEW — rà soát và đề xuất sửa references.bib

Đối chiếu theo metadata của nhà xuất bản, trang hội nghị chính thức, arXiv và Zenodo; trạng thái kiểm tra ngày 2026-11-28. Đây là bản hướng dẫn riêng, không tự sửa references.bib. Giữ nguyên citation key hiện tại để tránh gãy citation. DOI arXiv chỉ dùng khi bài đang trích chính bản preprint; không thay DOI của một ấn phẩm hội nghị/tạp chí bằng DOI arXiv.

## 1. Các mục hiện có

| Citation key | DOI và metadata nên dùng | Hành động |
|---|---|---|
| ngugi2020image | [10.1016/j.inpa.2020.04.004](https://www.sciencedirect.com/science/article/pii/S2214317320300196). *Recent advances in image processing techniques for automated leaf pest and disease recognition – A review*. Information Processing in Agriculture 8(1), 27–51, 2021. | Metadata hiện gắn nhầm bài khác: sai title, journal, volume, pages, year. Thay bằng metadata nêu ở đây. |
| chen2018encoder | [10.1007/978-3-030-01234-2_49](https://link.springer.com/chapter/10.1007/978-3-030-01234-2_49). *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation*. ECCV 2018, LNCS 11211, 833–851. | DOI đúng; sửa pages 801–818 thành 833–851. |
| wang2020high | [10.1109/TPAMI.2020.2983686](https://doi.org/10.1109/TPAMI.2020.2983686). *Deep High-Resolution Representation Learning for Visual Recognition*. IEEE TPAMI 43(10), 3349–3364, 2021; đăng trực tuyến năm 2020. | DOI/title/pages đúng; sửa year 2020 thành year xuất bản tập 2021. Tác giả đầy đủ bắt đầu Jingdong Wang, Ke Sun, Tianheng Cheng, Borui Jiang, Chaorui Deng, Yang Zhao, Dong Liu, Yadong Mu, Mingkui Tan, Xinggang Wang, Wenyu Liu, Bin Xiao. |
| mohanty2016using | [10.3389/fpls.2016.01419](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full). *Using Deep Learning for Image-Based Plant Disease Detection*. Frontiers in Plant Science 7, article 1419, 2016. | DOI/metadata đang đúng về cơ bản; giữ tiêu đề, journal, volume, article number và năm. |
| zhao2021lightweight | Số bài 106311 trong metadata hiện có được nhà xuất bản dùng cho [10.1016/j.compag.2021.106311](https://www.sciencedirect.com/science/article/pii/S0168169921003288), là *Robotics-based vineyard water potential monitoring at high resolution*, V. Saiz-Rubio, F. Rovira-Más, A. Cuenca-Cuenca, F. Alves, Computers and Electronics in Agriculture 187 (2021), article 106311. | Article number/DOI đó không khớp title DeepLabV3+ trong BibTeX; file hiện tại chưa có trường DOI. Không gán DOI này cho bài segmentation. Chưa xác định được nguồn chính xác của title đang ghi; tìm tài liệu gốc mà câu trích dẫn muốn nói đến, hoặc bỏ/thay citation và sửa câu tương ứng. |
| zhao2017pyramid | [10.1109/CVPR.2017.660](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhao_Pyramid_Scene_Parsing_CVPR_2017_paper.html). *Pyramid Scene Parsing Network*. CVPR 2017, 2881–2890. | DOI, title, pages và năm phù hợp; thêm DOI. |
| raspberrypi2024spec | [Trang thông số chính thức Raspberry Pi 4 Model B](https://www.raspberrypi.com/products/raspberry-pi-4-model-b/specifications/) và [product brief](https://pip-assets.raspberrypi.com/categories/545-raspberry-pi-4-model-b/documents/RP-008344-DS-7-raspberry-pi-4-product-brief.pdf). | Trang sản phẩm không có DOI. Sửa tên tổ chức thành Raspberry Pi Ltd./Raspberry Pi, xóa year 2019/2024 nếu không gắn với một phiên bản tài liệu cụ thể, thêm URL và ngày truy cập. Trang thông số hiện nêu CPU Cortex-A72 1.8 GHz, nhiều cấu hình RAM và VideoCore/OpenGL. |
| tensorflow2023lite | [LiteRT — tài liệu Google AI Edge](https://ai.google.dev/edge/litert); [ai-edge-litert 2.4.1 trên PyPI](https://pypi.org/project/ai-edge-litert/2.4.1/). | Không có DOI. Title hiện tại “TensorFlow Lite for microcontrollers” không mô tả runtime Linux trên Pi. Đổi thành LiteRT/AI Edge runtime; ghi chính xác ai-edge-litert 2.4.1 và ngày truy cập. |
| long2015fully | [10.1109/CVPR.2015.7298965](https://doi.org/10.1109/CVPR.2015.7298965). *Fully Convolutional Networks for Semantic Segmentation*. CVPR 2015, 3431–3440. | DOI/title/pages/năm đúng; thêm DOI. Lưu ý bài journal FCN về sau là bản khác với DOI và pages khác. |
| ronneberger2015u | [10.1007/978-3-319-24574-4_28](https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015, LNCS 9351, 234–241. | DOI/title/pages/năm đúng; thêm DOI. |
| badrinarayanan2017segnet | [10.1109/TPAMI.2016.2644615](https://ieeexplore.ieee.org/abstract/document/7803544/). *SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation*. IEEE TPAMI 39(12), 2481–2495, 2017. | DOI, volume, issue, pages và năm đúng; thêm DOI. |
| icnet2018 | [10.1007/978-3-030-01219-9_25](https://link.springer.com/chapter/10.1007/978-3-030-01219-9_25). *ICNet for Real-Time Semantic Segmentation on High-Resolution Images*. ECCV 2018, LNCS 11207, 418–434. | DOI đúng; sửa pages hiện tại 405–420 thành 418–434. |
| enet2016 | [10.48550/arXiv.1606.02147](https://arxiv.org/abs/1606.02147). *ENet: A Deep Neural Network Architecture for Real-Time Semantic Segmentation*. arXiv:1606.02147, 2016. | Nếu citation là preprint, đổi entry sang @misc, thêm DOI/URL arXiv và giữ metadata tác giả đúng. Không trình bày arXiv preprint như một hội nghị đã xuất bản. |
| bisenet2018 | [10.1007/978-3-030-01261-8_20](https://link.springer.com/chapter/10.1007/978-3-030-01261-8_20). *BiSeNet: Bilateral Segmentation Network for Real-Time Semantic Segmentation*. ECCV 2018, LNCS 11217, 334–349. | DOI đúng; sửa pages hiện tại 325–341 thành 334–349. |
| fastscnn2019 | [10.48550/arXiv.1902.04502](https://arxiv.org/abs/1902.04502). *Fast-SCNN: Fast Semantic Segmentation Network*. arXiv:1902.04502, 2019. | Nếu citation là preprint, chuyển từ @article arXiv sang @misc; thêm DOI và URL arXiv. Không nhầm tốc độ/IoU trên Cityscapes trong preprint với kết quả Pi của nghiên cứu. |
| mobilenetv22018 | [10.1109/CVPR.2018.00474](https://ieeexplore.ieee.org/abstract/document/8578572/). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018, 4510–4520. | Metadata/title/pages đúng; thêm DOI. |
| han2015learning | [Trang proceedings NeurIPS chính thức](https://papers.nips.cc/paper_files/paper/2015/hash/ae0eb3eed39d2bcef4622b2499a05fe6-Abstract.html). *Learning both Weights and Connections for Efficient Neural Networks*. NeurIPS 28, 2015, 1135–1143. | Dùng metadata proceedings; sửa title “Network” thành “Networks” theo bản paper. Không cần DOI cho entry proceedings này. Chỉ dùng DOI arXiv 10.48550/arXiv.1506.02626 nếu đổi citation sang bản arXiv. |
| hinton2015distilling | [10.48550/arXiv.1503.02531](https://arxiv.org/abs/1503.02531). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531, 2015. | Nếu giữ citation preprint, thêm DOI arXiv và URL; không gán DOI cho một hội nghị/tạp chí khác. |
| jacob2018quantization | [10.1109/CVPR.2018.00286](https://ieeexplore.ieee.org/abstract/document/8578384/). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018, 2704–2713. | DOI/title/pages/năm phù hợp; thêm DOI. |
| plantseg_dataset (mới) | [10.5281/zenodo.17719108](https://zenodo.org/records/17719108). *A Large-Scale In-the-wild Dataset for Plant Disease Segmentation*, PlantSeg v7, Zenodo, công bố 25-11-2025. | Thêm citation dataset riêng để ghi rõ phiên bản archive đã dùng; archive hiển thị MD5 9358a66dff88cdd15c4fe009763c40a3. |
| plantseg_paper (mới) | [10.1038/s41597-025-06513-4](https://www.nature.com/articles/s41597-025-06513-4). *A Large-Scale In-the-wild Dataset for Plant Disease Segmentation*. Scientific Data 13, article 205, 2026. | Thêm citation bài mô tả dataset riêng với citation Zenodo. Không thay citation dataset bằng bài báo hoặc ngược lại. |

## 2. BibTeX đề xuất cho các mục cần sửa mạnh

Các entry dưới đây giữ citation key cũ. Kiểm tra template dùng BibTeX/BibLaTeX; nếu IEEEtran không in trường doi, xem PDF và chỉ thêm note DOI khi template thật sự bỏ trường đó để tránh in DOI hai lần.

    @article{ngugi2020image,
      title   = {Recent advances in image processing techniques for automated leaf pest and disease recognition -- A review},
      author  = {Ngugi, Lawrence C. and Abelwahab, Moataz and Abo-Zahhad, Mohammed},
      journal = {Information Processing in Agriculture},
      volume  = {8},
      number  = {1},
      pages   = {27--51},
      year    = {2021},
      doi     = {10.1016/j.inpa.2020.04.004}
    }

    @inproceedings{chen2018encoder,
      title     = {Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation},
      author    = {Chen, Liang-Chieh and Zhu, Yukun and Papandreou, George and Schroff, Florian and Adam, Hartwig},
      booktitle = {Computer Vision -- ECCV 2018},
      series    = {Lecture Notes in Computer Science},
      volume    = {11211},
      pages     = {833--851},
      year      = {2018},
      doi       = {10.1007/978-3-030-01234-2_49}
    }

    @article{wang2020high,
      title   = {Deep High-Resolution Representation Learning for Visual Recognition},
      author  = {Wang, Jingdong and Sun, Ke and Cheng, Tianheng and Jiang, Borui and Deng, Chaorui and Zhao, Yang and Liu, Dong and Mu, Yadong and Tan, Mingkui and Wang, Xinggang and Liu, Wenyu and Xiao, Bin},
      journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
      volume  = {43},
      number  = {10},
      pages   = {3349--3364},
      year    = {2021},
      doi     = {10.1109/TPAMI.2020.2983686}
    }

    @inproceedings{icnet2018,
      title     = {ICNet for Real-Time Semantic Segmentation on High-Resolution Images},
      author    = {Zhao, Hengshuang and Qi, Xiaojuan and Shen, Xiaoyong and Shi, Jianping and Jia, Jiaya},
      booktitle = {Computer Vision -- ECCV 2018},
      series    = {Lecture Notes in Computer Science},
      volume    = {11207},
      pages     = {418--434},
      year      = {2018},
      doi       = {10.1007/978-3-030-01219-9_25}
    }

    @inproceedings{bisenet2018,
      title     = {BiSeNet: Bilateral Segmentation Network for Real-Time Semantic Segmentation},
      author    = {Yu, Changqian and Wang, Jingbo and Peng, Chao and Gao, Changxin and Yu, Gang and Sang, Nong},
      booktitle = {Computer Vision -- ECCV 2018},
      series    = {Lecture Notes in Computer Science},
      volume    = {11217},
      pages     = {334--349},
      year      = {2018},
      doi       = {10.1007/978-3-030-01261-8_20}
    }

    @misc{enet2016,
      title         = {ENet: A Deep Neural Network Architecture for Real-Time Semantic Segmentation},
      author        = {Paszke, Adam and Chaurasia, Abhishek and Kim, Sangpil and Culurciello, Eugenio},
      year          = {2016},
      eprint        = {1606.02147},
      archivePrefix = {arXiv},
      primaryClass  = {cs.CV},
      doi           = {10.48550/arXiv.1606.02147}
    }

    @misc{fastscnn2019,
      title         = {Fast-SCNN: Fast Semantic Segmentation Network},
      author        = {Poudel, Rudra P. K. and Liwicki, Stephan and Cipolla, Roberto},
      year          = {2019},
      eprint        = {1902.04502},
      archivePrefix = {arXiv},
      primaryClass  = {cs.CV},
      doi           = {10.48550/arXiv.1902.04502}
    }

    @misc{plantseg_dataset,
      title         = {A Large-Scale In-the-wild Dataset for Plant Disease Segmentation},
      author        = {Wei, Tianqi and Chen, Zhi and Yu, Xin and Chapman, Scott and Melloy, Paul and Huang, Zi},
      year          = {2025},
      howpublished  = {Zenodo, version v7},
      doi           = {10.5281/zenodo.17719108}
    }

    @article{plantseg_paper,
      title   = {A Large-Scale In-the-wild Dataset for Plant Disease Segmentation},
      author  = {Wei, Tianqi and Chen, Zhi and Yu, Xin and Chapman, Scott and Melloy, Paul and Huang, Zi},
      journal = {Scientific Data},
      volume  = {13},
      pages   = {205},
      year    = {2026},
      doi     = {10.1038/s41597-025-06513-4}
    }

## 3. Entry website và software không có DOI

Đề xuất giữ key cũ nhưng thay nội dung theo loại tài liệu thực tế:

- raspberrypi2024spec: dùng @misc/@online; author là Raspberry Pi Ltd.; title “Raspberry Pi 4 Model B specifications”; URL trang thông số chính thức; ghi “Accessed 2026-11-28”. Không gán DOI, không khẳng định năm phát hành của trang nếu không có trong trang.
- tensorflow2023lite: thay title “TensorFlow Lite for microcontrollers” bằng “LiteRT” hoặc “LiteRT Python runtime”; author/publisher là Google AI Edge; ghi URL tài liệu và phiên bản package ai-edge-litert 2.4.1 trong ghi chú/phương pháp. Không gán DOI.
- DOI field được BibTeX hỗ trợ tùy style. Trước khi nộp, biên dịch bibliography và xem PDF để xác nhận DOI in được và không lặp với note.

## 4. Các lỗi nội dung liên quan citation cần sửa cùng lúc

1. DOI 10.1016/j.compag.2021.106311 không thuộc bài “Lightweight network based on improved DeepLabV3+...”; DOI đó chỉ tới bài theo dõi water potential vườn nho bằng robot. Bỏ citation sai và xác định nguồn trước khi khẳng định nghiên cứu liên quan dùng DeepLabV3+ nhẹ.
2. Câu Raspberry Pi 4 “không tích hợp GPU” sai nếu nói phần cứng nói chung: tài liệu chính thức nêu VideoCore/GPU và khả năng đồ họa. Với thí nghiệm, diễn đạt “lần chạy này suy luận CPU-only, không dùng GPU/NPU/delegate gia tốc”.
3. Cấu hình chuẩn Pi 4 Model B hiện được nhà sản xuất mô tả Cortex-A72 1,8 GHz; Pi trong lần thí nghiệm là Rev 1.5, CPU báo model tối đa 1.8 GHz. Không giữ 1,5 GHz nếu không chỉ rõ một cấu hình xung thấp/thiết lập khác.
4. Giá Raspberry Pi phụ thuộc dung lượng RAM/thị trường/thời điểm; product brief hiện liệt kê nhiều mức giá. Bỏ claim phổ quát “dưới 50 USD” hoặc nêu đúng SKU, vùng và ngày báo giá.
5. Không dẫn bài PlantVillage/Mohanty để làm bằng chứng segmentation mask: bài Mohanty mô tả phân loại ảnh lá PlantVillage. Dùng citation đúng với câu và đúng nhiệm vụ.
6. PlantSeg có citation dataset version v7 trên Zenodo và bài data descriptor riêng trên Scientific Data. Ghi cả hai khi mô tả archive/split và tài liệu khoa học; kiểm tra archive, hash và split thực sự dùng trước khi nhận dữ liệu là đúng version.
7. DOI xác nhận nhận dạng tài liệu, không tự chứng minh câu văn được trích là đúng, claim tính mới, tình trạng công bố trước hoặc mức so sánh công bằng. Kiểm tra từng câu được trích và trang/PDF cuối cùng.

## 5. Nguồn đối chiếu chính

- Springer Nature: [DeepLabv3+](https://link.springer.com/chapter/10.1007/978-3-030-01234-2_49), [ICNet](https://link.springer.com/chapter/10.1007/978-3-030-01219-9_25), [BiSeNet](https://link.springer.com/chapter/10.1007/978-3-030-01261-8_20), [U-Net](https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28).
- IEEE/CVF: [PSPNet CVF](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhao_Pyramid_Scene_Parsing_CVPR_2017_paper.html), [SegNet IEEE](https://ieeexplore.ieee.org/abstract/document/7803544/), [MobileNetV2 IEEE](https://ieeexplore.ieee.org/abstract/document/8578572/), [quantization IEEE](https://ieeexplore.ieee.org/abstract/document/8578384/).
- Nhà xuất bản/dataset: [Ngugi et al. ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2214317320300196), [Mohanty et al. Frontiers](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full), [Zenodo PlantSeg v7](https://zenodo.org/records/17719108), [PlantSeg Scientific Data](https://www.nature.com/articles/s41597-025-06513-4), [bài thực sự mang DOI 106311](https://www.sciencedirect.com/science/article/pii/S0168169921003288).
- Tài liệu runtime/phần cứng: [LiteRT](https://ai.google.dev/edge/litert), [hướng dẫn post-training quantization](https://ai.google.dev/edge/litert/conversion/tensorflow/quantization/post_training_quantization), [ai-edge-litert 2.4.1](https://pypi.org/project/ai-edge-litert/2.4.1/), [Pi 4 specifications](https://www.raspberrypi.com/products/raspberry-pi-4-model-b/specifications/).
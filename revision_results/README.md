# Raspberry Pi 4 revision evaluation

This folder contains the earlier four-configuration evaluation of FP32 and dynamic-range quantization. The [six-configuration evaluation](../pi4_int8_results_20261129/) also covers full INT8 and supplies all six model files.

## Run and provenance

- Repository revision used: 7da261e5e64a35f8cd7aa04527d9e4da3cf61b52
- Device: Raspberry Pi 4 Model B Rev 1.5, Cortex-A72, aarch64, 4 CPU cores
- OS/runtime: Debian 13.7, Python 3.13.5, ai-edge-litert 2.4.1, NumPy 2.5.5
- Full test split: 1,561 images; split SHA-256 is recorded in manifest.json
- Benchmark: 4 threads, 20 warm-up invokes, 50 fixed images × 3 repeats per model variant
- Inference used the CPU with LiteRT/XNNPACK. No GPU/NPU accelerator was used.
- Dynamic-range PTQ models retain float32 input/output; these results are not full-integer INT8.
- Temperatures were 54.0°C before and 76.9°C after the run; throttling flags were 0x0.
- Timing covers invoke and input/output tensor conversion. It excludes image decode, resize from original files, camera/video capture, post-processing for display, and display.
- RAM, power and energy were not measured. This was one run on one Pi.

## Results

Macro IoU/Dice are per-image foreground metrics over the full test split. Model size is the TFLite file size in bytes. FPS is 1000 / mean invoke latency; it is not end-to-end video FPS.

| Model | Variant | Bytes | IoU macro | Dice macro | Invoke mean (ms) | P95 (ms) | Invoke FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| Fast-SCNN | FP32 | 2,149,928 | 0.470941 | 0.592699 | 14.483 | 14.705 | 69.05 |
| Fast-SCNN | Dynamic-range | 648,528 | 0.470489 | 0.592262 | 17.859 | 18.624 | 55.99 |
| ENet | FP32 | 624,412 | 0.419470 | 0.547181 | 51.595 | 51.962 | 19.38 |
| ENet | Dynamic-range | 203,912 | 0.419498 | 0.547200 | 51.560 | 51.909 | 19.39 |

Dynamic-range reduces model-file size by 69.83% for Fast-SCNN and 67.34% for ENet. Paired score changes are in paired_delta.csv.

## Files

- summary.csv: full-split aggregate metrics and benchmark summary
- paired_delta.csv: dynamic-range minus FP32 paired metric changes
- per_image.csv: confusion counts and metrics for every test image/model variant
- benchmark.csv: individual benchmark timings
- environment.json: device, OS, runtime, thread, temperature and tensor details
- manifest.json: model/checkpoint/cache hashes, split hash and conversion metadata
- selected_samples.csv: the four sample-selection rules and filenames
- figures/: worst, median, best and largest Fast-SCNN IoU-drop examples

The four figures contain PlantSeg samples. The source dataset record identifies PlantSeg v7 as CC BY-NC 4.0; the specific image URLs and license labels are recorded in image_credits.csv. This license does not cover the repository code or change the original source-image rights. See the [PlantSeg v7 record](https://zenodo.org/records/17719108).

The team subsequently provided the original epoch logs and confirmed training on an NVIDIA RTX 3090. The [training summary](../README.md#huấn-luyện-mô-hình) links both CSV files and reports the best validation IoU for each model. The training seed remains unknown.

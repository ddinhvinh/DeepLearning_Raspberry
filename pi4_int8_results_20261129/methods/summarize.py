"""Summarize one completed Pi run. Usage: python methods/summarize.py"""
import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'results_pi'
MODELS = {
    f'{family}_{key}': (name, variant, f'{family}_fp32')
    for family, name in [('fast', 'Fast-SCNN'), ('enet', 'ENet')]
    for key, variant in [('fp32', 'FP32'), ('dynamic', 'DR'), ('full_int8', 'INT8 toàn phần')]
}


def read_csv(filename):
    with (RAW / filename).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def vi(x, digits):
    return f'{x:.{digits}f}'.replace('.', ',')


def main():
    env = read_json(RAW / 'environment.json')
    man = read_json(RAW / 'manifest.json')
    audit = read_json(ROOT / 'int8_audit.json')
    summary_rows = read_csv('summary.csv')
    stats = {row['model']: row for row in summary_rows}
    if set(stats) != set(MODELS) or len(summary_rows) != 6:
        raise ValueError('Expected six distinct configurations from one run')
    if env['machine'] != 'aarch64' or env['smoke_test_only'] or env['test_count'] != 1561:
        raise ValueError('Expected a full on-device run')
    if (env['threads'], env['warmup'], env['repeats']) != (4, 20, 3):
        raise ValueError('Unexpected timing protocol')
    cal = man['calibration']
    if not cal['train_only'] or cal['seed'] != 42 or len({v['name'] for v in cal['images']}) != 200:
        raise ValueError('Unexpected calibration data')
    if len(audit) != 2 or not all(a['integer_graph'] for a in audit):
        raise ValueError('Missing integer graph checks')
    for a in audit:
        model = Path(a['file']).stem
        fam, kind = model.split('_',1)
        meta = env['models'][model]
        if a['sha256'] != man['models'][fam]['variants'][kind]['sha256'] or (meta['input_dtype'],meta['output_dtype']) != ('int8','int8'):
            raise ValueError(f'{model}: mismatch between host and Pi')
    images, timings = read_csv('per_image.csv'), read_csv('benchmark.csv')
    if Counter(i['model'] for i in images) != {m: 1561 for m in MODELS}:
        raise ValueError('Missing individual image results')
    if Counter(t['model'] for t in timings) != {m: 150 for m in MODELS}:
        raise ValueError('Missing timings')
    image_sets = [{i['image'] for i in images if i['model'] == m} for m in MODELS]
    if len(image_sets[0]) != 1561 or not all(s == image_sets[0] for s in image_sets):
        raise ValueError('Variants used different test images')
    if {v['name'] for v in cal['images']} & image_sets[0]:
        raise ValueError('Calibration overlaps test')
    bench_sets = [tuple((t['repeat'], t['image']) for t in timings if t['model'] == m) for m in MODELS]
    if not all(s == bench_sets[0] for s in bench_sets) or len(set(bench_sets[0])) != 150:
        raise ValueError('Timing samples do not match across configurations')
    rows, table, conclusions = [], [], []
    for model, (family, variant, base) in MODELS.items():
        x, b = stats[model], stats[base]
        size = int(x['bytes'])
        iou, dice = float(x['iou_macro']), float(x['dice_macro'])
        mean, p95 = float(x['invoke_mean_ms']), float(x['invoke_p95_ms'])
        io = float(x['io_pipeline_mean_ms'])
        speed_change = 100 * (mean / float(b['invoke_mean_ms']) - 1)
        iou_change = 100 * (iou - float(b['iou_macro']))
        size_change = 100 * (1 - size / int(b['bytes']))
        rows.append(dict(model=family, variant=variant, test_images=int(x['n']), tflite_bytes=size,
                         iou_macro=iou, dice_macro=dice, mean_invoke_ms=mean, p95_invoke_ms=p95,
                         mean_input_invoke_output_ms=io, invoke_fps=float(x['invoke_fps']),
                         file_reduction_vs_fp32_pct=size_change,
                         mean_latency_change_vs_fp32_pct=speed_change, iou_change_vs_fp32_pp=iou_change))
        display_size = f'{size:,}'.replace(',', '.')
        table.append(f'| {family} | {variant} | {display_size} | {vi(iou,5)} | {vi(dice,5)} | {vi(mean,3)} | {vi(p95,3)} | {vi(io,3)} |')
        if model.endswith('full_int8'):
            direction = 'giảm' if speed_change < 0 else 'tăng'
            quality = 'giảm' if iou_change < 0 else 'tăng'
            conclusions.append(f'- **{family}**. So với FP32 cùng lần chạy, INT8 toàn phần giảm {vi(size_change,2)}% dung lượng tệp. Độ trễ invoke trung bình {direction} {vi(abs(speed_change),2)}%. IoU macro {quality} {vi(abs(iou_change),3)} điểm phần trăm.')
    with (ROOT/'so_sanh_6_cau_hinh.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    thermals = [f"| {m} | {v.get('temp_before')} | {v.get('temp_after')} | {v.get('throttled_before')} | {v.get('throttled_after')} |" for m,v in env['models'].items()]
    input_notes = []
    for a in audit:
        q = a['input']
        lo = max(-128, min(127, round(q['zero_point'])))
        hi = max(-128, min(127, round(1 / q['scale'] + q['zero_point'])))
        family_name = MODELS[Path(a['file']).stem][0]
        input_notes.append(f"- **{family_name}**: scale đầu vào {vi(q['scale'],6)}, zero point {q['zero_point']}. Khoảng [0,1] ánh xạ vào các mã từ {lo} đến {hi} ({hi-lo+1} mức có thể biểu diễn).")
    report = ['# FP32, dynamic-range và INT8 toàn phần trên Raspberry Pi 4', '',
              '## Kết quả trên 1.561 ảnh kiểm tra', '',
              '| Mô hình | Biến thể | Tệp TFLite (byte) | IoU macro | Dice macro | Invoke TB (ms) | Invoke P95 (ms) | I/O + invoke TB (ms) |',
              '|---|---|---:|---:|---:|---:|---:|---:|', *table, '',
              *conclusions, '', '## Độ phân giải của đầu vào INT8', '', *input_notes, '',
              'Các mức trên tính từ tham số scale và zero point trong tệp TFLite và khoảng giá trị ảnh sau tiền xử lý. Để định lượng ảnh hưởng riêng của độ phân giải đầu vào lên IoU, cần thay đổi yếu tố này trong một thí nghiệm đối chứng riêng.', '', '## Điều kiện đo', '',
              f"- Lượt đo bắt đầu {(ROOT/'started_at.txt').read_text().strip()} trên Raspberry Pi 4 Model B Rev 1.5, CPU Cortex-A72, runtime {env['runtime']}, bốn luồng. Thứ tự chạy: {', '.join(env['models'])}.",
              '- Lượt đầu bị gián đoạn khi Pi khởi động lại. Toàn bộ sáu hàng trong bảng lấy từ lượt chạy lại sau đó.',
              '- Hai checkpoint được xuất thành FP32, DR và INT8 toàn phần. Hai bản INT8 dùng cùng 200 ảnh train để hiệu chuẩn, seed chọn mẫu 42. Đầu vào và đầu ra INT8, đồ thị được kiểm tra sau khi xuất. Danh sách ảnh và hash có trong manifest.',
              '- Ảnh RGB 256 × 256, ngưỡng foreground p > 0,5 sau khi đưa đầu ra INT8 về giá trị thực. IoU và Dice macro là trung bình đều theo ảnh trên toàn tập test.',
              '- Đo riêng tốc độ trên cùng 50 ảnh cố định: 20 lượt làm nóng và 3 lượt đo mỗi ảnh, tổng 150 lần đo cho mỗi cấu hình. P95 tính trên các lần gọi invoke. Cột I/O + invoke bao gồm chuẩn bị và chép tensor, gọi mô hình, lấy và kiểm tra đầu ra. Dữ liệu đầu vào đã được giải mã và resize.',
              '- Các chênh lệch mô tả lần chạy trên thiết bị này. Thứ tự chạy và nhiệt độ có thể ảnh hưởng thời gian. Chưa có phép đo riêng từng toán tử, camera/video, RAM hoặc năng lượng.', '',
              '## Nhiệt độ và cờ hệ thống trên Pi', '',
              '| Cấu hình | Nhiệt trước | Nhiệt sau | Cờ trước | Cờ sau |', '|---|---|---|---|---|', *thermals, '',
              '## Tệp đối chiếu', '',
              '- [Bảng sáu cấu hình, đủ độ chính xác](so_sanh_6_cau_hinh.csv) và [bảng gốc từ Pi](results_pi/summary.csv).',
              '- [Điểm từng ảnh](results_pi/per_image.csv), [các lần đo độ trễ](results_pi/benchmark.csv) và [chênh lệch ghép cặp](results_pi/paired_delta.csv).',
              '- [Thông tin thiết bị](results_pi/environment.json), [manifest mô hình và hiệu chuẩn](results_pi/manifest.json) và [kiểm tra đồ thị INT8](int8_audit.json).',
              '- [Hình đối chiếu](results_pi/figures/) và [danh sách ảnh được chọn](results_pi/selected_samples.csv).',
              '- [Sáu mô hình TFLite đã đo](models/), [danh mục 1.561 ảnh và hash](samples.csv), [nhật ký xuất mô hình](export.log) và [nhật ký chạy trên Pi](run.log).',
              '- [Mã đo](methods/review_experiment.py) và [mã lập bảng](methods/summarize.py). Sau khi ghi xong các mô hình, tiến trình TensorFlow trên Windows kết thúc trước khi ghi manifest. [Mã phục hồi](methods/manifest_from_exports.py) đối chiếu checkpoint, bốn mô hình đối chứng, mẫu test và kết quả kiểm tra FP32, sau đó ghi danh sách hiệu chuẩn và hash của hai tệp INT8 đã kiểm tra.', '']
    (ROOT/'README.md').write_text('\n'.join(report),encoding='utf-8')


if __name__ == '__main__':
    main()

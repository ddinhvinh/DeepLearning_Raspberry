#!/usr/bin/env python3
"""Paired PlantSeg test evaluation: exact repository preprocessing, TFLite on Pi.
Run prepare on a PC with TensorFlow; run eval on Pi with a Lite interpreter.
No training, no test-set calibration. See README_REVISION.md.
"""
import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def table(path, rows):
    if not rows:
        raise ValueError('No rows for ' + str(path))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def split_check(repo, data, split):
    paths = sorted(p for p in (data / split / 'images').glob('*') if p.is_file())
    if not paths:
        raise RuntimeError(f'No {split} images in {data}')
    names = [p.stem for p in paths]
    if len(set(names)) != len(names):
        raise RuntimeError(f'Duplicate stems in {split}')
    expected = (repo / 'splits' / (split + '.txt')).read_text(encoding='utf-8-sig').splitlines()
    expected = [n.strip() for n in expected if n.strip()]
    original = cmd('git', '-C', str(repo), 'show', 'HEAD:splits/' + split + '.txt')
    if original is not None and set(expected) != set(n.strip() for n in original.splitlines() if n.strip()):
        raise RuntimeError(f'{split} split changed from committed Git version')
    if len(expected) != len(set(expected)) or set(expected) != set(names):
        raise RuntimeError(f'{split} split mismatch: expected {len(expected)}, actual {len(names)}; '
                           f'missing {sorted(set(expected)-set(names))[:10]}, extra {sorted(set(names)-set(expected))[:10]}')
    pairs = [(p, data / split / 'masks' / (p.stem + '.png')) for p in paths]
    if any(not m.is_file() for _, m in pairs):
        raise RuntimeError(f'Missing masks in {split}')
    return pairs


def prepare(a):
    import tensorflow as tf
    # Keep caller-supplied paths intact. Path.resolve() follows Windows SUBST
    # drives back to their Unicode target, which can break TensorFlow's legacy
    # HDF5 loader on Windows paths containing non-ASCII characters.
    repo, data, bundle = Path(a.repo), Path(a.data_root), Path(a.bundle)
    if bundle.exists():
        raise RuntimeError('Bundle already exists; use a new directory, to avoid mixed runs.')
    sys.path.insert(0, str(repo))
    from tf_dataset import preprocess
    test = split_check(repo, data, 'test')
    train = split_check(repo, data, 'train') if a.full_int8 else None
    if train is not None and set(p.stem for p, _ in train) & set(p.stem for p, _ in test):
        raise RuntimeError('Train/test overlap')
    bundle.mkdir(parents=True)
    (bundle / 'samples').mkdir()
    (bundle / 'models').mkdir()
    (bundle / 'checkpoints').mkdir()
    manifest = {'repo_commit': cmd('git', '-C', str(repo), 'rev-parse', 'HEAD'),
                'dataset_version_claim': 'PlantSeg v7; verify original archive and training logs',
                'test_split_sha256': sha(repo / 'splits/test.txt'), 'test_count': len(test),
                'tensorflow_export': tf.__version__, 'keras_export': getattr(tf.keras, '__version__', None),
                'python_export': sys.version, 'preprocess_sha256': sha(repo / 'tf_dataset.py'),
                'threshold': 0.5, 'threshold_rule': 'strict >', 'models': {}, 'calibration': None}
    records = []
    # Exact TF preprocessing, not Pillow approximation. Float32 cache retains fractional resize values.
    for i, (p, m) in enumerate(test):
        x, y = preprocess(str(p), str(m), image_size=(256,256))
        x, y = x.numpy().astype(np.float32), y.numpy().astype(np.uint8)
        if x.shape != (256,256,3) or y.shape != (256,256,1):
            raise RuntimeError(f'Unexpected shape: {p}')
        name = f'{i:05d}.npz'
        np.savez_compressed(bundle / 'samples' / name, x=x, y=y)
        records.append({'sample': name, 'image': p.name, 'image_sha256': sha(p), 'mask_sha256': sha(m),
                        'cache_sha256': sha(bundle / 'samples' / name)})
        if (i+1) % 100 == 0 or i+1 == len(test):
            print(f'Cached {i+1}/{len(test)}', flush=True)
    table(bundle / 'samples.csv', records)
    calibration = []
    if train is not None:
        if a.calibration < 1:
            raise ValueError('calibration must be positive')
        calibration = random.Random(a.seed).sample(train, min(a.calibration, len(train)))
        manifest['calibration'] = {'seed': a.seed, 'train_only': True,
                                   'images': [{'name': p.name, 'sha256': sha(p)} for p, _ in calibration]}
    for family, filename, legacy in [('fast', 'final_model_fast.keras', 'fast_scnn_model.tflite'),
                                      ('enet', 'final_model_enet.keras', 'enet_model.tflite')]:
        checkpoint = repo / 'models' / filename
        with checkpoint.open('rb') as f:
            hdf5_checkpoint = f.read(8) == b'\x89HDF\r\n\x1a\n'
        if family == 'enet' and hdf5_checkpoint:
            # The published ENet checkpoint is HDF5 with a Lambda closure
            # serialized as Python bytecode. Rebuild the committed architecture
            # and load the weights directly to avoid non-portable bytecode.
            from models.enet import build_enet
            model = build_enet()
            model.load_weights(str(checkpoint))
            checkpoint_loading = 'repository_architecture_plus_hdf5_weights'
        else:
            model = tf.keras.models.load_model(str(checkpoint), compile=False)
            checkpoint_loading = 'full_model'
        if tuple(model.input_shape[1:]) != (256,256,3) or tuple(model.output_shape[1:]) != (256,256,1):
            raise RuntimeError(f'Unexpected model shape: {checkpoint}')
        layers = [{'name': l.name, 'type': type(l).__name__, 'params': int(l.count_params()),
                   'activation': getattr(getattr(l, 'activation', None), '__name__', None),
                   'filters': getattr(l, 'filters', None)} for l in model.layers]
        info = {'checkpoint': filename, 'checkpoint_sha256': sha(checkpoint),
                'checkpoint_loading': checkpoint_loading,
                'checkpoint_bytes': checkpoint.stat().st_size, 'total_params': int(model.count_params()),
                'trainable_params': int(sum(np.prod(w.shape) for w in model.trainable_weights)),
                'nontrainable_params': int(sum(np.prod(w.shape) for w in model.non_trainable_weights)),
                'layers': layers, 'variants': {}}
        bundled_checkpoint = bundle / 'checkpoints' / filename
        shutil.copy2(checkpoint, bundled_checkpoint)
        info['bundled_checkpoint'] = {'file': str(Path('checkpoints') / filename),
                                     'bytes': bundled_checkpoint.stat().st_size,
                                     'sha256': sha(bundled_checkpoint)}
        # Export same checkpoint once, then convert all variants from same SavedModel.
        saved = bundle / ('temporary_saved_' + family)
        if hasattr(model, 'export'):
            model.export(str(saved))
        else:
            tf.saved_model.save(model, str(saved))
        variants = ['fp32', 'dynamic'] + (['full_int8'] if a.full_int8 else [])
        for kind in variants:
            print('Converting', family, kind, flush=True)
            conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
            if kind != 'fp32':
                conv.optimizations = [tf.lite.Optimize.DEFAULT]
            if kind == 'full_int8':
                def representative():
                    for p, m in calibration:
                        x, _ = preprocess(str(p), str(m), image_size=(256,256))
                        yield [x[None, ...].numpy().astype(np.float32)]
                conv.representative_dataset = representative
                conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                conv.inference_input_type = tf.int8
                conv.inference_output_type = tf.int8
            target = bundle / 'models' / f'{family}_{kind}.tflite'
            try:
                target.write_bytes(conv.convert())
            except Exception as e:
                if kind != 'full_int8':
                    raise
                print(f'Full INT8 failed for {family}: {e}', file=sys.stderr)
                info['variants'][kind] = {'error': str(e)}
                continue
            info['variants'][kind] = {'file': target.name, 'bytes': target.stat().st_size, 'sha256': sha(target)}
            if kind == 'fp32':
                pred = Predictor(target, 1, interpreter=tf.lite.Interpreter)
                diffs = []
                for idx in sorted(set([0, len(test)//2, len(test)-1])):
                    with np.load(bundle / 'samples' / records[idx]['sample']) as z:
                        x = z['x']
                    original = model(x[None, ...], training=False).numpy()[0, :, :, 0]
                    converted, _, _ = pred(x)
                    diffs.append(float(np.max(np.abs(original - converted))))
                print(f'FP32 Keras spotcheck {family}: {diffs}', flush=True)
                info['fp32_keras_spotcheck_max_abs'] = max(diffs)
                if max(diffs) > 1e-3:
                    raise RuntimeError(f'FP32 conversion differs from Keras: {diffs}')
        shutil.rmtree(saved)
        legacy_path = repo / 'models' / legacy
        if legacy_path.is_file():
            target = bundle / 'models' / f'{family}_legacy.tflite'
            shutil.copy2(legacy_path, target)
            info['variants']['legacy'] = {'file': target.name, 'bytes': target.stat().st_size,
                                           'sha256': sha(target), 'warning': 'Original file; checkpoint provenance unverified'}
        manifest['models'][family] = info
        # Release TensorFlow graphs and interpreters before exporting the next
        # model; this avoids retaining converter state across architectures.
        if 'pred' in locals():
            del pred
        del model
        print(f'Completed conversion: {family}', flush=True)
    dump(bundle / 'manifest.json', manifest)
    print('Ready:', bundle, flush=True)


def get_interpreter():
    try:
        from ai_edge_litert.interpreter import Interpreter
        from importlib.metadata import version
        return Interpreter, 'ai-edge-litert ' + version('ai-edge-litert')
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
            from importlib.metadata import version
            return Interpreter, 'tflite-runtime ' + version('tflite-runtime')
        except ImportError:
            import tensorflow as tf
            return tf.lite.Interpreter, 'tensorflow ' + tf.__version__


class Predictor:
    def __init__(self, path, threads, interpreter=None):
        interpreter = interpreter or get_interpreter()[0]
        self.it = interpreter(model_path=str(path), num_threads=threads)
        self.it.allocate_tensors()
        ins, outs = self.it.get_input_details(), self.it.get_output_details()
        if len(ins) != 1 or len(outs) != 1:
            raise ValueError('Expected one input and output')
        self.inp, self.out = ins[0], outs[0]
        if tuple(self.inp['shape']) != (1,256,256,3) or tuple(self.out['shape']) != (1,256,256,1):
            raise ValueError(f'Unexpected shapes {self.inp["shape"]}, {self.out["shape"]}')
        self.metadata = {'input_dtype': np.dtype(self.inp['dtype']).name,
                         'output_dtype': np.dtype(self.out['dtype']).name,
                         'input_quantization': [float(self.inp['quantization'][0]), int(self.inp['quantization'][1])],
                         'output_quantization': [float(self.out['quantization'][0]), int(self.out['quantization'][1])],
                         'tensor_dtypes': {}}
        for d in self.it.get_tensor_details():
            k = np.dtype(d['dtype']).name
            self.metadata['tensor_dtypes'][k] = self.metadata['tensor_dtypes'].get(k, 0) + 1

    @staticmethod
    def scale(d):
        scale, zp = d['quantization']
        if scale <= 0:
            raise ValueError('Invalid integer quantization scale')
        return scale, zp

    def __call__(self, x):
        start = time.perf_counter_ns()
        dtype = self.inp['dtype']
        if np.issubdtype(dtype, np.integer):
            s, z = self.scale(self.inp)
            r = np.iinfo(dtype)
            x = np.clip(np.rint(x / s + z), r.min, r.max).astype(dtype)
        else:
            x = x.astype(dtype, copy=False)
        self.it.set_tensor(self.inp['index'], x[None, ...])
        t0 = time.perf_counter_ns()
        self.it.invoke()
        t1 = time.perf_counter_ns()
        y = self.it.get_tensor(self.out['index'])[0, :, :, 0]
        if np.issubdtype(y.dtype, np.integer):
            s, z = self.scale(self.out)
            y = (y.astype(np.float32) - z) * s
        if not np.all(np.isfinite(y)) or y.min() < -0.02 or y.max() > 1.02:
            raise ValueError('Output not finite sigmoid probability; verify model/preprocessing')
        end = time.perf_counter_ns()
        return y, (t1-t0)/1e6, (end-start)/1e6


def scores(y, pred):
    y, pred = y.astype(bool), pred.astype(bool)
    tp = int(np.count_nonzero(y & pred)); fp = int(np.count_nonzero(~y & pred))
    fn = int(np.count_nonzero(y & ~pred)); tn = int(y.size-tp-fp-fn)
    eps = 1e-6
    return {'tp':tp, 'fp':fp, 'fn':fn, 'tn':tn, 'iou':(tp+eps)/(tp+fp+fn+eps),
            'dice':(2*tp+eps)/(2*tp+fp+fn+eps), 'accuracy':(tp+tn)/y.size}


def overlay(rgb, gt, pred):
    out = rgb.copy().astype(np.float32)
    for mask, color in [(gt & pred, [0,220,80]), (~gt & pred, [235,45,45]), (gt & ~pred,[35,115,255])]:
        out[mask] = .4*out[mask] + .6*np.array(color)
    return Image.fromarray(out.astype(np.uint8))


def figure(path, x, y, preds, names, image_name):
    rgb = np.clip(np.rint(x*255),0,255).astype(np.uint8)
    gt = y[...,0].astype(bool)
    w, h = 256, 256
    canvas = Image.new('RGB', ((len(names)+2)*w, 2*h+92), 'white')
    d = ImageDraw.Draw(canvas)
    d.text((8, 5), image_name, fill='black')
    for i, (label, mask) in enumerate([('Input RGB (resized)',None),('Ground truth',gt)] + [(n,preds[n]) for n in names]):
        offset = i*w
        d.text((offset+5,25), label, fill='black')
        panel = Image.fromarray(rgb) if mask is None else Image.fromarray(mask.astype(np.uint8)*255).convert('RGB')
        canvas.paste(panel, (offset,45))
        if i>=2:
            s = scores(gt,mask)
            d.text((offset+5,302), f'IoU {s["iou"]:.3f}  Dice {s["dice"]:.3f}', fill='black')
            canvas.paste(overlay(rgb,gt,mask), (offset,321))
        elif i==0:
            d.text((5,325),'Green: TP (correct disease)',fill=(0,130,40))
            d.text((5,345),'Red: FP (false positive)',fill=(190,30,30))
            d.text((5,365),'Blue: FN (missed disease)',fill=(20,80,200))
    canvas.save(path)


def evaluate(a):
    bundle, out = Path(a.bundle), Path(a.output)
    if a.limit < 0 or a.threads < 1 or a.warmup < 0 or a.repeats < 1 or a.bench_images < 1:
        raise ValueError('Invalid limits/threads/repeats')
    if out.exists():
        raise RuntimeError('Output exists; choose a new name.')
    manifest = json.loads((bundle/'manifest.json').read_text(encoding='utf-8'))
    with (bundle/'samples.csv').open(encoding='utf-8-sig') as f:
        all_records = list(csv.DictReader(f))
    if len(all_records) != manifest['test_count']:
        raise RuntimeError('Test manifest mismatch')
    records = all_records[:a.limit] if a.limit else all_records
    variants = ['fast_fp32','fast_dynamic','enet_fp32','enet_dynamic']
    if a.include_legacy:
        variants += ['fast_legacy','enet_legacy']
    if a.include_full_int8:
        variants += ['fast_full_int8','enet_full_int8']
    for n in variants:
        p = bundle/'models'/(n+'.tflite')
        fam, kind = n.split('_',1)
        if not p.is_file() or sha(p) != manifest['models'][fam]['variants'].get(kind,{}).get('sha256'):
            raise RuntimeError(f'Model missing or changed: {p}')
    for r in records:
        if sha(bundle/'samples'/r['sample']) != r['cache_sha256']:
            raise RuntimeError(f'Cache changed: {r["sample"]}')
    out.mkdir(parents=True)
    (out/'figures').mkdir()
    interpreter, runtime = get_interpreter()
    env = {'runtime': runtime, 'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
           'machine': platform.machine(), 'cpuinfo': cmd('lscpu'), 'os': cmd('cat','/etc/os-release'),
           'threads':a.threads, 'warmup':a.warmup,'repeats':a.repeats,'test_count':len(records),
           'smoke_test_only': bool(a.limit), 'benchmark_scope':'invoke only and input/output conversion, no image decode/resize/display',
           'models':{}, 'temperature_before':cmd('vcgencmd','measure_temp'), 'throttled_before':cmd('vcgencmd','get_throttled')}
    rows, summaries, bench_rows = [], [], []
    by_model = {}
    bench_indices = random.Random(42).sample(range(len(records)),min(a.bench_images,len(records)))
    bench_x = []
    for i in bench_indices:
        with np.load(bundle/'samples'/records[i]['sample']) as z:
            bench_x.append(z['x'])
    # Run models sequentially to avoid keeping four interpreters in RAM during timing.
    for n in variants:
        print('Evaluating', n, flush=True)
        path = bundle/'models'/(n+'.tflite')
        pred = Predictor(path, a.threads, interpreter)
        env['models'][n] = pred.metadata
        env['models'][n]['temp_before'] = cmd('vcgencmd','measure_temp')
        env['models'][n]['throttled_before'] = cmd('vcgencmd','get_throttled')
        result = []
        for i,r in enumerate(records):
            with np.load(bundle/'samples'/r['sample']) as z:
                prob, _, _ = pred(z['x'])
                s = scores(z['y'][...,0],prob > .5)
            row = {'image':r['image'],'model':n,**s}
            result.append(row); rows.append(row)
            if (i+1)%100==0 or i+1==len(records):
                print(f'  {i+1}/{len(records)}',flush=True)
        by_model[n] = result
        # Benchmark fixed same inputs, warm up, then repeated runs.
        for i in range(a.warmup):
            pred(bench_x[i%len(bench_x)])
        invoke, pipeline = [], []
        for rep in range(a.repeats):
            for k,x in enumerate(bench_x):
                _, t, e = pred(x); invoke.append(t); pipeline.append(e)
                bench_rows.append({'model':n,'repeat':rep+1,'image':records[bench_indices[k]]['image'],
                                   'invoke_ms':t,'input_invoke_output_ms':e})
        env['models'][n]['temp_after'] = cmd('vcgencmd','measure_temp')
        env['models'][n]['throttled_after'] = cmd('vcgencmd','get_throttled')
        tp,fp,fn = (sum(r[k] for r in result) for k in ['tp','fp','fn'])
        base = bundle/'models'/(n.split('_',1)[0]+'_fp32.tflite')
        summaries.append({'model':n,'n':len(result),'iou_macro':float(np.mean([r['iou'] for r in result])),
                          'dice_macro':float(np.mean([r['dice'] for r in result])),
                          'accuracy':float(np.mean([r['accuracy'] for r in result])),
                          'iou_micro':(tp+1e-6)/(tp+fp+fn+1e-6),'dice_micro':(2*tp+1e-6)/(2*tp+fp+fn+1e-6),
                          'bytes':path.stat().st_size,'size_reduction_vs_fp32_pct':100*(1-path.stat().st_size/base.stat().st_size),
                          'bench_n':len(invoke),'invoke_mean_ms':float(np.mean(invoke)),
                          'invoke_p50_ms':float(np.percentile(invoke,50)),'invoke_p95_ms':float(np.percentile(invoke,95)),
                          'invoke_fps':1000/float(np.mean(invoke)), 'io_pipeline_mean_ms':float(np.mean(pipeline)),
                          'io_pipeline_fps':1000/float(np.mean(pipeline))})
        del pred
        table(out/'per_image.csv', rows); table(out/'summary.csv', summaries); table(out/'benchmark.csv',bench_rows)
        dump(out/'environment.json',env)
    deltas = []
    for n in variants:
        family, kind = n.split('_',1)
        if kind=='fp32': continue
        orig = by_model[family+'_fp32']; quant=by_model[n]
        di = np.array([b['iou']-c['iou'] for c,b in zip(orig,quant)])
        dd = np.array([b['dice']-c['dice'] for c,b in zip(orig,quant)])
        deltas.append({'model':n,'delta_iou_pp':float(100*di.mean()),'delta_dice_pp':float(100*dd.mean()),
                       'images_iou_decreased':int((di<0).sum()),'images_iou_equal':int((di==0).sum()),
                       'images_iou_increased':int((di>0).sum())})
    table(out/'paired_delta.csv',deltas)
    # Transparent sample selection, not only attractive results.
    rank = sorted(range(len(records)),key=lambda i:by_model['fast_dynamic'][i]['iou'])
    drop = sorted(range(len(records)),key=lambda i:by_model['fast_dynamic'][i]['iou']-by_model['fast_fp32'][i]['iou'])
    choices = [('worst',rank[0]),('median',rank[len(rank)//2]),('best',rank[-1]),('largest_drop',drop[0])]
    for img in a.sample:
        match=[i for i,r in enumerate(records) if r['image']==img or Path(r['image']).stem==img]
        if len(match)!=1: raise ValueError(f'Unknown sample: {img}')
        choices.append(('requested',match[0]))
    fig_names = ['fast_fp32','fast_dynamic','enet_dynamic']
    if a.include_full_int8: fig_names+=['fast_full_int8']
    if a.include_legacy: fig_names+=['fast_legacy','enet_legacy']
    predictors={n:Predictor(bundle/'models'/(n+'.tflite'),a.threads,interpreter) for n in fig_names}
    selection=[]
    for k,(why,i) in enumerate(choices):
        r=records[i]
        with np.load(bundle/'samples'/r['sample']) as z:
            x,y=z['x'],z['y']; preds={n:p(x)[0]>.5 for n,p in predictors.items()}
        filename=f'{k+1:02d}_{why}.png'
        figure(out/'figures'/filename,x,y,preds,fig_names,r['image'])
        selection.append({'reason':why,'image':r['image'],'figure':filename})
    table(out/'selected_samples.csv',selection)
    env['temperature_after']=cmd('vcgencmd','measure_temp'); env['throttled_after']=cmd('vcgencmd','get_throttled')
    dump(out/'environment.json',env)
    shutil.copy2(bundle/'manifest.json',out/'manifest.json')
    print(json.dumps(summaries,indent=2),flush=True)
    print('Results:',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='mode',required=True)
    s=subs.add_parser('prepare'); s.add_argument('--repo',default='.'); s.add_argument('--data-root',required=True)
    s.add_argument('--bundle',default='revision_bundle'); s.add_argument('--full-int8',action='store_true')
    s.add_argument('--calibration',type=int,default=200); s.add_argument('--seed',type=int,default=42); s.set_defaults(func=prepare)
    s=subs.add_parser('eval'); s.add_argument('--bundle',required=True); s.add_argument('--output',required=True)
    s.add_argument('--threads',type=int,default=4); s.add_argument('--warmup',type=int,default=20)
    s.add_argument('--repeats',type=int,default=3); s.add_argument('--bench-images',type=int,default=50)
    s.add_argument('--limit',type=int,default=0,help='Smoke test only; 0 = entire test split')
    s.add_argument('--include-legacy',action='store_true'); s.add_argument('--include-full-int8',action='store_true')
    s.add_argument('--sample',action='append',default=[]); s.set_defaults(func=evaluate)
    a=p.parse_args(); a.func(a)

if __name__=='__main__': main()

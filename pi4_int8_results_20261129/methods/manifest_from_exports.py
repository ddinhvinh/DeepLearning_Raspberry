"""Recover the final manifest after a Windows TF teardown fault following both exports."""
import argparse
import ast
import json
import random
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from review_experiment import dump, sha, split_check


def main():
    parser = argparse.ArgumentParser()
    for arg in ('repo', 'previous', 'bundle', 'report'):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    prior = json.loads((a.previous / 'manifest.json').read_text(encoding='utf-8'))
    log = (a.report / 'export.log').read_text(encoding='utf-8', errors='replace')
    audits = json.loads((a.report / 'int8_audit.json').read_text(encoding='utf-8'))
    if len(audits) != 2 or not all(x['integer_graph'] for x in audits):
        raise ValueError('Failed integer graph audit')
    data = a.repo / 'processed_binary'
    test, train = [split_check(a.repo, data, s) for s in ('test', 'train')]
    if {p.stem for p,_ in train} & {p.stem for p,_ in test}:
        raise ValueError('Split overlap')
    if len(test) != 1561 or sha(a.bundle/'samples.csv') != sha(a.previous/'samples.csv'):
        raise ValueError('Test input mismatch')
    if sha(a.repo/'tf_dataset.py') != prior['preprocess_sha256'] or sha(a.repo/'splits/test.txt') != prior['test_split_sha256']:
        raise ValueError('Input provenance mismatch')
    cal = random.Random(42).sample(train, 200)
    prior.update(repo_commit=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip(),
                 calibration={'seed':42,'train_only':True,'images':[{'name':p.name,'sha256':sha(p)} for p,_ in cal]},
                 tensorflow_export=version('tensorflow'), python_export=sys.version,
                 recovery_note='Reconstructed from written TFLites, equivalent base manifest, deterministic calibration selection, and export log after Windows converter exited during final teardown.',
                 samples_csv_sha256=sha(a.bundle/'samples.csv'), eval_script_sha256=sha(a.report/'methods/review_experiment.py'))
    for family, info in prior['models'].items():
        cp = info['checkpoint']
        if not (sha(a.bundle/'checkpoints'/cp) == sha(a.repo/'models'/cp) == info['checkpoint_sha256']):
            raise ValueError(f'Checkpoint mismatch: {family}')
        for item in info['variants'].values():
            if sha(a.bundle/'models'/item['file']) != item['sha256']:
                raise ValueError(f'Baseline differs: {family} {item["file"]}')
        diffs = ast.literal_eval(re.search(r'FP32 Keras spotcheck '+family+r': (\[[^\]]+\])', log).group(1))
        info['fp32_keras_spotcheck_max_abs'] = max(diffs)
        if max(diffs) > 1e-3:
            raise ValueError(f'FP32 spot check failed: {family}')
        target = a.bundle/'models'/(family+'_full_int8.tflite')
        digest = sha(target)
        if not any(x['file'] == target.name and x['sha256'] == digest for x in audits):
            raise ValueError('Audit digest mismatch')
        info['variants']['full_int8'] = {'file': target.name, 'bytes': target.stat().st_size, 'sha256': digest}
    dump(a.bundle/'manifest.json', prior)


if __name__ == '__main__':
    main()

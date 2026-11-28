"""Attach the prior test cache after verifying it uses the same sample index."""
import argparse
import hashlib
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('new_bundle', type=Path)
    parser.add_argument('previous_bundle', type=Path)
    args = parser.parse_args()
    if digest(args.new_bundle / 'samples.csv') != digest(args.previous_bundle / 'samples.csv'):
        raise SystemExit('Sample indexes differ; transfer the matching samples folder instead.')
    cache = (args.previous_bundle / 'samples').resolve(strict=True)
    if len(list(cache.glob('*.npz'))) != 1561:
        raise SystemExit('Previous cache is incomplete.')
    dest = args.new_bundle / 'samples'
    if not (dest.is_symlink() and dest.resolve() == cache):
        dest.symlink_to(cache, target_is_directory=True)
    print('Linked test cache; eval will verify each NPZ against its SHA-256.')

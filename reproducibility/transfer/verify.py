"""Verify all restored transfer artifacts against the published release manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    total = 0
    for name, expected in manifest['files'].items():
        relative = Path(name).relative_to('Transfer_checkpoints')
        path = root/relative
        if not path.is_file():raise SystemExit(f'Missing artifact: {relative}')
        if path.stat().st_size != expected['bytes']:raise SystemExit(f'Size mismatch: {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected['sha256']:
            raise SystemExit(f'SHA256 mismatch: {relative}')
        total += 1
    print(f'Verified {total} transfer artifacts against the release manifest.')


if __name__ == '__main__':main()

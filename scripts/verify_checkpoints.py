"""Verify downloaded release checkpoint files without deserializing them."""
from pathlib import Path
import argparse
import hashlib
import json

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    records = json.loads((root / 'checkpoints_manifest.json').read_text())
    checked = 0
    for rec in records:
        path = args.directory / rec['asset_name']
        if not path.exists() and rec.get('source_path', '').startswith('drive_'):
            historical_name = rec['source_path'].replace('/', '__').replace('=', '.')
            path = args.directory / historical_name
        if not path.exists():
            continue
        checksum = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                checksum.update(chunk)
        digest = checksum.hexdigest()
        assert path.stat().st_size == rec['bytes'] and digest == rec['sha256'], f'Checksum mismatch: {path.name}'
        print(f'OK {path.name}')
        checked += 1
    print(f'Checked {checked} downloaded assets; {len(records)-checked} were not downloaded.')
    if not checked:
        parser.exit(1, 'No known checkpoint assets found in that directory.\n')

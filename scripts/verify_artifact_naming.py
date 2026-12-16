"""Check current filenames, checksum entries and optional public Zenodo metadata."""
from pathlib import Path
import argparse,json,re
from urllib.request import urlopen
from urllib.parse import unquote,urlparse

ROOT=Path(__file__).resolve().parents[1]
OLD_NAME=re.compile(r'drive_run[12][^\s"<>]*__[^\s"<>]*\.pt')
SHORT_LABEL=re.compile(r'\bE[12]\b|E[1]_[E][2]')

def checksum_rows(text):
    rows={}
    for line in text.splitlines():
        if not line.strip():continue
        checksum,name=line.split(None,1);name=name.strip().lstrip('*')
        assert re.fullmatch('[0-9a-f]{64}',checksum),name
        assert name not in rows,('duplicate checksum entry',name)
        rows[name]=checksum
    return rows

def fetch(url):
    with urlopen(url,timeout=90) as response:return response.read()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zenodo',action='store_true',help='Also check the current public checkpoint record.')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'checkpoints_manifest.json').read_text())
    expected={r['asset_name']:r['sha256'] for r in manifest}
    assert len(expected)==len(manifest)==40
    assert checksum_rows((ROOT/'SHA256SUMS.txt').read_text())==expected
    for row in manifest:
        assert unquote(Path(urlparse(row['download_url']).path).name)==row['asset_name']
    scanned=0
    for p in ROOT.rglob('*'):
        if not p.is_file() or any(part in {'.git','__pycache__','generated'} for part in p.parts):continue
        try:text=p.read_text(encoding='utf-8')
        except (UnicodeError,OSError):continue
        assert not OLD_NAME.search(text),('obsolete flattened checkpoint name',str(p.relative_to(ROOT)))
        # One historical comment is preserved byte-for-byte in the original training module.
        # Pin the complete module hash so this cannot hide unrelated naming changes.
        if p.relative_to(ROOT).as_posix() == 'code/cube2mid_v12/run_experiment.py':
            import hashlib
            assert hashlib.sha256(p.read_bytes()).hexdigest() == '0d453e1c08030dfad0738404d12a85f04e551256e8e965fa345287ed1dc74e3a'
        else:
            assert not SHORT_LABEL.search(text),('use full run identifiers',str(p.relative_to(ROOT)))
        assert not SHORT_LABEL.search(p.name),('use descriptive public filenames',p.name)
        scanned+=1
    print(f'Checked {scanned} current text files; all {len(expected)} checksum names match the manifest; no obsolete flattened download names.')
    if args.zenodo:
        archive=json.loads((ROOT/'docs/ZENODO_CHECKPOINT_ARCHIVE.json').read_text())
        record_id=archive['record_url'].rstrip('/').rsplit('/',1)[1]
        record=json.loads(fetch('https://zenodo.org/api/records/'+record_id))
        files={r['key']:r for r in record['files']}
        assert archive['checkpoint_count']==len(expected)
        assert {name for name in files if name.endswith('.pt')}==set(expected)
        for name in ['README.md','SHA256SUMS.txt','checkpoints_manifest.json','LICENSE-RESULTS-CHECKPOINTS.md','CC-BY-4.0.txt']:
            text=fetch(files[name]['links']['self']).decode('utf-8')
            assert not OLD_NAME.search(text),('obsolete public Zenodo name',name)
            assert not SHORT_LABEL.search(text),('use full public run identifiers',name)
            if name=='SHA256SUMS.txt':assert checksum_rows(text)==expected
            if name=='checkpoints_manifest.json':assert json.loads(text)==manifest
        summary=fetch(files['completed_width_runs.json']['links']['self']).decode('utf-8')
        assert not SHORT_LABEL.search(summary)
        assert json.loads(summary)==json.loads((ROOT/'docs/completed_width_runs.json').read_text())
        print(f'Public Zenodo record {record_id}: all {len(expected)} names, checksum entries and manifest values match; all 6 support files checked.')

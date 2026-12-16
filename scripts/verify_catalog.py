"""Check tracker-derived statuses, artifact links and navigation without training."""
from pathlib import Path
import json
import re
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    data=json.loads((ROOT/'experiments/catalog.json').read_text(encoding='utf-8'))
    entries=data['entries']
    assert len(entries)==85
    assert len({r['tracker_id'] for r in entries})==85
    assert sum(r['tracker_done'] for r in entries)==68
    assert sum(r['completion_confirmed'] for r in entries)==70
    expected_models={m['download_url'] for m in json.loads((ROOT/'checkpoints_manifest.json').read_text())}
    for row in entries:
        assert row['tracker_done']==(row['tracker_done_original'].strip().lower() in {'true','done'})
        assert row['completion_confirmed']==(row['tracker_done'] or row['tracker_id'] in {76,81})
        if not row['completion_confirmed']:
            assert row['status']!='completed'
        assert not row['status'].startswith('follow-up'),row['id']
        if row['tracker_id'] in {76,81}:
            assert row['status']=='completed' and row['run_id'] and row['checkpoint_assets']
            assert '2026-12-16' in row['completion_evidence']
        for name in row['artifact_paths']:
            assert (ROOT/name).exists(),(row['id'],name)
        for model in row['checkpoint_assets']:
            assert model['url'] in expected_models,(row['id'],model['name'])
        if row['run_id']:
            raw=json.loads((ROOT/'results'/row['run_id']/'results.json').read_text(encoding='utf-8'))
            for d,metric in row['archived_shared_sample_metrics'].items():
                cell=raw['test_heldout_G/uniform']['per_distance'][d]
                assert metric['n']==cell['n']
                assert metric['correct']==round(cell['n']*cell['valid_midpoint'])
    principal={p.parent.name for p in (ROOT/'results').glob('*/results.json')}
    mapped={r['run_id'] for r in entries}
    assert principal<=mapped
    markdown=[ROOT/'README.md',ROOT/'START_HERE.md',ROOT/'code/README.md',ROOT/'notebooks/README.md',*list((ROOT/'experiments').rglob('*.md'))]
    links=0
    for p in markdown:
        for target in re.findall(r'\]\(([^()]*(?:\([^()]*\)[^()]*)*)\)',p.read_text(encoding='utf-8')):
            if target.startswith(('http://','https://','#','mailto:')):continue
            target=unquote(target.split('#',1)[0].strip('<>'))
            if not target:continue
            assert (p.parent/target).exists(),(str(p.relative_to(ROOT)),target)
            links+=1
    print(f'Verified {len(entries)} tracker records, all {len(principal)} principal run mappings, exact linked counts, model URLs and {links} internal navigation links.')
    print('frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 completion is artifact-confirmed; 70 complete activities, original 68 tracker checkboxes preserved. No training follow-ups remain. No training was performed.')

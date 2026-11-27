"""Resolve the transition between the original third-layer hit and over-high strikes."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from search import run

OUT = Path(__file__).resolve().parent


def main():
    config = json.loads((OUT/'config.json').read_text())
    summary = json.loads((OUT/'summary.json').read_text())
    assert summary['status'] == 'complete'
    rows = summary['results']
    config['refinement_factors'] = [1.15,1.25,1.35]
    (OUT/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run,factor) for factor in config['refinement_factors']]):
            rows.append(future.result())
            (OUT/'summary.json').write_text(json.dumps(dict(status='refining',results=rows),indent=2)+'\n')
    checks = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
              for p,h in config['protected_sha256'].items()}
    assert all(checks.values())
    (OUT/'summary.json').write_text(json.dumps(dict(status='complete',results=rows,source_preserved=checks),indent=2)+'\n')

if __name__ == '__main__':
    main()

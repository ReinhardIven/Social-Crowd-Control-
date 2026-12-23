"""Stream and verify the CPU-generated predictive APF demonstrations."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def inspect_cache(root):
    root = Path(root)
    cfg = json.loads((root/'config.json').read_text())
    if cfg['expert'] != 'field' or not cfg['navigation_shaping'] or cfg['tuned_orca']:
        raise ValueError('Expected predictive APF with the shared navigation reward')
    episodes, hashes = [], {}
    terminal = {'success': 1., 'timeout': -.75, 'collision': -1.}
    for start in range(0, cfg['il_episodes'], 100):
        path = root/'apf'/f'{start:05d}.npz'
        with np.load(path, allow_pickle=False) as data:
            rows, lengths, outcomes = data['rows'], data['lengths'], data['outcomes']
        count = min(100, cfg['il_episodes']-start)
        if len(lengths) != count or len(outcomes) != count or not np.all((lengths>0)&(lengths<=167)):
            raise ValueError(f'Invalid episode counts or lengths in {path}')
        if rows.dtype != np.float32 or rows.shape != (sum(lengths), 130) or not np.isfinite(rows).all():
            raise ValueError(f'Invalid transition tensor in {path}')
        offset = 0
        for i, (length, outcome) in enumerate(zip(lengths, outcomes), start):
            trajectory = rows[offset:offset+length]
            offset += length
            if (trajectory[:-1,-1].any() or trajectory[-1,-1] != 1 or
                    trajectory[-1,-2] != terminal[outcome] or (outcome=='timeout' and length!=167)):
                raise ValueError(f'Incorrect terminal transition in episode {i}')
            if not np.array_equal(trajectory[:-1,64:128], trajectory[1:,:64]):
                raise ValueError(f'Discontinuous transition in episode {i}')
            n = 0 if i%12 == 0 else (4,6,8,10,10,12)[i%6]
            episodes.append(dict(episode=i, humans=n, noisy=bool(n and i%2), outcome=str(outcome),
                                 steps=int(length), seconds=round(.15*int(length),2)))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (root/'apf_episodes.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    manifest = dict(teacher='predictive APF', episodes=len(episodes),
                    transitions=sum(r['steps'] for r in episodes), sha256=hashes)
    (root/'apf_manifest.json').write_text(json.dumps(manifest,indent=2))
    return cfg, episodes, manifest


def report(rows):
    from statistics import mean
    print(f"{'People':>8} {'Cases':>6} {'Success':>9} {'Collision':>10} {'Timeout':>9} {'Success time':>14}")
    for group in ['All','Crowded',*sorted({r['humans'] for r in rows})]:
        batch = [r for r in rows if group=='All' or (group=='Crowded' and r['humans']) or r['humans']==group]
        if not batch:
            continue
        times = [r['seconds'] for r in batch if r['outcome']=='success']
        rates = [mean(r['outcome']==o for r in batch) for o in ('success','collision','timeout')]
        duration = f'{mean(times):.2f} s' if times else 'n/a'
        print(f'{group:>8} {len(batch):6} {rates[0]:9.1%} {rates[1]:10.1%} {rates[2]:9.1%} {duration:>14}')

"""CUDA SARL training with tuned ORCA demonstrations. Windows workers import only NumPy and simulation code."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import json
import argparse
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent / 'runs' / 'sarl_orca_gpu'
WORKERS = 4


def generate(job):
    from sarl_workers import episode
    cfg, start, path = job
    if not path.exists():
        rows, lengths, outcomes = [], [], []
        for ep in range(start, min(start+100, cfg.il_episodes)):
            rng = np.random.default_rng([cfg.scenario_seed, ep, 0])
            try:
                next(episode(ep, cfg, rng, demo=True))
            except StopIteration as end:
                data, outcome, _ = end.value
                rows.append(data)
                lengths.append(len(data))
                outcomes.append(outcome)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, rows=np.concatenate(rows), lengths=lengths, outcomes=outcomes)
        tmp.replace(path)
    return start


def prepare(root, cfg, workers):
    folder = root/'orca'
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(SimpleNamespace(**vars(cfg)), i, folder/f'{i:05d}.npz')
            for i in range(0, cfg.il_episodes, 100)]
    missing = [job for job in jobs if not job[2].exists()]
    if missing:
        with mp.get_context('spawn').Pool(workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(generate, missing), 1):
                print(f'ORCA blocks {len(jobs)-len(missing)+i}/{len(jobs)}', flush=True)
    return [j[2] for j in jobs]


def configure(root, cfg):
    root.mkdir(parents=True, exist_ok=True)
    file = root/'config.json'
    if file.exists():
        if type(cfg).load(file) != cfg:
            raise ValueError('Run folder already has a different configuration')
        return
    file.write_text(json.dumps(vars(cfg), indent=2))


if __name__ == '__main__':
    from sarl_variants import Training
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT, help='Fresh or existing run directory')
    parser.add_argument('--workers', type=int, choices=range(1,13), default=WORKERS)
    args = parser.parse_args()
    ROOT = args.run_dir.resolve()
    WORKERS = args.workers
    config = Training(tuned_orca=True, orca_horizon=2.5)
    configure(ROOT, config)
    import torch
    from sarl_fast_il import train
    from sarl_parallel import resume
    torch.set_num_threads(1)
    print('SARL ORCA GPU |', torch.cuda.get_device_name(0), flush=True)
    if not (ROOT/'best.pt').exists():
        paths = prepare(ROOT, config, WORKERS)
        train(paths, config, ROOT, graphs=os.getenv('SARL_GRAPHS','1')=='1')
    torch.cuda.empty_cache()
    result = resume(ROOT, workers=WORKERS)
    print('Finished', result/'best.pt', flush=True)

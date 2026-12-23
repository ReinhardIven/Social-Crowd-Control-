"""Batched SARL rollouts. Workers own CPU simulation, the parent owns CUDA."""
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch
import Shared.sarl_agent as a

from types import SimpleNamespace
from Shared.sarl_workers import WIDTH, ACTIONS, demonstrations, worker


@torch.no_grad()
def choose(requests, planner, device):
    rf, pf, rewards, terminal = zip(*requests)
    padded = np.broadcast_to(a.DUMMY_ROW, (len(pf), ACTIONS, max(p.shape[1] for p in pf), 5)).copy()
    for i, p in enumerate(pf):
        padded[i, :, :p.shape[1]] = p
    values, _ = planner.net(torch.from_numpy(np.concatenate(rf)).to(device),
                            torch.from_numpy(padded).flatten(0, 1).to(device))
    q = np.stack(rewards) + planner.gamma * (~np.stack(terminal)) * values.view(-1, ACTIONS).cpu().numpy()
    return q.argmax(1).tolist()


def collect(pipes, start, count, planner, device, cfg):
    active = pipes[:count]
    results = {}
    planner.net.eval()
    for ep, pipe in enumerate(active, start):
        pipe.send((ep, cfg.epsilon(ep)))
    while active:
        requests, pending = [], []
        for pipe in active:
            data = pipe.recv()
            if len(data) == 2:
                results[pipe] = data
            else:
                requests.append(data)
                pending.append(pipe)
        if requests:
            for pipe, action in zip(pending, choose(requests, planner, device)):
                pipe.send(action)
        active = pending
    return [results[p] for p in pipes[:count]]


class Replay:
    def __init__(self, capacity, device):
        self.data = torch.zeros((capacity, 2*WIDTH+2), device=device)
        self.size = self.cursor = 0

    def add(self, rows):
        cap = len(self.data)
        batch = torch.from_numpy(rows[-cap:]).to(self.data.device)
        first = min(cap-self.cursor, len(batch))
        self.data[self.cursor:self.cursor+first] = batch[:first]
        self.data[:len(batch)-first] = batch[first:]
        self.cursor = (self.cursor + len(batch)) % cap
        self.size = min(cap, self.size + len(batch))

    def learn(self, planner, target, optimizer, cfg):
        if self.size < max(cfg.warmup, cfg.rl_batch):
            return
        planner.net.train()
        indices = torch.tensor([random.sample(range(self.size), cfg.rl_batch)
                                for _ in range(cfg.updates)], device=self.data.device)
        for ids in indices:
            batch = self.data.index_select(0, ids)
            state, nxt, reward, done = batch.split([WIDTH, WIDTH, 1, 1], dim=1)
            with torch.no_grad():
                future, _ = target(nxt[:, :4], nxt[:, 4:].reshape(-1, 12, 5))
                y = reward[:, 0] + (1-done[:, 0])*planner.gamma*future
            value, _ = planner.net(state[:, :4], state[:, 4:].reshape(-1, 12, 5))
            loss = torch.nn.functional.smooth_l1_loss(value, y, beta=.1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.net.parameters(), .5)
            optimizer.step()


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def resume(source, workers=4, device='cuda', limit=None, directory='parallel_rl'):
    source = Path(source)
    cfg = a.Training.load(source/'config.json')
    out = source / directory
    if out.resolve().parent != source.resolve():
        raise ValueError('Use a separate subfolder for RL')
    out.mkdir(exist_ok=True)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if not 1 <= workers <= 12:
        raise ValueError('Select 1 to 12 workers')
    total = cfg.rl_episodes if limit is None else min(limit, cfg.rl_episodes)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    initial = out/'initial.pt'
    if not initial.exists():
        if not (source/'best.pt').exists():
            raise FileNotFoundError('Wait for [Stage 1 IL] and interrupt the original notebook first.')
        weights = torch.load(source/'best.pt', map_location='cpu', weights_only=True)
        save(weights, initial)
        (out/'config.json').write_text(json.dumps(vars(cfg), indent=2))
    if a.Training.load(out/'config.json') != cfg:
        raise ValueError('Source configuration changed')
    planner = a.SARLPlanner(str(initial), config=cfg)
    planner.net.to(device)
    target = a.SARLPlanner(config=cfg).net.to(device).eval()
    target.load_state_dict(planner.net.state_dict())
    optimizer = torch.optim.Adam(planner.net.parameters(), lr=cfg.rl_lr, fused=True if cfg.shaped and device=="cuda" else None)
    replay = Replay(cfg.capacity, device)
    latest = out/'latest.pt'
    completed = 0
    outcomes = []
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        planner.net.load_state_dict(state['online'])
        target.load_state_dict(state['target'])
        optimizer.load_state_dict(state['optimizer'])
        replay.data.copy_(state['data'])
        replay.size, replay.cursor = state['size'], state['cursor']
        completed, best = state['completed'], state['best']
        outcomes = state['outcomes']
        random.setstate(state['random'])
        save(state['best_weights'], out/'best.pt')
        del state
    else:
        if cfg.seed_replay:
            # Older runs may already have an exact replay snapshot in this folder.
            legacy = out/'demonstrations.npy'
            replay.add(np.load(legacy, allow_pickle=False) if legacy.exists() else demonstrations(cfg))
        best, msg = a._eval_mujoco_val(planner)
        print('Starting validation', msg, flush=True)
        save(a._snapshot(planner.net), out/'best.pt')
    print(f'{completed}/{total} episodes | {workers} workers | {device} | replay {replay.size}', flush=True)
    if completed >= total:
        return out
    ctx = mp.get_context('spawn')
    pipes, processes = [], []
    try:
        for _ in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, SimpleNamespace(**vars(cfg))), daemon=True)
            proc.start()
            child.close()
            pipes.append(parent)
            processes.append(proc)
        start = time.monotonic()
        previous = completed
        while completed < total:
            count = min(workers, total-completed, cfg.validate_every-completed%cfg.validate_every,
                        cfg.target_every-completed%cfg.target_every)
            for rows, result in collect(pipes, completed, count, planner, device, cfg):
                replay.add(rows)
                replay.learn(planner, target, optimizer, cfg)
                outcomes.append(result)
                completed += 1
            if completed % cfg.target_every == 0:
                target.load_state_dict(planner.net.state_dict())
            validate = completed % cfg.validate_every == 0 or completed == total
            if validate:
                score, msg = a._eval_mujoco_val(planner)
                if score > best:
                    best = score
                    save(a._snapshot(planner.net), out/'best.pt')
                print(f'RL {completed} | training success {outcomes.count("success")/len(outcomes):.1%} | {msg}', flush=True)
                outcomes = []
            if completed % cfg.target_every == 0 or validate:
                save(dict(completed=completed, online=a._snapshot(planner.net),
                          target=a._snapshot(target), optimizer=optimizer.state_dict(),
                          data=replay.data.cpu(), cursor=replay.cursor, size=replay.size,
                          random=random.getstate(), outcomes=outcomes, best=best,
                          best_weights=torch.load(out/'best.pt', map_location='cpu', weights_only=True)), latest)
                rate = (completed-previous)/(time.monotonic()-start)
                print(f'Saved {completed}/{total} | {rate:.2f} episodes/s | best {best:.3f}', flush=True)
    finally:
        for pipe in pipes:
            pipe.close()
        for proc in processes:
            proc.join(timeout=1)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    return out

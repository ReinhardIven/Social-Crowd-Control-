"""Parallel training environments. Keep CUDA imports in the parent process."""
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import Shared.sarl_sim as a

# Fixed-width storage for the project's largest training crowd.
WIDTH = 4 + 12 * a.PAIR_DIM
ACTIONS = len(a.CANDIDATE_ACTIONS)


def pack(state):
    rf, pf = state
    out = np.empty(WIDTH, np.float32)
    out[:4] = rf
    pairs = out[4:].reshape(12, 5)
    pairs[:] = a.DUMMY_ROW
    pairs[:len(pf)] = pf
    return out


def episode(ep, cfg, rng, demo=False):
    """Yield greedy action requests, then return one episode of transitions."""
    tuned_orca = getattr(cfg, 'tuned_orca', False)
    shaped = tuned_orca or getattr(cfg, "navigation_shaping", False)
    if shaped:
        from Shared.sarl_sim import navigation_reward
    score = navigation_reward if shaped else a.compute_sarl_reward
    n = 0 if ep % (12 if demo else 15) == 0 else (4, 6, 8, 10, 10, 12)[ep % 6]
    pos, goal, starts, goals = a._generate_training_scenario(n, rng)
    starts = np.asarray(starts, dtype=float).reshape(-1, 2)
    goals = np.asarray(goals, dtype=float).reshape(-1, 2)
    humans = starts.copy()
    args = (humans, np.zeros_like(humans), goals, starts, [None]*n,
            [np.zeros(2) for _ in range(n)], bool(ep % 2 and n), rng)
    hp = [h.copy() for h in humans if np.linalg.norm(h-pos) <= a.SENSE_RANGE]
    hv = [np.zeros(2) for _ in hp]
    theta = v = w = 0.
    side = 1 if demo and rng.random() < .5 else -1
    state = pack(a.build_sarl_features(pos, theta, v, goal, hp, hv))
    history = []
    rewards = []
    distance = float(np.linalg.norm(goal-pos))
    outcome = 'timeout'
    for step in range(167):
        if demo:
            if cfg.expert == 'orca':
                command = a.orca_teacher(pos, theta, v, goal, hp, hv, a.R_SUM + (.20 if tuned_orca else 0.),
                                         a.CONTROL_DECISION_DT, cfg.orca_horizon, 4. if tuned_orca else 2.)
            else:
                command = a._il_demonstrator(pos, theta, goal, hp, hv, side=side)
        elif rng.random() < cfg.epsilon:
            command = a.CANDIDATE_ACTIONS[rng.integers(ACTIONS)]
        else:
            rf, pf, dn, clearance = a.candidates(pos, theta, goal, hp, hv)
            reward, terminal = zip(*(score(distance, float(d), float(c))
                                     for d, c in zip(dn, clearance)))
            index = yield rf, pf, np.asarray(reward), np.asarray(terminal)
            command = a.CANDIDATE_ACTIONS[index]
        pos, theta, v, w, gap, hp, hv = a._step_robot_and_sense(
            pos, theta, *command, v, w, *args)
        new_distance = float(np.linalg.norm(goal-pos))
        reward, done = score(distance, new_distance, gap)
        if shaped and step == 166 and not done:
            reward, done, outcome = -.75, True, 'timeout'
            timed_out = True
        else:
            timed_out = False
        nxt = pack(a.build_sarl_features(pos, theta, v, goal, hp, hv))
        if demo:
            rewards.append(reward)
        history.append(np.concatenate((state, nxt, np.array([reward, done], np.float32))))
        state, distance = nxt, new_distance
        if done:
            outcome = 'timeout' if timed_out else ('collision' if gap < 0 else 'success')
            break
    rows = np.stack(history)
    if demo:
        return rows, outcome, rewards
    if not demo:
        # Same left-right augmentation as _mirror_sample, interleaved in replay.
        rows = rows.repeat(2, axis=0)
        for start in (0, WIDTH):
            rows[1::2, start+2] *= -1
            rows[1::2, start+5:start+WIDTH:5] *= -1
            rows[1::2, start+7:start+WIDTH:5] *= -1
    return rows, outcome


def cache_folder(cfg):
    # Network, optimizer, discount and replay capacity do not affect expert trajectories.
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ('sarl_sim', 'sarl_workers', 'Day2_controllergoal', 'Day3_Estimation',
                 'Day3_ModellingCrowd', 'Day5_Sarl_Reward', 'robot_kinematics'):
        digest.update((root / (name + '.py')).read_text(encoding='utf8').encode())
    settings = [getattr(cfg, "navigation_shaping", False), getattr(cfg, "tuned_orca", False), cfg.expert, cfg.scenario_seed, float(cfg.orca_horizon) if cfg.expert == 'orca' else None]
    digest.update(json.dumps(settings).encode())
    return root.parent / 'demonstration_cache' / f'{cfg.expert}_{cfg.scenario_seed}_{digest.hexdigest()[:16]}'


def trajectories(cfg, rng):
    """Commit 100 episodes per chunk. Restore simulation RNG even on cache hits."""
    folder = cache_folder(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    print('Expert cache', folder, flush=True)
    for start in range(0, cfg.il_episodes, 100):
        stop = min(start + 100, cfg.il_episodes)
        path = folder / f'{start:05d}-{stop:05d}.npz'
        if not path.exists():
            print(f'Generating demonstrations {start}-{stop}/{cfg.il_episodes}', flush=True)
            blocks, lengths, outcomes, rewards = [], [], [], []
            for ep in range(start, stop):
                try:
                    next(episode(ep, cfg, rng, demo=True))
                except StopIteration as end:
                    rows, result, raw = end.value
                    blocks.append(rows)
                    lengths.append(len(rows))
                    outcomes.append(result)
                    rewards.extend(raw)
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                tmp = Path(f.name)
                np.savez_compressed(f, rows=np.concatenate(blocks), lengths=lengths,
                                    outcomes=outcomes, rewards=rewards,
                                    rng=json.dumps(rng.bit_generator.state))
            tmp.replace(path)
        else:
            print(f'Loading demonstrations {start}-{stop}/{cfg.il_episodes}', flush=True)
        with np.load(path, allow_pickle=False) as data:
            rows, rewards = data['rows'], data['rewards']
            rng.bit_generator.state = json.loads(data['rng'].item())
            offset = 0
            for length, outcome in zip(data['lengths'], data['outcomes']):
                yield rows[offset:offset+length], outcome, rewards[offset:offset+length]
                offset += length


def demonstrations(cfg):
    from collections import deque
    rng = np.random.default_rng(cfg.scenario_seed)
    replay = deque(maxlen=cfg.capacity)
    for rows, _, _ in trajectories(cfg, rng):
        replay.extend(rows)
    return np.stack(replay)


def worker(pipe, cfg):
    try:
        while (job := pipe.recv()) is not None:
            ep, cfg.epsilon = job
            sim = episode(ep, cfg, np.random.default_rng([cfg.scenario_seed, ep, 1]))
            action = None
            while True:
                try:
                    request = sim.send(action)
                except StopIteration as end:
                    pipe.send(end.value)
                    break
                pipe.send(request)
                action = pipe.recv()
    except EOFError:
        pass
    finally:
        pipe.close()

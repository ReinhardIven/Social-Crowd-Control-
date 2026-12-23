"""FP32 imitation updates with GPU-resident demonstrations and CUDA graph replay."""
import time
import numpy as np
import torch
from Shared.sarl_agent import SARLPlanner, _snapshot
from sarl_parallel import save
from Shared.sarl_workers import WIDTH


def dataset(paths, cfg, root):
    blocks, targets = [], []
    successes = collisions = count = 0
    discount = cfg.discount(.15)
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            rows = f['rows']
            blocks.append(rows)
            successes += int((f['outcomes']=='success').sum())
            collisions += int((f['outcomes']=='collision').sum())
            count += len(f['lengths'])
            offset = 0
            for length in f['lengths']:
                ret = 0.
                target = np.empty(length, dtype=np.float32)
                for idx in reversed(range(length)):
                    ret = float(rows[offset+idx,-2]) + discount*ret
                    target[idx] = ret
                targets.append(target)
                offset += length
            assert offset == len(rows)
    assert count == cfg.il_episodes
    raw = np.concatenate(blocks)
    del blocks
    folder = root/'parallel_rl'
    folder.mkdir(exist_ok=True)
    tmp = folder/'building.npy'
    np.save(tmp, raw[-cfg.capacity:])
    tmp.replace(folder/'demonstrations.npy')
    x = torch.from_numpy(raw[:, :WIDTH].copy()).cuda().repeat_interleave(2, dim=0)
    x[1::2, 2].neg_()
    x[1::2, 5::5].neg_()
    x[1::2, 7::5].neg_()
    y = torch.from_numpy(np.concatenate(targets)).cuda().repeat_interleave(2)
    print(f'Expert: {successes}/{count} successes, {collisions} collisions, '
          f'{count-successes-collisions} timeouts | {len(x)} IL samples', flush=True)
    return x, y


def train(paths, cfg, root, graphs=True):
    torch.manual_seed(cfg.seed)
    net = SARLPlanner(config=cfg).net.cuda().train()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.il_lr, fused=True, capturable=True)
    x, y = dataset(paths, cfg, root)
    checkpoint = root/'il_latest.pt'
    first = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        first = state['epoch']
        torch.cuda.set_rng_state(state['rng'])
    batch = cfg.il_batch
    ids = torch.empty(batch, dtype=torch.long, device='cuda')
    total = torch.zeros((), device='cuda')
    graph = None

    def update(index):
        data = x.index_select(0, index)
        pred, _ = net(data[:, :4], data[:, 4:].reshape(-1,12,5))
        loss = torch.nn.functional.smooth_l1_loss(pred, y.index_select(0,index), beta=.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., foreach=True)
        opt.step()
        total.add_(loss.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for epoch in range(first, cfg.epochs):
            start = time.monotonic()
            total.zero_()
            batches = torch.randperm(len(x), device='cuda').split(batch)
            for i, index in enumerate(batches):
                if not graphs or len(index)!=batch or (graph is None and i<5):
                    update(index)
                    continue
                ids.copy_(index)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        update(ids)
                    print('CUDA graph captured', flush=True)
                graph.replay()
            loss = total.item()/len(batches)
            if not np.isfinite(loss):
                raise FloatingPointError('IL loss diverged')
            steps = int(next(iter(opt.state.values()))['step'].item())
            assert steps == (epoch+1)*len(batches), (steps, epoch, len(batches))
            save(dict(net=_snapshot(net), optimizer=opt.state_dict(), epoch=epoch+1,
                      rng=torch.cuda.get_rng_state()), checkpoint)
            print(f'IL {epoch+1}/{cfg.epochs} | loss {loss:.6f} | {steps} updates | '
                  f'{time.monotonic()-start:.2f} s', flush=True)
        save(_snapshot(net), root/'best.pt')
    stream.synchronize()

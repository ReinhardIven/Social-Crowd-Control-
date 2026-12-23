# GPU training for differential-drive SARL with ORCA or predictive APF

Use the project root as your working directory. The tested environment was Windows x64, Python 3.14.3 and an NVIDIA RTX 4050 Laptop GPU. Use a driver compatible with CUDA 13.0.

## Install and run in PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r GPU-Training/requirements-sarl-gpu.txt
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -c "import torch, mujoco; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
.\.venv\Scripts\python.exe -u GPU-Training/train_sarl_orca_gpu.py 1>> sarl_orca_gpu.log 2>> sarl_orca_gpu_errors.log
```

The training command stays in the foreground. Monitor from another terminal with `Get-Content .\sarl_orca_gpu.log -Tail 12 -Wait` or run [SARL_GPU_Monitor.ipynb](SARL_GPU_Monitor.ipynb) in a separate .venv kernel. Use UTF-8 for logs if using Windows PowerShell 5.1, which can redirect output as UTF-16.

Restart with the same command after an interruption. Never run two trainers against the same folder. For a fresh run, pass `--run-dir runs/my_run` and change the log filenames to match the folder name. Set the monitor root to the same directory. Use `--workers 2` if memory is limited. The default is four. Set `$env:SARL_GRAPHS = "0"` before starting to disable CUDA graph capture.

The default schedule is 3,000 ORCA demonstrations, 50 imitation epochs and 10,000 RL episodes. Both stages use batch size 100. The training configuration lives in `Shared/sarl_variants.py` with overrides in `train_sarl_orca_gpu.py`. Cached demonstrations and weights are generated locally. Use a new run directory if you change the simulator, reward or expert. Exact GPU results may vary.

## Predictive artificial potential field teacher

Run [APF_Preparation.ipynb](APF_Preparation.ipynb) in the project kernel to prepare and verify 3,000 demonstrations. The trainer uses the original predictive field demonstrator, with a random tangential direction per episode. It shares the tuned ORCA training reward, scoring, model and schedule. The cache, reports and checkpoints use `runs/sarl_apf_gpu/`. Its demonstration blocks are in `apf/`.

For a terminal-only workflow, the first command prepares data and the second starts training. Use only one preparation process at a time.

```powershell
.\.venv\Scripts\python.exe -u GPU-Training/train_sarl_apf_gpu.py --prepare-only
.\.venv\Scripts\python.exe -u GPU-Training/train_sarl_apf_gpu.py 1>> sarl_apf_gpu.log 2>> sarl_apf_gpu_errors.log
```

The APF entry point uses the shared runner in `train_sarl_orca_gpu.py`. To evaluate APF weights, use `runs/sarl_apf_gpu/parallel_rl` in the loading example below.

## Files in runs/sarl_orca_gpu

- `config.json` stores the paper preset and the tuned ORCA switch.
- `orca/` stores the 3,000 new expert trajectories in 100-episode blocks.
- `il_latest.pt` restores the last complete imitation epoch including Adam and CUDA RNG state.
- `best.pt` at the experiment root is the final IL network.
- `parallel_rl/best.pt` is the selected network including the IL baseline.
- `parallel_rl/latest.pt` restores ongoing RL, including optimizer, target and replay. Updates are saved every 20 episodes and at validation.

## Method

The expert uses 20 cm extra planning clearance, a 2.5 s horizon and steering gain 4. The physical collision threshold remains 45 cm. Training scenes have independent per-episode RNG streams. Compare algorithms on shared test seeds rather than pairing historical demonstration indices.

The reward gives +1 for arrival, −1 for collision and −0.75 for timeout at the 167th step. Other steps give 0.15 times progress in metres minus 0.006 and a continuous proximity cost. The cost is 0.18 times the shortfall below 0.45 m plus 1.02 times the shortfall below 0.25 m. The planner keeps the one-step motion approximation.

IL uses FP32, fused Adam and CUDA graphs. Four CPU workers collect RL episodes with a shared policy until the group finishes. Each episode still contributes six gradient updates. Independent random streams and grouped collection change sample order relative to serial training.

Validation uses the original MuJoCo seeds. Crowded success is the primary ranking criterion. The secondary score penalizes collisions, timeouts, discomfort and time, and rewards empty-scene success. Compare individual metrics across experiments because the score scale changed.

## Load the selected model

```python
from pathlib import Path
from Shared.sarl_agent import SARLPlanner, Training

folder = Path("runs/sarl_orca_gpu/parallel_rl")
cfg = Training.load(folder / "config.json")
planner = SARLPlanner(str(folder / "best.pt"), config=cfg)
planner.net.to("cuda").eval()
```

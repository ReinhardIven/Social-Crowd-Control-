# Repository guide

The project runs a two-wheel differential-drive robot through a simulated pedestrian crowd. SARL uses attention to estimate state value and scores 24 candidate motion commands. The pretrained variants use the same network architecture and training schedule with different demonstration teachers.

## Set up and choose a model

Use the repository root as the working directory. The [README](README.md) shows CPU installation and evaluation commands. The [GPU setup guide](GPU-Training/SARL_GPU.md) records the tested Windows environment and CUDA-enabled PyTorch installation.

| Model | Teacher and files |
|---|---|
| [ORCA-SARL](Model-Pretrained/ORCA-SARL/) | Tuned ORCA-based demonstrations with differential-drive steering. The folder contains the validation-selected weights and run configuration. |
| [APF-SARL](Model-Pretrained/APF-SARL/) | Predictive artificial potential field demonstrations. The folder contains the validation-selected weights and run configuration. |
| Legacy SARL | `Model-Pretrained/sarl_weights.pt` belongs to the earlier network and is used by the historical comparison scripts. |

Keep `best.pt` and `config.json` together. The configuration selects the network, discount and reward rules. The copies in `Model-Pretrained/` are snapshots. Training outputs go under `runs/`.

## Reproduce the held-out test

```powershell
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model ORCA-SARL --device cuda
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model APF-SARL --device cuda
```

Omit `--device cuda` to use CPU. Small numerical differences can change an action in a close decision. Use the same device for comparisons. The default test uses seeds 0–19, 10 pedestrians per episode, 4 m sensing range and Gaussian position noise with 0.03 m standard deviation. Use `--episodes 1` for a quick setup check. Training validation uses crowded seeds 100–109 and an additional empty scene.

The robot starts at (−3, 0) m and heads for (3, 0) m. Pedestrians travel right to left or cross vertically. The episode succeeds within 0.20 m of the goal, ends in a collision below 0.45 m center-to-center distance, or times out after 25 seconds. Discomfort is the fraction of control ticks with under 0.25 m of surface clearance. Physics advances every 0.002 s, sensing and control every 0.05 s, and SARL selects an action every 0.15 s.

## Train and resume

- **CPU** Run `.\.venv\Scripts\python.exe -u CPU-Training/train_sarl.py` for the original serial workflow. See [CPU training](CPU-Training/README.md).
- **GPU** Run `.\.venv\Scripts\python.exe -u GPU-Training/train_sarl_apf_gpu.py` or substitute `train_sarl_orca_gpu.py`. The paper-style schedule uses 3,000 demonstrations, 50 imitation epochs and 10,000 reinforcement learning episodes with batches of 100. The accelerated trainer uses parallel CPU simulation and CUDA for network updates.
- **Preparation and monitoring** The [APF notebook](GPU-Training/APF_Preparation.ipynb) generates or verifies reusable CPU demonstrations. The [monitor](GPU-Training/SARL_GPU_Monitor.ipynb) uses redirected logs. The [GPU guide](GPU-Training/SARL_GPU.md) shows the log commands.
- **Checkpoints** Under a GPU run directory, `best.pt` is the completed imitation checkpoint. `parallel_rl/best.pt` is selected by validation and `parallel_rl/latest.pt` holds the state used for resuming. Restart with the same run directory to continue or choose a new `--run-dir` for a fresh experiment.

## Follow the code

| File | Role |
|---|---|
| `Shared/sarl_agent.py` | Planner, legacy value network, serial trainer and MuJoCo validation |
| `Shared/sarl_variants.py` | Training presets and paper-style value network |
| `Shared/sarl_sim.py` | Training simulator, demonstration policies, shaped reward and action predictions |
| `Shared/sarl_workers.py` | Episode collection and demonstration cache |
| `Shared/mujoco_crowd_env.py` | Test geometry, physics, sensing loop and metrics |
| `Shared/robot_kinematics.py` and `Shared/Day*.py` | Wheel commands, crowd forces, estimation, baseline planner and rewards |
| `GPU-Training/sarl_fast_il.py` and `GPU-Training/sarl_parallel.py` | CUDA imitation learning, parallel RL and checkpoint recovery |
| `Evaluation/` | Primary held-out evaluator and historical baseline analyses |
| `Reports/` | Prior reports, reference PDFs, figures, and video assets |
| `studio/` | MuJoCo Studio integration |

Run directories, logs, demonstration caches and sweep outputs are local artifacts. Historical reports and the current pretrained checkpoints may describe different experiment settings.

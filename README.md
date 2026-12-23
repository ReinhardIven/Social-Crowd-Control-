# Social Crowd Robot Navigation in MuJoCo

This project compares classical potential-field navigation with Socially Attentive Reinforcement Learning (SARL) for a differential-drive robot in a simulated pedestrian crowd. It includes two pretrained SARL models, one trained with ORCA demonstrations and the other with predictive Artificial Potential Field (APF) demonstrations.

## Quick start

Run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model ORCA-SARL
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model APF-SARL
```

Both commands evaluate the saved checkpoints on the same 20 held-out scenarios. For CUDA setup and training, see the [GPU guide](GPU-Training/SARL_GPU.md).

## Watch a run in MuJoCo
<img width="727" height="554" alt="image" src="https://github.com/user-attachments/assets/4e409b85-46d2-4b7d-9498-0e4267a3f6e5" />


Simulation of the test scenario in MuJoCo. Robot is Blue, Goal is Green


From the repository root in PowerShell, launch the viewer with a saved checkpoint.

```powershell
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model APF-SARL --view --seed 0
```

The viewer opens above the arena with the side panels hidden. Follow the blue robot through the crowd toward the green goal. The window closes when each episode ends. The terminal reports success, collision, timeout, and discomfort rates after the run.

| Option | Default | What it changes |
|---|---|---|
| `--view` | Off | Opens the top-down MuJoCo viewer. Omit it for evaluation without a window. |
| `--model` | `ORCA-SARL` | Selects `ORCA-SARL` or `APF-SARL`. |
| `--seed` | `0` | Sets the first scenario seed. Keep the seed and pedestrian count the same to compare models on the same crowd layout. |
| `--humans` | `10` | Sets the number of pedestrians. Use `0` for an empty arena. |
| `--episodes` | `1` with `--view`, otherwise `20` | Sets the number of episodes. The seed increases by one for each subsequent episode. |
| `--device` | `cpu` | Runs model inference on `cpu` or `cuda`. CUDA requires a compatible PyTorch installation. |

To watch three scenes with four pedestrians each, starting at seed 5:

```powershell
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model ORCA-SARL --view --humans 4 --seed 5 --episodes 3
```

## Repository layout

| Folder | Contents |
|---|---|
| [Model-Pretrained](Model-Pretrained/) | ORCA and APF checkpoints with their matching configurations |
| [Evaluation](Evaluation/) | Held-out MuJoCo tests and historical comparisons |
| [CPU-Training](CPU-Training/) | CPU trainer and robot control examples |
| [GPU-Training](GPU-Training/) | GPU trainers, demonstration preparation, and monitoring |
| [Shared](Shared/) | SARL models, robot control, crowd dynamics, and simulation |
| [Reports](Reports/) | Reports, papers, figures, and videos |

The [repository guide](REPOSITORY_GUIDE.md) describes the test scenario, training commands, and checkpoint recovery. The [project report](Reports/LAPORAN_HASIL.md) is available in Indonesian.

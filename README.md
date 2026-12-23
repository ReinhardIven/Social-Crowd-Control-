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

# Social Crowd Robot Navigation in MuJoCo

<<<<<<< Updated upstream
Proyek analisis perbandingan pendekatan **Classical (Force Field / SFM)** vs **Deep Learning (SARL — Socially Attentive Reinforcement Learning)** untuk navigasi robot *2-wheel differential drive* pada lingkup **Sensing, State Estimation, dan Motion Planning** menggunakan **MuJoCo**.
=======
This project compares classical potential-field navigation and Socially Attentive Reinforcement Learning (SARL) for a differential-drive robot in a simulated pedestrian crowd.

| Folders | What to find |
|---|---|
| [Model-Pretrained](Model-Pretrained/) | ORCA-trained and APF-trained SARL checkpoints with their configurations |
| [Evaluation](Evaluation/) | Held-out MuJoCo evaluation and earlier comparison scripts |
| [CPU-Training](CPU-Training/) | Serial CPU training and robot examples |
| [GPU-Training](GPU-Training/) | GPU trainers, APF preparation and monitoring notebooks |
| [Shared](Shared/) | SARL models and policies, crowd dynamics, robot control and MuJoCo |
| [Reports](Reports/) | Reports, reference papers, figures and videos |
>>>>>>> Stashed changes

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model ORCA-SARL
.\.venv\Scripts\python.exe Evaluation/evaluate.py --model APF-SARL
```

For matching CUDA evaluation or GPU training, follow the [GPU setup guide](GPU-Training/SARL_GPU.md). For the directory map, scenario settings, checkpoint conventions and workflow commands, see the [repository guide](REPOSITORY_GUIDE.md).

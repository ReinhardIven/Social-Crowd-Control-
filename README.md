# Social Crowd Robot Navigation in MuJoCo: Classical Force Field vs Deep Learning (SARL)

[Pelatihan SARL di GPU dengan demonstrasi ORCA](SARL_GPU.md) | [Monitor pelatihan](SARL_GPU_Monitor.ipynb)

Proyek analisis perbandingan pendekatan **Classical (Force Field / SFM)** vs **Deep Learning (SARL — Socially Attentive Reinforcement Learning)** untuk navigasi robot *2-wheel differential drive* pada lingkup **Sensing, State Estimation, dan Motion Planning** menggunakan **MuJoCo**.

## Struktur Berkas Utama
- `robot_kinematics.py` — Model kinematika *2-wheel differential drive* (`vw_to_wheel_vel`)
- `Day2_controllergoal.py` — Kontroler *closed-loop* dasar menuju target (`goal_controller`, `wrap_to_pi`)
- `Day3_ModellingCrowd.py` — Gaya tolak *Social Force Model* untuk kerumunan pejalan kaki (`compute_repulsion`)
- `Day3_Estimation.py` — Estimator posisi & kecepatan pejalan kaki (`alpha_beta_update`)
- `Day4_ForceField.py` & `Day4_tuning.py` — Perencana *Classical Force Field* dan *grid search* parameter $(A_{\text{rep}}, B_{\text{rep}})$
- `Day5_Sarl_Reward.py` & `sarl_agent.py` — Fungsi *reward*, arsitektur PyTorch `SARLValueNet` (*Attention + Value*), dan skrip *training*
- `mujoco_crowd_env.py` — Simulator arena & pejalan kaki di MuJoCo + perhitungan 6 metrik KPI
- `compare_ff_vs_sarl.py` — Evaluasi *apple-to-apple* (10 *seed*, 6 & 10 manusia) dan grafik `comparison_ff_vs_sarl.png`
- `LAPORAN_HASIL.md` — Ringkasan lengkap *Problem Formulation*, *System Modelling*, persamaan matematis, dan hasil eksperimen

## Cara Menjalankan
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python compare_ff_vs_sarl.py
```

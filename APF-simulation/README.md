# APF-fair simulation — classical baseline

Simulasi planner **APF Fair-Info** untuk skenario uji 10 pejalan kaki, 20 seed held-out (0–19), di MuJoCo. Folder ini berisi kode reproduksi, hasil per seed, trajektori, figur, animasi, dan laporan hasil.

## Ringkasan hasil test (seed 0–19)

| Metrik | Nilai |
|---|---:|
| Success Rate (SR) | **50.0%** (10/20) |
| Collision Rate (CR) | **40.0%** (8/20) |
| Timeout Rate (TO) | **10.0%** (2/20) |
| Navigation time, episode sukses | **20.805 ± 4.333 s** (median 22.65 s) |
| Discomfort rate, semua episode | **0.0721 ± 0.0662** |
| Path efficiency, episode sukses | **0.4685 ± 0.0964** |
| Angular jerk, semua episode | **1.121 ± 0.307 rad/s²** |
| Minimum clearance, semua seed | **−0.0280 m** |

`±` adalah standard deviation sampel (`ddof=1`). `T_nav` dan path efficiency dirata-ratakan hanya atas episode sukses; metrik lain atas 20 episode.

## Apa yang dimaksud “APF fair” di sini

Planner yang dipakai adalah `force_field_fair_planner` dari `repo/Shared/Day4_ForceField.py`: APF hibrida bergaya VFF–SFM dengan lookahead kecepatan konstan dan sidestep tangensial. Ini bukan implementasi kanonik Khatib. Konfigurasi yang dilaporkan adalah lengan **PF Fair-Info dengan `t_pred = 0.15 s`**, yaitu horizon prediksi satu langkah keputusan SARL. Parameter `A_rep=4.5`, `B_rep=0.55`, dan `k_tang=0.45` dipilih dari grid 36 konfigurasi pada **seed validasi 100–109** dengan skor `SR − 0.5·CR − 0.1·DR`; seed uji 0–19 tidak dipakai untuk memilih parameter.

Asumsi eksekusi mengikuti repositori: planner APF menghitung ulang perintah setiap tick kontrol 0,05 s dan perintah ditahan sampai tick berikutnya. Interval keputusan SARL 0,15 s adalah konteks protokol uji dan tidak mengubah laju kontrol APF pada hasil utama. Sebagai pemeriksaan tambahan, folder `sensitivity/decision_hold_015/` berisi varian ketika perintah APF juga ditahan 0,15 s.

## Skenario

| Setting | Nilai |
|---|---:|
| Robot | Two-wheel differential drive, MuJoCo |
| Radius robot / pejalan kaki | 0.15 m / 0.30 m |
| Pejalan kaki | 10 |
| Maksimum waktu episode | 25 s |
| Jangkauan sensor | 4 m |
| Noise posisi | Gaussian, σ = 0.03 m per koordinat |
| Timestep fisika | 0.002 s |
| Interval kontrol dan sensing | 0.05 s |
| Interval keputusan SARL | 0.15 s |
| Seed uji | 0–19 |
| Start → goal | (−3, 0) → (3, 0) m |
| Ambang sukses / tabrakan | 0.20 m dari goal / clearance < 0 |
| Ambang tidak nyaman | clearance < 0.25 m |

Clearance adalah jarak pusat-ke-pusat dikurangi `0.15 + 0.30 = 0.45 m`. Detail metrik dan definisi ada di `results/summary.json`.

## Struktur folder

| Path | Isi |
|---|---|
| `config.json` | Skenario, parameter planner, protokol seleksi validasi |
| `simulate.py` | Loop simulasi terrekam; menulis CSV, JSON, NPZ |
| `select_config.py` | Reproduksi grid validasi 100–109 (bukan data uji) |
| `verify_results.py` | Cek skema, trace, ringkasan, replay ke simulator repo |
| `plot_results.py` | Membuat tiga figur dari hasil |
| `animate_episode.py` | Render satu trace menjadi MP4 real-time |
| `analyze_local_minima.py` | Diagnosis kuantitatif dua episode timeout (trapping vs late arrival) |
| `requirements.txt` | Dependensi Python untuk folder ini |
| `HASIL_SIMULASI.md` | Laporan hasil, tabel per seed, interpretasi, keterbatasan |
| `results/per_seed.csv` | Satu baris per seed dengan semua metrik |
| `results/summary.json` | Agregat, definisi metrik, parameter, konfigurasi |
| `results/run_manifest.json` | Versi paket, commit repo, hash konfigurasi dan simulator |
| `results/trajectories/seed_XX.npz` | Trace robot, 10 pejalan kaki, clearance, perintah kendali |
| `results/validation_grid.csv` | 36 hasil grid pada seed validasi 100–109 |
| `results/validation_selection.json` | Konfigurasi terpilih dan skornya |
| `figures/fig_trajectories.png` | Grid 20 trajektori robot dan pejalan kaki |
| `figures/fig_metrics.png` | Enam panel metrik per episode |
| `figures/fig_clearance_profiles.png` | Clearance minimum terhadap waktu |
| `figures/fig_local_minima.png` | Trajektori dan riwayat jarak goal untuk seed timeout 3 dan 8 |
| `results/local_minima_diagnostics.json` | Statistik pendukung diagnosis lokal minimum/limit cycle |
| `media/apf_fair_seed_06_success.mp4` | Animasi contoh sukses (19,5 s) |
| `media/apf_fair_seed_00_collision.mp4` | Animasi contoh tabrakan (3,3 s) |
| `sensitivity/decision_hold_015/` | Hasil tambahan bila perintah APF ditahan 0,15 s |

## Cara menjalankan ulang

Dari folder `APF-simulation` di PowerShell:

```powershell
$py = "C:\Users\abdaz\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"

# Opsional: reproduksi seleksi validasi (36 konfigurasi x 10 seed, sekitar 3 menit)
& $py -u .\select_config.py

# Simulasi test seed 0–19 (sekitar 15 detik)
& $py -u .\simulate.py

# Verifikasi: replay 20 seed ke run_episode asli repo + cek trace/ringkasan
& $py -u .\verify_results.py

# Figur dan animasi
& $py .\plot_results.py
& $py .\analyze_local_minima.py
& $py .\animate_episode.py --seed 6 --out .\media\apf_fair_seed_06_success.mp4
& $py .\animate_episode.py --seed 0 --out .\media\apf_fair_seed_00_collision.mp4
```

Skrip mencari `Shared/mujoco_crowd_env.py` di folder induk terlebih dahulu, lalu di `../repo`, sehingga folder ini bisa dijalankan baik di samping repo maupun setelah disalin ke dalam repo. Tidak ada file repositori yang diubah. Run terakhir memakai baseline commit `5b9e6f9`, MuJoCo 4.2.0, NumPy 1.26.4, Python 3.12.14. Bila lokasi venv berbeda, gunakan `.venv/Scripts/python.exe` dari root repo atau Python lingkungan lain dengan paket di `requirements.txt`. Animasi membutuhkan `imageio-ffmpeg`; tanpa itu, lewati bagian animasi.

## Isi trace NPZ

Setiap `results/trajectories/seed_XX.npz` berisi array NumPy:

- `t` — waktu state (s), mulai 0; langkah 0,05 s.
- `robot_xy`, `robot_theta` — pose robot pada grid waktu `t`.
- `human_xy`, `human_vel` — posisi dan kecepatan sebenarnya 10 pejalan kaki, shape `(len(t), 10, 2)`.
- `min_clearance_m` — clearance minimum terhadap semua pejalan kaki pada state sebelum aksi; untuk timeout panjangnya satu lebih pendek daripada `t`.
- `sensed_humans` — jumlah pejalan kaki dalam jangkauan sensor pada tiap tick keputusan.
- `v_cmd_rad`, `w_cmd_rad_s` — perintah kecepatan linear/angular yang dieksekusi; elemen terakhir `NaN` karena state terminal tidak diikuti aksi.
- `goal`, `robot_start`, `human_start`, `human_goal` — metadata skenario.

## Verifikasi yang sudah dijalankan

`verify_results.py` mencetak:

```text
PASS reference replay: 20/20 seeds match repo run_episode exactly
PASS validation provenance: 36 configs, selected matched arm agrees with config
PASS manifest: seeds and hashes match
PASS all checks | SR=0.500 CR=0.400 TO=0.100 | T_nav=20.8050 s | DR=0.072150
```

Replay membandingkan outcome, `nav_time`, `discomfort_rate`, `path_efficiency`, `angular_jerk`, `min_clearance`, dan `max_h_jump` tiap seed terhadap `Shared.mujoco_crowd_env.run_episode` yang tidak dimodifikasi. Simulasi ini belum diuji pada robot fisik; cakupannya adalah model MuJoCo dan protokol test di repositori.

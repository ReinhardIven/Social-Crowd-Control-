# Sensitivitas: perintah APF ditahan 0.15 s

Folder ini **bukan hasil test utama**. Isinya adalah run tambahan dengan planner dan parameter yang sama seperti `../../config.json`, tetapi `apf_decision_interval_s` diubah dari 0.05 menjadi 0.15 s. Perintah `(v, omega)` dari APF diperbarui setiap tiga tick kontrol dan ditahan di antara pembaruan.

Hasil utama test seed 0–19 tetap berada di `../../results/`. Hasil sensitivitas ini dibuat hanya untuk memeriksa apakah kesimpulan berubah bila laju keputusan APF disamakan dengan interval keputusan SARL 0.15 s.

| Metrik | Utama (0.05 s) | Hold 0.15 s |
|---|---:|---:|
| SR / CR / TO | 50.0% / 40.0% / 10.0% | 50.0% / 40.0% / 10.0% |
| `T_nav` sukses (s) | 20.805 ± 4.333 | 20.565 ± 4.265 |
| Discomfort rate | 0.07215 | 0.07572 |
| Path efficiency | 0.4685 | 0.4703 |
| Angular jerk (rad/s²) | 1.121 ± 0.307 | 0.990 ± 0.248 |
| Minimum clearance (m) | −0.0280 | −0.0473 |

Kategori outcome tiap seed tidak berubah. Isi folder: `config.json`, `results/per_seed.csv`, `results/summary.json`, `results/trajectories/`, dan `results/run_manifest.json`. Pemeriksaan skema/trace/ringkasan lulus dengan `verify_results.py --skip-reference`.

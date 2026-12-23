# Laporan Hasil Simulasi — APF Fair-Info sebagai Classical Approach

**Tanggal run:** 23 Desember 2026 (UTC 11:39)  
**Metode:** `Shared.Day4_ForceField.force_field_fair_planner`  
**Data uji:** seed 0–19, 10 pejalan kaki, MuJoCo  
**Repo baseline:** commit `5b9e6f9` (setelah fast-forward lima commit dokumentasi/viewer dari remote)

## 1. Ringkasan

| Metrik | Hasil |
|---|---:|
| Success Rate (SR) | **50.0%** (10 dari 20 seed) |
| Collision Rate (CR) | **40.0%** (8 dari 20 seed) |
| Timeout Rate (TO) | **10.0%** (2 dari 20 seed) |
| Navigation time (`T_nav`, sukses) | **20.805 ± 4.333 s**; median 22.65 s; rentang 11.80–24.90 s |
| Discomfort rate (20 episode) | **0.0721 ± 0.0662**; median 0.0781; rentang 0–0.2027 |
| Path efficiency (sukses) | **0.4685 ± 0.0964**; median 0.4314; rentang 0.3857–0.6916 |
| Angular jerk (20 episode) | **1.121 ± 0.307 rad/s²**; median 1.147; rentang 0.566–1.858 |
| Minimum clearance global | **−0.0280 m** (seed 0) |
| Maximum perpindahan pejalan kaki per tick | **0.0525 m** (batas anti-teleportasi 0.15 m terpenuhi) |

`±` adalah standard deviation sampel (`ddof=1`). `T_nav` dan path efficiency memakai 10 episode sukses. Discomfort rate, angular jerk, minimum clearance, dan waktu terminal memakai seluruh 20 episode.

Interval kepercayaan Wilson 95% untuk proporsi dengan n = 20 cukup lebar: SR 29.9–70.1%, CR 21.9–61.3%, dan TO 2.8–30.1%. Karena itu angka SR 50% sebaiknya dibaca sebagai estimasi untuk 20 seed ini, bukan angka populasi.

## 2. Skenario dan asumsi

| Setting | Nilai |
|---|---:|
| Robot | Two-wheel differential drive di MuJoCo |
| Radius robot | 0.15 m |
| Radius pejalan kaki | 0.30 m |
| Pejalan kaki | 10 |
| Maksimum waktu episode | 25 s |
| Jangkauan sensor | 4 m |
| Noise posisi | Gaussian, σ = 0.03 m per koordinat (x, y) |
| Timestep fisika | 0.002 s |
| Interval kontrol dan sensing | 0.05 s |
| Interval keputusan SARL | 0.15 s (konteks protokol uji) |
| Seed uji | 0–19 |
| Posisi awal → goal | (−3, 0) → (3, 0) m |
| Ambang sukses | jarak ke goal < 0.20 m, dicek sebelum tabrakan |
| Ambang tabrakan | jarak pusat robot–pejalan kaki < 0.45 m |
| Ambang discomfort | clearance < 0.25 m |

Urutan satu tick mengikuti `repo/Shared/mujoco_crowd_env.py`: baca pose robot, lakukan sensing dan estimasi dengan Alpha–Beta filter (`α=0.35`, `β=0.05`), perbarui clearance dan metrik, cek kondisi terminal, pilih perintah, perbarui kerumunan Social Force, lalu jalankan 25 substep MuJoCo. Pejalan kaki yang mencapai goal membalik tujuan secara kontinu; tidak ada teleportasi.

Ada dua hal yang perlu dibedakan. Pertama, `t_pred = 0.15 s` pada APF adalah **horizon prediksi** satu langkah keputusan SARL. Kedua, pada hasil utama planner APF tetap dipanggil setiap tick kontrol 0.05 s dan perintahnya ditahan sampai tick berikutnya, sesuai `run_episode`. Jadi 0.15 s pada tabel skenario tidak berarti perintah APF di-hold selama 0.15 s. Varian hold 0.15 s disimulasikan terpisah di Bagian 6.

## 3. Metode: APF Fair-Info

Implementasi aktual adalah APF hibrida yang diwarisi dari repositori, bukan reproduksi rumus Khatib, VFF, atau SFM secara utuh. Komponennya:

1. Gaya tarik konstan ke goal:

   \[
   \mathbf F_{\rm att}=k_{\rm att}\frac{\mathbf p_g-\mathbf p_r}{\|\mathbf p_g-\mathbf p_r\|}.
   \]

2. Untuk setiap pejalan kaki yang jarak sekarangnya ≤ 4 m, pilih posisi prediksi terdekat ke robot di antara tiga kandidat:

   \[
   \mathbf p_{h,i}^{*}=\operatorname*{arg\,min}_{\tau\in\{0,\,0.5t_{\rm pred},\,t_{\rm pred}\}}
   \|\mathbf p_{h,i}+\tau\mathbf v_{h,i}-\mathbf p_r\|.
   \]

   Dengan `t_pred=0.15 s`, kandidatnya adalah τ = 0, 0.075, dan 0.15 s. Kecepatan berasal dari estimasi Alpha–Beta, bukan kecepatan sebenarnya.

3. Tolakan eksponensial dari posisi prediksi, ditambah komponen tangensial:

   \[
   \mathbf F_{{\rm rep},i}=A_{\rm rep}\exp\!\left(\frac{r_r+r_h-d_i}{B_{\rm rep}}\right)\mathbf n_i,
   \qquad \mathbf n_i=\frac{\mathbf p_r-\mathbf p_{h,i}^{*}}{d_i},
   \]

   \[
   \mathbf F_{{\rm rep},i}^{\rm (mod)}
   =\mathbf F_{{\rm rep},i}
   +k_{\rm tang}\|\mathbf F_{{\rm rep},i}\|\,\mathbf t_i,
   \qquad \mathbf t_i=[-n_{i,y},\,n_{i,x}].
   \]

4. Superposisi \(\mathbf F_{\rm tot}=\mathbf F_{\rm att}+\sum_i \mathbf F_{{\rm rep},i}^{\rm (mod)}\). Jika arah resultan adalah \(\alpha=\operatorname{wrap}(\operatorname{atan2}(F_{{\rm tot},y},F_{{\rm tot},x})-\theta)\), perintah robot adalah

   \[
   \omega=\operatorname{clip}(k_w\alpha,-\omega_{\max},\omega_{\max}),\qquad
   v=\operatorname{clip}\!\left(k_f\|\mathbf F_{\rm tot}\|\max(0,\cos\alpha),0,v_{\max}\right).
   \]

Parameter yang dipakai:

| Parameter | Nilai | Asal |
|---|---:|---|
| `r_robot`, `r_human` | 0.15, 0.30 m | Skenario |
| `k_att` | 1.8 | Tetap pada benchmark repo |
| `A_rep` | 4.5 | Terpilih pada validasi |
| `B_rep` | 0.55 m | Terpilih pada validasi |
| `k_tang` | 0.45 | Terpilih pada validasi |
| `t_pred` | 0.15 s | Horizon satu langkah SARL |
| `sense_range` | 4.0 m | Skenario |
| `k_w` | 2.0 | Default repo |
| `k_f` | 0.7 | Tetap pada benchmark repo |
| `v_max`, `w_max` | 0.8 m/s, 1.8 rad/s | Default repo |
| `stop_radius` | 0.15 m | Default repo |

Pemilihan `A_rep`, `B_rep`, dan `k_tang` dilakukan pada **seed validasi 100–109** saja, memakai 36 kombinasi `A_rep ∈ {3.0, 4.5, 6.0}`, `B_rep ∈ {0.40, 0.55}`, `k_tang ∈ {0.45, 0.70}`, dan `t_pred ∈ {0.15, 0.60, 0.90}`. Skor seleksi adalah `SR − 0.5·CR − 0.1·DR`, tie-break `T_nav` lebih rendah. Pada lengan `t_pred=0.15`, konfigurasi terpilih mencapai SR 50%, CR 50%, TO 0%, DR 0.0939, dan `T_nav` 15.24 s pada 10 seed validasi. Seed uji 0–19 tidak pernah dilihat saat seleksi. Semua 36 baris tersedia di `results/validation_grid.csv`.

## 4. Hasil test

![Trajektori 20 seed](figures/fig_trajectories.png)

Gambar di atas menampilkan 20 episode. Garis abu-abu adalah lintasan pejalan kaki, garis berwarna adalah lintasan robot yang diwarnai menurut waktu, dan tanda silang merah adalah posisi terminal saat tabrakan. Trajektori robot yang berhenti jauh dari goal dan berwarna kuning adalah timeout.

![Metrik per episode](figures/fig_metrics.png)

![Profil clearance](figures/fig_clearance_profiles.png)

### 4.1 Distribusi outcome

- **Sukses — 10 seed:** 4, 5, 6, 9, 10, 12, 13, 14, 15, 16.
- **Tabrakan — 8 seed:** 0, 1, 2, 7, 11, 17, 18, 19.
- **Timeout — 2 seed:** 3 dan 8.

Kedelapan tabrakan terjadi pada 2.80–3.65 s (rata-rata 3.18 s). Pada saat tabrakan, posisi x robot masih antara −1.76 dan −0.33 m; artinya kegagalan terjadi pada kontak pertama dengan arus pejalan kaki, jauh sebelum robot mencapai goal di x = 3 m. Kedua timeout perlu dibedakan:

- **Seed 3:** berakhir 25 s pada jarak 4.14 m dari goal setelah menempuh 13.92 m; robot terus bergerak dan berulang kali memutar di dekat area start.
- **Seed 8:** berakhir 25 s pada jarak 0.61 m dari goal setelah menempuh 16.67 m; robot sebenarnya masih mendekat pada akhir episode dan kehabisan waktu.

Sepuluh episode sukses memerlukan rata-rata 13.21 m lintasan untuk perjalanan lurus 6 m, sekitar 2.2 kali garis lurus. Path efficiency rata-ratanya 0.4685; angka ini menunjukkan bahwa menghindari kerumunan menuntut detour besar. Delapan dari 10 episode sukses selesai setelah 18 s, dan enam setelah 22 s, sehingga banyak keberhasilan terjadi dekat batas 25 s.

Enam dari 10 episode sukses pernah memiliki clearance di bawah ambang nyaman 0.25 m pada setidaknya satu tick, meskipun tidak sampai tabrakan. Discomfort rate seluruh episode 7.21%, sedangkan rata-rata discomfort rate khusus episode sukses 2.96%. Sebagian besar discomfort karena itu berasal dari episode yang berakhir tabrakan. Minimum clearance global −0.0280 m berarti terjadi penetrasi geometri sekitar 2.8 cm pada titik terdekat.

### 4.2 Local minimum: apa yang ditunjukkan oleh dua timeout

![Diagnosis dua timeout](figures/fig_local_minima.png)

APF klasik mengalami local minimum ketika gaya tarik dan gaya tolak saling meniadakan di titik selain goal, sehingga robot berhenti di situ. Pada APF Fair-Info, suku tangensial dan pejalan kaki yang bergerak membuat kegagalan terlihat sebagai **cyclic trapping/limit cycle**: robot tetap bergerak, tetapi berputar dan tidak memperbaiki jarak ke goal. Istilah “local minimum” tetap lazim untuk gejala ini, tetapi untuk laporan lebih tepat disebut local trapping atau limit cycle, bukan titik tetap yang benar-benar diam.

Bukti terkuat ada pada **seed 3**:

- Jarak minimum ke goal hanya 2.96 m, tercapai pada 22.35 s, dan jarak akhir 4.14 m; robot tidak pernah masuk radius 1 m dari goal.
- Total perubahan heading 21.33 rad, sekitar 3.4 putaran penuh. Kecepatan rata-rata 0.558 m/s dan hanya 2.8% waktu yang berkecepatan di bawah 0.05 m/s. Jadi robot tidak macet karena aktuator atau aturan berhenti.
- Riwayat jarak goal turun-naik tanpa pernah memotong ambang 0.20 m. Ini adalah bukti lokal trapping dalam simulasi test.

**Seed 8 tidak sekuat bukti local minimum.** Pada t = 20 s robot masih 3.10 m dari goal, lalu jarak turun menjadi 0.61 m pada akhir episode (25.00 s); jarak minimumnya justru terjadi di state terminal. Dalam 5 s terakhir robot bergerak bersih 3.18 m dan masih mendekat. Episode ini lebih tepat dikategorikan **timeout karena detour/terlambat**, bukan robot yang tertahan di local minimum.

Untuk klaim “local minimum akibat gaya tarik–tolak yang saling meniadakan”, diperlukan uji terkontrol tambahan dengan pejalan kaki/rintangan statis yang simetris di antara robot dan goal, serta (bila perlu) `k_tang = 0` agar tidak ada limit cycle. Uji 20 seed standar ini tidak memuat demonstrasi titik tetap seperti itu; ia menunjukkan trapping siklik pada seed 3 dan keterlambatan pada seed 8. Data pendukung ada di `results/local_minima_diagnostics.json`.

### 4.3 Tabel per seed

| Seed | Outcome | T (s) | DR | η | Jerk (rad/s²) | Min clearance (m) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | collision | 3.25 | 0.121 | 0 | 0.810 | −0.028 |
| 1 | collision | 3.15 | 0.078 | 0 | 0.566 | −0.013 |
| 2 | collision | 3.65 | 0.203 | 0 | 1.255 | −0.001 |
| 3 | timeout | 25.00 | 0.078 | 0 | 1.503 | 0.137 |
| 4 | success | 11.80 | 0.000 | 0.692 | 1.151 | 0.362 |
| 5 | success | 24.90 | 0.034 | 0.386 | 1.314 | 0.180 |
| 6 | success | 19.45 | 0.000 | 0.495 | 0.994 | 0.253 |
| 7 | collision | 3.15 | 0.094 | 0 | 0.585 | −0.007 |
| 8 | timeout | 25.00 | 0.000 | 0 | 1.155 | 0.284 |
| 9 | success | 22.70 | 0.000 | 0.416 | 1.151 | 0.341 |
| 10 | success | 24.60 | 0.089 | 0.401 | 1.559 | 0.144 |
| 11 | collision | 2.85 | 0.121 | 0 | 0.829 | −0.028 |
| 12 | success | 18.20 | 0.104 | 0.447 | 0.938 | 0.035 |
| 13 | success | 23.00 | 0.007 | 0.413 | 1.203 | 0.248 |
| 14 | success | 22.60 | 0.000 | 0.406 | 1.192 | 0.355 |
| 15 | success | 16.15 | 0.022 | 0.575 | 1.090 | 0.233 |
| 16 | success | 24.65 | 0.040 | 0.454 | 1.143 | 0.196 |
| 17 | collision | 2.95 | 0.200 | 0 | 1.858 | −0.016 |
| 18 | collision | 2.80 | 0.158 | 0 | 1.061 | −0.010 |
| 19 | collision | 3.65 | 0.095 | 0 | 1.057 | −0.008 |

Nilai lengkap tanpa pembulatan ada di `results/per_seed.csv`. Metrik `T` untuk collision/timeout adalah waktu terminal, bukan waktu navigasi sukses; `η` didefinisikan 0 untuk episode gagal.

## 5. Interpretasi dan keterbatasan

APF Fair-Info memberi perbaikan informasi dibanding APF reaktif dasar: ia memakai posisi dan kecepatan hasil estimasi, memprediksi posisi pejalan kaki satu langkah ke depan, dan menambahkan sidestep. Namun hasil ini menunjukkan tiga keterbatasan yang tetap terlihat pada kerumunan 10 orang:

1. **Kegagalan awal di kerumunan depan.** Tolakan dari beberapa pejalan kaki bisa saling meniadakan atau berubah terlalu cepat saat pejalan kaki saling memotong. Delapan tabrakan awal menunjukkan reaksi satu langkah dengan horizon 0.15 s belum cukup untuk memilih celah yang aman.
2. **Local trapping dan keterlambatan.** Seed 3 menunjukkan cyclic trapping: robot bergerak cukup cepat tetapi berulang kali berputar dan tidak pernah mendekati goal. Medan gaya tidak konservatif karena ada komponen tangensial; resultan gaya dapat berbalik arah dan membuat robot mengorbit area lokal. Seed 8 adalah timeout karena detour panjang, bukan contoh local minimum yang bersih.
3. **Detour dan waktu penyelesaian panjang.** Path efficiency 0.4685 dan banyaknya episode sukses di atas 18 s menunjukkan APF cenderung memutar jauh sebelum mencapai goal.

Keterbatasan studi ini: hanya satu planner classical yang disimulasikan; tidak ada pembanding SARL dalam folder ini; hanya 20 seed dengan satu realisasi noise per seed; belum ada uji pada robot fisik. APF Fair-Info di sini adalah model hibrida repositori, sehingga hasil tidak boleh digeneralisasi sebagai performa semua metode potential field. Pemilihan parameter juga hanya dilakukan pada grid terbatas dan 10 seed validasi.

## 6. Uji sensitivitas: perintah APF di-hold 0.15 s

Untuk menjawab kemungkinan tafsir bahwa APF juga harus mengambil keputusan setiap 0.15 s, simulator dijalankan ulang dengan parameter yang sama tetapi perintah planner diperbarui setiap tiga tick kontrol (0.15 s) dan ditahan di antaranya. Hasil ini **bukan hasil utama**, tetapi disimpan di `sensitivity/decision_hold_015/`.

| Metrik | Hasil utama (perintah tiap 0.05 s) | Hold 0.15 s |
|---|---:|---:|
| SR / CR / TO | 50.0% / 40.0% / 10.0% | 50.0% / 40.0% / 10.0% |
| `T_nav` sukses (s) | 20.805 ± 4.333 | 20.565 ± 4.265 |
| Discomfort rate | 0.07215 | 0.07572 |
| Path efficiency | 0.4685 | 0.4703 |
| Angular jerk (rad/s²) | 1.121 ± 0.307 | 0.990 ± 0.248 |
| Minimum clearance (m) | −0.0280 | −0.0473 |

Kategori outcome tiap seed tidak berubah. Perbedaan utama adalah angular jerk yang lebih rendah dan clearance minimum yang sedikit lebih buruk. Dengan demikian kesimpulan utama (SR 50%, CR 40%, TO 10%) tidak bergantung pada pilihan laju pembaruan perintah ini, meskipun angka waktu dan kenyamanan sedikit bergeser.

## 7. Reproduksi dan pemeriksaan

`verify_results.py` sudah dijalankan dengan hasil:

```text
PASS reference replay: 20/20 seeds match repo run_episode exactly
PASS validation provenance: 36 configs, selected matched arm agrees with config
PASS manifest: seeds and hashes match
PASS all checks | SR=0.500 CR=0.400 TO=0.100 | T_nav=20.8050 s | DR=0.072150
```

Pemeriksaan tersebut mencakup konsistensi CSV/JSON, bentuk dan grid waktu trace, perhitungan ulang clearance dari posisi sebenarnya, pencocokan state terminal dengan outcome, serta perbandingan metrik tiap seed dengan `run_episode` repositori yang tidak diubah. Detail versi, commit, dan hash ada di `results/run_manifest.json`. Gambar dan video dihasilkan dari trace yang sama; contoh animasi ada di `media/apf_fair_seed_06_success.mp4` (sukses, 19.5 s) dan `media/apf_fair_seed_00_collision.mp4` (tabrakan, 3.3 s).

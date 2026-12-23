# Analisis Perbandingan Classical (Force Field) vs Deep Learning (SARL) untuk Social Crowd Robot Navigation di MuJoCo

**Lingkup Studi:** Sensing, State Estimation, dan Motion Planning pada Robot *2-Wheel Differential Drive*

---

## 1. Problem Formulation (Formulasi Masalah)

Navigasi sosial di kerumunan (*Social Crowd Robot Navigation*) dimodelkan sebagai masalah pengambilan keputusan sekuensial (*Markov Decision Process* / MDP) pada bidang 2D $(x, y)$ dengan $N$ agen pejalan kaki dinamis.

* **Tujuan:** Menggerakkan robot dari titik awal $\mathbf{p}_0 = (-3.0, 0.0)\text{ m}$ menuju titik tujuan $\mathbf{p}_{\text{goal}} = (3.0, 0.0)\text{ m}$ (jarak lurus $6.0\text{ m}$) dalam batas waktu $T_{\max} = 25.0\text{ s}$ tanpa tabrakan serta menjaga jarak nyaman sosial.
* **State Robot ($\mathbf{w}_r$):**
  $$\mathbf{w}_r = [p_x, p_y, \theta, v, g_x, g_y, r_r]$$
  dengan radius bodi robot $r_r = 0.15\text{ m}$, batas kecepatan linear $v \in [0, 0.8]\text{ m/s}$, dan batas kecepatan sudut $\omega \in [-1.8, 1.8]\text{ rad/s}$.
* **State Manusia ke-$i$ ($\mathbf{w}_{h,i}$):**
  $$\mathbf{w}_{h,i} = [p_{x,i}, p_{y,i}, v_{x,i}, v_{y,i}, r_h]$$
  dengan radius tubuh manusia $r_h = 0.30\text{ m}$ dan jarak nyaman (*personal comfort margin*) $d_{\text{comfort}} = 0.25\text{ m}$.
* **Kendala (*Constraints*):**
  1. **Bebas Tabrakan (*Collision-Free*):**
     $$c_i(t) = \|\mathbf{p}_r(t) - \mathbf{p}_{h,i}(t)\|_2 - (r_r + r_h) > 0, \quad \forall i, t$$
  2. **Kinematika Non-Holonomic:** Robot tidak dapat bergerak menyamping secara langsung ($\dot{y}_{\text{lokal}} = 0$).

---

## 2. System Modelling (Pemodelan Sistem di MuJoCo)

Simulasi dibangun di **MuJoCo (`4.0.1`)** dengan langkah fisika $\Delta t_{\text{sim}} = 0.002\text{ s}$ ($500\text{ Hz}$, integrator `mjINT_IMPLICITFAST`) dan siklus perencana (*planner loop*) $\Delta t_{\text{ctrl}} = 0.05\text{ s}$ ($20\text{ Hz}$).

### 2.1 Model Robot 2-Wheel Differential Drive (`robot_kinematics.py`)
* **Dimensi Fisik:** Chassis silinder ($r_r = 0.15\text{ m}$, massa $2.0\text{ kg}$), dua roda penggerak ($r_w = 0.05\text{ m}$, jarak antar roda $L = 0.26\text{ m}$), dan dua *caster wheel* depan-belakang (`priority=1`, gesekan rendah `0.001` agar tidak mengerem gerak maju).
* **Model Kinematika & Konversi Roda:**
  $$\dot{x} = v\cos\theta, \quad \dot{y} = v\sin\theta, \quad \dot{\theta} = \omega$$
  $$\omega_L = \text{clip}\left(\frac{v - \frac{L}{2}\omega}{r_w},\; -20,\; 20\right), \quad \omega_R = \text{clip}\left(\frac{v + \frac{L}{2}\omega}{r_w},\; -20,\; 20\right)$$
* **Dinamika Aktuator MuJoCo:** Velocity servo menghasilkan torsi $\tau = k_v (\omega_{\text{target}} - \omega_{\text{aktual}})$ dengan $k_v = 0.8$ dan `armature = 0.005`.

### 2.2 Model Lingkungan & Crowd Manusia (`Day3_ModellingCrowd.py`, `mujoco_crowd_env.py`)
Agen manusia dimodelkan sebagai pejalan kaki silinder-berkepala ($r_h = 0.30\text{ m}$) yang berjalan dalam skenario berpapasan (*counter-flow*) dan menyeberang (*crossing*) menggunakan **Social Force Model (SFM) dengan komponen tangensial (*sidestepping*)**:
$$\mathbf{F}_{h,i} = k_{\text{goal}}(\mathbf{v}_{\text{pref}, i} - \mathbf{v}_i) + \sum_{j \neq i} \left(\mathbf{F}_{\text{rep}, ij} + 0.45 \|\mathbf{F}_{\text{rep}, ij}\|_2 \mathbf{t}_{ij}\right)$$
di mana $\mathbf{t}_{ij} = [-n_{y,ij}, n_{x,ij}]$ membuat manusia menggeser ke samping saat berpapasan agar aliran jalan tetap alami.

### 2.3 Model Sensing & Estimation (`Day3_Estimation.py`)
* **Sensing:** Robot hanya mendeteksi manusia dalam jangkauan $R_{\text{sense}} = 4.0\text{ m}$ dengan *Gaussian measurement noise* $\mathbf{z}_{i,t} = \mathbf{p}_{h,i}(t) + \mathcal{N}(0, \sigma^2 I)$, $\sigma = 0.03\text{ m}$.
* **Estimation (Alpha-Beta Filter):** Untuk menghindari ledakan *noise* saat menghitung kecepatan dari turunan posisi mentah, estimasi posisi $\hat{\mathbf{p}}_i$ dan kecepatan $\hat{\mathbf{v}}_i$ diperbarui dengan $\alpha = 0.35$, $\beta = 0.05$:
  $$\hat{\mathbf{p}}_{\text{pred}} = \hat{\mathbf{p}}_{t-1} + \hat{\mathbf{v}}_{t-1}\Delta t_{\text{ctrl}}, \qquad \mathbf{r} = \mathbf{z}_t - \hat{\mathbf{p}}_{\text{pred}}$$
  $$\hat{\mathbf{p}}_t = \hat{\mathbf{p}}_{\text{pred}} + \alpha \mathbf{r}, \qquad \hat{\mathbf{v}}_t = \hat{\mathbf{v}}_{t-1} + \frac{\beta}{\Delta t_{\text{ctrl}}}\mathbf{r}$$

---

## 3. Persamaan Matematis Kedua Algoritma

### 3.1 Pendekatan Classical: Force Field (`Day4_ForceField.py`)
Resultan gaya total pada robot dihitung dari gaya tarik ke *goal* dan gaya tolak eksponensial terhadap manusia terdeteksi:
$$\mathbf{F}_{\text{att}} = k_{\text{att}} \frac{\mathbf{p}_{\text{goal}} - \mathbf{p}_r}{\|\mathbf{p}_{\text{goal}} - \mathbf{p}_r\|_2}, \qquad \mathbf{F}_{\text{rep}, i} = A_{\text{rep}} \exp\left(\frac{(r_r + r_h) - d_i}{B_{\text{rep}}}\right)\mathbf{n}_i$$
$$\mathbf{F}_{\text{total}} = \mathbf{F}_{\text{att}} + \sum_{d_i \le R_{\text{sense}}} \mathbf{F}_{\text{rep}, i}$$
Arah gaya dikonversi ke perintah non-holonomic $(v, \omega)$ dengan $\Delta\theta = \text{wrap\_to\_pi}(\text{atan2}(F_y, F_x) - \theta)$:
$$\omega = \text{clip}(k_\omega \Delta\theta,\; -\omega_{\max},\; \omega_{\max}), \qquad v = \text{clip}\big(k_f \|\mathbf{F}_{\text{total}}\|_2 \max(0, \cos\Delta\theta),\; 0,\; v_{\max}\big)$$
*(Catatan: Force Field hanya menggunakan posisi $\hat{\mathbf{p}}_i$, belum memanfaatkan kecepatan $\hat{\mathbf{v}}_i$.)*

### 3.2 Pendekatan Deep Learning: SARL (`Day5_Sarl_Reward.py`, `sarl_agent.py`)
SARL memanfaatkan **posisi dan kecepatan relatif** dalam kerangka koordinat robot (*robot-centric*) melalui 3 modul jaringan saraf:
1. **Pairwise Interaction Embedding:** $\mathbf{e}_i = \phi_{\text{enc}}(\mathbf{w}_r, \mathbf{w}_{h,i}) \in \mathbb{R}^{64}$
2. **Self-Attention Pooling:**
   $$\alpha_i = \frac{\exp(\psi_{\text{att}}(\mathbf{e}_i, \bar{\mathbf{e}}))}{\sum_{j=1}^{N}\exp(\psi_{\text{att}}(\mathbf{e}_j, \bar{\mathbf{e}}))}, \qquad \mathbf{c} = \sum_{i=1}^{N} \alpha_i \mathbf{e}_i$$
3. **Value Network & 1-Step Lookahead Policy:**
   $$V(s) = \text{MLP}([\mathbf{w}_r, \mathbf{c}]), \qquad a_t^* = \arg\max_{(v,\omega)\in\mathcal{A}} \left[R(s_t, a) + \gamma V(\hat{s}_{t+1}) - \lambda_{\text{smooth}}|\omega - \omega_{t-1}|\right]$$
   dengan 17 kandidat aksi diskrit, $\gamma = 0.98$, fungsi *reward* `compute_sarl_reward` ($+1.0$ goal, $-1.0$ tabrakan, $+0.05\Delta d$ progres, $-0.1(0.25 - c_{\min})$ saat melanggar ruang nyaman), dilatih via *Stage 1 Imitation Learning* (`244/350` sukses, `Avg Loss = 0.0567`) dan *Stage 2 RL Fine-Tuning* (`81/150` sukses).

---

## 4. Persamaan Metrik Evaluasi Performa (KPI)

Untuk membandingkan kedua metode secara kuantitatif dan adil (*apple-to-apple*):
1. **Success Rate ($SR$):** $SR = \frac{1}{K}\sum_{k=1}^{K} \mathbb{I}(\text{goal tercapai tanpa tabrakan pada seed } k)$
2. **Collision Rate ($CR$):** $CR = \frac{1}{K}\sum_{k=1}^{K} \mathbb{I}(\text{terjadi } c_{\min} < 0 \text{ pada seed } k)$
3. **Discomfort Rate ($DR$):** $DR = \frac{\text{jumlah langkah dengan } c_{\min}(t) < 0.25\text{ m}}{\text{total langkah simulasi}}$
4. **Navigation Time ($T_{\text{nav}}$):** Rata-rata waktu simulasi untuk episode sukses (atau $25.00\text{ s}$ jika tidak ada yang sukses).
5. **Path Efficiency ($\eta$):** $\eta = \frac{\|\mathbf{p}_{\text{goal}} - \mathbf{p}_0\|_2}{\sum_{t} \|\mathbf{p}_r(t+1) - \mathbf{p}_r(t)\|_2}$
6. **Angular Jerk ($\bar{J}_\omega$):** $\bar{J}_\omega = \frac{1}{T}\sum_{t=1}^{T-1} \left|\frac{\omega_t - \omega_{t-1}}{\Delta t_{\text{ctrl}}}\right|$

---

## 5. Hasil Eksperimen & Analisis

### 5.1 Grid Search Tuning Force Field (`Day4_tuning.py`, 6 manusia, `seed 0..4`)

| $A_{\text{rep}}$ | $B_{\text{rep}}$ (m) | $SR$ (%) | $T_{\text{nav}}$ (s) | $DR$ | Catatan Perilaku |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 3.0 | 0.4 | 60.0 | 9.00 | 0.076 | Cepat tetapi agresif/sering menyerempet |
| 5.0 | 0.4 | 80.0 | 10.39 | 0.045 | Cukup seimbang |
| **7.0** | **0.6** | **100.0** | **17.52** | **0.000** | **Baseline terbaik Force Field (aman total, namun lambat)** |
| 7.0 | 0.8 | 60.0 | 20.52 | 0.002 | Terlalu defensif $\to$ mengalami *timeout* (`seed 1`) & terjebak (`seed 2`) |

### 5.2 Perbandingan Apple-to-Apple: Force Field vs SARL (`compare_ff_vs_sarl.py`, `seed 0..9`, `noise = 0.03 m`)

| Skenario | Metode | $SR$ (%) | $CR$ (%) | $DR$ | $T_{\text{nav}}$ (s) | $\eta$ | $\bar{J}_\omega$ ($\text{rad/s}^2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **6 orang** | Force Field (`A=7.0, B=0.6`) | **50.0** | **0.0** | 0.005 | **17.52** | **0.547** | **1.343** |
| **6 orang** | SARL (Attention RL) | 20.0 | **0.0** | **0.000** | 23.05 | 0.402 | 3.966 |
| **10 orang** | Force Field (`A=7.0, B=0.6`) | 0.0 | 30.0 | 0.018 | 25.00 | 0.000 | **1.586** |
| **10 orang** | SARL (Attention RL) | **30.0** | **0.0** | **0.000** | **23.67** | **0.370** | 3.472 |

*(Grafik perbandingan tersimpan pada `comparison_ff_vs_sarl.png`.)*

---

## 6. Kesimpulan & Perbandingan Kritis

| Aspek | Classical (Force Field) | Deep Learning (SARL) |
| :--- | :--- | :--- |
| **Sensing & Estimation** | Hanya butuh posisi relatif $\hat{\mathbf{p}}_i$; rentan terhadap keterlambatan reaksi saat manusia bergerak cepat. | Memanfaatkan posisi & kecepatan ($\hat{\mathbf{p}}_i, \hat{\mathbf{v}}_i$) dari Alpha-Beta Filter untuk mengantisipasi lintasan manusia. |
| **Keselamatan di Kerumunan Padat** | Pada **10 orang**, Force Field gagal total ($SR = 0\%$, $CR = 30\%$) karena tumpukan gaya tolak menyebabkan *local minima* / terjebak. | Tetap mempertahankan **$CR = 0.0\%$** dan **$DR = 0.000$** di kedua kepadatan (`6` & `10` orang), serta masih mampu menembus kerumunan 10 orang ($SR = 30\%$). |
| **Kecepatan & Batas Waktu** | Lebih cepat pada skenario 6 orang yang lolos ($17.52\text{ s}$), tetapi 50% skenario macet hingga *timeout* $25\text{ s}$. | Sangat konservatif/berhati-hati sehingga banyak episode tertahan oleh batas waktu $25\text{ s}$ ($T_{\text{nav}} \approx 23\text{ s}$). |
| **Kehalusan Gerak ($\bar{J}_\omega$)** | **Lebih halus** ($\bar{J}_\omega = 1.34\text{–}1.59$) karena perintah $(v, \omega)$ bersifat kontinu. | **Lebih patah-patah** ($\bar{J}_\omega = 3.47\text{–}3.97$) akibat pemilihan 17 aksi diskrit dan jeda keputusan $0.15\text{ s}$. |

**Rekomendasi Pengembangan Lanjutan:**
1. Memperpanjang durasi *training* RL dan menambah penalti waktu kecil pada *reward* SARL agar robot lebih tegas mengejar *goal* tanpa mengorbankan $CR = 0\%$.
2. Menambahkan *continuous action* (atau interpolasi *low-pass filter* pada $\omega$) di SARL untuk menurunkan *angular jerk* ($\bar{J}_\omega$).
3. Menguji sensitivitas estimasi ($\sigma = 0.00\text{ m}$ vs $\sigma = 0.08\text{ m}$) untuk mengkuantifikasi ketahanan *Alpha-Beta Filter* terhadap gangguan sensor.

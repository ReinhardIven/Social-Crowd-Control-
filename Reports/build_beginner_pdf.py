"""Membangun buku panduan PDF ramah pemula (level Kalkulus I & II):
d:/Robotics/Panduan_Pemula_PotentialField_vs_SARL.pdf

Membedah tuntas:
- Kamus bahasa matematika & alasan penamaan setiap variabel di kode
- Penurunan zero-skip: Robot 2-Roda, SFM Crowd, Alpha-Beta Filter
- Penurunan Kalkulus II Potential Field (F = -grad U) & bukti 4 kegagalan struktural
- Penurunan lengkap SARL terbaru (CPA, Reward, Bellman, Masked Self-Attention,
  4-Step Lookahead, IL-Anchored 5-Step TD RL)
- Jawaban kritis Pertanyaan #1 (>80%/100%?), #3 (Apple-to-Apple & Tuning Bias),
  dan #4 (Kondisi A PF vs Kondisi B SARL) beserta grafik simulasi & inline SVG.

Merender HTML+MathML -> PDF menggunakan Microsoft Edge Headless.
Tidak menimpa Panduan_Lengkap_SARL_Crowd_Navigation.pdf.
"""

from __future__ import annotations

import base64
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent
SCRATCH = pathlib.Path(r"C:\Users\Rein\.gemini\antigravity\brain\3336455b-58ef-46b7-bd7d-e696abd0255d\scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)
OUT_HTML = SCRATCH / "panduan_pemula.html"
OUT_PDF = ROOT / "Panduan_Pemula_PotentialField_vs_SARL.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def img_data_uri(name: str) -> str:
    p = ROOT / name
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_stats() -> dict:
    p = SCRATCH / "pdf_stats.json"
    return json.loads(p.read_text(encoding="utf-8"))


CSS = """
@page {
  size: A4;
  margin: 14mm 14mm 16mm 14mm;
  @bottom-center {
    content: "Panduan Pemula: Potential Field vs SARL  •  Halaman " counter(page) " dari " counter(pages);
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
}
@page :first {
  margin: 0;
  @bottom-center { content: ""; }
}
* { box-sizing: border-box; }
body {
  font-family: 'Segoe UI', 'Inter', Arial, sans-serif;
  font-size: 9.2pt;
  line-height: 1.48;
  color: #1e293b;
  margin: 0;
  padding: 0;
  background: white;
}
math {
  font-family: 'Cambria Math', 'STIX Two Math', serif;
  font-size: 10pt;
}
math[display="block"] {
  margin: 6pt auto;
  font-size: 10.6pt;
}
/* Cover Page */
.cover {
  width: 210mm;
  height: 297mm;
  background: linear-gradient(155deg, #0b1930 0%, #102a4e 52%, #0d4b5a 100%);
  color: #f8fafc;
  padding: 24mm 20mm 18mm 20mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  page-break-after: always;
}
.cover-badge {
  display: inline-block;
  border: 1px solid rgba(148, 210, 230, 0.5);
  background: rgba(255, 255, 255, 0.08);
  color: #7dd3fc;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 8pt;
  font-weight: 700;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  margin-bottom: 14px;
}
.cover h1 {
  font-size: 27pt;
  line-height: 1.15;
  margin: 0 0 14px 0;
  color: #ffffff;
  font-weight: 800;
  border: none;
  padding: 0;
}
.cover-sub {
  font-size: 10.8pt;
  line-height: 1.55;
  color: #cbd5e1;
  max-width: 162mm;
  margin-bottom: 22px;
}
.cover-card {
  background: rgba(15, 23, 42, 0.55);
  border: 1px solid rgba(125, 211, 252, 0.28);
  border-radius: 12px;
  padding: 15px 18px;
}
.cover-card h3 {
  margin: 0 0 10px 0;
  color: #67e8f9;
  font-size: 8.8pt;
  letter-spacing: 0.7px;
  text-transform: uppercase;
}
.cover-card ol {
  margin: 0;
  padding-left: 18px;
  font-size: 9pt;
  line-height: 1.55;
  color: #e2e8f0;
}
.cover-card li { margin-bottom: 6px; }
.cover-meta {
  border-top: 1px solid rgba(255,255,255,0.2);
  padding-top: 10px;
  display: flex;
  justify-content: space-between;
  font-size: 8.3pt;
  color: #cbd5e1;
}
/* Headings */
.chapter-banner {
  background: linear-gradient(120deg, #0f294a 0%, #164e63 100%);
  color: white;
  padding: 11px 16px;
  border-radius: 8px;
  margin: 0 0 12px 0;
  page-break-before: always;
  break-after: avoid;
}
.chapter-banner.first-ch { page-break-before: auto; }
.chapter-kicker {
  font-size: 7.4pt;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  color: #7dd3fc;
  font-weight: 700;
  margin-bottom: 2px;
}
.chapter-banner h1 {
  font-size: 15pt;
  margin: 0;
  color: white;
  font-weight: 800;
}
h2 {
  font-size: 11.6pt;
  color: #0f294a;
  border-bottom: 1.8px solid #1d4ed8;
  padding-bottom: 3px;
  margin: 13px 0 7px 0;
  break-after: avoid;
}
h3 {
  font-size: 9.8pt;
  color: #164e63;
  margin: 9px 0 4px 0;
  break-after: avoid;
}
p { margin: 4px 0 6px 0; text-align: left; }
ul, ol { margin: 3px 0 6px 0; padding-left: 17px; }
li { margin-bottom: 2.5px; }
code {
  font-family: 'Cascadia Code', 'Consolas', monospace;
  font-size: 8pt;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  padding: 0.5px 3.5px;
  border-radius: 3px;
  color: #0f172a;
}
/* Callout Boxes */
.box {
  border-radius: 7px;
  padding: 8px 11px;
  margin: 7px 0;
  break-inside: avoid;
}
.box-title {
  font-weight: 700;
  font-size: 8.8pt;
  margin-bottom: 3px;
  display: block;
}
.box-yellow {
  background: #fffbeb;
  border-left: 4px solid #d97706;
  border-top: 1px solid #fde68a;
  border-right: 1px solid #fde68a;
  border-bottom: 1px solid #fde68a;
}
.box-yellow .box-title { color: #92400e; }
.box-blue {
  background: #f0f9ff;
  border-left: 4px solid #0284c7;
  border-top: 1px solid #bae6fd;
  border-right: 1px solid #bae6fd;
  border-bottom: 1px solid #bae6fd;
}
.box-blue .box-title { color: #075985; }
.box-green {
  background: #f0fdf4;
  border-left: 4px solid #16a34a;
  border-top: 1px solid #bbf7d0;
  border-right: 1px solid #bbf7d0;
  border-bottom: 1px solid #bbf7d0;
}
.box-green .box-title { color: #166534; }
.box-red {
  background: #fef2f2;
  border-left: 4px solid #dc2626;
  border-top: 1px solid #fecaca;
  border-right: 1px solid #fecaca;
  border-bottom: 1px solid #fecaca;
}
.box-red .box-title { color: #991b1b; }
/* Equation Display */
.eq-block {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 5px 10px;
  margin: 5px 0;
  text-align: center;
  break-inside: avoid;
}
.eq-note {
  font-size: 7.8pt;
  color: #475569;
  text-align: center;
  margin-top: 2px;
}
/* Tables */
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.9pt;
  margin: 5px 0 7px 0;
  break-inside: auto;
}
tr { break-inside: avoid; page-break-inside: avoid; }
thead { display: table-header-group; }
th {
  background: #0f294a;
  color: white;
  padding: 4.5px 6px;
  text-align: left;
  font-weight: 700;
  border: 1px solid #0f294a;
}
td {
  padding: 4px 6px;
  border: 1px solid #cbd5e1;
  vertical-align: top;
}
tr:nth-child(even) td { background: #f8fafc; }
td.num, th.num { text-align: center; }
/* Figures & SVGs */
.fig {
  text-align: center;
  margin: 7px 0 9px 0;
  break-inside: avoid;
}
.fig img {
  max-width: 100%;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
}
.fig svg {
  max-width: 100%;
  height: auto;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  background: #ffffff;
}
.fig-cap {
  font-size: 7.7pt;
  color: #475569;
  font-style: italic;
  margin-top: 3px;
  text-align: center;
}
.two-col {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  margin: 6px 0;
  break-inside: avoid;
}
.mini-card {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 7px 10px;
}
.mini-card h4 {
  margin: 0 0 4px 0;
  font-size: 8.6pt;
  color: #0f294a;
}
.pb { page-break-before: always; }
.small { font-size: 8pt; }
"""


def svg_closed_loop() -> str:
    return """
<svg viewBox="0 0 760 155" xmlns="http://www.w3.org/2000/svg" width="740">
  <defs>
    <marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
    <marker id="arb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0369a1"/>
    </marker>
  </defs>
  <rect x="8" y="8" width="744" height="139" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="5,4"/>
  <text x="20" y="25" font-size="9.5" font-weight="bold" fill="#0f294a" font-family="Segoe UI">OUTER LOOP (20 Hz, Δt_ctrl = 0.05 s) — Sensing, Estimasi, &amp; Perencanaan Gerak</text>

  <rect x="22" y="42" width="150" height="62" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.6"/>
  <text x="97" y="61" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#92400e" font-family="Segoe UI">1. Sensor &amp; Estimator</text>
  <text x="97" y="76" text-anchor="middle" font-size="8" fill="#451a03" font-family="Segoe UI">Jarak ≤ 4.0 m, noise σ=0.03 m</text>
  <text x="97" y="90" text-anchor="middle" font-size="8" fill="#451a03" font-family="Segoe UI">Alpha-Beta Filter (Day3)</text>

  <rect x="208" y="38" width="182" height="70" rx="7" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.8"/>
  <text x="299" y="56" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#075985" font-family="Segoe UI">2. CONTROLLER / PLANNER</text>
  <text x="299" y="72" text-anchor="middle" font-size="8.2" fill="#0c4a6e" font-family="Segoe UI">Force Field (Day4_ForceField.py)</text>
  <text x="299" y="85" text-anchor="middle" font-size="8.2" font-weight="bold" fill="#c2410c" font-family="Segoe UI">ATAU SARL (sarl_agent.py, 0.15 s)</text>
  <text x="299" y="99" text-anchor="middle" font-size="7.5" fill="#475569" font-family="Segoe UI">(Hanya blok ini yang dibandingkan!)</text>

  <rect x="424" y="42" width="132" height="62" rx="7" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/>
  <text x="490" y="61" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1e293b" font-family="Segoe UI">3. Invers Kinematika</text>
  <text x="490" y="76" text-anchor="middle" font-size="8" fill="#334155" font-family="Segoe UI">(v, ω) → (ω_L, ω_R)</text>
  <text x="490" y="90" text-anchor="middle" font-size="8" fill="#334155" font-family="Segoe UI">clip ±20 rad/s (Day1)</text>

  <rect x="590" y="38" width="148" height="70" rx="7" fill="#dcfce7" stroke="#16a34a" stroke-width="1.8"/>
  <text x="664" y="57" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#166534" font-family="Segoe UI">4. PLANT (Inner 500 Hz)</text>
  <text x="664" y="72" text-anchor="middle" font-size="8" fill="#14532d" font-family="Segoe UI">MuJoCo (Δt_sim = 0.002 s)</text>
  <text x="664" y="85" text-anchor="middle" font-size="8" fill="#14532d" font-family="Segoe UI">Massa, ban, servo roda</text>
  <text x="664" y="98" text-anchor="middle" font-size="8" fill="#14532d" font-family="Segoe UI">+ Manusia SFM (mocap)</text>

  <line x1="172" y1="73" x2="206" y2="73" stroke="#1e293b" stroke-width="1.6" marker-end="url(#ar)"/>
  <text x="189" y="66" text-anchor="middle" font-size="8" font-weight="bold" fill="#0f294a" font-family="Cambria Math">p̂, v̂</text>
  <line x1="390" y1="73" x2="422" y2="73" stroke="#1e293b" stroke-width="1.6" marker-end="url(#ar)"/>
  <text x="406" y="66" text-anchor="middle" font-size="8" font-weight="bold" fill="#0f294a" font-family="Cambria Math">v, ω</text>
  <line x1="556" y1="73" x2="588" y2="73" stroke="#1e293b" stroke-width="1.6" marker-end="url(#ar)"/>
  <text x="572" y="66" text-anchor="middle" font-size="7.5" font-weight="bold" fill="#0f294a" font-family="Cambria Math">ω_L,ω_R</text>

  <path d="M 664 108 L 664 132 L 97 132 L 97 106" fill="none" stroke="#0369a1" stroke-width="1.6" marker-end="url(#arb)"/>
  <rect x="255" y="122" width="250" height="18" rx="4" fill="#f8fafc"/>
  <text x="380" y="134" text-anchor="middle" font-size="8" font-weight="bold" fill="#0369a1" font-family="Segoe UI">Umpan Balik: Pose Robot (x, y, θ) &amp; Posisi Manusia p_h</text>
</svg>"""


def svg_potential_hill() -> str:
    return """
<svg viewBox="0 0 740 165" xmlns="http://www.w3.org/2000/svg" width="720">
  <defs>
    <marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
    <marker id="ar3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
  </defs>
  <!-- Left: Attractive Cone -->
  <rect x="10" y="8" width="228" height="149" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="124" y="25" text-anchor="middle" font-size="9" font-weight="bold" fill="#1e40af" font-family="Segoe UI">1. Energi Tarik U_att (Corong)</text>
  <line x1="25" y1="125" x2="222" y2="125" stroke="#64748b" stroke-width="1.2"/>
  <path d="M 32 45 L 124 122 L 216 45" fill="none" stroke="#2563eb" stroke-width="2.5"/>
  <circle cx="66" cy="73" r="6" fill="#0f172a"/>
  <line x1="72" y1="78" x2="102" y2="103" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#ar2)"/>
  <circle cx="124" cy="122" r="5" fill="#16a34a"/>
  <text x="124" y="140" text-anchor="middle" font-size="7.8" fill="#15803d" font-weight="bold" font-family="Segoe UI">Goal (titik terendah!)</text>
  <text x="72" y="60" font-size="7.5" fill="#1d4ed8" font-family="Segoe UI">F_att = −∇U_att</text>

  <!-- Middle: Repulsive Hill -->
  <rect x="256" y="8" width="228" height="149" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="370" y="25" text-anchor="middle" font-size="9" font-weight="bold" fill="#991b1b" font-family="Segoe UI">2. Energi Tolak U_rep (Bukit)</text>
  <line x1="270" y1="125" x2="468" y2="125" stroke="#64748b" stroke-width="1.2"/>
  <path d="M 275 123 C 325 122, 345 110, 370 38 C 395 110, 415 122, 465 123" fill="#fee2e2" fill-opacity="0.7" stroke="#dc2626" stroke-width="2.5"/>
  <circle cx="370" cy="125" r="5" fill="#ea580c"/>
  <line x1="348" y1="88" x2="316" y2="103" stroke="#dc2626" stroke-width="2.2" marker-end="url(#ar3)"/>
  <line x1="392" y1="88" x2="424" y2="103" stroke="#dc2626" stroke-width="2.2" marker-end="url(#ar3)"/>
  <text x="370" y="140" text-anchor="middle" font-size="7.8" fill="#9a3412" font-weight="bold" font-family="Segoe UI">Manusia (puncak bukit!)</text>
  <text x="315" y="75" font-size="7.3" fill="#dc2626" font-family="Segoe UI">mendorong turun</text>

  <!-- Right: Sum = Local Minimum Trap -->
  <rect x="502" y="8" width="228" height="149" rx="8" fill="#fef2f2" stroke="#fca5a5"/>
  <text x="616" y="25" text-anchor="middle" font-size="9" font-weight="bold" fill="#991b1b" font-family="Segoe UI">3. Jumlah U = U_att + U_rep</text>
  <line x1="516" y1="125" x2="714" y2="125" stroke="#64748b" stroke-width="1.2"/>
  <path d="M 522 50 C 542 86, 560 96, 578 88 C 594 80, 604 42, 616 40 C 628 42, 642 96, 668 122 L 708 65" fill="none" stroke="#7c2d12" stroke-width="2.5"/>
  <circle cx="566" cy="91" r="6" fill="#2563eb"/>
  <text x="562" y="111" text-anchor="middle" font-size="7.2" fill="#1d4ed8" font-weight="bold" font-family="Segoe UI">Terjebak di d*!</text>
  <text x="562" y="121" text-anchor="middle" font-size="7" fill="#1d4ed8" font-family="Segoe UI">(∇U = 0)</text>
  <circle cx="668" cy="122" r="4.5" fill="#16a34a"/>
  <text x="678" y="140" text-anchor="middle" font-size="7.8" fill="#15803d" font-weight="bold" font-family="Segoe UI">Goal (tak tercapai)</text>
</svg>"""


def svg_cpa() -> str:
    return """
<svg viewBox="0 0 700 142" xmlns="http://www.w3.org/2000/svg" width="680">
  <defs>
    <marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
  </defs>
  <rect x="8" y="8" width="684" height="126" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="350" y="24" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#0f294a" font-family="Segoe UI">Geometri CPA (Closest Point of Approach) dalam Kacamata Robot (Diam di Origin)</text>
  <!-- Robot at origin -->
  <circle cx="130" cy="82" r="14" fill="#bfdbfe" stroke="#1d4ed8" stroke-width="2"/>
  <text x="130" y="86" text-anchor="middle" font-size="8" font-weight="bold" fill="#1e3a8a" font-family="Segoe UI">Robot</text>
  <text x="130" y="110" text-anchor="middle" font-size="7.5" fill="#475569" font-family="Segoe UI">(0, 0)</text>

  <!-- Relative trajectory line of human -->
  <line x1="485" y1="45" x2="210" y2="108" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4" marker-end="url(#ag)"/>
  <circle cx="485" cy="45" r="12" fill="#fed7aa" stroke="#c2410c" stroke-width="1.8"/>
  <text x="485" y="48" text-anchor="middle" font-size="7.5" font-weight="bold" fill="#9a3412" font-family="Segoe UI">h(0)</text>
  <text x="530" y="44" font-size="7.8" fill="#9a3412" font-family="Segoe UI">posisi Δp sekarang</text>
  <text x="530" y="56" font-size="7.5" fill="#dc2626" font-family="Segoe UI">gerak relatif Δv = v_h − v_r</text>

  <!-- Closest point perpendicular drop -->
  <circle cx="290" cy="89" r="12" fill="#fecaca" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="3,2"/>
  <text x="290" y="92" text-anchor="middle" font-size="7" font-weight="bold" fill="#991b1b" font-family="Segoe UI">CPA</text>
  <line x1="144" y1="82" x2="278" y2="89" stroke="#2563eb" stroke-width="2" marker-end="url(#ab)"/>
  <text x="211" y="75" text-anchor="middle" font-size="7.8" font-weight="bold" fill="#1d4ed8" font-family="Segoe UI">d_CPA (minimum!)</text>
  <text x="290" y="116" text-anchor="middle" font-size="7.4" fill="#991b1b" font-family="Segoe UI">saat t = t_CPA (tegak lurus 90°!)</text>
  <text x="460" y="112" font-size="7.8" fill="#334155" font-family="Segoe UI">c_CPA = d_CPA − (r_r + r_h)</text>
  <text x="460" y="124" font-size="7.3" fill="#475569" font-family="Segoe UI">&lt; 0 berarti akan tabrakan jika tidak belok!</text>
</svg>"""


def svg_sarl_net() -> str:
    return """
<svg viewBox="0 0 760 175" xmlns="http://www.w3.org/2000/svg" width="740">
  <defs>
    <marker id="as" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>
  <rect x="6" y="6" width="748" height="163" rx="9" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="380" y="23" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#0f294a" font-family="Segoe UI">Arsitektur 3-Modul SARLValueNet + Masked Self-Attention (sarl_agent.py baris 140–189)</text>

  <!-- Inputs -->
  <rect x="18" y="42" width="104" height="46" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
  <text x="70" y="59" text-anchor="middle" font-size="8.2" font-weight="bold" fill="#1e3a8a" font-family="Segoe UI">Fitur Robot f_r</text>
  <text x="70" y="72" text-anchor="middle" font-size="7.2" fill="#1e40af" font-family="Segoe UI">4 angka: d_g/6, cosα,</text>
  <text x="70" y="82" text-anchor="middle" font-size="7.2" fill="#1e40af" font-family="Segoe UI">sinα, v_r</text>

  <rect x="18" y="100" width="104" height="54" rx="6" fill="#ffedd5" stroke="#ea580c" stroke-width="1.5"/>
  <text x="70" y="116" text-anchor="middle" font-size="8.2" font-weight="bold" fill="#9a3412" font-family="Segoe UI">N Manusia f_h,i</text>
  <text x="70" y="129" text-anchor="middle" font-size="7" fill="#7c2d12" font-family="Segoe UI">7 angka/orang: px, py,</text>
  <text x="70" y="139" text-anchor="middle" font-size="7" fill="#7c2d12" font-family="Segoe UI">vx, vy, d, c_CPA, close</text>
  <text x="70" y="149" text-anchor="middle" font-size="6.8" fill="#b91c1c" font-family="Segoe UI">(mask: d/4 &lt; 9.0)</text>

  <!-- Module 1 -->
  <rect x="148" y="72" width="126" height="62" rx="6" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.6"/>
  <text x="211" y="90" text-anchor="middle" font-size="8.4" font-weight="bold" fill="#075985" font-family="Segoe UI">MODUL 1: Interaction</text>
  <text x="211" y="103" text-anchor="middle" font-size="7.4" fill="#0c4a6e" font-family="Segoe UI">Gabung [f_r, f_h,i] (11)</text>
  <text x="211" y="115" text-anchor="middle" font-size="7.4" fill="#0c4a6e" font-family="Segoe UI">11 → 128 → 64 (ReLU)</text>
  <text x="211" y="127" text-anchor="middle" font-size="7.2" fill="#0369a1" font-weight="bold" font-family="Segoe UI">× valid → e_i (64)</text>

  <!-- Module 2 -->
  <rect x="304" y="64" width="152" height="90" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.6"/>
  <text x="380" y="81" text-anchor="middle" font-size="8.4" font-weight="bold" fill="#5b21b6" font-family="Segoe UI">MODUL 2: Masked Attention</text>
  <text x="380" y="95" text-anchor="middle" font-size="7.2" fill="#4c1d95" font-family="Segoe UI">ē = rata-rata e_i valid</text>
  <text x="380" y="107" text-anchor="middle" font-size="7.2" fill="#4c1d95" font-family="Segoe UI">128 → 64 → 1 (skor u_i)</text>
  <text x="380" y="119" text-anchor="middle" font-size="7.1" fill="#b91c1c" font-family="Segoe UI">dummy → u_i = −1e9 (mask!)</text>
  <text x="380" y="132" text-anchor="middle" font-size="7.3" fill="#5b21b6" font-weight="bold" font-family="Segoe UI">α_i = Softmax(u_i) · valid</text>
  <text x="380" y="145" text-anchor="middle" font-size="7.2" fill="#166534" font-weight="bold" font-family="Segoe UI">c = (∑ α_i e_i) · has_any</text>

  <!-- Module 3 -->
  <rect x="492" y="60" width="136" height="72" rx="6" fill="#dcfce7" stroke="#16a34a" stroke-width="1.7"/>
  <text x="560" y="79" text-anchor="middle" font-size="8.4" font-weight="bold" fill="#166534" font-family="Segoe UI">MODUL 3: Value MLP</text>
  <text x="560" y="94" text-anchor="middle" font-size="7.3" fill="#14532d" font-family="Segoe UI">Gabung [f_r, c] (4+64=68)</text>
  <text x="560" y="107" text-anchor="middle" font-size="7.3" fill="#14532d" font-family="Segoe UI">68 → 128 → 64 → 1</text>
  <text x="560" y="121" text-anchor="middle" font-size="7.1" fill="#15803d" font-family="Segoe UI">(Jika N=0: c = 0 eksak!)</text>

  <!-- Output -->
  <rect x="652" y="74" width="90" height="44" rx="6" fill="#0f294a"/>
  <text x="697" y="93" text-anchor="middle" font-size="9" font-weight="bold" fill="#7dd3fc" font-family="Segoe UI">OUTPUT: V(s)</text>
  <text x="697" y="107" text-anchor="middle" font-size="7.2" fill="#e2e8f0" font-family="Segoe UI">1 skor keadaan</text>

  <!-- Arrows -->
  <path d="M 122 58 L 560 40 L 560 58" fill="none" stroke="#2563eb" stroke-width="1.4" stroke-dasharray="4,2" marker-end="url(#as)"/>
  <text x="340" y="36" text-anchor="middle" font-size="7" fill="#1d4ed8" font-family="Segoe UI">jalur langsung fitur robot f_r (4 angka) ke Value MLP</text>
  <line x1="122" y1="72" x2="146" y2="90" stroke="#334155" stroke-width="1.4" marker-end="url(#as)"/>
  <line x1="122" y1="127" x2="146" y2="112" stroke="#334155" stroke-width="1.4" marker-end="url(#as)"/>
  <line x1="274" y1="103" x2="302" y2="103" stroke="#334155" stroke-width="1.4" marker-end="url(#as)"/>
  <line x1="456" y1="112" x2="490" y2="103" stroke="#334155" stroke-width="1.4" marker-end="url(#as)"/>
  <line x1="628" y1="96" x2="650" y2="96" stroke="#334155" stroke-width="1.5" marker-end="url(#as)"/>
</svg>"""


def build_html() -> str:
    st = load_stats()
    ab = st["ab"]
    fc = st["fc"]

    img_ab = img_data_uri("fig_kondisi_a_vs_b.png")
    img_fc = img_data_uri("fig_fairness_and_ceiling.png")
    img_pf = img_data_uri("pf_failure_cases_sim.png")
    img_audit = img_data_uri("audit_current_sarl.png")
    img_comp = img_data_uri("comparison_ff_vs_sarl.png")

    html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Panduan Pemula: Potential Field vs SARL (Level Kalkulus I &amp; II)</title>
<style>{CSS}</style>
</head>
<body>

<!-- ========================= COVER PAGE ========================= -->
<div class="cover">
  <div>
    <div class="cover-badge">Buku Saku Ramah Pemula &bull; Level Kalkulus I &amp; II</div>
    <h1>Potential Field vs SARL:<br>Dari Nol, Penurunan Rumus,<br>sampai Bukti Simulasi</h1>
    <p class="cover-sub">
      Ditulis khusus untuk pembaca yang memahami <strong>Kalkulus I &amp; II</strong> (turunan, aturan rantai, gradien,
      deret geometri, dan titik minimum) namun masih asing dengan persamaan robotika dan <em>Reinforcement Learning</em>.
      <strong>Setiap simbol dijelaskan arti &amp; asal penamaannya langsung di tempat</strong>, tanpa melompati satu pun baris aljabar,
      lengkap dengan contoh angka nyata, tautan ke kode Python aktual di <code>d:/Robotics</code>, serta jawaban jujur untuk
      seluruh 4 pertanyaan Anda.
    </p>
    <div class="cover-card">
      <h3>4 Pertanyaan Utama yang Dijawab Tuntas di Buku Ini</h3>
      <ol>
        <li><strong>Bisakah Success Rate di atas 80% — atau bahkan 100%?</strong> Dibahas di <strong>Bab 5.1</strong> lengkap dengan hasil SARL baru (<strong>90% di 6 orang</strong>, <strong>60% / 75% non-teleport di 10 orang</strong>), bukti <em>respawn teleport</em>, batas teoretis <em>Inevitable Collision States</em>, dan resep menuju 85–99%.</li>
        <li><strong>Penjelasan seluruh persamaan &amp; seluruh nama variabel dari nol:</strong> Dibahas penuh dari <strong>Bab 1 hingga Bab 4</strong> (Kamus Simbol → Robot 2-Roda → Kerumunan SFM → Alpha-Beta Filter → Gradien Potential Field → CPA, Reward, Masked Attention, &amp; 4-Step Bellman SARL).</li>
        <li><strong>Apakah perbandingan ini benar-benar <em>apple-to-apple</em> (bebas bias tuning)?</strong> Dibahas jujur dan kritis di <strong>Bab 5.2</strong> lengkap dengan hasil uji <em>PF Best-of-Grid</em> dan <em>PF Upgraded (Predictive + Sidestep)</em> melawan SARL Baru.</li>
        <li><strong>Siapa lebih baik — di Kondisi A atau Kondisi B?</strong> Dibahas di <strong>Bab 6</strong> lengkap dengan persamaan matematis, latensi komputasi terukur, dan grafik simulasi berdampingan (<code>fig_kondisi_a_vs_b.png</code>).</li>
      </ol>
    </div>
  </div>
  <div class="cover-meta">
    <div><strong>Workspace Acuan:</strong> <code>d:/Robotics</code> (MuJoCo 4.0.1 + PyTorch)</div>
    <div><strong>Gaya:</strong> Zero-Skip &bull; Arti Setiap Variabel &bull; Bukti Kode Nyata</div>
  </div>
</div>

<!-- ========================= BAB 1 ========================= -->
<div class="chapter-banner first-ch">
  <div class="chapter-kicker">Bab 1 &bull; Peta Besar &amp; Jembatan Kalkulus I–II</div>
  <h1>Cara Membaca Seluruh Persamaan &amp; Kamus Nama Variabel</h1>
</div>

<div class="box box-yellow">
  <span class="box-title">Bayangan Nyata — Kenapa Banyak Sekali Huruf Asing di Robotika?</span>
  Tenang! Persamaan robotika sebenarnya cuma memakai <strong>matematika Kalkulus I &amp; II yang sudah Anda kenal</strong>
  (kecepatan = turunan posisi, gradien = arah tanjakan tercuram, titik minimum = turunan nol, deret geometri = jumlah berbobot masa depan).
  Yang membuatnya terlihat seram hanyalah <em>singkatan bahasa Inggris</em> yang ditempel di huruf-hurufnya (seperti <code>att</code> = <em>attractive</em>/tarik,
  <code>rep</code> = <em>repulsive</em>/tolak, <code>prev</code> = <em>previous</em>/sebelumnya). Bab ini adalah kamus penerjemahnya!
</div>

<h2>1.1 Memisahkan Tegas: Plant (Dunia Fisik) vs Estimator vs Controller</h2>
<p>Agar tidak bingung mana rumus "dunia nyata" dan mana rumus "otak robot", bayangkan sistem di <code>d:/Robotics</code> seperti pengemudi mobil yang terbagi menjadi <strong>4 kotak terpisah</strong>. Saat kita membandingkan <strong>Potential Field</strong> vs <strong>SARL</strong>, kotak 1, 3, dan 4 <em>persis sama</em> — hanya kotak 2 di tengah yang ditukar!</p>

<div class="fig">
  {svg_closed_loop()}
  <div class="fig-cap">Gambar 1.1: Peta besar sistem lup tertutup (closed-loop) di d:/Robotics. Plant MuJoCo berjalan 500×/detik (Δt<sub>sim</sub> = 0.002 s), sementara Sensor/Estimator/Force Field berjalan 20×/detik (Δt<sub>ctrl</sub> = 0.05 s) dan SARL memilih aksi tiap 0.15 s (6.67 Hz).</div>
</div>

<h2>1.2 Kamus Lengkap Notasi Matematika &amp; Asal Penamaan Variabel</h2>
<p>Simpan tabel ini sebagai pegangan. Setiap kali Anda melihat simbol di bab-bab berikutnya, asalnya pasti ada di sini:</p>

<table>
  <thead>
    <tr><th style="width:18%;">Simbol / Tanda</th><th style="width:24%;">Cara Membaca &amp; Asal Nama</th><th style="width:38%;">Arti di Dunia Fisik (Analogi Kalkulus I &amp; II)</th><th style="width:20%;">Contoh di Kode</th></tr>
  </thead>
  <tbody>
    <tr><td><math><msub><mi>p</mi><mi>x</mi></msub></math> vs <math><mi mathvariant="bold">p</mi></math></td><td>Huruf biasa vs <strong>tebal</strong></td><td>Huruf biasa = 1 angka (<em>skalar</em>), mis. <code>3.0</code>. Huruf <strong>tebal</strong> = pasangan angka arah (<em>vektor 2D</em>), mis. <code>[x, y]</code>.</td><td><code>robot_pos</code></td></tr>
    <tr><td><math><mover><mi>x</mi><mo>˙</mo></mover><mo>,</mo><mover><mi>θ</mi><mo>˙</mo></mover></math></td><td>"x-dot" (tanda titik atas)</td><td>Singkatan Kalkulus I untuk <strong>turunan terhadap waktu</strong>: <math><mover><mi>x</mi><mo>˙</mo></mover><mo>=</mo><mfrac><mrow><mi>d</mi><mi>x</mi></mrow><mrow><mi>d</mi><mi>t</mi></mrow></mfrac></math> (kecepatan).</td><td><code>vx</code>, <code>omega</code></td></tr>
    <tr><td><math><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mo>,</mo><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover></math></td><td>"p-hat" (tanda topi atas)</td><td>Artinya <strong>nilai taksiran/estimasi</strong> (hasil saringan filter atau prediksi masa depan), bukan angka asli Tuhan yang tersembunyi.</td><td><code>p_hat</code>, <code>v_hat</code></td></tr>
    <tr><td><math><mi>r</mi><mo>,</mo><mi>h</mi><mo>,</mo><mi>g</mi></math></td><td>Indeks bawah (subscript)</td><td><code>r</code> = <em>robot</em>, <code>h</code> = <em>human</em> (manusia), <code>g</code> = <em>goal</em> (titik tujuan). Jadi <math><msub><mi mathvariant="bold">p</mi><mi>r</mi></msub></math> = posisi robot, <math><msub><mi mathvariant="bold">p</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub></math> = posisi manusia ke-<code>i</code>.</td><td><code>r_pos</code>, <code>h_pos[i]</code>, <code>goal_pos</code></td></tr>
    <tr><td><math><mi>i</mi><mo>,</mo><mi>j</mi><mo>,</mo><mi>k</mi><mo>,</mo><mi>t</mi></math></td><td>Indeks penghitung bulat</td><td><code>i</code>, <code>j</code> = nomor urut manusia (<code>0, 1, ..., N−1</code>). <code>k</code> atau <code>t</code> = nomor langkah waktu diskrit (<code>t=0, 1, 2, ...</code>).</td><td><code>for i in range(n)</code></td></tr>
    <tr><td><math><mi mathvariant="normal">att</mi><mo>,</mo><mi mathvariant="normal">rep</mi></math></td><td><em>attractive</em>, <em>repulsive</em></td><td><code>att</code> = gaya <strong>tarik</strong> ke tujuan (seperti magnet ke goal). <code>rep</code> = gaya <strong>tolak</strong> menjauhi bahaya (seperti kutub magnet sama).</td><td><code>F_att</code>, <code>F_rep</code>, <code>A_rep</code>, <code>B_rep</code></td></tr>
    <tr><td><math><mi mathvariant="normal">loc</mi><mo>,</mo><mi mathvariant="normal">cmd</mi><mo>,</mo><mi mathvariant="normal">prev</mi></math></td><td><em>local</em>, <em>command</em>, <em>previous</em></td><td><code>loc</code> = koordinat dilihat dari kacamata robot. <code>cmd</code> = perintah ke motor. <code>prev</code> = nilai 1 langkah sebelumnya.</td><td><code>px_loc</code>, <code>v_cmd</code>, <code>prev_w</code></td></tr>
    <tr><td><math><mi mathvariant="normal">eff</mi><mo>,</mo><mi mathvariant="normal">cpa</mi></math></td><td><em>effective</em>, <em>closest point of approach</em></td><td><code>eff</code> = kecepatan nyata setelah dipotong lag inersia motor. <code>cpa</code> = momen &amp; jarak <strong>paling dekat</strong> di masa depan jika tidak ada yang belok.</td><td><code>v_eff</code>, <code>t_cpa</code>, <code>c_cpa</code></td></tr>
    <tr><td><math><msub><mrow><mo>‖</mo><mi mathvariant="bold">a</mi><mo>‖</mo></mrow><mn>2</mn></msub></math></td><td>Norma Euclidean (Pythagoras)</td><td>Panjang garis lurus vektor 2D: <math><msqrt><msup><msub><mi>a</mi><mi>x</mi></msub><mn>2</mn></msup><mo>+</mo><msup><msub><mi>a</mi><mi>y</mi></msub><mn>2</mn></msup></msqrt></math>. Angka 2 kecil berarti pangkat 2 di dalam akar.</td><td><code>np.linalg.norm(a)</code></td></tr>
    <tr><td><math><mi mathvariant="bold">a</mi><mo>⋅</mo><mi mathvariant="bold">b</mi></math></td><td><em>Dot product</em> (perkalian titik)</td><td><math><msub><mi>a</mi><mi>x</mi></msub><msub><mi>b</mi><mi>x</mi></msub><mo>+</mo><msub><mi>a</mi><mi>y</mi></msub><msub><mi>b</mi><mi>y</mi></msub></math>. Hasilnya <strong>0</strong> jika tegak lurus (90°), <strong>positif</strong> jika searah, <strong>negatif</strong> jika berlawanan arah.</td><td><code>dp_x*dv_x + dp_y*dv_y</code></td></tr>
    <tr><td><math><mo>∇</mo><mi>U</mi></math></td><td>Gradien (Kalkulus II)</td><td>Vektor turunan parsial <math><mrow><mo>[</mo><mfrac><mrow><mo>∂</mo><mi>U</mi></mrow><mrow><mo>∂</mo><mi>x</mi></mrow></mfrac><mo>,</mo><mfrac><mrow><mo>∂</mo><mi>U</mi></mrow><mrow><mo>∂</mo><mi>y</mi></mrow></mfrac><mo>]</mo></mrow></math>: menunjuk arah <strong>tanjakan tercuram</strong> fungsi <math><mi>U</mi></math>. Maka <math><mo>−</mo><mo>∇</mo><mi>U</mi></math> = arah <strong>turunan tercuram</strong>!</td><td><code>F_total = F_att + F_rep</code></td></tr>
    <tr><td><math><mi>clip</mi><mo stretchy="false">(</mo><mi>x</mi><mo>,</mo><mi>a</mi><mo>,</mo><mi>b</mi><mo stretchy="false">)</mo></math></td><td>Penjepit batas (saturasi)</td><td>Jika <math><mi>x</mi><mo>&lt;</mo><mi>a</mi></math> dipaksa jadi <math><mi>a</mi></math>; jika <math><mi>x</mi><mo>&gt;</mo><mi>b</mi></math> dipaksa jadi <math><mi>b</mi></math>. Sama seperti batas daya maksimum motor nyata.</td><td><code>np.clip(x, a, b)</code></td></tr>
    <tr><td><math><msub><mi mathvariant="double-struck">I</mi><mtext>kondisi</mtext></msub></math></td><td>Fungsi indikator (0 atau 1)</td><td>"Saklar matematika": bernilai <strong>1</strong> jika syarat di bawahnya benar (<em>True</em>), dan <strong>0</strong> jika salah (<em>False</em>).</td><td><code>1.0 if done else 0.0</code></td></tr>
    <tr><td><math><mtext>exp</mtext><mo stretchy="false">(</mo><mi>z</mi><mo stretchy="false">)</mo><mo>=</mo><msup><mi>e</mi><mi>z</mi></msup></math></td><td>Eksponensial natural</td><td><math><mi>e</mi><mo>≈</mo><mn>2.718</mn></math>. Pangkat positif → meledak naik sangat cepat; pangkat nol → <code>1</code>; pangkat negatif → cepat mendekati <code>0</code> tanpa pernah minus!</td><td><code>np.exp(z)</code></td></tr>
  </tbody>
</table>

<div class="box box-green">
  <span class="box-title">Tips Membaca Sudut Radian (Pengganti Derajat di Semua Kode)</span>
  Di Kalkulus I &amp; II, turunan <math><mfrac><mi>d</mi><mrow><mi>d</mi><mi>x</mi></mrow></mfrac><mi>sin</mi><mi>x</mi><mo>=</mo><mi>cos</mi><mi>x</mi></math> hanya berlaku dalam satuan <strong>radian</strong>.
  Patokan cepat: <math><mi>π</mi><mo>≈</mo><mn>3.14</mn><mtext>&nbsp;rad</mtext><mo>=</mo><msup><mn>180</mn><mo>∘</mo></msup></math>, sehingga <math><mfrac><mi>π</mi><mn>2</mn></mfrac><mo>≈</mo><mn>1.57</mn><mtext>&nbsp;rad</mtext><mo>=</mo><msup><mn>90</mn><mo>∘</mo></msup></math>,
  dan <math><mn>1</mn><mtext>&nbsp;rad</mtext><mo>≈</mo><msup><mn>57.3</mn><mo>∘</mo></msup></math>. Jadi batas kecepatan belok robot <code>w_max = 1.8 rad/s</code> artinya robot boleh berputar maksimal sekitar <strong>103° per detik</strong>!
</div>

<!-- ========================= BAB 2 ========================= -->
<div class="chapter-banner">
  <div class="chapter-kicker">Bab 2 &bull; Persamaan Plant &amp; Estimator (Dipakai Bersama PF &amp; SARL)</div>
  <h1>Robot 2-Roda, Kerumunan Manusia, &amp; Filter Sensor</h1>
</div>

<h2>2.1 Kinematika Robot 2-Roda (<code>robot_kinematics.py</code> baris 5–20)</h2>

<div class="box box-yellow">
  <span class="box-title">Bayangan Nyata</span>
  Bayangkan kursi roda elektrik: hanya punya <strong>2 roda penggerak</strong> (kiri &amp; kanan) ditambah 2 roda kecil bebas (<em>caster</em>) agar tidak jatuh.
  Perencana gerak (PF atau SARL) berpikir dalam bahasa manusia: <em>"Maju <code>v</code> m/s sambil belok <code>ω</code> rad/s."</em>
  Motor roda kiri dan kanan tidak paham bahasa itu — mereka cuma paham: <em>"Porosku harus berputar berapa rad/s (<code>ω_L</code> dan <code>ω_R</code>)?"</em>
</div>

<table>
  <thead><tr><th style="width:16%;">Simbol</th><th style="width:24%;">Asal Nama &amp; Variabel Kode</th><th style="width:45%;">Arti Fisik &amp; Konvensi Tanda</th><th style="width:15%;">Nilai / Satuan</th></tr></thead>
  <tbody>
    <tr><td><math><msub><mi>r</mi><mi>w</mi></msub></math></td><td><em>radius of wheel</em> (<code>WHEEL_RADIUS</code>)</td><td>Jarak dari poros tengah roda ke permukaan luar karet ban.</td><td><code>0.05 m</code></td></tr>
    <tr><td><math><mi>L</mi></math></td><td><em>length / wheelbase</em> (<code>WHEELBASE</code>)</td><td>Lebar lintasan antara titik tengah ban kiri dan ban kanan. Setengahnya = <math><mi>L</mi><mo>/</mo><mn>2</mn><mo>=</mo><mn>0.13</mn><mtext>&nbsp;m</mtext></math>.</td><td><code>0.26 m</code></td></tr>
    <tr><td><math><msub><mi>r</mi><mi>r</mi></msub></math></td><td><em>radius of robot</em> (<code>CHASSIS_RADIUS</code>)</td><td>Jari-jari silinder bodi robot untuk menghitung batas tabrakan.</td><td><code>0.15 m</code></td></tr>
    <tr><td><math><mi>v</mi><mo>,</mo><mi>ω</mi></math></td><td><em>velocity</em>, omega (<code>v_cmd</code>, <code>w_cmd</code>)</td><td><math><mi>v</mi></math> = laju maju titik tengah robot; <math><mi>ω</mi><mo>&gt;</mo><mn>0</mn></math> = belok <strong>kiri</strong>, <math><mi>ω</mi><mo>&lt;</mo><mn>0</mn></math> = belok <strong>kanan</strong>.</td><td><code>0..0.8 m/s</code>, <code>±1.8 rad/s</code></td></tr>
    <tr><td><math><msub><mi>v</mi><mi>L</mi></msub><mo>,</mo><msub><mi>v</mi><mi>R</mi></msub></math></td><td><em>left / right linear wheel speed</em></td><td>Kecepatan garis lurus permukaan ban kiri &amp; kanan menyapu lantai.</td><td>m/s</td></tr>
    <tr><td><math><msub><mi>ω</mi><mi>L</mi></msub><mo>,</mo><msub><mi>ω</mi><mi>R</mi></msub></math></td><td><code>omega_left</code>, <code>omega_right</code></td><td>Target kecepatan putar poros motor kiri &amp; kanan yang dikirim ke MuJoCo.</td><td><code>±20 rad/s</code></td></tr>
  </tbody>
</table>

<div class="box box-blue">
  <span class="box-title">Penurunan Zero-Skip (Eliminasi Aljabar SMA + Proyeksi Trigonometri)</span>
  <p><strong>1. Gerak Robot di Koordinat Dunia (<em>Non-Holonomic</em>):</strong> Karena roda tidak bisa menggeser menyamping, seluruh kecepatan maju <math><mi>v</mi></math> diproyeksikan ke sumbu <math><mi>X</mi></math> dan <math><mi>Y</mi></math> sesuai sudut hadap hidung <math><mi>θ</mi></math>:</p>
  <div class="eq-block"><math display="block"><mover><mi>x</mi><mo>˙</mo></mover><mo>=</mo><mi>v</mi><mi>cos</mi><mi>θ</mi><mo>,</mo><mspace width="1.2em"/><mover><mi>y</mi><mo>˙</mo></mover><mo>=</mo><mi>v</mi><mi>sin</mi><mi>θ</mi><mo>,</mo><mspace width="1.2em"/><mover><mi>θ</mi><mo>˙</mo></mover><mo>=</mo><mi>ω</mi></math></div>
  <p><strong>2. Hubungan Kecepatan Ban ke Gerak Bodi:</strong> Panjang busur roda = sudut × jari-jari (<math><mi>s</mi><mo>=</mo><msub><mi>θ</mi><mi>w</mi></msub><msub><mi>r</mi><mi>w</mi></msub></math>). Turunkan terhadap waktu (Kalkulus I) → <math><msub><mi>v</mi><mi>L</mi></msub><mo>=</mo><msub><mi>ω</mi><mi>L</mi></msub><msub><mi>r</mi><mi>w</mi></msub></math> dan <math><msub><mi>v</mi><mi>R</mi></msub><mo>=</mo><msub><mi>ω</mi><mi>R</mi></msub><msub><mi>r</mi><mi>w</mi></msub></math>. Titik tengah bodi punya kecepatan rata-rata kedua ban, dan selisihnya dibagi lebar <math><mi>L</mi></math> menghasilkan laju putar:</p>
  <div class="eq-block"><math display="block"><mi>v</mi><mo>=</mo><mfrac><mrow><msub><mi>v</mi><mi>R</mi></msub><mo>+</mo><msub><mi>v</mi><mi>L</mi></msub></mrow><mn>2</mn></mfrac><mo>⇒</mo><mn>2</mn><mi>v</mi><mo>=</mo><msub><mi>v</mi><mi>R</mi></msub><mo>+</mo><msub><mi>v</mi><mi>L</mi></msub><mspace width="1.6em"/><mi>ω</mi><mo>=</mo><mfrac><mrow><msub><mi>v</mi><mi>R</mi></msub><mo>−</mo><msub><mi>v</mi><mi>L</mi></msub></mrow><mi>L</mi></mfrac><mo>⇒</mo><mi>L</mi><mi>ω</mi><mo>=</mo><msub><mi>v</mi><mi>R</mi></msub><mo>−</mo><msub><mi>v</mi><mi>L</mi></msub></math></div>
  <p><strong>3. Eliminasi (Jumlahkan &amp; Kurangkan kedua persamaan):</strong></p>
  <div class="eq-block"><math display="block"><mtable><mtr><mtd><mtext>(+)&nbsp;</mtext><mn>2</mn><mi>v</mi><mo>+</mo><mi>L</mi><mi>ω</mi><mo>=</mo><mn>2</mn><msub><mi>v</mi><mi>R</mi></msub><mo>⇒</mo><msub><mi>v</mi><mi>R</mi></msub><mo>=</mo><mi>v</mi><mo>+</mo><mfrac><mi>L</mi><mn>2</mn></mfrac><mi>ω</mi><mo>⇒</mo><msub><mi>ω</mi><mi>R</mi></msub><mo>=</mo><mfrac><mrow><mi>v</mi><mo>+</mo><mfrac><mi>L</mi><mn>2</mn></mfrac><mi>ω</mi></mrow><msub><mi>r</mi><mi>w</mi></msub></mfrac></mtd></mtr><mtr><mtd><mtext>(−)&nbsp;</mtext><mn>2</mn><mi>v</mi><mo>−</mo><mi>L</mi><mi>ω</mi><mo>=</mo><mn>2</mn><msub><mi>v</mi><mi>L</mi></msub><mo>⇒</mo><msub><mi>v</mi><mi>L</mi></msub><mo>=</mo><mi>v</mi><mo>−</mo><mfrac><mi>L</mi><mn>2</mn></mfrac><mi>ω</mi><mo>⇒</mo><msub><mi>ω</mi><mi>L</mi></msub><mo>=</mo><mfrac><mrow><mi>v</mi><mo>−</mo><mfrac><mi>L</mi><mn>2</mn></mfrac><mi>ω</mi></mrow><msub><mi>r</mi><mi>w</mi></msub></mfrac></mtd></mtr></mtable></math></div>
</div>

<div class="box box-green">
  <span class="box-title">Cek Angka Nyata — Maju <math><mi>v</mi><mo>=</mo><mn>0.4</mn></math> m/s Sambil Belok Kiri <math><mi>ω</mi><mo>=</mo><mo>+</mo><mn>1.0</mn></math> rad/s</span>
  Dengan <math><mi>L</mi><mo>/</mo><mn>2</mn><mo>=</mo><mn>0.13</mn></math> m dan <math><msub><mi>r</mi><mi>w</mi></msub><mo>=</mo><mn>0.05</mn></math> m:
  <math><msub><mi>ω</mi><mi>L</mi></msub><mo>=</mo><mfrac><mrow><mn>0.4</mn><mo>−</mo><mo stretchy="false">(</mo><mn>0.13</mn><mo stretchy="false">)</mo><mo stretchy="false">(</mo><mn>1.0</mn><mo stretchy="false">)</mo></mrow><mn>0.05</mn></mfrac><mo>=</mo><mn mathvariant="bold">5.40</mn><mtext>&nbsp;rad/s</mtext></math> dan
  <math><msub><mi>ω</mi><mi>R</mi></msub><mo>=</mo><mfrac><mrow><mn>0.4</mn><mo>+</mo><mo stretchy="false">(</mo><mn>0.13</mn><mo stretchy="false">)</mo><mo stretchy="false">(</mo><mn>1.0</mn><mo stretchy="false">)</mo></mrow><mn>0.05</mn></mfrac><mo>=</mo><mn mathvariant="bold">10.60</mn><mtext>&nbsp;rad/s</mtext></math>.
  Masuk akal! Roda kanan berputar hampir 2× lebih cepat daripada roda kiri sehingga robot melengkung ke kiri.
</div>

<div class="box box-red">
  <span class="box-title">Constraint Dunia Nyata di MuJoCo (<code>mujoco_crowd_env.py</code> baris 87–190)</span>
  <strong>(1) Saturasi motor:</strong> <code>np.clip(omega, -20.0, 20.0)</code> (baris 17–18 <code>robot_kinematics.py</code>).
  <strong>(2) Lag inersia servo:</strong> Torsi servo <math><mi>τ</mi><mo>=</mo><msub><mi>k</mi><mi>v</mi></msub><mrow><mo>(</mo><msub><mi>ω</mi><mtext>target</mtext></msub><mo>−</mo><msub><mi>ω</mi><mtext>aktual</mtext></msub><mo>)</mo></mrow></math> dengan <code>kv = 0.8</code>, massa bodi <code>2.0 kg</code>. Uji <em>step response</em> nyata kami menunjukkan dari diam ke <code>0.8 m/s</code>, robot baru mencapai <code>38%</code> kecepatan di <code>0.05 s</code>, <code>77%</code> di <code>0.10 s</code>, dan stabil di <strong>~97% (<code>0.78 m/s</code>)</strong> setelah <code>0.15 s</code>! Itulah alasan kode SARL baru memakai faktor <code>0.95×</code> &amp; <code>0.94×</code>.
</div>

<h2>2.2 Model Kerumunan Manusia: Social Force + Sidestepping (<code>mujoco_crowd_env.py</code> baris 193–256)</h2>
<p>Setiap manusia ke-<code>i</code> di dalam simulator memiliki jari-jari tubuh <math><msub><mi>r</mi><mi>h</mi></msub><mo>=</mo><mn>0.30</mn></math> m (<code>HUMAN_RADIUS</code>), sehingga <strong>jarak sentuh minimum pusat-ke-pusat</strong> antara robot dan manusia adalah <math><mi>R</mi><mo>=</mo><msub><mi>r</mi><mi>r</mi></msub><mo>+</mo><msub><mi>r</mi><mi>h</mi></msub><mo>=</mo><mn>0.15</mn><mo>+</mo><mn>0.30</mn><mo>=</mo><mn mathvariant="bold">0.45</mn><mtext>&nbsp;m</mtext></math>. Jarak bersih (<em>clearance</em>) dihitung: <math><msub><mi>c</mi><mi>i</mi></msub><mo>=</mo><msub><mrow><mo>‖</mo><msub><mi mathvariant="bold">p</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>−</mo><msub><mi mathvariant="bold">p</mi><mi>r</mi></msub><mo>‖</mo></mrow><mn>2</mn></msub><mo>−</mo><mn>0.45</mn></math>. Jika <math><msub><mi>c</mi><mi>i</mi></msub><mo>&lt;</mo><mn>0</mn></math> → <strong>tabrakan!</strong></p>

<div class="box box-blue">
  <span class="box-title">Penurunan Gaya Gerak Manusia (Social Force Model — Helbing &amp; Molnár, 1995)</span>
  <div class="eq-block"><math display="block"><msub><mi mathvariant="bold">F</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>=</mo><munder><mrow><mn>3.0</mn><mrow><mo>(</mo><msub><mi mathvariant="bold">v</mi><mrow><mtext>des</mtext><mo>,</mo><mi>i</mi></mrow></msub><mo>−</mo><msub><mi mathvariant="bold">v</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>)</mo></mrow></mrow><mtext>dorong ke tujuan</mtext></munder><mo>+</mo><munder><mo>∑</mo><mrow><mi>j</mi><mo>≠</mo><mi>i</mi></mrow></munder><mrow><mo>(</mo><msub><mi mathvariant="bold">F</mi><mrow><mtext>rep</mtext><mo>,</mo><mi>i</mi><mi>j</mi></mrow></msub><mo>+</mo><mn>0.45</mn><msub><mrow><mo>‖</mo><msub><mi mathvariant="bold">F</mi><mrow><mtext>rep</mtext><mo>,</mo><mi>i</mi><mi>j</mi></mrow></msub><mo>‖</mo></mrow><mn>2</mn></msub><msub><mi mathvariant="bold">t</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>)</mo></mrow><mo>+</mo><msub><mi mathvariant="bold">F</mi><mrow><mi>r</mi><mo>→</mo><mi>i</mi></mrow></msub></math></div>
  <p>Di mana: <code>v_des</code> = kecepatan jalan ideal manusia (~<code>0.75–0.99 m/s</code>); <code>F_rep</code> = gaya tolak eksponensial (<code>compute_repulsion</code> di <code>Day3_ModellingCrowd.py</code>); <math><msub><mi mathvariant="bold">n</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>=</mo><mrow><mo>[</mo><msub><mi>n</mi><mi>x</mi></msub><mo>,</mo><msub><mi>n</mi><mi>y</mi></msub><mo>]</mo></mrow></math> = arah satuan menjauh dari <code>j</code> ke <code>i</code>; dan <math><msub><mi mathvariant="bold">t</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>=</mo><mrow><mo>[</mo><mo>−</mo><msub><mi>n</mi><mi>y</mi></msub><mo>,</mo><msub><mi>n</mi><mi>x</mi></msub><mo>]</mo></mrow></math> = vektor geser samping (<em>tangent</em>). <strong>Bukti 90°:</strong> <math><msub><mi mathvariant="bold">n</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>⋅</mo><msub><mi mathvariant="bold">t</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>=</mo><msub><mi>n</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mo>−</mo><msub><mi>n</mi><mi>y</mi></msub><mo stretchy="false">)</mo><mo>+</mo><msub><mi>n</mi><mi>y</mi></msub><mo stretchy="false">(</mo><msub><mi>n</mi><mi>x</mi></msub><mo stretchy="false">)</mo><mo>=</mo><mn>0</mn></math>! Kemudian posisi diperbarui dengan <strong>integrasi Euler</strong> (riemann sum 1 langkah): <math><msub><mi mathvariant="bold">v</mi><mi>h</mi></msub><mo stretchy="false">[</mo><mi>k</mi><mo>+</mo><mn>1</mn><mo stretchy="false">]</mo><mo>=</mo><msub><mtext>limit</mtext><mn>1.05</mn></msub><mo stretchy="false">(</mo><msub><mi mathvariant="bold">v</mi><mi>h</mi></msub><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>+</mo><msub><mi mathvariant="bold">F</mi><mi>h</mi></msub><mi>Δ</mi><mi>t</mi><mo stretchy="false">)</mo></math>, lalu <math><msub><mi mathvariant="bold">p</mi><mi>h</mi></msub><mo stretchy="false">[</mo><mi>k</mi><mo>+</mo><mn>1</mn><mo stretchy="false">]</mo><mo>=</mo><msub><mi mathvariant="bold">p</mi><mi>h</mi></msub><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>+</mo><msub><mi mathvariant="bold">v</mi><mi>h</mi></msub><mo stretchy="false">[</mo><mi>k</mi><mo>+</mo><mn>1</mn><mo stretchy="false">]</mo><mi>Δ</mi><mi>t</mi></math>.</p>
</div>

<div class="box box-red">
  <span class="box-title">Transparansi 2 Penyederhanaan Penting di Simulator</span>
  <strong>(1) <code>mocap=True</code> (<code>mujoco_crowd_env.py:149-161</code>):</strong> Manusia digerakkan secara kinematik (bukan humanoid berkaki 30-DOF) agar simulasi ratusan kali lebih cepat. Deteksi tabrakan tetap akurat dari jarak geometris <code>c_i &lt; 0</code>.<br>
  <strong>(2) Artefak <em>Respawn Teleport</em> (<code>mujoco_crowd_env.py:208-212</code>):</strong> Saat seorang pejalan kaki mencapai ujung koridor (<code>dist_g &lt; 0.35 m</code>), ia langsung <strong>dipindahkan balik</strong> ke titik start (<code>human_pos[i] = human_starts[i].copy()</code>). Di kerumunan 10 orang, ini terbukti menyebabkan <strong>2 tabrakan mustahil dihindari</strong> (<code>h_jump = 5.67 m</code> &amp; <code>5.43 m</code> dalam 1 tick 0.05 s — dibahas detail di Bab 5.1!).
</div>

<h2 style="page-break-before: always;">2.3 Sensor Bernoise &amp; Alpha-Beta Filter (<code>Day3_Estimation.py</code> baris 3–18)</h2>
<div class="box box-yellow">
  <span class="box-title">Bayangan Nyata — Kenapa Tidak Langsung Pakai Rumus SMA <math><mi>v</mi><mo>=</mo><mi>Δ</mi><mi>z</mi><mo>/</mo><mi>Δ</mi><mi>t</mi></math>?</span>
  Sensor robot hanya melihat manusia dalam radius <code>4.0 m</code> dan getarannya (<em>noise</em> acak) rata-rata <code>σ = 0.03 m</code> (3 cm).
  Jika dibagi <code>Δt = 0.05 s</code> (20 Hz), error 3 cm langsung <strong>meledak 20× lipat</strong> menjadi <code>0.03 / 0.05 = 0.60 m/s</code>! Padahal kecepatan manusia cuma <code>0.85 m/s</code>! Filter <strong>Alpha-Beta</strong> menebak posisi &amp; kecepatan secara halus tanpa ledakan noise.
</div>

<div class="box box-blue">
  <span class="box-title">Penurunan 4 Baris Alpha-Beta Filter + Buka Kurungnya!</span>
  <div class="eq-block"><math display="block"><mtable><mtr><mtd><mtext>1. Prediksi:&nbsp;</mtext><msub><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mtext>pred</mtext></msub><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>=</mo><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mo stretchy="false">[</mo><mi>k</mi><mo>−</mo><mn>1</mn><mo stretchy="false">]</mo><mo>+</mo><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mo stretchy="false">[</mo><mi>k</mi><mo>−</mo><mn>1</mn><mo stretchy="false">]</mo><mi>Δ</mi><msub><mi>t</mi><mtext>ctrl</mtext></msub></mtd></mtr><mtr><mtd><mtext>2. Residual (selisih sensor − prediksi):&nbsp;</mtext><mi mathvariant="bold">r</mi><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>=</mo><mi mathvariant="bold">z</mi><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>−</mo><msub><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mtext>pred</mtext></msub><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo></mtd></mtr><mtr><mtd><mtext>3. Update posisi:&nbsp;</mtext><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>=</mo><msub><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mtext>pred</mtext></msub><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>+</mo><mi>α</mi><mi mathvariant="bold">r</mi><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>=</mo><mrow><mo>(</mo><mn>1</mn><mo>−</mo><mi>α</mi><mo>)</mo></mrow><msub><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mtext>pred</mtext></msub><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>+</mo><mi>α</mi><mi mathvariant="bold">z</mi><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo></mtd></mtr><mtr><mtd><mtext>4. Update kecepatan:&nbsp;</mtext><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo><mo>=</mo><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mo stretchy="false">[</mo><mi>k</mi><mo>−</mo><mn>1</mn><mo stretchy="false">]</mo><mo>+</mo><mfrac><mi>β</mi><mrow><mi>Δ</mi><msub><mi>t</mi><mtext>ctrl</mtext></msub></mrow></mfrac><mi mathvariant="bold">r</mi><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo></mtd></mtr></mtable></math></div>
  <p>Arti setiap nama variabel: <code>z_meas</code> (<math><mi mathvariant="bold">z</mi><mo stretchy="false">[</mo><mi>k</mi><mo stretchy="false">]</mo></math>) = bacaan sensor mentah ber-noise; <code>p_pred</code> = tebakan awal sebelum bacaan baru datang; <code>r</code> (<em>residual</em>) = seberapa meleset tebakan kita; <code>alpha</code> (<code>α = 0.35</code>) = bobot kepercayaan posisi → artinya <strong>65% percaya prediksi halus + 35% percaya sensor baru</strong>; <code>beta</code> (<code>β = 0.05</code>) = bobot koreksi kecepatan → <math><mi>β</mi><mo>/</mo><mi>Δ</mi><mi>t</mi><mo>=</mo><mn>0.05</mn><mo>/</mo><mn>0.05</mn><mo>=</mo><mn>1.0</mn></math> (noise diredam <strong>20× lipat</strong> dibanding <math><mn>1</mn><mo>/</mo><mn>0.05</mn><mo>=</mo><mn>20.0</mn></math>!).</p>
</div>

<div class="box box-green">
  <span class="box-title">Cek Angka Nyata (Persis Uji di <code>Day3_Estimation.py</code> baris 20–27)</span>
  Diketahui <math><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mo>=</mo><mo stretchy="false">[</mo><mn>1.0</mn><mo>,</mo><mn>0</mn><mo stretchy="false">]</mo></math>, <math><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mo>=</mo><mo stretchy="false">[</mo><mn>1.0</mn><mo>,</mo><mn>0</mn><mo stretchy="false">]</mo></math>, sensor <math><mi mathvariant="bold">z</mi><mo>=</mo><mo stretchy="false">[</mo><mn>1.2</mn><mo>,</mo><mn>0</mn><mo stretchy="false">]</mo></math>, <code>dt=0.1</code>, <code>α=0.5</code>, <code>β=0.1</code>:
  (1) <code>p_pred = 1.0 + 1.0×0.1 = 1.10 m</code>. (2) <code>r = 1.20 − 1.10 = +0.10 m</code>.
  (3) <code>p_new = 0.5×1.10 + 0.5×1.20 = 1.15 m</code>. (4) <code>v_new = 1.0 + (0.1/0.1)×0.10 = 1.10 m/s</code>.
</div>

<!-- ========================= BAB 3 ========================= -->
<div class="chapter-banner">
  <div class="chapter-kicker">Bab 3 &bull; Pendekatan Klasik (Kalkulus II: Gradien Energi Potensial)</div>
  <h1>Bedah Total Potential Field &amp; Bukti 4 Kegagalan Strukturalnya</h1>
</div>

<div class="box box-yellow">
  <span class="box-title">Bayangan Nyata — Bola Menggelinding di Atas Bukit &amp; Corong</span>
  Anggap robot kita adalah <strong>bola kelereng</strong> di permukaan tanah bergelombang. Titik <em>goal</em> adalah <strong>dasar corong lembah</strong> (energi rendah),
  sedangkan setiap manusia adalah <strong>bukit curam</strong> (energi tinggi). Bola tidak pernah berpikir ke masa depan — ia cukup merasakan kemiringan tanah tepat di bawah kakinya, lalu <strong>menggelinding turun</strong>! Dalam Kalkulus II, arah turun tercuram adalah <strong>minus gradien (<math><mo>−</mo><mo>∇</mo><mi>U</mi></math>)</strong>.
</div>

<div class="fig">
  {svg_potential_hill()}
  <div class="fig-cap">Gambar 3.1: Analogi energi potensial U(x, y). (1) Goal membentuk corong tarik U_att. (2) Manusia membentuk bukit tolak U_rep. (3) Ketika keduanya dijumlahkan, bisa muncul cekungan palsu (local minimum) di d* di mana kemiringan tanah rata (∇U = 0) sehingga robot berhenti selamanya!</div>
</div>

<h2>3.1 Penurunan Rumus Force Field dari Kalkulus II (<code>Day4_ForceField.py</code> baris 7–56)</h2>

<table>
  <thead><tr><th style="width:17%;">Simbol &amp; Kode</th><th style="width:27%;">Arti &amp; Asal Penamaan</th><th style="width:41%;">Efek Fisik Jika Nilainya Diperbesar</th><th style="width:15%;">Nilai / Satuan</th></tr></thead>
  <tbody>
    <tr><td><math><msub><mi>k</mi><mtext>att</mtext></msub></math> (<code>k_att</code>)</td><td><em>attractive gain</em> (konstanta tarik)</td><td>Makin besar → robot makin "ngotot" tertarik lurus menuju goal.</td><td><code>1.5</code></td></tr>
    <tr><td><math><msub><mi>A</mi><mtext>rep</mtext></msub></math> (<code>A_rep</code>)</td><td><em>repulsion amplitude</em> (tinggi bukit)</td><td>Kuat tolakan <strong>tepat saat jarak bersentuhan</strong> (<math><msub><mi>d</mi><mi>i</mi></msub><mo>=</mo><msub><mi>r</mi><mi>r</mi></msub><mo>+</mo><msub><mi>r</mi><mi>h</mi></msub></math>).</td><td><code>7.0</code> (baseline)</td></tr>
    <tr><td><math><msub><mi>B</mi><mtext>rep</mtext></msub></math> (<code>B_rep</code>)</td><td><em>repulsion range</em> (lebar bukit)</td><td>Seberapa <strong>jauh</strong> manusia mulai terasa menolak (makin besar → makin defensif).</td><td><code>0.6 m</code></td></tr>
    <tr><td><math><msub><mi>k</mi><mi>w</mi></msub><mo>,</mo><msub><mi>k</mi><mi>f</mi></msub></math> (<code>k_w</code>, <code>k_f</code>)</td><td><em>gain</em> sudut &amp; <em>gain</em> gaya maju</td><td>Mengubah arah &amp; panjang panah gaya menjadi kecepatan belok <math><mi>ω</mi></math> dan maju <math><mi>v</mi></math>.</td><td><code>2.0</code>, <code>0.6</code></td></tr>
    <tr><td><code>stop_radius</code></td><td>Radius berhenti di goal</td><td>Jika jarak ke goal &lt; 0.15 m, robot langsung berhenti (<code>v=0, ω=0</code>).</td><td><code>0.15 m</code></td></tr>
  </tbody>
</table>

<div class="box box-blue">
  <span class="box-title">Penurunan Zero-Skip: Dari Energi Potensial <math><mi>U</mi><mo stretchy="false">(</mo><msub><mi>x</mi><mi>r</mi></msub><mo>,</mo><msub><mi>y</mi><mi>r</mi></msub><mo stretchy="false">)</mo></math> → Gaya <math><mi mathvariant="bold">F</mi><mo>=</mo><mo>−</mo><mo>∇</mo><mi>U</mi></math></span>
  <p><strong>A. Gaya Tarik (<math><msub><mi mathvariant="bold">F</mi><mtext>att</mtext></msub></math>):</strong> Definisikan energi corong linear <math><msub><mi>U</mi><mtext>att</mtext></msub><mo>=</mo><msub><mi>k</mi><mtext>att</mtext></msub><msub><mi>d</mi><mi>g</mi></msub></math>, di mana <math><msub><mi>d</mi><mi>g</mi></msub><mo>=</mo><msqrt><msup><mrow><mo stretchy="false">(</mo><msub><mi>x</mi><mi>r</mi></msub><mo>−</mo><msub><mi>x</mi><mi>g</mi></msub><mo stretchy="false">)</mo></mrow><mn>2</mn></msup><mo>+</mo><msup><mrow><mo stretchy="false">(</mo><msub><mi>y</mi><mi>r</mi></msub><mo>−</mo><msub><mi>y</mi><mi>g</mi></msub><mo stretchy="false">)</mo></mrow><mn>2</mn></msup></msqrt></math>. Turunkan terhadap <math><msub><mi>x</mi><mi>r</mi></msub></math> memakai <strong>aturan rantai Kalkulus I</strong> (<math><mfrac><mi>d</mi><mrow><mi>d</mi><mi>u</mi></mrow></mfrac><msqrt><mi>u</mi></msqrt><mo>=</mo><mfrac><mn>1</mn><mrow><mn>2</mn><msqrt><mi>u</mi></msqrt></mrow></mfrac></math>):</p>
  <div class="eq-block"><math display="block"><mfrac><mrow><mo>∂</mo><msub><mi>U</mi><mtext>att</mtext></msub></mrow><mrow><mo>∂</mo><msub><mi>x</mi><mi>r</mi></msub></mrow></mfrac><mo>=</mo><msub><mi>k</mi><mtext>att</mtext></msub><mo>⋅</mo><mfrac><mrow><mn>2</mn><mrow><mo>(</mo><msub><mi>x</mi><mi>r</mi></msub><mo>−</mo><msub><mi>x</mi><mi>g</mi></msub><mo>)</mo></mrow></mrow><mrow><mn>2</mn><msub><mi>d</mi><mi>g</mi></msub></mrow></mfrac><mo>=</mo><msub><mi>k</mi><mtext>att</mtext></msub><mfrac><mrow><msub><mi>x</mi><mi>r</mi></msub><mo>−</mo><msub><mi>x</mi><mi>g</mi></msub></mrow><msub><mi>d</mi><mi>g</mi></msub></mfrac></math></div>
  <p>Lakukan hal sama untuk <math><msub><mi>y</mi><mi>r</mi></msub></math>, lalu kalikan tanda minus (<math><mo>−</mo><mo>∇</mo><msub><mi>U</mi><mtext>att</mtext></msub></math>) sehingga tanda di pembilang terbalik menjadi <math><msub><mi mathvariant="bold">p</mi><mi>g</mi></msub><mo>−</mo><msub><mi mathvariant="bold">p</mi><mi>r</mi></msub></math> (menunjuk <strong>ke arah goal!</strong>):</p>
  <div class="eq-block"><math display="block"><msub><mi mathvariant="bold">F</mi><mtext>att</mtext></msub><mo>=</mo><mo>−</mo><mo>∇</mo><msub><mi>U</mi><mtext>att</mtext></msub><mo>=</mo><msub><mi>k</mi><mtext>att</mtext></msub><mfrac><mrow><msub><mi mathvariant="bold">p</mi><mi>g</mi></msub><mo>−</mo><msub><mi mathvariant="bold">p</mi><mi>r</mi></msub></mrow><msub><mi>d</mi><mi>g</mi></msub></mfrac></math></div>

  <p><strong>B. Gaya Tolak (<math><msub><mi mathvariant="bold">F</mi><mrow><mtext>rep</mtext><mo>,</mo><mi>i</mi></mrow></msub></math>):</strong> Definisikan energi bukit eksponensial <math><msub><mi>U</mi><mrow><mtext>rep</mtext><mo>,</mo><mi>i</mi></mrow></msub><mo>=</mo><msub><mi>A</mi><mtext>rep</mtext></msub><msub><mi>B</mi><mtext>rep</mtext></msub><mi>exp</mi><mrow><mo>(</mo><mfrac><mrow><mi>R</mi><mo>−</mo><msub><mi>d</mi><mi>i</mi></msub></mrow><msub><mi>B</mi><mtext>rep</mtext></msub></mfrac><mo>)</mo></mrow></math>, dengan <math><mi>R</mi><mo>=</mo><msub><mi>r</mi><mi>r</mi></msub><mo>+</mo><msub><mi>r</mi><mi>h</mi></msub><mo>=</mo><mn>0.45</mn></math> m. Turunkan dengan aturan rantai (<math><mfrac><mi>d</mi><mrow><mi>d</mi><mi>u</mi></mrow></mfrac><msup><mi>e</mi><mi>u</mi></msup><mo>=</mo><msup><mi>e</mi><mi>u</mi></msup></math>):</p>
  <div class="eq-block"><math display="block"><mo>−</mo><mfrac><mrow><mo>∂</mo><msub><mi>U</mi><mrow><mtext>rep</mtext><mo>,</mo><mi>i</mi></mrow></msub></mrow><mrow><mo>∂</mo><msub><mi mathvariant="bold">p</mi><mi>r</mi></msub></mrow></mfrac><mo>=</mo><mo>−</mo><msub><mi>A</mi><mtext>rep</mtext></msub><msub><mi>B</mi><mtext>rep</mtext></msub><msup><mi>e</mi><mfrac><mrow><mi>R</mi><mo>−</mo><msub><mi>d</mi><mi>i</mi></msub></mrow><msub><mi>B</mi><mtext>rep</mtext></msub></mfrac></msup><mo>⋅</mo><mrow><mo>(</mo><mo>−</mo><mfrac><mn>1</mn><msub><mi>B</mi><mtext>rep</mtext></msub></mfrac><mo>)</mo></mrow><mo>⋅</mo><mfrac><mrow><msub><mi mathvariant="bold">p</mi><mi>r</mi></msub><mo>−</mo><msub><mi mathvariant="bold">p</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub></mrow><msub><mi>d</mi><mi>i</mi></msub></mfrac><mo>=</mo><msub><mi>A</mi><mtext>rep</mtext></msub><mi>exp</mi><mrow><mo>(</mo><mfrac><mrow><mi>R</mi><mo>−</mo><msub><mi>d</mi><mi>i</mi></msub></mrow><msub><mi>B</mi><mtext>rep</mtext></msub></mfrac><mo>)</mo></mrow><msub><mi mathvariant="bold">n</mi><mi>i</mi></msub></math></div>
  <p>Lihat bagaimana faktor <code>B_rep</code> dan tanda minus saling menghabiskan! Hasilnya persis sama dengan <code>compute_repulsion()</code> (<code>Day3_ModellingCrowd.py:19-21</code>) dan dijumlahkan untuk semua manusia dalam jarak <code>4.0 m</code>: <math><msub><mi mathvariant="bold">F</mi><mtext>total</mtext></msub><mo>=</mo><msub><mi mathvariant="bold">F</mi><mtext>att</mtext></msub><mo>+</mo><msub><mo>∑</mo><mrow><msub><mi>d</mi><mi>i</mi></msub><mo>≤</mo><mn>4</mn></mrow></msub><msub><mi mathvariant="bold">F</mi><mrow><mtext>rep</mtext><mo>,</mo><mi>i</mi></mrow></msub></math>.</p>

  <p><strong>C. Konversi ke Perintah Roda (baris 50–56):</strong> Hitung selisih sudut <math><mi>α</mi><mo>=</mo><mtext>wrap_to_pi</mtext><mo stretchy="false">(</mo><mtext>atan2</mtext><mo stretchy="false">(</mo><msub><mi>F</mi><mi>y</mi></msub><mo>,</mo><msub><mi>F</mi><mi>x</mi></msub><mo stretchy="false">)</mo><mo>−</mo><mi>θ</mi><mo stretchy="false">)</mo></math>, lalu:</p>
  <div class="eq-block"><math display="block"><mi>ω</mi><mo>=</mo><mtext>clip</mtext><mrow><mo>(</mo><msub><mi>k</mi><mi>w</mi></msub><mi>α</mi><mo>,</mo><mo>−</mo><mn>1.8</mn><mo>,</mo><mn>1.8</mn><mo>)</mo></mrow><mo>,</mo><mspace width="1.5em"/><mi>v</mi><mo>=</mo><mtext>clip</mtext><mrow><mo>(</mo><msub><mi>k</mi><mi>f</mi></msub><msub><mrow><mo>‖</mo><msub><mi mathvariant="bold">F</mi><mtext>total</mtext></msub><mo>‖</mo></mrow><mn>2</mn></msub><mi>max</mi><mo stretchy="false">(</mo><mn>0</mn><mo>,</mo><mi>cos</mi><mi>α</mi><mo stretchy="false">)</mo><mo>,</mo><mn>0</mn><mo>,</mo><mn>0.8</mn><mo>)</mo></mrow></math></div>
  <p>Mengapa dikali <math><mi>max</mi><mo stretchy="false">(</mo><mn>0</mn><mo>,</mo><mi>cos</mi><mi>α</mi><mo stretchy="false">)</mo></math>? Jika arah gaya masih di samping (90° → <math><mi>cos</mi><msup><mn>90</mn><mo>∘</mo></msup><mo>=</mo><mn>0</mn></math>) atau di belakang, robot otomatis mengerem <code>v = 0</code> dan berputar dulu menghadap arah gaya!</p>
</div>

<div class="box box-green">
  <span class="box-title">Cek Angka Nyata (Persis Uji di <code>Day4_ForceField.py</code> baris 60–78)</span>
  Robot di <code>(0,0)</code> hadap <code>θ=0</code>, goal di <code>(5,0)</code>, 1 manusia di <code>(0.8, 0)</code>, <code>k_att=1.5, A=3.0, B=0.4</code>:
  (1) <math><msub><mi mathvariant="bold">F</mi><mtext>att</mtext></msub><mo>=</mo><mo stretchy="false">[</mo><mo>+</mo><mn>1.500</mn><mo>,</mo><mn>0</mn><mo stretchy="false">]</mo></math>.
  (2) <math><msub><mi>F</mi><mtext>rep</mtext></msub><mo>=</mo><mn>3.0</mn><mo>⋅</mo><msup><mi>e</mi><mrow><mo stretchy="false">(</mo><mn>0.45</mn><mo>−</mo><mn>0.80</mn><mo stretchy="false">)</mo><mo>/</mo><mn>0.4</mn></mrow></msup><mo>=</mo><mn>3.0</mn><mo>⋅</mo><msup><mi>e</mi><mrow><mo>−</mo><mn>0.875</mn></mrow></msup><mo>=</mo><mn>1.251</mn></math> ke kiri → <math><mo stretchy="false">[</mo><mo>−</mo><mn>1.251</mn><mo>,</mo><mn>0</mn><mo stretchy="false">]</mo></math>.
  (3) <math><msub><mi mathvariant="bold">F</mi><mtext>total</mtext></msub><mo>=</mo><mo stretchy="false">[</mo><mo>+</mo><mn>0.249</mn><mo>,</mo><mn>0</mn><mo stretchy="false">]</mo></math> → <code>v = 0.6×0.249×1 = 0.150 m/s</code>, <code>ω = 0.0</code>! Perhatikan robot tetap <strong>maju lurus ke arah manusia</strong> karena <math><msub><mi>F</mi><mi>y</mi></msub><mo>=</mo><mn>0</mn></math>!
</div>

<h2>3.2 Bukti Matematis 4 Kegagalan Struktural Potential Field (Kebal Tuning!)</h2>
<p>Keempat kegagalan berikut <strong>tidak bisa disembuhkan</strong> hanya dengan mengganti angka <code>k_att</code>, <code>A_rep</code>, maupun <code>B_rep</code>:</p>
<ol>
  <li><strong><em>Local Minimum</em> &amp; Gerbang Simetris (<math><msub><mi>F</mi><mi>y</mi></msub><mo>≡</mo><mn>0</mn></math>):</strong> Untuk 1 manusia kolinear di <code>(0,0)</code>, gaya total nol terjadi ketika <math><msub><mi>k</mi><mtext>att</mtext></msub><mo>=</mo><msub><mi>A</mi><mtext>rep</mtext></msub><mi>exp</mi><mo stretchy="false">(</mo><mo stretchy="false">(</mo><mi>R</mi><mo>−</mo><msup><mi>d</mi><mo>*</mo></msup><mo stretchy="false">)</mo><mo>/</mo><msub><mi>B</mi><mtext>rep</mtext></msub><mo stretchy="false">)</mo></math>. Ambil logaritma natural (<code>ln</code>):
    <math display="inline"><msup><mi>d</mi><mo>*</mo></msup><mo>=</mo><mi>R</mi><mo>+</mo><msub><mi>B</mi><mtext>rep</mtext></msub><mi>ln</mi><mrow><mo>(</mo><mfrac><msub><mi>A</mi><mtext>rep</mtext></msub><msub><mi>k</mi><mtext>att</mtext></msub></mfrac><mo>)</mo></mrow></math>.
    Dengan <code>A=7, B=0.6, k_att=1.5</code> → <strong><math><msup><mi>d</mi><mo>*</mo></msup><mo>=</mo><mn>1.374</mn><mtext>&nbsp;m</mtext></math></strong>! Turunan keduanya <math><mfrac><mrow><mo>∂</mo><msub><mi>F</mi><mi>x</mi></msub></mrow><mrow><mo>∂</mo><msub><mi>x</mi><mi>r</mi></msub></mrow></mfrac><mo>=</mo><mo>−</mo><mfrac><msub><mi>k</mi><mtext>att</mtext></msub><msub><mi>B</mi><mtext>rep</mtext></msub></mfrac><mo>&lt;</mo><mn>0</mn></math> membuktikan (Uji Turunan Kedua Kalkulus I!) titik itu adalah <strong>ekuilibrium stabil</strong> — sedikit terdorong maju, gaya langsung mendorong balik. Hasil uji 40 kombinasi tuning PF: <strong>0/40 sukses</strong>!</li>
  <li><strong><em>Velocity Blindness</em>:</strong> Karena variabel <math><msub><mi mathvariant="bold">v</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub></math> tidak ada di rumus, turunan parsialnya identik nol: <math><mfrac><mrow><mo>∂</mo><msub><mi mathvariant="bold">F</mi><mtext>PF</mtext></msub></mrow><mrow><mo>∂</mo><msub><mi mathvariant="bold">v</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub></mrow></mfrac><mo>≡</mo><mn mathvariant="bold">0</mn></math>. Saat manusia berada di <code>(0, 1.2)</code> dan robot di <code>(-1, 0)</code>, gaya PF selalu <code>[+0.798, -0.843]</code> tak peduli manusia sedang <em>menyerong menabrak ke bawah</em> atau <em>pergi ke atas</em>!</li>
  <li><strong><em>Freezing Robot Problem</em> (10 manusia, MuJoCo):</strong> Dari 20 kombinasi tuning <code>A ∈ [1..10], B ∈ [0.25..0.80]</code>, <strong>0/20 kombinasi</strong> mencapai <code>CR = 0%</code> dengan <code>SR &gt; 0%</code>. Menaikkan <code>A, B</code> cuma menukar <code>100% Tabrakan</code> menjadi <code>100% Freezing/Timeout</code>!</li>
  <li><strong>Ledakan Linier <math><mi mathvariant="script">O</mi><mo stretchy="false">(</mo><mi>N</mi><mo stretchy="false">)</mo></math>:</strong> Penjumlahan tanpa normalisasi membuat gaya tolak membengkak tak terbatas saat <code>N</code> naik (di simulasi kami: dari <code>2.37</code> pada <code>N=1</code> menjadi <strong><code>8.24</code> pada <code>N=15</code></strong>, &gt;5× lebih kuat dari gaya tarik <code>k_att=1.5</code>!).</li>
</ol>

<div class="fig">
  <img src="{img_pf}" alt="4 kasus gagal Potential Field">
  <div class="fig-cap">Gambar 3.2: Bukti simulasi 4 kegagalan struktural Potential Field (analyze_sarl_vs_pf.py): (A) 0/40 tuning lolos gerbang simetris; (B) terdorong ke lintasan depan manusia yang menyeberang; (C) dinding Pareto 0/20 pada 10 manusia MuJoCo; (D) ledakan ‖∑F_rep‖ vs kestabilan Softmax Attention ∑α_i = 1.</div>
</div>

<!-- ========================= BAB 4 ========================= -->
<div class="chapter-banner">
  <div class="chapter-kicker">Bab 4 &bull; Pendekatan Deep Learning (Kode Terbaru sarl_agent.py &amp; Day5_Sarl_Reward.py)</div>
  <h1>Bedah Total Persamaan SARL Terbaru (Seluruh Variabel &amp; Perbaikan)</h1>
</div>

<div class="box box-yellow">
  <span class="box-title">Apa Beda SARL Lama vs SARL Terbaru di Workspace?</span>
  Pada audit awal (<code>audit_current_sarl.png</code>), SARL lama sempat <strong>gagal 0% bahkan di arena kosong</strong> karena 5 bug (terutama <em>bug dummy OOD</em> saat <code>N=0</code> dan tidak adanya penalti waktu). Bab ini membedah <strong>versi SARL terbaru yang sudah diperbaiki</strong> di <code>sarl_agent.py</code> &amp; <code>Day5_Sarl_Reward.py</code>!
</div>

<h2>4.1 Kacamata Robot, <em>Closing Rate</em>, &amp; Penurunan Kalkulus <em>CPA</em> (<code>sarl_agent.py:44-109</code>)</h2>
<p>Alih-alih menghafal ribuan koordinat dunia <code>(x, y, θ)</code>, <code>build_sarl_features()</code> memutar seluruh dunia sebesar <code>−θ</code> ke kacamata robot sehingga hidung robot selalu menghadap sumbu <code>+X_lokal</code>. Semua angka lalu <strong>dibagi konstanta skala</strong> (<em>normalisasi</em>) agar kira-kira berada di kisaran <code>−1..+1</code> supaya jaringan saraf mudah belajar:</p>

<table>
  <thead><tr><th style="width:20%;">Nama Fitur / Simbol</th><th style="width:26%;">Asal Penamaan &amp; Pembagi</th><th style="width:54%;">Arti Fisis di Kacamata Robot (4 Fitur Robot + 7 Fitur per Manusia)</th></tr></thead>
  <tbody>
    <tr><td><code>dist_g / 6.0</code> (<math><msub><mover><mi>d</mi><mo>~</mo></mover><mi>g</mi></msub></math>)</td><td><em>distance to goal</em> (÷ 6 m)</td><td>Jarak sisa ke tujuan (<code>0</code> = sampai, <code>1.0</code> = jarak awal 6 m; dibatasi maks <code>1.5</code>).</td></tr>
    <tr><td><code>cos(α)</code>, <code>sin(α)</code></td><td>Sudut goal relatif <math><msub><mi>α</mi><mi>g</mi></msub></math></td><td>Dipecah jadi dua agar <strong>kontinu 360°</strong> (di belakang robot <code>+179° → −179°</code> tidak melompat <code>6.24 rad</code>!).</td></tr>
    <tr><td><code>robot_v</code> (<math><msub><mi>v</mi><mi>r</mi></msub></math>)</td><td>Kecepatan maju robot</td><td>Seberapa cepat robot melaju saat ini (<code>0..0.8 m/s</code>).</td></tr>
    <tr><td><code>px_loc/4</code>, <code>py_loc/4</code></td><td><em>position local</em> (÷ 4 m)</td><td>Hasil rotasi <math><mi mathvariant="bold">R</mi><mo stretchy="false">(</mo><mo>−</mo><mi>θ</mi><mo stretchy="false">)</mo><mi>Δ</mi><mi mathvariant="bold">p</mi></math>: <code>px &gt; 0</code> = di depan, <code>py &gt; 0</code> = di kiri robot.</td></tr>
    <tr><td><code>vx_loc/1.5</code>, <code>vy_loc/1.5</code></td><td><em>velocity local</em> (÷ 1.5 m/s)</td><td>Kecepatan relatif <math><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>=</mo><msub><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mi>h</mi></msub><mo>−</mo><msub><mi mathvariant="bold">v</mi><mi>r</mi></msub></math> diputar ke kacamata robot.</td></tr>
    <tr><td><code>d / 4.0</code> (<math><msub><mover><mi>d</mi><mo>~</mo></mover><mi>i</mi></msub></math>)</td><td>Jarak lurus (÷ 4 m)</td><td>Jarak sensor saat ini. <strong>Penting:</strong> jika <code>N=0</code> diisi sentinel <code>10.0</code> untuk <em>masking</em>!</td></tr>
    <tr><td><code>c_cpa / 2.0</code> (<math><msub><mover><mi>c</mi><mo>~</mo></mover><mtext>CPA</mtext></msub></math>)</td><td><em>clearance at CPA</em> (÷ 2 m)</td><td><strong>Fitur baru!</strong> Perkiraan celah terdekat hingga <code>1.5 s</code> ke depan (negatif = bakal tabrakan!).</td></tr>
    <tr><td><code>closing / 1.5</code></td><td><em>closing rate</em> (÷ 1.5 m/s)</td><td>Seberapa cepat jarak menyusut (positif saat mendekat, <code>0</code> saat menjauh).</td></tr>
  </tbody>
</table>

<div class="box box-blue">
  <span class="box-title">Penurunan Kalkulus I: <em>Closing Rate</em> (<math><mo>−</mo><mover><mi>d</mi><mo>˙</mo></mover></math>) dan <em>Closest Point of Approach</em> (<math><msub><mi>t</mi><mtext>CPA</mtext></msub></math>)</span>
  <p><strong>1. Closing Rate (Turunan Implisit):</strong> Dari Pythagoras <math><msup><mrow><mi>d</mi><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo></mrow><mn>2</mn></msup><mo>=</mo><mi>Δ</mi><msubsup><mi>p</mi><mi>x</mi><mn>2</mn></msubsup><mo>+</mo><mi>Δ</mi><msubsup><mi>p</mi><mi>y</mi><mn>2</mn></msubsup></math>, turunkan kedua ruas terhadap waktu <math><mi>t</mi></math>:</p>
  <div class="eq-block"><math display="block"><mn>2</mn><mi>d</mi><mover><mi>d</mi><mo>˙</mo></mover><mo>=</mo><mn>2</mn><mi>Δ</mi><msub><mi>p</mi><mi>x</mi></msub><mi>Δ</mi><msub><mi>v</mi><mi>x</mi></msub><mo>+</mo><mn>2</mn><mi>Δ</mi><msub><mi>p</mi><mi>y</mi></msub><mi>Δ</mi><msub><mi>v</mi><mi>y</mi></msub><mo>⇒</mo><msub><mi>v</mi><mtext>close</mtext></msub><mo>=</mo><mi>max</mi><mrow><mo>(</mo><mn>0</mn><mo>,</mo><mo>−</mo><mfrac><mrow><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>⋅</mo><mi>Δ</mi><mi mathvariant="bold">v</mi></mrow><mrow><mi>d</mi><mo>+</mo><mn>0.1</mn></mrow></mfrac><mo>)</mo></mrow></math></div>
  <p><strong>2. Waktu Terdekat <math><msub><mi>t</mi><mtext>CPA</mtext></msub></math> (Mencari Minimum Fungsi <math><mi>f</mi><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo></math> dengan <math><msup><mi>f</mi><mo>′</mo></msup><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo><mo>=</mo><mn>0</mn></math>!):</strong> Jika tidak ada yang belok, posisi relatif saat waktu <math><mi>t</mi></math> adalah <math><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>+</mo><mi>t</mi><mi>Δ</mi><mi mathvariant="bold">v</mi></math>. Definisikan kuadrat jarak <math><mi>f</mi><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo><mo>=</mo><msubsup><mrow><mo>‖</mo><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>+</mo><mi>t</mi><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>‖</mo></mrow><mn>2</mn><mn>2</mn></msubsup><mo>=</mo><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>⋅</mo><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>+</mo><mn>2</mn><mi>t</mi><mo stretchy="false">(</mo><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>⋅</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo stretchy="false">)</mo><mo>+</mo><msup><mi>t</mi><mn>2</mn></msup><mo stretchy="false">(</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>⋅</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo stretchy="false">)</mo></math>. Turunkan terhadap <math><mi>t</mi></math> dan set sama dengan nol:</p>
  <div class="eq-block"><math display="block"><msup><mi>f</mi><mo>′</mo></msup><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo><mo>=</mo><mn>2</mn><mrow><mo>(</mo><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>⋅</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>)</mo></mrow><mo>+</mo><mn>2</mn><mi>t</mi><msubsup><mrow><mo>‖</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>‖</mo></mrow><mn>2</mn><mn>2</mn></msubsup><mo>=</mo><mn>0</mn><mo>⇒</mo><msub><mi>t</mi><mtext>CPA</mtext></msub><mo>=</mo><mtext>clip</mtext><mrow><mo>(</mo><mo>−</mo><mfrac><mrow><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>⋅</mo><mi>Δ</mi><mi mathvariant="bold">v</mi></mrow><mrow><msubsup><mrow><mo>‖</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>‖</mo></mrow><mn>2</mn><mn>2</mn></msubsup><mo>+</mo><msup><mn>10</mn><mrow><mo>−</mo><mn>4</mn></mrow></msup></mrow></mfrac><mo>,</mo><mn>0</mn><mo>,</mo><mn>1.5</mn><mo>)</mo></mrow></math></div>
  <p>Karena <math><msup><mi>f</mi><mo>″</mo></msup><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo><mo>=</mo><mn>2</mn><msup><mrow><mo>‖</mo><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>‖</mo></mrow><mn>2</mn></msup><mo>≥</mo><mn>0</mn></math>, titik ini <strong>pasti titik minimum global!</strong> Lalu celah minimumnya: <math><msub><mi>c</mi><mtext>CPA</mtext></msub><mo>=</mo><msub><mrow><mo>‖</mo><mi>Δ</mi><mi mathvariant="bold">p</mi><mo>+</mo><msub><mi>t</mi><mtext>CPA</mtext></msub><mi>Δ</mi><mi mathvariant="bold">v</mi><mo>‖</mo></mrow><mn>2</mn></msub><mo>−</mo><mn>0.45</mn></math>.</p>
</div>

<div class="fig">
  {svg_cpa()}
  <div class="fig-cap">Gambar 4.1: CPA membedakan dua manusia di jarak sama — orang yang berjalan menjauh (t_CPA = 0, aman) vs orang yang menyerong menuju jalur robot (t_CPA &gt; 0, c_CPA &lt; 0, bahaya!).</div>
</div>

<h2>4.2 Fungsi Reward <em>Safety-First</em> &amp; Dasar Bellman (Deret Geometri Kalkulus II)</h2>
<p>Agar robot cepat sampai goal <strong>tanpa nekat menyerempet</strong>, <code>compute_sarl_reward()</code> (<code>Day5_Sarl_Reward.py:4-28</code>) memberi "skor disiplin" tiap langkah <code>Δt = 0.15 s</code>:</p>
<div class="eq-block"><math display="block"><mi>R</mi><mo stretchy="false">(</mo><msub><mi>s</mi><mi>t</mi></msub><mo>,</mo><msub><mi>a</mi><mi>t</mi></msub><mo stretchy="false">)</mo><mo>=</mo><mo>{{</mo><mtable columnalign="left"><mtr><mtd><mo>−</mo><mn>2.0</mn></mtd><mtd><mtext>jika&nbsp;</mtext><msub><mi>c</mi><mi>min</mi></msub><mo>&lt;</mo><mn>0</mn><mtext>&nbsp;(tabrakan, done=True)</mtext></mtd></mtr><mtr><mtd><mo>+</mo><mn>1.0</mn></mtd><mtd><mtext>jika&nbsp;</mtext><msub><mi>d</mi><mtext>curr</mtext></msub><mo>&lt;</mo><mn>0.20</mn><mtext>&nbsp;m (goal, done=True)</mtext></mtd></mtr><mtr><mtd><mn>0.08</mn><mo stretchy="false">(</mo><msub><mi>d</mi><mtext>prev</mtext></msub><mo>−</mo><msub><mi>d</mi><mtext>curr</mtext></msub><mo stretchy="false">)</mo><mo>−</mo><mn>0.004</mn><mo>−</mo><mn>1.20</mn><mo stretchy="false">(</mo><mn>0.25</mn><mo>−</mo><msub><mi>c</mi><mi>min</mi></msub><mo stretchy="false">)</mo></mtd><mtd><mtext>jika&nbsp;</mtext><mn>0</mn><mo>≤</mo><msub><mi>c</mi><mi>min</mi></msub><mo>&lt;</mo><mn>0.25</mn><mtext>&nbsp;(ruang nyaman)</mtext></mtd></mtr><mtr><mtd><mn>0.08</mn><mo stretchy="false">(</mo><msub><mi>d</mi><mtext>prev</mtext></msub><mo>−</mo><msub><mi>d</mi><mtext>curr</mtext></msub><mo stretchy="false">)</mo><mo>−</mo><mn>0.004</mn><mo>−</mo><mn>0.18</mn><mo stretchy="false">(</mo><mn>0.45</mn><mo>−</mo><msub><mi>c</mi><mi>min</mi></msub><mo stretchy="false">)</mo></mtd><mtd><mtext>jika&nbsp;</mtext><mn>0.25</mn><mo>≤</mo><msub><mi>c</mi><mi>min</mi></msub><mo>&lt;</mo><mn>0.45</mn><mtext>&nbsp;(buffer)</mtext></mtd></mtr><mtr><mtd><mn>0.08</mn><mo stretchy="false">(</mo><msub><mi>d</mi><mtext>prev</mtext></msub><mo>−</mo><msub><mi>d</mi><mtext>curr</mtext></msub><mo stretchy="false">)</mo><mo>−</mo><mn>0.004</mn></mtd><mtd><mtext>jika&nbsp;</mtext><msub><mi>c</mi><mi>min</mi></msub><mo>≥</mo><mn>0.45</mn><mtext>&nbsp;(area aman)</mtext></mtd></mtr></mtable></math></div>

<div class="box box-green">
  <span class="box-title">Cek Angka Nyata Kenapa <code>step_penalty = 0.004</code> Menghilangkan Kabur/Diam</span>
  <strong>Diam di tempat:</strong> <math><mn>0.08</mn><mo stretchy="false">(</mo><mn>0</mn><mo stretchy="false">)</mo><mo>−</mo><mn>0.004</mn><mo>=</mo><mn mathvariant="bold">−0.004</mn></math> (rugi terus!).
  <strong>Maju lurus aman 0.114 m (0.8 m/s × 0.15 s):</strong> <math><mn>0.08</mn><mo stretchy="false">(</mo><mn>0.114</mn><mo stretchy="false">)</mo><mo>−</mo><mn>0.004</mn><mo>=</mo><mn mathvariant="bold">+0.0051</mn></math> (untung!).
  <strong>Mepet 0.10 m:</strong> <math><mo>+</mo><mn>0.0051</mn><mo>−</mo><mn>1.20</mn><mo stretchy="false">(</mo><mn>0.15</mn><mo stretchy="false">)</mo><mo>=</mo><mn mathvariant="bold">−0.175</mn></math> (jauh lebih rugi → robot memilih memutar!).
</div>

<p><strong>Deret Geometri Kalkulus II → Persamaan Bellman:</strong> Robot tidak hanya mengejar hadiah sesaat <math><msub><mi>R</mi><mi>t</mi></msub></math>, melainkan total hadiah masa depan yang didiskon (<em>Discounted Return</em> <math><msub><mi>G</mi><mi>t</mi></msub></math>, dengan <code>γ = 0.97</code> konsisten saat training &amp; evaluasi):</p>
<div class="eq-block"><math display="block"><msub><mi>G</mi><mi>t</mi></msub><mo>=</mo><msub><mi>R</mi><mi>t</mi></msub><mo>+</mo><mi>γ</mi><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>+</mo><msup><mi>γ</mi><mn>2</mn></msup><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mn>2</mn></mrow></msub><mo>+</mo><mo>⋯</mo><mo>=</mo><msub><mi>R</mi><mi>t</mi></msub><mo>+</mo><mi>γ</mi><msub><mi>G</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mspace width="1.2em"/><mo>⇒</mo><mspace width="1.2em"/><msup><mi>V</mi><mo>*</mo></msup><mo stretchy="false">(</mo><msub><mi>s</mi><mi>t</mi></msub><mo stretchy="false">)</mo><mo>=</mo><munder><mi>max</mi><mi>a</mi></munder><mrow><mo>[</mo><mi>R</mi><mo stretchy="false">(</mo><msub><mi>s</mi><mi>t</mi></msub><mo>,</mo><mi>a</mi><mo stretchy="false">)</mo><mo>+</mo><mi>γ</mi><msup><mi>V</mi><mo>*</mo></msup><mo stretchy="false">(</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo stretchy="false">)</mo><mo>]</mo></mrow></math></div>
<p class="small">Ingat deret geometri Kalkulus II: karena <math><mn>0</mn><mo>&lt;</mo><mi>γ</mi><mo>=</mo><mn>0.97</mn><mo>&lt;</mo><mn>1</mn></math>, maka jumlah maksimum deret <math><msubsup><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>0</mn></mrow><mo>∞</mo></msubsup><msup><mi>γ</mi><mi>k</mi></msup><mo>=</mo><mfrac><mn>1</mn><mrow><mn>1</mn><mo>−</mo><mi>γ</mi></mrow></mfrac><mo>≈</mo><mn>33.3</mn></math> <strong>pasti konvergen</strong> (tidak meledak ke <math><mo>∞</mo></math>)!</p>

<h2>4.3 Arsitektur 3-Modul <code>SARLValueNet</code> + <em>Masked Self-Attention</em> (<code>sarl_agent.py:140-189</code>)</h2>
<div class="fig">
  {svg_sarl_net()}
  <div class="fig-cap">Gambar 4.2: Aliran tensor SARL terbaru. Penambahan masker valid (d/4 &lt; 9.0) dan has_any membuat vektor konteks kerumunan c = 0 secara eksak saat N = 0 (menghilangkan bug dummy OOD!).</div>
</div>

<div class="box box-blue">
  <span class="box-title">Persamaan Lengkap 3 Modul (Plus Bukti Softmax &amp; Zero-NaN Masking)</span>
  <ol>
    <li><strong>Linear Layer &amp; ReLU:</strong> <math><mi mathvariant="bold">y</mi><mo>=</mo><mi mathvariant="bold">W</mi><mi mathvariant="bold">x</mi><mo>+</mo><mi mathvariant="bold">b</mi></math> (seperti <em>op-amp weighted summer</em>) diikuti <math><mtext>ReLU</mtext><mo stretchy="false">(</mo><mi>z</mi><mo stretchy="false">)</mo><mo>=</mo><mi>max</mi><mo stretchy="false">(</mo><mn>0</mn><mo>,</mo><mi>z</mi><mo stretchy="false">)</mo></math> (dioda penyearah ideal). Modul 1 menghasilkan embedding pasangan <math><msub><mi mathvariant="bold">e</mi><mi>i</mi></msub><mo>=</mo><msub><mtext>MLP</mtext><mtext>int</mtext></msub><mo stretchy="false">(</mo><mo stretchy="false">[</mo><msub><mi mathvariant="bold">f</mi><mi>r</mi></msub><mo>,</mo><msub><mi mathvariant="bold">f</mi><mrow><mi>h</mi><mo>,</mo><mi>i</mi></mrow></msub><mo stretchy="false">]</mo><mo stretchy="false">)</mo><mo>⋅</mo><msub><mi>m</mi><mi>i</mi></msub><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mn>64</mn></msup></math>, di mana <math><msub><mi>m</mi><mi>i</mi></msub><mo>=</mo><msub><mi mathvariant="double-struck">I</mi><mrow><msub><mover><mi>d</mi><mo>~</mo></mover><mi>i</mi></msub><mo>&lt;</mo><mn>9</mn></mrow></msub></math> (variabel <code>valid</code>).</li>
    <li><strong>Masked Self-Attention:</strong> Hitung rata-rata valid <math><mover><mi mathvariant="bold">e</mi><mo>¯</mo></mover><mo>=</mo><mfrac><mrow><mo>∑</mo><msub><mi mathvariant="bold">e</mi><mi>i</mi></msub></mrow><mrow><mi>max</mi><mo stretchy="false">(</mo><mn>1</mn><mo>,</mo><mo>∑</mo><msub><mi>m</mi><mi>i</mi></msub><mo stretchy="false">)</mo></mrow></mfrac></math>, hitung skor mentah <math><msub><mi>u</mi><mi>i</mi></msub><mo>=</mo><msub><mtext>MLP</mtext><mtext>att</mtext></msub><mo stretchy="false">(</mo><mo stretchy="false">[</mo><msub><mi mathvariant="bold">e</mi><mi>i</mi></msub><mo>,</mo><mover><mi mathvariant="bold">e</mi><mo>¯</mo></mover><mo stretchy="false">]</mo><mo stretchy="false">)</mo></math> (jika <em>dummy</em> diganti <code>−1e9</code> sehingga <math><msup><mi>e</mi><mrow><mo>−</mo><msup><mn>10</mn><mn>9</mn></msup></mrow></msup><mo>=</mo><mn>0</mn></math>!), lalu:
      <div class="eq-block"><math display="block"><msub><mi>α</mi><mi>i</mi></msub><mo>=</mo><mfrac><msup><mi>e</mi><msub><mi>u</mi><mi>i</mi></msub></msup><mrow><msubsup><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></msubsup><msup><mi>e</mi><msub><mi>u</mi><mi>j</mi></msub></msup></mrow></mfrac><mo>⋅</mo><msub><mi>m</mi><mi>i</mi></msub><mo>,</mo><mspace width="1.4em"/><mi mathvariant="bold">c</mi><mo>=</mo><mrow><mo>(</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><msub><mi>α</mi><mi>i</mi></msub><msub><mi mathvariant="bold">e</mi><mi>i</mi></msub><mo>)</mo></mrow><mo>⋅</mo><msub><mi mathvariant="double-struck">I</mi><mrow><mo>∑</mo><msub><mi>m</mi><mi>i</mi></msub><mo>&gt;</mo><mn>0</mn></mrow></msub></math></div>
      <strong>Bukti Sifat Hebat:</strong> Saat <math><mi>N</mi><mo>≥</mo><mn>1</mn></math>, jumlah semua <math><msub><mi>α</mi><mi>i</mi></msub><mo>≡</mo><mn>1</mn></math> (100%) sehingga <math><msub><mrow><mo>‖</mo><mi mathvariant="bold">c</mi><mo>‖</mo></mrow><mn>2</mn></msub></math> <strong>terbatas selamanya</strong> — tidak meledak seperti Potential Field! Saat <math><mi>N</mi><mo>=</mo><mn>0</mn></math>, <math><mi mathvariant="bold">c</mi><mo>=</mo><mn mathvariant="bold">0</mn></math> eksak tanpa <code>NaN</code>. Dan karena penjumlahan bersifat komutatif, urutan manusia dibolak-balik hasilnya <strong>100% sama</strong> (<em>permutation invariant</em>).</li>
    <li><strong>Value MLP:</strong> <math><mi>V</mi><mo stretchy="false">(</mo><mi>s</mi><mo stretchy="false">)</mo><mo>=</mo><msub><mtext>MLP</mtext><mtext>val</mtext></msub><mo stretchy="false">(</mo><mo stretchy="false">[</mo><msub><mi mathvariant="bold">f</mi><mi>r</mi></msub><mo>,</mo><mi mathvariant="bold">c</mi><mo stretchy="false">]</mo><mo stretchy="false">)</mo><mo>∈</mo><mi mathvariant="double-struck">R</mi></math> (1 angka skor kebaikan keadaan).</li>
  </ol>
</div>

<h2>4.4 <em>4-Step Bellman Lookahead</em> &amp; Pelatihan 2 Tahap (<code>sarl_agent.py:214-309 &amp; 637-913</code>)</h2>
<p>Bagaimana 1 angka skor <math><mi>V</mi><mo stretchy="false">(</mo><mi>s</mi><mo stretchy="false">)</mo></math> diubah menjadi perintah <code>(v, ω)</code>? Robot mencoba <strong>24 kandidat aksi simetris</strong> (termasuk diam <code>(0, 0)</code>, putar <code>(0, ±1.5)</code>, dan <code>v ∈ {{0.30, 0.55, 0.80}}</code> × <code>ω ∈ {{-1.6, -1.0, -0.5, 0, +0.5, +1.0, +1.6}}</code>). Setiap aksi disimulasikan di pikiran robot selama <strong>4 langkah × 0.15 s = 0.60 s</strong> (meluruskan <math><msub><mi>ω</mi><mn>3</mn></msub><mo>=</mo><mn>0.5</mn><mi>ω</mi></math> di langkah terakhir), dicek terhadap kecepatan manusia penuh (<code>1.0×</code>), melambat (<code>0.45×</code>), dan diam (<code>0×</code>) dikurangi margin keamanan noise <strong><code>0.06 m</code></strong>:</p>
<div class="eq-block"><math display="block"><mi>S</mi><mo stretchy="false">(</mo><msub><mi>a</mi><mi>m</mi></msub><mo stretchy="false">)</mo><mo>=</mo><mrow><mo>(</mo><munderover><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>K</mi><mo>−</mo><mn>1</mn></mrow></munderover><msup><mi>γ</mi><mi>k</mi></msup><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mi>k</mi></mrow></msub><mo>+</mo><mrow><mo>(</mo><mn>1</mn><mo>−</mo><msub><mi mathvariant="double-struck">I</mi><mtext>done</mtext></msub><mo>)</mo></mrow><msup><mi>γ</mi><mi>K</mi></msup><mi>V</mi><mo stretchy="false">(</mo><msubsup><mover><mi>s</mi><mo>^</mo></mover><mrow><mi>t</mi><mo>+</mo><mi>K</mi></mrow><mrow><mo stretchy="false">(</mo><mi>m</mi><mo stretchy="false">)</mo></mrow></msubsup><mo stretchy="false">)</mo><mo>)</mo></mrow><mo>−</mo><mn>0.016</mn><mrow><mo>|</mo><msub><mi>ω</mi><mi>m</mi></msub><mo>−</mo><msub><mi>ω</mi><mtext>prev</mtext></msub><mo>|</mo></mrow></math></div>
<p class="small">Suku terakhir (<code>smooth_pen = 0.016</code>) memberi penalti kecil bila ganti arah belok mendadak sehingga robot lebih halus. Aksi pemenang adalah <math><msup><mi>a</mi><mo>*</mo></msup><mo>=</mo><mi>arg</mi><munder><mi>max</mi><mi>m</mi></munder><mi>S</mi><mo stretchy="false">(</mo><msub><mi>a</mi><mi>m</mi></msub><mo stretchy="false">)</mo></math>.</p>

<p><strong>Cara Melatih Bobot <math><mi>θ</mi></math> (Turunan / Aturan Rantai Kalkulus II — <em>Gradient Descent</em>):</strong> Semua bobot jaringan diperbarui mengikuti arah turunnya error <math><mi>θ</mi><mo>←</mo><mi>θ</mi><mo>−</mo><mi>η</mi><msub><mo>∇</mo><mi>θ</mi></msub><mi mathvariant="script">L</mi></math> memakai <em>Smooth L1 (Huber) Loss</em> (stabil terhadap lonjakan error besar) dalam 2 tahap:</p>
<ul>
  <li><strong>Stage 1 — <em>Symmetric Imitation Learning</em> (360 episode, 20 epoch):</strong> Meniru 2 guru prediktif simetris (<em>Hybrid Rollout</em> &amp; <em>Predictive SFM</em> arah acak <code>side ∈ {{−1, +1}}</code>) dengan <strong>augmentasi cermin kiri-kanan</strong> (<code>py → −py, vy → −vy, sin α → −sin α</code>), <code>sense_range = 4.0 m</code>, 50% <em>Alpha-Beta Filter + noise</em>, dan lag aktuator.</li>
  <li><strong>Stage 2 — <em>IL-Anchored 5-Step TD Deep V-Learning</em> (150 episode):</strong> Robot mengemudi sendiri lalu belajar dari target 5-langkah <math><msubsup><mi>y</mi><mi>t</mi><mrow><mo stretchy="false">(</mo><mn>5</mn><mo stretchy="false">)</mo></mrow></msubsup><mo>=</mo><msubsup><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>m</mi><mo>−</mo><mn>1</mn></mrow></msubsup><msup><mi>γ</mi><mi>k</mi></msup><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mi>k</mi></mrow></msub><mo>+</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msub><mi mathvariant="double-struck">I</mi><mtext>done</mtext></msub><mo stretchy="false">)</mo><msup><mi>γ</mi><mi>m</mi></msup><msub><mi>V</mi><msup><mi>θ</mi><mo>−</mo></msup></msub><mo stretchy="false">(</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mi>m</mi></mrow></msub><mo stretchy="false">)</mo></math> memakai <em>loss campuran</em> <math><mi mathvariant="script">L</mi><mo>=</mo><mn>0.75</mn><msub><mi mathvariant="script">L</mi><mtext>RL</mtext></msub><mo>+</mo><mn>0.25</mn><msub><mi mathvariant="script">L</mi><mtext>IL</mtext></msub></math> (jangkar IL mencegah lupa!). Seleksi checkpoint terbaik dilakukan pada <strong><em>held-out validation seeds</em> 100–103</strong> (tidak pernah menyentuh seed tes <code>0..9</code>!).</li>
</ul>

<div class="fig">
  <img src="{img_audit}" alt="Audit SARL Lama sebelum perbaikan">
  <div class="fig-cap">Gambar 4.3: Bukti mengapa audit kode itu krusial — SARL lama sebelum perbaikan mengalami korelasi 1:1 (r = 0.9984) antara N_sensed = 0 (dummy OOD) dan berputar di tempat selama 25 detik. Setelah 5 perbaikan di atas, 0h langsung 100% sukses (7.55 s, Jerk = 0.00)!</div>
</div>

<!-- ========================= BAB 5 ========================= -->
<div class="chapter-banner">
  <div class="chapter-kicker">Bab 5 &bull; Menjawab Pertanyaan #1 &amp; #3</div>
  <h1>Bisakah &gt;80% atau 100%? &amp; Apakah Perbandingan Ini Apple-to-Apple?</h1>
</div>

<h2>5.1 Jawaban Pertanyaan #1: Apakah Success Rate Bisa &gt;80% — atau 100%?</h2>
<p><strong>Jawaban singkat:</strong> Di <strong>6 orang</strong>, kita <strong>sudah tembus 90%</strong> (<code>9/10</code>, hanya 1 serempetan <code>4 mm</code>!). Di <strong>10 orang</strong>, hasil terukur sekarang <strong>60%</strong> — namun secara riil di luar 2 <em>artefak teleport</em> simulator, sebenarnya sudah <strong>75% (<code>6/8</code>)</strong>!</p>

<div class="box box-red">
  <span class="box-title">Mengapa 100% Secara Matematis Hampir Mustahil di Dunia Nyata? (<em>Inevitable Collision States</em>)</span>
  Dalam teori perencanaan gerak (Fraichard &amp; Asama, 2004), sebuah keadaan disebut <strong>ICS (<em>Inevitable Collision State</em>)</strong> bila <em>tidak ada satu pun perintah kemudi legal</em> yang bisa mencegah tabrakan di masa depan — misalnya ketika robot melaju maks <code>0.8 m/s</code> dikepung pejalan kaki yang berjalan lebih cepat (<code>1.05 m/s</code>), atau ketika seorang pejalan kaki berbelok tiba-tiba dalam jarak &lt; 0.3 m (diperparah oleh noise sensor <code>3 cm</code> &amp; lag Alpha-Beta Filter). Ditambah lagi di simulator <code>mujoco_crowd_env.py:208-212</code>, <strong>2 dari 4 tabrakan di 10 orang</strong> (<code>seed=0</code>: <code>h_jump = 5.67 m</code> dan <code>seed=3</code>: <code>h_jump = 5.43 m</code>) benar-benar akibat <em>manusia berteleportasi menimpa robot tepat di depan goal</em>!
</div>

<table>
  <thead><tr><th style="width:29%;">Tingkatan Sistem / Kondisi</th><th class="num" style="width:15%;">6 Orang</th><th class="num" style="width:15%;">10 Orang</th><th style="width:41%;">Penjelasan &amp; Syarat Untuk Mencapainya</th></tr></thead>
  <tbody>
    <tr><td><strong>SARL Lama</strong> (bug dummy OOD)</td><td class="num">20%</td><td class="num">30%</td><td>Tersandera bug <code>N=0</code>, tanpa time penalty, timeout 70–80%.</td></tr>
    <tr><td><strong>SARL Baru saat ini</strong> (+ teleport env)</td><td class="num"><strong>90%</strong></td><td class="num"><strong>60%</strong></td><td><code>0%</code> timeout! <code>6h</code>: 1 serempetan 4 mm; <code>10h</code>: 2 teleport + 2 serempetan 3 cm.</td></tr>
    <tr><td><strong>SARL Baru</strong> (tanpa 2 teleport env)</td><td class="num"><strong>90%</strong></td><td class="num"><strong>75%</strong></td><td>Bukti audit: <code>s0</code> &amp; <code>s3</code> melompat &gt;5.4 m dalam 1 tick 0.05 s.</td></tr>
    <tr><td><strong>Target realistis terbaik</strong> (non-holonomic)</td><td class="num">95–99%</td><td class="num">85–95%</td><td>Perbaiki <em>safe respawn</em>, latih 2.000–10.000 ep RL, tambah aksi kontinu / MPC-CBF.</td></tr>
    <tr><td><strong>Paper asli SARL</strong> (Chen et al., ICRA 2019)</td><td class="num" colspan="2">~99–100% (5 org)</td><td>Memakai robot <em>holonomic</em> (bisa jalan menyamping instan), tanpa noise sensor, tanpa inersia, dan tanpa teleport.</td></tr>
  </tbody>
</table>

<h2>5.2 Jawaban Pertanyaan #3: Jujur Kritis — Apakah Ini Benar-Benar <em>Apple-to-Apple</em>?</h2>
<p>Pertanyaan Anda <strong>sangat tajam dan tepat secara ilmiah!</strong> Sebagai engineer yang jujur, jawaban kita terbagi menjadi dua:</p>
<div class="two-col">
  <div class="mini-card">
    <h4>&#10004; Yang SUDAH Apple-to-Apple (Adil)</h4>
    <ul class="small">
      <li>Lingkungan MuJoCo 500 Hz, massa, ban, &amp; servo 100% identik.</li>
      <li>Sensor <code>R = 4.0 m</code>, noise <code>σ = 0.03 m</code>, &amp; Alpha-Beta Filter identik.</li>
      <li>10 skenario tes (<code>seed 0..9</code>) persis sama &amp; <em>tidak pernah</em> dipakai memilih checkpoint SARL (validasi di <code>seed 100..103</code>).</li>
      <li>Batas waktu <code>25.0 s</code>, <code>v_max = 0.8 m/s</code>, <code>w_max = 1.8 rad/s</code>, &amp; 6 rumus KPI persis sama.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h4>&#9888; Potensi Bias yang Wajib Diakui Jujur</h4>
    <ul class="small">
      <li><strong>Bias informasi input:</strong> PF standar hanya diberi posisi <math><msub><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mi>i</mi></msub></math>, sementara SARL memakai <math><msub><mover><mi mathvariant="bold">p</mi><mo>^</mo></mover><mi>i</mi></msub></math> <em>dan</em> kecepatan <math><msub><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mi>i</mi></msub></math>.</li>
      <li><strong>Bias kapasitas tuning:</strong> PF cuma punya 2–3 knob skalar (<code>A, B, k_att</code>) lewat grid search; SARL punya puluhan ribu bobot jaringan saraf + 4-step lookahead + buffer 0.06 m.</li>
      <li><strong>Bias kecepatan hitung:</strong> SARL menghabiskan ~15–23 ms/aksi; PF hanya ~0.1 ms/aksi.</li>
    </ul>
  </div>
</div>

<p><strong>Solusi Pengujian Adil — Bagaimana Membuktikan Keunggulan Bukan Sekadar Bias Tuning?</strong><br>
Kami menguji ulang melawan <strong>2 lawan yang lebih kuat</strong> di MuJoCo nyata (<code>seeds 0..9</code>, <code>noise = 0.03 m</code>): (1) <strong>PF Best-of-Grid</strong> (<code>A=5, B=0.4</code> di 6h dan <code>A=10, B=0.4</code> di 10h), serta (2) <strong>PF Upgraded (Predictive + Sidestepping)</strong> yang <em>diberi akses penuh ke kecepatan manusia <math><msub><mover><mi mathvariant="bold">v</mi><mo>^</mo></mover><mi>h</mi></msub></math></em> persis seperti SARL!</p>

<table>
  <thead><tr><th style="width:24%;">Metode (10 seeds, MuJoCo)</th><th class="num">6h SR</th><th class="num">6h CR</th><th class="num">6h T<sub>nav</sub></th><th class="num">10h SR</th><th class="num">10h CR</th><th class="num">10h T<sub>nav</sub></th><th style="width:22%;">Kesimpulan Adil</th></tr></thead>
  <tbody>
    <tr><td>PF Baseline (<code>A=7, B=0.6</code>)</td><td class="num">50%</td><td class="num"><strong>0%</strong></td><td class="num">17.52 s</td><td class="num">0%</td><td class="num">30%</td><td class="num">25.00 s</td><td>Aman di 6h, macet total di 10h.</td></tr>
    <tr><td>PF Best-of-Grid*</td><td class="num">60%</td><td class="num">40%</td><td class="num">11.04 s</td><td class="num">30%</td><td class="num">60%</td><td class="num">21.88 s</td><td>Naikkan SR → CR ikut meledak!</td></tr>
    <tr><td><strong>PF Upgraded (Pred + Side)</strong></td><td class="num"><strong>80%</strong></td><td class="num">20%</td><td class="num">17.59 s</td><td class="num">30%</td><td class="num"><strong>10%</strong></td><td class="num">21.45 s</td><td>Bantu besar di 6h; tetap 60% macet di 10h!</td></tr>
    <tr><td>SARL Lama (buggy)</td><td class="num">20%</td><td class="num">0%</td><td class="num">23.05 s</td><td class="num">30%</td><td class="num">0%</td><td class="num">23.67 s</td><td>Tersandera bug dummy OOD.</td></tr>
    <tr><td><strong>SARL Baru (4-step)</strong></td><td class="num"><strong>90%</strong></td><td class="num">10%</td><td class="num"><strong>10.13 s</strong></td><td class="num"><strong>60%</strong></td><td class="num">40%†</td><td class="num"><strong>13.14 s</strong></td><td>Menang SR &amp; waktu bahkan vs PF Upgraded!</td></tr>
  </tbody>
</table>
<p class="small"><em>*PF Best-of-Grid memakai parameter berbeda per kepadatan (A=5, B=0.4 untuk 6h; A=10, B=0.4 untuk 10h). †Dua dari 4 tabrakan 10h adalah teleport respawn (non-teleport: 6/8 = 75%).</em></p>

<div class="fig">
  <img src="{img_fc}" alt="Uji Keadilan dan Batas Teoretis">
  <div class="fig-cap">Gambar 5.1: (A) Uji keadilan anti-tuning-bias di MuJoCo 10 seed: bahkan ketika PF diberi prediksi kecepatan &amp; sidestepping (PF Upgraded), SARL Baru tetap unggul di SR &amp; kecepatan! (B) Posisi SARL saat ini terhadap target realistis dan batas teoretis ICS.</div>
</div>

<!-- ========================= BAB 6 ========================= -->
<div class="chapter-banner">
  <div class="chapter-kicker">Bab 6 &bull; Menjawab Pertanyaan #4 &amp; Benang Merah End-to-End</div>
  <h1>Siapa Lebih Baik? Kondisi A (PF Menang) vs Kondisi B (SARL Menang)</h1>
</div>

<p><strong>Jawaban jujur:</strong> Tidak ada metode yang selalu menang di <em>semua</em> dunia! Masing-masing unggul telak di wilayah kerjanya sendiri karena struktur matematisnya berbeda:</p>

<div class="two-col">
  <div class="mini-card" style="border-left:4px solid #2563eb;">
    <h4>&#128309; Kondisi A — Potential Field Lebih Baik</h4>
    <p class="small"><strong>1. Kehalusan Gerak (<math><msup><mi>C</mi><mo>∞</mo></msup></math>):</strong> Rumus PF terdiferensialkan mulus tanpa loncatan. Pada rintangan terbuka <code>(0, +0.35)</code>, <code>Jerk PF = 0.34 rad/s²</code> vs <code>SARL = 1.29 rad/s²</code> (<strong>3.8× lebih halus!</strong>).</p>
    <p class="small"><strong>2. Kecepatan Komputasi <math><mi mathvariant="script">O</mi><mo stretchy="false">(</mo><mi>N</mi><mo stretchy="false">)</mo></math>:</strong> Pengukuran CPU nyata menunjukkan PF <strong>135×–203× lebih cepat</strong> (<code>0.03–0.24 ms</code> vs <code>4.4–41.9 ms</code>). Sangat cocok untuk mikrokontroler murah (ESP32/STM32).</p>
    <p class="small"><strong>3. Tanpa Training &amp; Stabil OOD:</strong> Langsung jalan 100% tanpa risiko <em>bug dummy</em> atau overfitting data training.</p>
  </div>
  <div class="mini-card" style="border-left:4px solid #16a34a;">
    <h4>&#128994; Kondisi B — SARL Lebih Baik</h4>
    <p class="small"><strong>1. Gerbang Simetris &amp; Local Minima:</strong> Saat <math><msub><mi>F</mi><mi>y</mi></msub><mo>≡</mo><mn>0</mn></math>, PF gagal <strong>0/40</strong> tuning; SARL Baru lolos mulus dalam <strong><code>{ab['b1_sarl']['time']:.2f} s</code></strong> (<code>clr = +{ab['b1_sarl']['clr']:.2f} m</code>).</p>
    <p class="small"><strong>2. Pejalan Kaki Menyeberang (Sadar <math><msub><mi mathvariant="bold">v</mi><mi>h</mi></msub></math>):</strong> PF terdorong ke lintasan masa depan (<code>COLL</code> atau detour <code>12.15 s</code>); SARL Baru memotong halus di belakang manusia dalam <strong><code>{ab['b2_sarl']['time']:.2f} s</code></strong> (<code>clr = +{ab['b2_sarl']['clr']:.2f} m</code>).</p>
    <p class="small"><strong>3. Kerumunan Padat Dinamis:</strong> <em>Masked Softmax Attention</em> (<math><mo>∑</mo><msub><mi>α</mi><mi>i</mi></msub><mo>≡</mo><mn>1</mn></math>) + <em>long-horizon</em> <math><mi>V</mi><mo stretchy="false">(</mo><mi>s</mi><mo stretchy="false">)</mo></math> menembus <code>90%</code> (6h) &amp; <code>60–75%</code> (10h) tanpa <em>freezing</em>!</p>
  </div>
</div>

<div class="fig">
  <img src="{img_ab}" alt="Simulasi Kondisi A vs Kondisi B">
  <div class="fig-cap">Gambar 6.1: Bukti simulasi berdampingan (fig_kondisi_a_vs_b.png): (A) Profil ω(t) PF kontinu mulus vs tangga diskrit SARL; (B) Latensi ms/step skala log (batas 20 Hz = 50 ms); (C) Gerbang simetris 1B NarrowGate; (D) Pejalan menyeberang tegak lurus.</div>
</div>

<div class="fig">
  <img src="{img_comp}" alt="Grafik perbandingan apple-to-apple terbaru">
  <div class="fig-cap">Gambar 6.2: Hasil akhir compare_ff_vs_sarl.py setelah seluruh perbaikan SARL (6 &amp; 10 manusia, 10 seed, noise 0.03 m).</div>
</div>

<h2>6.1 Matriks Keputusan &amp; Benang Merah Teori vs Dunia Nyata</h2>
<table>
  <thead><tr><th style="width:28%;">Skenario Aplikasi</th><th style="width:22%;">Rekomendasi Terbaik</th><th style="width:50%;">Alasan Teknis Singkat</th></tr></thead>
  <tbody>
    <tr><td>Ruang terbuka / rintangan jarang, MCU murah (ESP32)</td><td><strong>Potential Field</strong></td><td>135–203× lebih cepat, gerak kontinu halus, nol training.</td></tr>
    <tr><td>Koridor ramai, mal, stasiun, banyak orang menyeberang</td><td><strong>SARL (Attention RL)</strong></td><td>Paham kecepatan relatif &amp; CPA, bebas freezing, anti ledakan <math><mi mathvariant="script">O</mi><mo stretchy="false">(</mo><mi>N</mi><mo stretchy="false">)</mo></math>.</td></tr>
    <tr><td>Robot fisik nyata bernilai tinggi (standar industri)</td><td><strong>Hybrid (SARL + CBF/SFM)</strong></td><td>SARL merencanakan manuver sosial jangka panjang, lalu <em>safety filter</em> kontinu (CBF/DWA) menghaluskan <math><mi>ω</mi><mo stretchy="false">(</mo><mi>t</mi><mo stretchy="false">)</mo></math> &amp; menjamin batas aman!</td></tr>
  </tbody>
</table>

<h3>Rantai End-to-End &amp; Ringkasan Teori Ideal vs Modifikasi Kode Nyata</h3>
<p class="small"><strong>Alur 1 Siklus:</strong> Sensor (<code>≤4 m, σ=0.03 m</code>) → Alpha-Beta Filter (<code>p̂, v̂</code>) → <em>Controller</em> (PF atau SARL 24 aksi × 4-step Bellman + Masked Attention) → <code>vw_to_wheel_vel</code> (<code>clip ±20</code>) → Servo Roda MuJoCo 500 Hz → Umpan balik pose <code>(x, y, θ)</code>.</p>

<table>
  <thead><tr><th style="width:26%;">Komponen</th><th style="width:33%;">Teori Ideal (Buku Teks / Paper)</th><th style="width:41%;">Modifikasi Dunia Nyata di Kode <code>d:/Robotics</code></th></tr></thead>
  <tbody>
    <tr><td>Kinematika Roda</td><td>Respon instan <math><mi>v</mi><mo>=</mo><msub><mi>v</mi><mtext>cmd</mtext></msub></math></td><td>Servo torsi + lag <code>0.95× / 0.94×</code> + <code>clip ±20 rad/s</code> (<code>robot_kinematics.py</code>)</td></tr>
    <tr><td>Estimasi Kecepatan</td><td>Kecepatan sejati diketahui pasti</td><td>Noise <code>σ=0.03 m</code> disaring <code>alpha_beta_update(0.35, 0.05)</code></td></tr>
    <tr><td>SARL Attention (<code>N=0</code>)</td><td>Minimal 1 agen selalu ada</td><td><em>Masked Self-Attention</em> (<code>d/4 &lt; 9.0</code>) → <code>c = 0</code> bebas <code>NaN</code> &amp; bug OOD</td></tr>
    <tr><td>SARL Lookahead</td><td>1-step ideal tanpa noise</td><td>4-step (<code>0.60 s</code>), cek <code>1.0× / 0.45× / 0×</code> kecepatan + buffer <code>0.06 m</code></td></tr>
    <tr><td>Stabilitas Training</td><td>RL murni dari acak</td><td>Stage 1 Symmetric IL + Mirror Aug + <code>0.75 RL + 0.25 IL</code> anchor + val <code>s100..103</code></td></tr>
  </tbody>
</table>

<h3>Referensi Bacaan Lanjutan</h3>
<ol class="small">
  <li>C. Chen, Y. Liu, S. Kreiss, &amp; A. Alahi (2019). <em>"Crowd-Robot Interaction: Crowd-aware Robot Navigation with Attention-based Deep RL,"</em> IEEE ICRA (arXiv:1809.08835) — <strong>paper utama SARL</strong>.</li>
  <li>D. Helbing &amp; P. Molnár (1995). <em>"Social force model for pedestrian dynamics,"</em> Physical Review E, 51(5) — dasar gaya tolak eksponensial.</li>
  <li>O. Khatib (1986). <em>"Real-Time Obstacle Avoidance for Manipulators and Mobile Robots,"</em> IJRR — asal mula <em>Artificial Potential Field</em>.</li>
  <li>T. Fraichard &amp; H. Asama (2004). <em>"Inevitable Collision States — A Step Towards Safer Robots?"</em> Advanced Robotics — bukti matematis batas 100%.</li>
  <li>R. S. Sutton &amp; A. G. Barto (2018). <em>Reinforcement Learning: An Introduction</em> (2nd ed., MIT Press) — Bab 3 (Bellman) &amp; Bab 6 (TD Learning).</li>
</ol>

</body>
</html>"""
    return html


def main() -> None:
    html = build_html()
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[HTML WRITTEN] {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")

    res = subprocess.run(
        [
            EDGE,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            OUT_HTML.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Edge PDF failed rc={res.returncode}: {res.stderr}")
    print(f"[PDF SAVED] {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

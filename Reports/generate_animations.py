"""Generate 1-minute vertical 9:16 (1080x1920) modular animation suite
(5 parts + combined ~59s MP4) explaining Potential (Force) Field vs. SARL
using the /skills_ppt visual style (NO ITB logo), Futura-style geometric
sans-serif (Jost) explanations, STIX LaTeX equations, and real MuJoCo 3D renders.
"""

from __future__ import annotations

import contextlib
import io
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

# Silence module-level test prints from Shared.Day4_ForceField / Day3_Estimation
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

with contextlib.redirect_stdout(io.StringIO()):
    from Shared.Day2_controllergoal import wrap_to_pi
    from Shared.Day3_Estimation import alpha_beta_update
    from Shared.Day3_ModellingCrowd import compute_repulsion
    from Shared.Day4_ForceField import force_field_planner
    from Shared.Day5_Sarl_Reward import compute_sarl_reward
    from Shared.mujoco_crowd_env import (
        CHASSIS_RADIUS,
        COMFORT_DIST,
        HUMAN_RADIUS,
        build_crowd_spec,
        generate_crowd_scenario,
        get_robot_pose,
        step_crowd_sfm,
    )
    from Shared.robot_kinematics import vw_to_wheel_vel
    from Shared.sarl_agent import (
        CANDIDATE_ACTIONS,
        CONTROL_DECISION_DT,
        SARLPlanner,
        _min_segment_clearance,
        build_sarl_features,
    )

# -----------------------------------------------------------------------------
# Paths & Constants (9:16 Vertical Portrait)
# -----------------------------------------------------------------------------
OUT_DIR = ROOT_DIR / "Reports" / "video_animations"
FONT_DIR = OUT_DIR / "fonts"
PREVIEW_DIR = OUT_DIR / "previews"
CACHE_DIR = OUT_DIR / "cache"
RESOURCES_DIR = Path(r"C:\Users\Rein\.gemini\config\skills\skills_ppt\resources")

W, H = 1080, 1920
FPS = 30

# /skills_ppt Palette (Blue & White core + restrained semantic diagram colors)
TITLE_BLUE = (74, 134, 232)       # #4A86E8
FOOTER_BLUE = (66, 133, 244)      # #4285F4
DARK_BLUE = (33, 82, 168)         # #2152A8
CARD_BG = (247, 250, 255)         # #F7FAFF
ROW_ALT = (243, 247, 254)         # #F3F7FE
CARD_BORDER = (198, 218, 248)     # #C6DAF8
HAIRLINE = (223, 234, 252)        # #DFEAFC
BLACK = (0, 0, 0)
BODY_TEXT = (24, 30, 42)
MUTED = (88, 99, 118)
WHITE = (255, 255, 255)

# Semantic accents (strictly for vectors, attention, and pass/fail badges)
GREEN = (22, 163, 74)             # #16A34A
GREEN_BG = (232, 248, 238)
GREEN_BORDER = (134, 239, 172)
RED = (220, 38, 38)               # #DC2626
RED_BG = (254, 235, 235)
RED_BORDER = (252, 165, 165)
ORANGE = (234, 118, 36)           # #EA7624
ORANGE_BG = (255, 243, 232)


# -----------------------------------------------------------------------------
# Font Loader (Georgia titles + Jost Futura-style explanations)
# -----------------------------------------------------------------------------
def _pick_font_path(candidates: list[Path]) -> str:
    for p in candidates:
        if p.exists() and p.stat().st_size > 1000:
            return str(p)
    raise FileNotFoundError(f"None of font candidates exist: {candidates}")


GEORGIA_PATH = _pick_font_path([Path(r"C:\Windows\Fonts\georgia.ttf")])
GEORGIA_ITALIC_PATH = _pick_font_path(
    [Path(r"C:\Windows\Fonts\georgiai.ttf"), Path(r"C:\Windows\Fonts\georgia.ttf")]
)
JOST_REG_PATH = _pick_font_path(
    [FONT_DIR / "Jost-Regular.ttf", Path(r"C:\Windows\Fonts\GOTHIC.TTF")]
)
JOST_MED_PATH = _pick_font_path(
    [FONT_DIR / "Jost-Medium.ttf", FONT_DIR / "Jost-Regular.ttf", Path(r"C:\Windows\Fonts\GOTHICB.TTF")]
)
JOST_BOLD_PATH = _pick_font_path(
    [FONT_DIR / "Jost-Bold.ttf", Path(r"C:\Windows\Fonts\GOTHICB.TTF")]
)
JOST_ITAL_PATH = _pick_font_path(
    [FONT_DIR / "Jost-Italic.ttf", Path(r"C:\Windows\Fonts\GOTHICI.TTF")]
)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    key = (style, size)
    if key not in _FONT_CACHE:
        path_map = {
            "title": GEORGIA_PATH,
            "title_i": GEORGIA_ITALIC_PATH,
            "body": JOST_REG_PATH,
            "med": JOST_MED_PATH,
            "bold": JOST_BOLD_PATH,
            "italic": JOST_ITAL_PATH,
        }
        _FONT_CACHE[key] = ImageFont.truetype(path_map[style], size)
    return _FONT_CACHE[key]


# -----------------------------------------------------------------------------
# Easing & Drawing Helpers
# -----------------------------------------------------------------------------
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def prog(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0))


def blend_alpha(base: Image.Image, overlay: Image.Image, alpha: float) -> None:
    if alpha <= 0.005:
        return
    if alpha >= 0.995:
        base.paste(overlay, (0, 0), overlay)
        return
    ov = overlay.copy()
    r, g, b, a = ov.split()
    a = a.point(lambda v: int(v * alpha))
    ov = Image.merge("RGBA", (r, g, b, a))
    base.paste(ov, (0, 0), ov)


def paste_rgba_scaled(
    base: Image.Image,
    img: Image.Image,
    xy: tuple[int, int],
    alpha: float = 1.0,
) -> None:
    if alpha <= 0.005:
        return
    ov = img
    if alpha < 0.995:
        ov = img.copy()
        r, g, b, a = ov.split()
        a = a.point(lambda v: int(v * alpha))
        ov = Image.merge("RGBA", (r, g, b, a))
    base.paste(ov, xy, ov)


def round_rect_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int] = CARD_BG,
    outline: tuple[int, int, int] = CARD_BORDER,
    radius: int = 18,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def round_clip_image(arr: np.ndarray, size: tuple[int, int], radius: int = 16) -> Image.Image:
    im = Image.fromarray(arr).resize(size, Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", size, 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=255)
    im.putalpha(mask)
    return im


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    max_width: int,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = BODY_TEXT,
    line_spacing: float = 1.30,
    align: str = "left",
) -> int:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    x, y = xy
    fh = font.size
    step = int(fh * line_spacing)
    for line in lines:
        if align == "center":
            bb = draw.textbbox((0, 0), line, font=font)
            lw = bb[2] - bb[0]
            draw.text((x + (max_width - lw) // 2, y), line, font=font, fill=fill)
        elif align == "right":
            bb = draw.textbbox((0, 0), line, font=font)
            lw = bb[2] - bb[0]
            draw.text((x + max_width - lw, y), line, font=font, fill=fill)
        else:
            draw.text((x, y), line, font=font, fill=fill)
        y += step
    return y


def draw_pill(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    bg: tuple[int, ...],
    fg: tuple[int, ...],
    border: tuple[int, ...] | None = None,
    font_size: int = 20,
    pad_x: int = 18,
    pad_y: int = 8,
    font_style: str = "med",
    anchor_right: bool = False,
    anchor_center: bool = False,
) -> tuple[int, int, int, int]:
    f = get_font(font_style, font_size)
    bb = draw.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y + 2
    if anchor_center:
        x0 = xy[0] - bw // 2
    elif anchor_right:
        x0 = xy[0] - bw
    else:
        x0 = xy[0]
    y0 = xy[1]
    box = (x0, y0, x0 + bw, y0 + bh)
    draw.rounded_rectangle(
        box, radius=bh // 2, fill=bg, outline=border, width=2 if border else 0
    )
    draw.text((x0 + pad_x - bb[0], y0 + pad_y - bb[1] + 1), text, font=f, fill=fg)
    return box


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, ...],
    width: int = 6,
    head_len: float = 18.0,
    head_width: float = 11.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 4.0:
        return
    ux, uy = dx / L, dy / L
    hl = min(head_len, L * 0.65)
    hw = head_width * (hl / head_len)
    bx, by = x1 - ux * hl, y1 - uy * hl
    draw.line([(x0, y0), (bx, by)], fill=color, width=width)
    px, py = -uy, ux
    poly = [(x1, y1), (bx + px * hw, by + py * hw), (bx - px * hw, by - py * hw)]
    draw.polygon(poly, fill=color)


# -----------------------------------------------------------------------------
# LaTeX STIX Renderer (transparent cropped RGBA PIL Image)
# -----------------------------------------------------------------------------
_EQ_CACHE: dict[tuple[str, int, str], Image.Image] = {}


def render_latex(
    tex: str,
    fontsize: int = 28,
    color: str = "#000000",
    target_max_w: int | None = None,
    target_max_h: int | None = None,
) -> Image.Image:
    key = (tex, fontsize, color)
    if key not in _EQ_CACHE:
        matplotlib.rcParams["mathtext.fontset"] = "stix"
        matplotlib.rcParams["font.family"] = "STIXGeneral"
        fig = Figure(figsize=(10.0, 2.4), dpi=260)
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, tex, fontsize=fontsize, color=color, ha="center", va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=260, transparent=True, bbox_inches="tight", pad_inches=0.06)
        buf.seek(0)
        im = Image.open(buf).convert("RGBA")
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
        _EQ_CACHE[key] = im

    im = _EQ_CACHE[key]
    if target_max_w or target_max_h:
        iw, ih = im.size
        scale = 1.0
        if target_max_w and iw > target_max_w:
            scale = min(scale, target_max_w / iw)
        if target_max_h and ih > target_max_h:
            scale = min(scale, target_max_h / ih)
        if scale < 0.999:
            return im.resize((max(1, int(iw * scale)), max(1, int(ih * scale))), Image.Resampling.LANCZOS)
    return im


# -----------------------------------------------------------------------------
# Shared /skills_ppt Corner Graphics (NO ITB Logo)
# -----------------------------------------------------------------------------
def _load_asset(name: str) -> Image.Image:
    p = RESOURCES_DIR / name
    return Image.open(p).convert("RGBA")


ASSET_CORNER_TL = _load_asset("corner_top_left.png").resize((240, 188), Image.Resampling.LANCZOS)
ASSET_CORNER_BR = _load_asset("corner_bottom_right.png").resize((420, 358), Image.Resampling.LANCZOS)


def make_cover_base() -> Image.Image:
    bg = Image.new("RGB", (W, H), WHITE)
    bg.paste(ASSET_CORNER_TL, (0, 0), ASSET_CORNER_TL)
    bg.paste(ASSET_CORNER_BR, (W - 420, H - 358), ASSET_CORNER_BR)
    return bg


def make_content_base(title: str, part_num: int, total_parts: int = 5, subtitle: str | None = None) -> Image.Image:
    bg = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(bg)

    # Georgia Regular (NOT bold) title in #4A86E8 — exact /skills_ppt rule (no logo)
    t_size = 56 if len(title) <= 28 else 48
    f_title = get_font("title", t_size)
    draw.text((60, 56), title, font=f_title, fill=TITLE_BLUE)

    if subtitle:
        f_sub = get_font("body", 26)
        draw.text((62, 130), subtitle, font=f_sub, fill=MUTED)

    # Thin crisp blue accent hairline beneath header
    draw.line([(60, 184), (1020, 184)], fill=HAIRLINE, width=2)

    # 3-segment footer bar (#4285F4) matching build_ppt.py style
    bar_y0, bar_y1 = 1844, 1920
    segments = [
        (0, 388, "Social Crowd Nav", get_font("med", 24)),
        (396, 788, "Force Field vs. SARL", get_font("title", 24)),
        (796, 1080, f"Part {part_num} / {total_parts}", get_font("med", 24)),
    ]
    for x0, x1, label, fnt in segments:
        draw.rectangle((x0, bar_y0, x1, bar_y1), fill=FOOTER_BLUE)
        bb = draw.textbbox((0, 0), label, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = x0 + (x1 - x0 - tw) // 2 - bb[0]
        ty = bar_y0 + (bar_y1 - bar_y0 - th) // 2 - bb[1]
        draw.text((tx, ty), label, font=fnt, fill=WHITE)

    return bg


# -----------------------------------------------------------------------------
# MuJoCo 3D Simulation Recorder & Disk Cache (960x560 crisp HD captures)
# -----------------------------------------------------------------------------
def _evaluate_sarl_candidates(
    planner: SARLPlanner,
    robot_pos: np.ndarray,
    robot_theta: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
    prev_w: float,
) -> tuple[float, float, np.ndarray, list[dict[str, Any]], int]:
    """Run exact 4-step lookahead rollout matching updated sarl_agent.SARLPlanner (24 actions)."""
    dist_curr = float(np.linalg.norm(goal_pos - robot_pos))
    if dist_curr < 0.20:
        return 0.0, 0.0, np.zeros(max(1, len(human_positions))), [], -1

    robot_batch = []
    pair_batch = []
    roll_info: list[tuple[float, float, bool]] = []
    cands_geom: list[dict[str, Any]] = []
    n_steps = 4

    for v, w in CANDIDATE_ACTIONS:
        p, th, hs = robot_pos, robot_theta, human_positions
        d_prev = dist_curr
        acc_r = 0.0
        disc = 1.0
        ended = False
        arc = [robot_pos.copy()]
        for k in range(n_steps):
            wk = w if k < 3 else 0.5 * w
            pn, thn, hn = planner.predict_next_state(
                p, th, v, wk, hs, human_velocities, lookahead_dt=CONTROL_DECISION_DT
            )
            dn = float(np.linalg.norm(goal_pos - pn))
            clr = _min_segment_clearance(p, pn, hs, hn)
            if len(hs) > 0:
                hn_slow = [hp + 0.45 * hv * CONTROL_DECISION_DT for hp, hv in zip(hs, human_velocities)]
                clr = min(clr, _min_segment_clearance(p, pn, hs, hn_slow)) - 0.04
            rk, dk = compute_sarl_reward(d_prev, dn, clr)
            acc_r += disc * rk
            disc *= planner.gamma
            p, th, hs, d_prev = pn, thn, hn, dn
            arc.append(pn.copy())
            if dk:
                ended = True
                break

        rf, pf = build_sarl_features(p, th, v, goal_pos, hs, human_velocities)
        robot_batch.append(rf)
        pair_batch.append(pf)
        roll_info.append((acc_r, disc, ended))
        cands_geom.append({"v": v, "w": w, "arc": np.array(arc), "vis_arc": np.array(arc)})

    with torch.no_grad():
        r_tensor = torch.from_numpy(np.stack(robot_batch))
        p_tensor = torch.from_numpy(np.stack(pair_batch))
        values, alphas = planner.net(r_tensor, p_tensor)

    scores = []
    for idx, (_, w_cand) in enumerate(CANDIDATE_ACTIONS):
        acc_r, disc, ended = roll_info[idx]
        q_val = acc_r if ended else acc_r + disc * float(values[idx].item())
        smooth_pen = 0.016 * abs(w_cand - prev_w)
        sc = q_val - smooth_pen
        scores.append(sc)
        cands_geom[idx]["score"] = float(sc)

    best_idx = int(np.argmax(scores))
    attn = alphas[best_idx].numpy().copy()
    return CANDIDATE_ACTIONS[best_idx][0], CANDIDATE_ACTIONS[best_idx][1], attn, cands_geom, best_idx


def record_episode(
    name: str,
    num_humans: int,
    seed: int,
    planner_mode: str,
    sarl_planner: SARLPlanner | None = None,
    render_w: int = 960,
    render_h: int = 560,
    sensor_noise: float = 0.03,
    sense_range: float = 4.0,
    A_rep: float = 7.0,
    B_rep: float = 0.6,
    max_time: float = 25.0,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = CACHE_DIR / f"{name}.mp4"
    pkl_path = CACHE_DIR / f"{name}_telemetry.pkl"
    if mp4_path.exists() and pkl_path.exists():
        print(f"[Cache hit] {name} -> {mp4_path.name}")
        with open(pkl_path, "rb") as f:
            payload = pickle.load(f)
        return mp4_path, payload["ticks"], payload["meta"]

    print(f"[Recording] {name} (humans={num_humans}, seed={seed}, mode={planner_mode}, {render_w}x{render_h})...")
    rng = np.random.default_rng(seed)
    robot_start, goal_pos, h_starts, h_goals = generate_crowd_scenario(num_humans, seed)

    spec = build_crowd_spec(robot_start, goal_pos, h_starts)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.diffuse = [0.68, 0.68, 0.68]
    spec.visual.headlight.ambient = [0.40, 0.40, 0.40]
    spec.visual.rgba.fog = [0.95, 0.96, 0.98, 1.0]
    for g in spec.worldbody.geoms:
        if g.name == "floor":
            g.size[:] = [30.0, 30.0, 0.1]
            g.rgba[:] = [0.94, 0.96, 0.98, 1.0]
    for gx in range(-6, 7):
        spec.worldbody.add_geom(
            name=f"grid_x_{gx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[float(gx), -1.5, 0.001],
            size=[0.014, 8.0, 0.001],
            contype=0,
            conaffinity=0,
            rgba=[0.84, 0.89, 0.95, 1.0],
        )
    for gy in range(-7, 5):
        spec.worldbody.add_geom(
            name=f"grid_y_{gy}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, float(gy), 0.001],
            size=[8.0, 0.014, 0.001],
            contype=0,
            conaffinity=0,
            rgba=[0.84, 0.89, 0.95, 1.0],
        )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if num_humans == 6:
        cam.lookat[:] = [0.25, -0.85, 0.15]
        cam.distance = 9.4
        cam.elevation = -62.0
    elif seed == 4:
        cam.lookat[:] = [0.0, -0.4, 0.15]
        cam.distance = 10.6
        cam.elevation = -62.0
    else:
        cam.lookat[:] = [0.15, -1.95, 0.15]
        cam.distance = 12.6
        cam.elevation = -62.0
    cam.azimuth = 90.0

    h_pos = [p.copy() for p in h_starts]
    h_vel = [np.zeros(2) for _ in range(num_humans)]
    h_est_pos: list[np.ndarray | None] = [None] * num_humans
    h_est_vel = [np.zeros(2) for _ in range(num_humans)]

    control_dt = 0.05
    substeps = int(round(control_dt / model.opt.timestep))
    max_ticks = int(max_time / control_dt)

    min_clearance = float("inf")
    collided = False
    success = False
    v_cmd, w_cmd = 0.0, 0.0
    prev_omega = 0.0
    last_attn = np.zeros(num_humans, dtype=np.float32)
    last_sensed_idx: list[int] = []
    last_cands: list[dict[str, Any]] = []
    last_best_idx = -1
    ticks_log: list[dict[str, Any]] = []

    writer = imageio.get_writer(
        str(mp4_path), fps=20, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1
    )
    try:
        with mujoco.Renderer(model, height=render_h, width=render_w) as renderer:
            for tick in range(max_ticks):
                r_pos, r_theta = get_robot_pose(data)

                sensed_positions: list[np.ndarray] = []
                sensed_velocities: list[np.ndarray] = []
                sensed_indices: list[int] = []
                for i in range(num_humans):
                    true_d = float(np.linalg.norm(h_pos[i] - r_pos))
                    if true_d <= sense_range:
                        z_meas = h_pos[i] + rng.normal(0.0, sensor_noise, size=2)
                        if h_est_pos[i] is None:
                            h_est_pos[i] = z_meas
                            h_est_vel[i] = np.zeros(2)
                        else:
                            h_est_pos[i], h_est_vel[i] = alpha_beta_update(
                                h_est_pos[i], h_est_vel[i], z_meas, dt=control_dt, alpha=0.35, beta=0.05
                            )
                        sensed_positions.append(h_est_pos[i].copy())
                        sensed_velocities.append(h_est_vel[i].copy())
                        sensed_indices.append(i)
                    else:
                        h_est_pos[i] = None

                    clearance = true_d - (CHASSIS_RADIUS + HUMAN_RADIUS)
                    min_clearance = min(min_clearance, clearance)
                    if clearance < 0.0:
                        collided = True

                f_att = np.zeros(2)
                f_rep_list: list[tuple[int, np.ndarray]] = []
                f_total = np.zeros(2)
                tick_min_clr = min(
                    float(np.linalg.norm(hp - r_pos)) - (CHASSIS_RADIUS + HUMAN_RADIUS)
                    for hp in h_pos
                )

                if not collided and float(np.linalg.norm(goal_pos - r_pos)) < 0.20:
                    success = True

                if planner_mode == "sarl":
                    assert sarl_planner is not None
                    if not collided and not success and tick % 3 == 0:
                        v_cmd, w_cmd, attn_w, cands, best_idx = _evaluate_sarl_candidates(
                            sarl_planner, r_pos, r_theta, goal_pos,
                            sensed_positions, sensed_velocities, prev_w=prev_omega
                        )
                        last_attn = np.zeros(num_humans, dtype=np.float32)
                        if len(sensed_indices) == len(attn_w):
                            for k, hidx in enumerate(sensed_indices):
                                last_attn[hidx] = float(attn_w[k])
                        last_sensed_idx = list(sensed_indices)
                        last_cands = cands
                        last_best_idx = best_idx
                    elif collided or success:
                        v_cmd, w_cmd = 0.0, 0.0
                else:
                    diff_g = goal_pos - r_pos
                    dg = float(np.linalg.norm(diff_g))
                    if dg >= 0.15:
                        f_att = 1.5 * diff_g / dg
                    for hidx, sp in zip(sensed_indices, sensed_positions):
                        rep = compute_repulsion(r_pos, sp, CHASSIS_RADIUS, HUMAN_RADIUS, A_rep, B_rep)
                        f_rep_list.append((hidx, rep))
                    f_total = f_att + sum((r for _, r in f_rep_list), np.zeros(2))
                    if collided or success:
                        v_cmd, w_cmd = 0.0, 0.0
                    else:
                        v_cmd, w_cmd, _ = force_field_planner(
                            r_pos, r_theta, goal_pos, sensed_positions,
                            A_rep=A_rep, B_rep=B_rep, sense_range=sense_range
                        )

                for i in range(num_humans):
                    mocap_id = model.body(f"human_{i}").mocapid[0]
                    data.mocap_pos[mocap_id][0] = float(h_pos[i][0])
                    data.mocap_pos[mocap_id][1] = float(h_pos[i][1])
                    vx, vy = float(h_vel[i][0]), float(h_vel[i][1])
                    if math.hypot(vx, vy) > 0.05:
                        yaw_h = math.atan2(vy, vx)
                        data.mocap_quat[mocap_id] = [
                            math.cos(0.5 * yaw_h), 0.0, 0.0, math.sin(0.5 * yaw_h)
                        ]
                mujoco.mj_forward(model, data)

                renderer.update_scene(data, camera=cam)
                frame = renderer.render().copy()
                writer.append_data(frame)

                ticks_log.append(
                    {
                        "t": float(data.time),
                        "r_pos": r_pos.copy(),
                        "r_theta": float(r_theta),
                        "h_pos": [hp.copy() for hp in h_pos],
                        "h_vel": [hv.copy() for hv in h_vel],
                        "sensed_indices": list(last_sensed_idx if planner_mode == "sarl" else sensed_indices),
                        "f_att": f_att.copy(),
                        "f_rep_list": [(idx, r.copy()) for idx, r in f_rep_list],
                        "f_total": f_total.copy(),
                        "sarl_attn": last_attn.copy(),
                        "sarl_cands": last_cands,
                        "sarl_best_idx": last_best_idx,
                        "v_cmd": float(v_cmd),
                        "w_cmd": float(w_cmd),
                        "tick_clearance": float(tick_min_clr),
                        "min_clearance": float(min_clearance),
                        "collided": bool(collided),
                        "success": bool(success),
                    }
                )

                if collided or success:
                    break

                prev_omega = w_cmd
                w_l, w_r = vw_to_wheel_vel(v_cmd, w_cmd)
                step_crowd_sfm(h_pos, h_vel, h_goals, h_starts, r_pos, control_dt)
                for i in range(num_humans):
                    mocap_id = model.body(f"human_{i}").mocapid[0]
                    data.mocap_pos[mocap_id][0] = float(h_pos[i][0])
                    data.mocap_pos[mocap_id][1] = float(h_pos[i][1])

                for _ in range(substeps):
                    data.actuator("left_vel").ctrl[0] = w_l
                    data.actuator("right_vel").ctrl[0] = w_r
                    mujoco.mj_step(model, data)
    finally:
        writer.close()

    meta = {
        "name": name,
        "num_humans": num_humans,
        "seed": seed,
        "planner_mode": planner_mode,
        "robot_start": robot_start,
        "goal_pos": goal_pos,
        "final_time": float(ticks_log[-1]["t"]),
        "min_clearance": float(min_clearance),
        "collided": bool(collided),
        "success": bool(success),
        "num_ticks": len(ticks_log),
    }
    with open(pkl_path, "wb") as f:
        pickle.dump({"ticks": ticks_log, "meta": meta}, f)
    print(
        f"  -> {name}: ticks={meta['num_ticks']}, t={meta['final_time']:.2f}s, "
        f"succ={meta['success']}, col={meta['collided']}, clr={meta['min_clearance']:.2f}m"
    )
    return mp4_path, ticks_log, meta


class VideoFrames:
    def __init__(self, mp4_path: Path) -> None:
        reader = imageio.get_reader(str(mp4_path))
        self.frames = [f for f in reader]
        reader.close()

    def get(self, idx: int) -> np.ndarray:
        return self.frames[max(0, min(idx, len(self.frames) - 1))]


# -----------------------------------------------------------------------------
# 2D World-to-Canvas Mapping Helper
# -----------------------------------------------------------------------------
def make_world_mapper(
    box: tuple[int, int, int, int],
    x_lim: tuple[float, float] = (-3.8, 3.8),
    y_lim: tuple[float, float] = (-3.3, 3.3),
):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    xw = x_lim[1] - x_lim[0]
    yw = y_lim[1] - y_lim[0]
    scale = min(bw / xw, bh / yw)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    wx_mid = (x_lim[0] + x_lim[1]) / 2.0
    wy_mid = (y_lim[0] + y_lim[1]) / 2.0

    def to_px(p: np.ndarray | tuple[float, float]) -> tuple[float, float]:
        px = cx + (float(p[0]) - wx_mid) * scale
        py = cy - (float(p[1]) - wy_mid) * scale
        return px, py

    return to_px, scale


def draw_grid(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], to_px) -> None:
    x0, y0, x1, y1 = box
    for gx in range(-5, 6):
        px, _ = to_px((gx, 0))
        if x0 + 6 < px < x1 - 6:
            draw.line([(px, y0 + 8), (px, y1 - 8)], fill=(228, 237, 250), width=1)
    for gy in range(-6, 5):
        _, py = to_px((0, gy))
        if y0 + 6 < py < y1 - 6:
            draw.line([(x0 + 8, py), (x1 - 8, py)], fill=(228, 237, 250), width=1)


def draw_robot_2d(draw: ImageDraw.ImageDraw, pos: np.ndarray, theta: float, to_px, scale: float) -> None:
    cx, cy = to_px(pos)
    r = max(13.0, CHASSIS_RADIUS * scale)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=TITLE_BLUE, outline=DARK_BLUE, width=3)
    nx = cx + math.cos(theta) * r * 0.70
    ny = cy - math.sin(theta) * r * 0.70
    nr = max(5.0, r * 0.28)
    draw.ellipse((nx - nr, ny - nr, nx + nr, ny + nr), fill=(239, 68, 68), outline=WHITE, width=2)


# -----------------------------------------------------------------------------
# PART 1: THE HOOK (7.0s, 1080x1920)
# -----------------------------------------------------------------------------
def render_part1_hook(sarl_vid: VideoFrames, out_path: Path) -> None:
    print("[Render] Part 1: Hook (7.0s, 1080x1920)")
    dur = 7.0
    n_frames = int(dur * FPS)
    base = make_cover_base()

    f_title = get_font("title", 74)
    f_sub = get_font("med", 34)
    f_hook = get_font("body", 30)

    vp_x, vp_y, vp_w, vp_h = 60, 822, 960, 590

    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    try:
        for fi in range(n_frames):
            t = fi / FPS
            frame = base.copy()
            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)

            p_eye = ease_out_cubic(prog(t, 0.1, 0.7))
            p_title = ease_out_cubic(prog(t, 0.25, 1.0))
            p_sub = ease_out_cubic(prog(t, 0.55, 1.25))
            p_hook = ease_out_cubic(prog(t, 0.95, 1.7))

            lx = 60
            if p_eye > 0:
                draw_pill(
                    od,
                    "MUJOCO SOCIAL NAVIGATION",
                    (lx, int(214 + (1 - p_eye) * 18)),
                    bg=ROW_ALT + (int(255 * p_eye),),
                    fg=TITLE_BLUE + (int(255 * p_eye),),
                    border=CARD_BORDER + (int(255 * p_eye),),
                    font_size=21,
                    pad_x=20,
                    pad_y=8,
                )

            if p_title > 0:
                ty = int(286 + (1 - p_title) * 24)
                col_t = TITLE_BLUE + (int(255 * p_title),)
                od.text((lx, ty), "Crowd Robot", font=f_title, fill=col_t)
                od.text((lx, ty + 88), "Navigation", font=f_title, fill=col_t)

            if p_sub > 0:
                sy = int(492 + (1 - p_sub) * 20)
                od.text((lx, sy), "Reactive Physics vs. Social AI", font=f_sub, fill=BODY_TEXT + (int(255 * p_sub),))
                bw = int(340 * p_sub)
                od.rounded_rectangle((lx, sy + 52, lx + bw, sy + 59), radius=4, fill=TITLE_BLUE + (255,))

            if p_hook > 0:
                hy = int(586 + (1 - p_hook) * 24)
                a = int(255 * p_hook)
                od.rounded_rectangle(
                    (lx, hy, 1020, hy + 190),
                    radius=20,
                    fill=CARD_BG + (int(246 * p_hook),),
                    outline=CARD_BORDER + (a,),
                    width=2,
                )
                od.rounded_rectangle((lx, hy + 24, lx + 8, hy + 166), radius=4, fill=TITLE_BLUE + (a,))
                draw_wrapped_text(
                    od,
                    "How do you guide a robot through a busy crowd without bumping into anyone — or freezing in place?",
                    (lx + 34, hy + 30),
                    max_width=896,
                    font=f_hook,
                    fill=BODY_TEXT + (a,),
                    line_spacing=1.38,
                )

            p_vp = ease_out_cubic(prog(t, 0.2, 0.9))
            tick_idx = int((t / dur) * (len(sarl_vid.frames) - 1) * 0.72)
            od.rounded_rectangle(
                (vp_x - 4, vp_y - 4, vp_x + vp_w + 4, vp_y + vp_h + 4),
                radius=24,
                fill=(255, 255, 255, int(255 * p_vp)),
                outline=CARD_BORDER + (int(255 * p_vp),),
                width=4,
            )
            blend_alpha(frame, overlay, 1.0)
            clip_im = round_clip_image(sarl_vid.get(tick_idx), (vp_w, vp_h), radius=20)
            paste_rgba_scaled(frame, clip_im, (vp_x, vp_y), alpha=p_vp)

            ov2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d2 = ImageDraw.Draw(ov2)
            if p_vp > 0.2:
                pulse = 0.5 + 0.5 * math.sin(t * 6.0)
                dot_r = 7 + pulse * 3.0
                draw_pill(
                    d2,
                    "    10-Person Dynamic Crowd (MuJoCo)",
                    (vp_x + 22, vp_y + 22),
                    bg=(255, 255, 255, int(238 * p_vp)),
                    fg=DARK_BLUE + (int(255 * p_vp),),
                    border=CARD_BORDER + (int(255 * p_vp),),
                    font_size=21,
                    pad_x=18,
                    pad_y=8,
                )
                dx, dy = vp_x + 44, vp_y + 42
                d2.ellipse(
                    (dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r),
                    fill=TITLE_BLUE + (int(255 * p_vp),),
                )
                draw_pill(
                    d2,
                    "2-wheel robot  •  20 Hz control  •  noise 0.03 m",
                    (W // 2, vp_y + vp_h + 26),
                    bg=(255, 255, 255, int(240 * p_vp)),
                    fg=MUTED + (int(255 * p_vp),),
                    border=CARD_BORDER + (int(255 * p_vp),),
                    font_size=21,
                    pad_x=22,
                    pad_y=9,
                    anchor_center=True,
                )
            blend_alpha(frame, ov2, 1.0)

            writer.append_data(np.array(frame))
            if fi == int(4.2 * FPS):
                frame.save(PREVIEW_DIR / "part1_mid.png")
    finally:
        writer.close()


# -----------------------------------------------------------------------------
# PART 2: POTENTIAL FORCE FIELD (19.0s, 1080x1920)
# -----------------------------------------------------------------------------
def render_part2_force_field(
    ff6_vid: VideoFrames,
    ff6_ticks: list[dict[str, Any]],
    ff6_meta: dict[str, Any],
    ff10_vid: VideoFrames,
    ff10_ticks: list[dict[str, Any]],
    ff10_meta: dict[str, Any],
    out_path: Path,
) -> None:
    print("[Render] Part 2: Potential Force Field (19.0s, 1080x1920)")
    dur = 19.0
    n_frames = int(dur * FPS)
    base = make_content_base(
        "Potential Force Field",
        part_num=2,
        subtitle="Classical reactive navigation via attractive & repulsive forces",
    )

    eq_full = render_latex(
        r"$\mathbf{F}_{\mathrm{total}} = \mathbf{F}_{\mathrm{att}} + \sum_{i} A \exp\!\left(\frac{r_r + r_h - d_i}{B}\right)\mathbf{n}_i$",
        fontsize=32,
        target_max_w=880,
        target_max_h=118,
    )
    eq_att_part = render_latex(
        r"$\mathbf{F}_{\mathrm{att}}$",
        fontsize=20,
        color="#15803D",
        target_max_w=70,
        target_max_h=30,
    )
    eq_rep_part = render_latex(
        r"$A\exp(\cdot)\,\mathbf{n}_i$",
        fontsize=20,
        color="#DC2626",
        target_max_w=135,
        target_max_h=30,
    )

    f_sec = get_font("bold", 26)
    f_small = get_font("med", 21)

    eq_box = (60, 212, 1020, 536)
    vp_x, vp_y, vp_w, vp_h = 60, 616, 960, 450
    stat_box = (60, 1084, 1020, 1180)
    vec_box = (60, 1204, 1020, 1812)
    diag_box = (86, 1266, 994, 1720)

    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    try:
        for fi in range(n_frames):
            t = fi / FPS
            frame = base.copy()
            d = ImageDraw.Draw(frame)

            is_trap = t >= 9.5
            p_eq = ease_out_cubic(prog(t, 0.0, 0.6))
            att_hi = ease_in_out(prog(t, 0.8, 1.5)) * (1.0 - 0.55 * ease_in_out(prog(t, 5.2, 6.0)))
            rep_hi = ease_in_out(prog(t, 3.6, 4.4))

            # --- Top Card: Governing LaTeX Equation ---
            round_rect_card(d, eq_box, fill=CARD_BG, outline=CARD_BORDER, radius=18, width=2)
            d.text((88, 234), "Governing Force Equation", font=f_sec, fill=DARK_BLUE)
            draw_pill(
                d, "Position only — no velocity!", (994, 228),
                bg=ORANGE_BG, fg=(180, 83, 9), border=(253, 186, 116),
                font_size=19, pad_x=16, pad_y=6, anchor_right=True,
            )

            ex = eq_box[0] + (eq_box[2] - eq_box[0] - eq_full.width) // 2
            ey = 304 + (118 - eq_full.height) // 2
            paste_rgba_scaled(frame, eq_full, (ex, ey), alpha=p_eq)

            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            if att_hi > 0.05:
                a_bg = int(255 * att_hi)
                od.rounded_rectangle(
                    (88, 448, 496, 512), radius=14,
                    fill=GREEN_BG + (a_bg,), outline=GREEN_BORDER + (a_bg,), width=2,
                )
                paste_rgba_scaled(ov, eq_att_part, (116, 448 + (64 - eq_att_part.height) // 2), alpha=att_hi)
                od.text((116 + eq_att_part.width + 14, 464), "pulls toward goal", font=get_font("med", 23), fill=(21, 128, 61, a_bg))
            if rep_hi > 0.05:
                a_bg = int(255 * rep_hi)
                od.rounded_rectangle(
                    (520, 448, 992, 512), radius=14,
                    fill=RED_BG + (a_bg,), outline=RED_BORDER + (a_bg,), width=2,
                )
                paste_rgba_scaled(ov, eq_rep_part, (548, 448 + (64 - eq_rep_part.height) // 2), alpha=rep_hi)
                od.text((548 + eq_rep_part.width + 14, 464), "pushes away", font=get_font("med", 23), fill=RED + (a_bg,))
            blend_alpha(frame, ov, 1.0)

            # Active episode selection
            if not is_trap:
                sim_frac = clamp(t / 9.0)
                idx = int(sim_frac * (len(ff6_ticks) - 1))
                tick = ff6_ticks[idx]
                active_vid = ff6_vid
                active_meta = ff6_meta
            else:
                sim_frac = clamp((t - 9.5) / 8.0)
                idx = int((0.18 + 0.82 * sim_frac) * (len(ff10_ticks) - 1))
                tick = ff10_ticks[idx]
                active_vid = ff10_vid
                active_meta = ff10_meta

            # --- Middle Section: Real MuJoCo 3D Viewport ---
            badge_bg = GREEN_BG if not is_trap else RED_BG
            badge_fg = GREEN if not is_trap else RED
            badge_bd = GREEN_BORDER if not is_trap else RED_BORDER
            badge_txt = "6 Humans: Smooth Navigation" if not is_trap else "10 Humans: Trapped & Collision!"
            draw_pill(d, badge_txt, (vp_x, 560), bg=badge_bg, fg=badge_fg, border=badge_bd, font_size=22, font_style="bold", pad_x=20, pad_y=7)
            draw_pill(d, f"t = {tick['t']:4.1f} s", (vp_x + vp_w, 560), bg=ROW_ALT, fg=DARK_BLUE, border=CARD_BORDER, font_size=22, pad_x=20, pad_y=7, anchor_right=True)

            d.rounded_rectangle(
                (vp_x - 4, vp_y - 4, vp_x + vp_w + 4, vp_y + vp_h + 4),
                radius=20, fill=WHITE,
                outline=RED if (is_trap and tick["collided"]) else CARD_BORDER, width=4,
            )
            paste_rgba_scaled(frame, round_clip_image(active_vid.get(idx), (vp_w, vp_h), radius=17), (vp_x, vp_y))

            if is_trap and tick["collided"]:
                ov_c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                dc = ImageDraw.Draw(ov_c)
                dc.rounded_rectangle((vp_x + 230, vp_y + 180, vp_x + vp_w - 230, vp_y + 272), radius=18, fill=RED + (235,))
                txt = f"COLLISION at {tick['t']:.1f} s"
                fc = get_font("bold", 34)
                bb = dc.textbbox((0, 0), txt, font=fc)
                dc.text((vp_x + (vp_w - (bb[2] - bb[0])) // 2, vp_y + 204), txt, font=fc, fill=WHITE + (255,))
                blend_alpha(frame, ov_c, 1.0)

            # Telemetry bar
            d = ImageDraw.Draw(frame)
            round_rect_card(d, stat_box, fill=CARD_BG, outline=CARD_BORDER, radius=16, width=2)
            clr_val = tick["tick_clearance"]
            clr_col = RED if clr_val < 0.0 else (ORANGE if clr_val < 0.25 else GREEN)
            stats = [
                ("MIN CLEARANCE", f"{clr_val:+.2f} m", clr_col),
                ("SPEED v", f"{tick['v_cmd']:.2f} m/s", DARK_BLUE),
                ("TURN RATE", f"{tick['w_cmd']:+.2f} rad/s", DARK_BLUE),
                ("PARAMS", "A=7.0, B=0.6", MUTED),
            ]
            col_w = (stat_box[2] - stat_box[0]) // 4
            for si, (k, v, c) in enumerate(stats):
                sx = stat_box[0] + si * col_w + 26
                d.text((sx, 1100), k, font=get_font("med", 16), fill=MUTED)
                d.text((sx, 1126), v, font=get_font("bold", 26), fill=c)
                if si > 0:
                    d.line([(stat_box[0] + si * col_w, 1102), (stat_box[0] + si * col_w, 1164)], fill=CARD_BORDER, width=2)

            # --- Bottom Card: Clipped Live 2D Force Vector Diagram ---
            round_rect_card(d, vec_box, fill=WHITE, outline=CARD_BORDER, radius=18, width=2)
            label_vec = "Live Force Vectors  •  6-Human Flow" if not is_trap else "Local Minimum Trap  •  10-Human Crowd"
            col_vec = DARK_BLUE if not is_trap else RED
            d.text((88, 1222), label_vec, font=f_sec, fill=col_vec)

            dw, dh = diag_box[2] - diag_box[0], diag_box[3] - diag_box[1]
            d_img = Image.new("RGBA", (dw, dh), (250, 252, 255, 255))
            dd = ImageDraw.Draw(d_img)
            if not is_trap:
                to_px, scale = make_world_mapper((0, 0, dw, dh), x_lim=(-3.6, 3.8), y_lim=(-2.7, 1.3))
            else:
                to_px, scale = make_world_mapper((0, 0, dw, dh), x_lim=(-4.1, 3.4), y_lim=(-3.3, 1.4))
            draw_grid(dd, (0, 0, dw, dh), to_px)

            gx, gy = to_px(active_meta["goal_pos"])
            gr = max(14.0, 0.22 * scale)
            dd.ellipse((gx - gr, gy - gr, gx + gr, gy + gr), fill=GREEN_BG, outline=GREEN, width=3)

            rp = tick["r_pos"]
            r_px = to_px(rp)
            sensed_set = set(hidx for hidx, _ in tick["f_rep_list"])
            for hi, hp in enumerate(tick["h_pos"]):
                hx, hy = to_px(hp)
                hr = max(12.0, HUMAN_RADIUS * scale * 0.78)
                fill_h = (254, 215, 170) if hi in sensed_set else (229, 231, 235)
                out_h = ORANGE if hi in sensed_set else (156, 163, 175)
                dd.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=fill_h, outline=out_h, width=3)

            vec_scale = 44.0
            f_att = tick["f_att"]
            if np.linalg.norm(f_att) > 0.01:
                p_end = (r_px[0] + f_att[0] * vec_scale, r_px[1] - f_att[1] * vec_scale)
                draw_arrow(dd, r_px, p_end, GREEN, width=6, head_len=18, head_width=11)

            for hidx, rep in tick["f_rep_list"]:
                mag = float(np.linalg.norm(rep))
                if mag > 0.06:
                    capped = min(mag, 2.8) * (rep / mag)
                    p_end = (r_px[0] + capped[0] * vec_scale, r_px[1] - capped[1] * vec_scale)
                    draw_arrow(dd, r_px, p_end, RED, width=5, head_len=16, head_width=9.5)

            f_tot = tick["f_total"]
            tmag = float(np.linalg.norm(f_tot))
            if tmag > 0.05:
                capped = min(tmag, 3.0) * (f_tot / tmag)
                p_end = (r_px[0] + capped[0] * vec_scale, r_px[1] - capped[1] * vec_scale)
                draw_arrow(dd, r_px, p_end, TITLE_BLUE, width=6, head_len=18, head_width=11)

            draw_robot_2d(dd, rp, tick["r_theta"], to_px, scale)
            mask = Image.new("L", (dw, dh), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, dw - 1, dh - 1), radius=14, fill=255)
            frame.paste(d_img, (diag_box[0], diag_box[1]), mask)
            d.rounded_rectangle(diag_box, radius=14, outline=HAIRLINE, width=2)

            if not is_trap:
                d.ellipse((110, 1756, 128, 1774), fill=GREEN)
                d.text((140, 1748), "Goal Pull", font=f_small, fill=BODY_TEXT)
                d.ellipse((360, 1756, 378, 1774), fill=RED)
                d.text((390, 1748), "Human Repulsion", font=f_small, fill=BODY_TEXT)
                d.ellipse((700, 1756, 718, 1774), fill=TITLE_BLUE)
                d.text((730, 1748), "Net Force", font=f_small, fill=BODY_TEXT)
            else:
                d.rounded_rectangle((86, 1736, 994, 1794), radius=12, fill=RED_BG, outline=RED_BORDER, width=2)
                txt_tr = "Opposing forces cancel out: robot hesitates, stalls, or collides!"
                f_tr = get_font("med", 22)
                bb = d.textbbox((0, 0), txt_tr, font=f_tr)
                d.text((540 - (bb[2] - bb[0]) // 2, 1750), txt_tr, font=f_tr, fill=RED)

            writer.append_data(np.array(frame))
            if fi == int(4.8 * FPS):
                frame.save(PREVIEW_DIR / "part2_eq.png")
            elif fi == int(17.8 * FPS):
                frame.save(PREVIEW_DIR / "part2_trap.png")
    finally:
        writer.close()


# -----------------------------------------------------------------------------
# PART 3: SARL MATH MADE SIMPLE (16.0s, 1080x1920)
# -----------------------------------------------------------------------------
def render_part3_sarl_math(
    sarl_ticks: list[dict[str, Any]],
    sarl_meta: dict[str, Any],
    out_path: Path,
) -> None:
    print("[Render] Part 3: SARL Math (16.0s, 1080x1920)")
    dur = 16.0
    n_frames = int(dur * FPS)
    base = make_content_base(
        "Socially Attentive RL (SARL)",
        part_num=3,
        subtitle="Two neural modules turning human motion into social foresight",
    )

    eq_attn_1 = render_latex(
        r"$\alpha_i = \mathrm{softmax}\!\left(\psi(\mathbf{e}_i,\; \bar{\mathbf{e}})\right)$",
        fontsize=28,
        target_max_w=820,
        target_max_h=60,
    )
    eq_attn_2 = render_latex(
        r"$\mathbf{c} = \sum_{i=1}^{N} \alpha_i \, \mathbf{e}_i$",
        fontsize=28,
        target_max_w=540,
        target_max_h=88,
    )
    eq_val = render_latex(
        r"$a_t^* = \arg\max_{a \in \mathcal{A}} \left[ R(s_t, a) + \gamma \, V(\hat{s}_{t+1}) \right]$",
        fontsize=28,
        target_max_w=860,
        target_max_h=78,
    )

    f_sec = get_font("bold", 28)
    f_body = get_font("body", 24)
    f_med = get_font("med", 21)
    f_tiny = get_font("bold", 20)

    c1_box = (60, 212, 1020, 566)
    c2_box = (60, 588, 1020, 892)
    brain_box = (60, 916, 1020, 1812)
    plot_box = (86, 984, 994, 1732)

    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    try:
        for fi in range(n_frames):
            t = fi / FPS
            frame = base.copy()
            d = ImageDraw.Draw(frame)

            is_lookahead = t >= 8.0
            p_c1 = ease_out_cubic(prog(t, 0.0, 0.6))

            # --- Card 1: Social Attention Pooling ---
            c1_outline = TITLE_BLUE if not is_lookahead else CARD_BORDER
            c1_fill = CARD_BG if not is_lookahead else WHITE
            round_rect_card(d, c1_box, fill=c1_fill, outline=c1_outline, radius=18, width=4 if not is_lookahead else 2)
            d.text((92, 234), "1. Social Attention Pooling", font=f_sec, fill=TITLE_BLUE if not is_lookahead else MUTED)
            draw_pill(d, "Position + Velocity", (992, 230), bg=ROW_ALT, fg=DARK_BLUE, border=CARD_BORDER, font_size=19, pad_x=16, pad_y=6, anchor_right=True)

            paste_rgba_scaled(frame, eq_attn_1, (c1_box[0] + (c1_box[2] - c1_box[0] - eq_attn_1.width) // 2, 294), alpha=p_c1)
            paste_rgba_scaled(frame, eq_attn_2, (c1_box[0] + (c1_box[2] - c1_box[0] - eq_attn_2.width) // 2, 368), alpha=p_c1)
            draw_wrapped_text(
                d,
                "Weighs every nearby pedestrian using relative position and velocity — locking focus onto whoever threatens the path.",
                (92, 474),
                max_width=896,
                font=f_body,
                fill=BODY_TEXT if not is_lookahead else MUTED,
                line_spacing=1.28,
            )

            # --- Card 2: 4-Step Lookahead Policy ---
            c2_outline = TITLE_BLUE if is_lookahead else CARD_BORDER
            c2_fill = CARD_BG if is_lookahead else WHITE
            round_rect_card(d, c2_box, fill=c2_fill, outline=c2_outline, radius=18, width=4 if is_lookahead else 2)
            c2_alpha = 1.0 if is_lookahead else 0.45
            d.text((92, 610), "2. Lookahead Value Policy", font=f_sec, fill=TITLE_BLUE if is_lookahead else MUTED)
            draw_pill(
                d, "24 Candidate Actions", (992, 606),
                bg=GREEN_BG if is_lookahead else ROW_ALT,
                fg=GREEN if is_lookahead else MUTED,
                border=GREEN_BORDER if is_lookahead else CARD_BORDER,
                font_size=19, pad_x=16, pad_y=6, anchor_right=True,
            )

            paste_rgba_scaled(frame, eq_val, (c2_box[0] + (c2_box[2] - c2_box[0] - eq_val.width) // 2, 680), alpha=c2_alpha)
            draw_wrapped_text(
                d,
                "Simulates 24 discrete (v, w) actions ahead and picks the safest path with the highest value V(s').",
                (92, 790),
                max_width=896,
                font=f_body,
                fill=BODY_TEXT if is_lookahead else MUTED,
                line_spacing=1.28,
            )

            # --- Bottom Panel: Live SARL Brain View (robot-centered radar) ---
            round_rect_card(d, brain_box, fill=WHITE, outline=CARD_BORDER, radius=18, width=2)
            hdr = "Live Attention Weights" if not is_lookahead else "Live 24-Action Lookahead"
            d.text((92, 936), f"SARL Brain View  •  {hdr}", font=get_font("bold", 26), fill=DARK_BLUE)

            n_t = max(1, len(sarl_ticks))
            if not is_lookahead:
                frac = clamp(t / 8.0)
                s1, e1 = int(0.10 * n_t), int(0.55 * n_t)
                idx = clamp(int(s1 + frac * max(1, e1 - s1)), 0, n_t - 1)
                half_x, half_y = 4.3, 3.5
            else:
                frac = clamp((t - 8.0) / 8.0)
                s2, e2 = int(0.45 * n_t), int(0.92 * n_t)
                idx = clamp(int(s2 + frac * max(1, e2 - s2)), 0, n_t - 1)
                half_x, half_y = 3.6, 2.9
            tick = sarl_ticks[int(idx)]

            pw, ph = plot_box[2] - plot_box[0], plot_box[3] - plot_box[1]
            b_img = Image.new("RGBA", (pw, ph), (249, 252, 255, 255))
            bd = ImageDraw.Draw(b_img)

            rp = tick["r_pos"]
            to_px, scale = make_world_mapper(
                (0, 0, pw, ph),
                x_lim=(float(rp[0]) - half_x, float(rp[0]) + half_x),
                y_lim=(float(rp[1]) - half_y, float(rp[1]) + half_y),
            )
            draw_grid(bd, (0, 0, pw, ph), to_px)

            r_px = to_px(rp)
            for rm in (1.5, 2.5, 3.5):
                rr_px = rm * scale
                bd.ellipse((r_px[0] - rr_px, r_px[1] - rr_px, r_px[0] + rr_px, r_px[1] + rr_px), outline=(214, 227, 248, 255), width=2)

            gx, gy = to_px(sarl_meta["goal_pos"])
            if 24 < gx < pw - 24 and 24 < gy < ph - 24:
                gr = max(16.0, 0.22 * scale)
                bd.ellipse((gx - gr, gy - gr, gx + gr, gy + gr), fill=GREEN_BG, outline=GREEN, width=4)
                bd.text((gx - 28, gy + gr + 6), "GOAL", font=f_tiny, fill=GREEN)
            else:
                dg = sarl_meta["goal_pos"] - rp
                ang = math.atan2(dg[1], dg[0])
                ix = clamp(r_px[0] + math.cos(ang) * 280, 56, pw - 96)
                iy = clamp(r_px[1] - math.sin(ang) * 230, 44, ph - 44)
                draw_arrow(bd, (ix - math.cos(ang) * 28, iy + math.sin(ang) * 28), (ix, iy), GREEN, width=5, head_len=14, head_width=9)
                bd.text((ix - 28, iy + 12), "GOAL", font=f_tiny, fill=GREEN)

            attn = tick["sarl_attn"]
            max_a = float(np.max(attn)) if len(attn) > 0 and float(np.max(attn)) > 1e-5 else 1.0

            if not is_lookahead:
                top_indices = list(np.argsort(attn)[::-1][:2])
                for hi, hp in enumerate(tick["h_pos"]):
                    hx, hy = to_px(hp)
                    if not (-30 < hx < pw + 30 and -30 < hy < ph + 30):
                        continue
                    aw = float(attn[hi]) if hi < len(attn) else 0.0
                    norm_a = clamp(aw / max(max_a, 0.16))
                    lw = max(2, int(2 + 10 * norm_a))
                    ray_a = int(50 + 200 * norm_a)
                    ray_col = (234, 88, 12, ray_a) if norm_a > 0.50 else (74, 134, 232, ray_a)
                    bd.line([r_px, (hx, hy)], fill=ray_col, width=lw)

                    if norm_a > 0.35:
                        rr = max(22.0, HUMAN_RADIUS * scale * (0.98 + 0.52 * norm_a))
                        bd.ellipse((hx - rr, hy - rr, hx + rr, hy + rr), outline=(234, 88, 12, int(225 * norm_a)), width=4)

                    hv = tick["h_vel"][hi]
                    if np.linalg.norm(hv) > 0.08:
                        draw_arrow(bd, (hx, hy), (hx + hv[0] * 56.0, hy - hv[1] * 56.0), (55, 65, 81, 220), width=4, head_len=13, head_width=8)

                    hr = max(14.0, HUMAN_RADIUS * scale * 0.72)
                    h_fill = (254, 215, 170, 255) if norm_a > 0.45 else (229, 231, 235, 255)
                    h_out = (234, 88, 12, 255) if norm_a > 0.45 else (148, 163, 184, 255)
                    bd.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=h_fill, outline=h_out, width=3)

                    if hi in top_indices and aw > 0.05:
                        lbl = f"a = {aw:.2f}"
                        lx_l = clamp(hx - 46, 10, pw - 106)
                        ly_l = clamp(hy - hr - 38, 10, ph - 40)
                        bd.rounded_rectangle((lx_l, ly_l, lx_l + 96, ly_l + 32), radius=10, fill=(255, 255, 255, 245), outline=ORANGE + (255,), width=2)
                        bd.text((lx_l + 12, ly_l + 4), lbl, font=f_tiny, fill=(194, 65, 12, 255))
            else:
                for hi, hp in enumerate(tick["h_pos"]):
                    hx, hy = to_px(hp)
                    if not (-30 < hx < pw + 30 and -30 < hy < ph + 30):
                        continue
                    hv = tick["h_vel"][hi]
                    if np.linalg.norm(hv) > 0.08:
                        draw_arrow(bd, (hx, hy), (hx + hv[0] * 54.0, hy - hv[1] * 54.0), (100, 116, 139, 185), width=4, head_len=12, head_width=7.5)
                    hr = max(14.0, HUMAN_RADIUS * scale * 0.72)
                    bd.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(254, 215, 170, 238), outline=ORANGE + (255,), width=3)

                cands = tick["sarl_cands"]
                best_idx = tick["sarl_best_idx"]
                if cands:
                    scores = [c["score"] for c in cands]
                    s_min, s_max = min(scores), max(scores)
                    s_span = max(s_max - s_min, 1e-4)
                    for ci, cand in enumerate(cands):
                        if ci == best_idx:
                            continue
                        norm_s = (cand["score"] - s_min) / s_span
                        pts = [to_px(pt) for pt in cand["vis_arc"]]
                        col = (148, 163, 184, int(85 + 110 * norm_s))
                        bd.line(pts, fill=col, width=4)
                    if 0 <= best_idx < len(cands):
                        pts = [to_px(pt) for pt in cands[best_idx]["vis_arc"]]
                        bd.line(pts, fill=GREEN + (255,), width=10)
                        ex, ey = pts[-1]
                        bd.ellipse((ex - 11, ey - 11, ex + 11, ey + 11), fill=GREEN + (255,), outline=WHITE + (255,), width=3)
                        tx_b = clamp(ex + 16, 12, pw - 134)
                        ty_b = clamp(ey - 18, 12, ph - 40)
                        bd.rounded_rectangle((tx_b, ty_b, tx_b + 118, ty_b + 36), radius=10, fill=GREEN_BG + (248,), outline=GREEN + (255,), width=2)
                        bd.text((tx_b + 14, ty_b + 6), "best a*", font=f_tiny, fill=GREEN + (255,))

            draw_robot_2d(bd, rp, tick["r_theta"], to_px, scale)
            mask = Image.new("L", (pw, ph), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, pw - 1, ph - 1), radius=14, fill=255)
            frame.paste(b_img, (plot_box[0], plot_box[1]), mask)
            d.rounded_rectangle(plot_box, radius=14, outline=HAIRLINE, width=2)

            if not is_lookahead:
                d.line([(96, 1768), (144, 1768)], fill=ORANGE, width=8)
                d.text((156, 1754), "High attention (threat)", font=f_med, fill=BODY_TEXT)
                d.line([(450, 1768), (498, 1768)], fill=TITLE_BLUE, width=4)
                d.text((510, 1754), "Low attention", font=f_med, fill=BODY_TEXT)
                d.text((880, 1754), f"t = {tick['t']:.1f} s", font=f_med, fill=MUTED)
            else:
                d.line([(96, 1768), (144, 1768)], fill=GREEN, width=8)
                d.text((156, 1754), "Selected optimal action a*", font=f_med, fill=GREEN)
                d.line([(500, 1768), (548, 1768)], fill=(148, 163, 184), width=5)
                d.text((560, 1754), "Other 23 arcs", font=f_med, fill=MUTED)
                d.text((870, 1754), f"t = {tick['t']:.1f} s", font=f_med, fill=MUTED)

            writer.append_data(np.array(frame))
            if fi == int(4.5 * FPS):
                frame.save(PREVIEW_DIR / "part3_attn.png")
            elif fi == int(12.2 * FPS):
                frame.save(PREVIEW_DIR / "part3_lookahead.png")
    finally:
        writer.close()


# -----------------------------------------------------------------------------
# PART 4: HEAD-TO-HEAD DEMO & BENCHMARK (12.0s, 1080x1920)
# -----------------------------------------------------------------------------
def render_part4_comparison_demo(
    ff10_vid: VideoFrames,
    ff10_ticks: list[dict[str, Any]],
    sarl_vid: VideoFrames,
    sarl_ticks: list[dict[str, Any]],
    out_path: Path,
) -> None:
    print("[Render] Part 4: Head-to-Head Comparison Demo (12.0s, 1080x1920)")
    dur = 12.0
    n_frames = int(dur * FPS)
    base = make_content_base(
        "Head-to-Head: 10-Person Crowd",
        part_num=4,
        subtitle="Exact same scenario (seed = 4, noise = 0.03 m) stacked vertically",
    )

    f_hdr = get_font("bold", 26)
    f_card_hdr = get_font("bold", 24)
    f_lbl = get_font("med", 21)
    f_val = get_font("bold", 24)

    vp_x, vp_w, vp_h = 60, 960, 490
    top_y = 266
    mid_y = 828
    bench_box = (60, 1348, 1020, 1812)

    max_sim_t = max(ff10_ticks[-1]["t"], sarl_ticks[-1]["t"])

    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    try:
        for fi in range(n_frames):
            t = fi / FPS
            frame = base.copy()
            d = ImageDraw.Draw(frame)

            sim_t = min(max_sim_t, (t / 10.0) * max_sim_t)
            ff_idx = min(len(ff10_ticks) - 1, int(round(sim_t / 0.05)))
            sr_idx = min(len(sarl_ticks) - 1, int(round(sim_t / 0.05)))
            ff_tick = ff10_ticks[ff_idx]
            sr_tick = sarl_ticks[sr_idx]

            # Top Viewport: Force Field
            ff_done_fail = (not ff_tick["success"]) and (ff_tick["collided"] or ff_idx == len(ff10_ticks) - 1 or ff_tick["t"] >= 24.9)
            d.text((vp_x + 4, 214), "Potential Force Field (A=7.0, B=0.6)", font=f_hdr, fill=RED if ff_done_fail else DARK_BLUE)
            draw_pill(d, f"t = {ff_tick['t']:4.1f} s", (vp_x + vp_w, 210), bg=ROW_ALT, fg=DARK_BLUE, border=CARD_BORDER, font_size=21, pad_x=18, pad_y=6, anchor_right=True)
            d.rounded_rectangle((vp_x - 4, top_y - 4, vp_x + vp_w + 4, top_y + vp_h + 4), radius=20, fill=WHITE, outline=RED if ff_done_fail else CARD_BORDER, width=4)
            paste_rgba_scaled(frame, round_clip_image(ff10_vid.get(ff_idx), (vp_w, vp_h), radius=17), (vp_x, top_y))

            # Middle Viewport: SARL
            d.text((vp_x + 4, 776), "SARL (Attention RL)", font=f_hdr, fill=GREEN if sr_tick["success"] else DARK_BLUE)
            draw_pill(
                d, f"t = {sr_tick['t']:4.1f} s", (vp_x + vp_w, 772),
                bg=GREEN_BG if sr_tick["success"] else ROW_ALT,
                fg=GREEN if sr_tick["success"] else DARK_BLUE,
                border=GREEN_BORDER if sr_tick["success"] else CARD_BORDER,
                font_size=21, pad_x=18, pad_y=6, anchor_right=True,
            )
            d.rounded_rectangle((vp_x - 4, mid_y - 4, vp_x + vp_w + 4, mid_y + vp_h + 4), radius=20, fill=WHITE, outline=GREEN if sr_tick["success"] else CARD_BORDER, width=4)
            paste_rgba_scaled(frame, round_clip_image(sarl_vid.get(sr_idx), (vp_w, vp_h), radius=17), (vp_x, mid_y))

            # Overlays inside viewports
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            draw_pill(
                od, f"min clr: {ff_tick['min_clearance']:+.2f} m", (vp_x + 20, top_y + 18),
                bg=(255, 255, 255, 238), fg=(RED if ff_tick["min_clearance"] < 0 else BODY_TEXT) + (255,),
                border=CARD_BORDER + (255,), font_size=19, pad_x=16, pad_y=6,
            )
            draw_pill(
                od, f"min clr: {sr_tick['min_clearance']:+.2f} m", (vp_x + 20, mid_y + 18),
                bg=(255, 255, 255, 238), fg=GREEN + (255,),
                border=GREEN_BORDER + (255,), font_size=19, pad_x=16, pad_y=6,
            )

            if ff_tick["collided"]:
                od.rounded_rectangle((vp_x + 220, top_y + 196, vp_x + vp_w - 220, top_y + 292), radius=18, fill=RED + (238,))
                txt = f"COLLISION ({ff_tick['t']:.1f} s)"
                fc = get_font("bold", 34)
                bb = od.textbbox((0, 0), txt, font=fc)
                od.text((vp_x + (vp_w - (bb[2] - bb[0])) // 2, top_y + 222), txt, font=fc, fill=WHITE + (255,))
            elif ff_done_fail:
                od.rounded_rectangle((vp_x + 165, top_y + 196, vp_x + vp_w - 165, top_y + 292), radius=18, fill=ORANGE + (240,))
                txt = f"TRAPPED / TIMEOUT ({ff_tick['t']:.1f} s)"
                fc = get_font("bold", 31)
                bb = od.textbbox((0, 0), txt, font=fc)
                od.text((vp_x + (vp_w - (bb[2] - bb[0])) // 2, top_y + 224), txt, font=fc, fill=WHITE + (255,))

            if sr_tick["success"]:
                od.rounded_rectangle((vp_x + 190, mid_y + 196, vp_x + vp_w - 190, mid_y + 292), radius=18, fill=GREEN + (238,))
                txt = f"GOAL REACHED ({sr_tick['t']:.1f} s)"
                fc = get_font("bold", 33)
                bb = od.textbbox((0, 0), txt, font=fc)
                od.text((vp_x + (vp_w - (bb[2] - bb[0])) // 2, mid_y + 223), txt, font=fc, fill=WHITE + (255,))
            blend_alpha(frame, ov, 1.0)

            # Bottom Benchmark Summary Card (3 stacked rows from LAPORAN_HASIL.md)
            d = ImageDraw.Draw(frame)
            round_rect_card(d, bench_box, fill=CARD_BG, outline=CARD_BORDER, radius=18, width=2)
            d.text((92, 1370), "Report Benchmark: 10 Humans (10 Seeds)", font=f_card_hdr, fill=DARK_BLUE)

            p_bar = ease_out_cubic(prog(t, 2.0, 4.8))
            metrics = [
                ("Collision Rate (lower is better)", 30.0, "30.0%", RED, 0.0, "0.0%", GREEN, 40.0),
                ("Discomfort Rate (lower is better)", 0.018, "0.018", ORANGE, 0.0, "0.000", GREEN, 0.025),
                ("Success Rate (higher is better)", 0.0, "0.0%", MUTED, 30.0, "30.0%", TITLE_BLUE, 40.0),
            ]
            for mi, (title_m, v1, t1, c1, v2, t2, c2, vmax) in enumerate(metrics):
                my = 1424 + mi * 124
                if mi > 0:
                    d.line([(92, my - 10), (988, my - 10)], fill=HAIRLINE, width=2)
                d.text((92, my), title_m, font=get_font("bold", 19), fill=BODY_TEXT)

                # Row 1: Force Field
                ry1 = my + 34
                d.text((92, ry1), "Force Field", font=f_lbl, fill=MUTED)
                bx0, bx1 = 236, 868
                d.rounded_rectangle((bx0, ry1 + 5, bx1, ry1 + 25), radius=10, fill=(226, 234, 248))
                fw1 = int((bx1 - bx0) * clamp((v1 / vmax) * p_bar))
                if fw1 > 3:
                    d.rounded_rectangle((bx0, ry1 + 5, bx0 + fw1, ry1 + 25), radius=10, fill=c1)
                d.text((888, ry1 - 1), t1, font=f_val, fill=c1)

                # Row 2: SARL
                ry2 = my + 70
                d.text((92, ry2), "SARL", font=f_lbl, fill=MUTED)
                d.rounded_rectangle((bx0, ry2 + 5, bx1, ry2 + 25), radius=10, fill=(226, 234, 248))
                fw2 = int((bx1 - bx0) * clamp((v2 / vmax) * p_bar))
                if fw2 > 3:
                    d.rounded_rectangle((bx0, ry2 + 5, bx0 + fw2, ry2 + 25), radius=10, fill=c2)
                d.text((888, ry2 - 1), t2, font=f_val, fill=c2)

            writer.append_data(np.array(frame))
            if fi == int(11.2 * FPS):
                frame.save(PREVIEW_DIR / "part4_split.png")
    finally:
        writer.close()


# -----------------------------------------------------------------------------
# PART 5: HONEST TRADE-OFF & CLOSING (6.0s, 1080x1920)
# -----------------------------------------------------------------------------
def render_part5_closing(
    ff10_ticks: list[dict[str, Any]],
    sarl_ticks: list[dict[str, Any]],
    sarl_meta: dict[str, Any],
    out_path: Path,
) -> None:
    print("[Render] Part 5: Closing (6.0s, 1080x1920)")
    dur = 6.0
    n_frames = int(dur * FPS)
    base = make_cover_base()

    f_title = get_font("title", 54)
    f_card_t = get_font("bold", 28)
    f_body = get_font("body", 25)
    f_punch = get_font("title", 54)
    f_tiny = get_font("bold", 20)

    plot_box = (60, 265, 1020, 885)
    ff_pts = [tk["r_pos"] for tk in ff10_ticks]
    sr_pts = [tk["r_pos"] for tk in sarl_ticks]

    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    try:
        for fi in range(n_frames):
            t = fi / FPS
            frame = base.copy()
            d = ImageDraw.Draw(frame)

            # Centered Georgia Regular title
            t_txt = "Trajectory & Key Takeaway"
            bb_t = d.textbbox((0, 0), t_txt, font=f_title)
            d.text(((W - (bb_t[2] - bb_t[0])) // 2, 168), t_txt, font=f_title, fill=TITLE_BLUE)

            # Animated trajectory comparison card (auto-bounded & clipped!)
            round_rect_card(d, plot_box, fill=WHITE, outline=CARD_BORDER, radius=20, width=2)
            inner = (88, 336, 992, 858)
            iw, ih = inner[2] - inner[0], inner[3] - inner[1]
            p_img = Image.new("RGBA", (iw, ih), (255, 255, 255, 255))
            pd = ImageDraw.Draw(p_img)

            all_pts = np.array(ff_pts + sr_pts + [sarl_meta["robot_start"], sarl_meta["goal_pos"]])
            pad_x, pad_y = 0.85, 0.85
            to_px, scale = make_world_mapper(
                (0, 0, iw, ih),
                x_lim=(float(all_pts[:, 0].min()) - pad_x, float(all_pts[:, 0].max()) + pad_x),
                y_lim=(float(all_pts[:, 1].min()) - pad_y, float(all_pts[:, 1].max()) + pad_y),
            )
            draw_grid(pd, (0, 0, iw, ih), to_px)

            sx, sy = to_px(sarl_meta["robot_start"])
            gx, gy = to_px(sarl_meta["goal_pos"])
            pd.ellipse((sx - 12, sy - 12, sx + 12, sy + 12), fill=ROW_ALT, outline=TITLE_BLUE, width=4)
            pd.text((sx - 32, sy - 38), "START", font=f_tiny, fill=TITLE_BLUE)
            pd.ellipse((gx - 14, gy - 14, gx + 14, gy + 14), fill=GREEN_BG, outline=GREEN, width=4)
            pd.text((gx - 28, gy - 40), "GOAL", font=f_tiny, fill=GREEN)

            p_path = ease_out_cubic(prog(t, 0.2, 2.8))
            ff_end = max(2, int(p_path * len(ff_pts)))
            sr_end = max(2, int(p_path * len(sr_pts)))

            ff_px = [to_px(p) for p in ff_pts[:ff_end]]
            sr_px = [to_px(p) for p in sr_pts[:sr_end]]
            pd.line(ff_px, fill=RED, width=6)
            pd.line(sr_px, fill=TITLE_BLUE, width=7)

            if p_path > 0.96:
                cx, cy = ff_px[-1]
                pd.line([(cx - 12, cy - 12), (cx + 12, cy + 12)], fill=RED, width=6)
                pd.line([(cx - 12, cy + 12), (cx + 12, cy - 12)], fill=RED, width=6)
                ff_last = ff10_ticks[-1]
                ff_lbl = f"FF collision ({ff_last['t']:.1f}s)" if ff_last["collided"] else f"FF timeout ({ff_last['t']:.1f}s)"
                lx1 = clamp(cx + 18, 12, iw - 234)
                ly1 = clamp(cy + 26, 10, ih - 44)
                pd.rounded_rectangle((lx1, ly1, lx1 + 220, ly1 + 34), radius=10, fill=RED_BG, outline=RED_BORDER, width=2)
                pd.text((lx1 + 12, ly1 + 5), ff_lbl, font=f_tiny, fill=RED)

                ex, ey = sr_px[-1]
                pd.ellipse((ex - 9, ey - 9, ex + 9, ey + 9), fill=GREEN, outline=WHITE, width=3)
                sr_last = sarl_ticks[-1]
                sr_lbl = f"SARL success ({sr_last['t']:.1f}s)" if sr_last["success"] else f"SARL end ({sr_last['t']:.1f}s)"
                lx2 = clamp(ex - 252, 12, iw - 246)
                ly2 = clamp(ey + 18, 10, ih - 44)
                pd.rounded_rectangle((lx2, ly2, lx2 + 232, ly2 + 34), radius=10, fill=GREEN_BG, outline=GREEN_BORDER, width=2)
                pd.text((lx2 + 12, ly2 + 5), sr_lbl, font=f_tiny, fill=GREEN)

            frame.paste(p_img, (inner[0], inner[1]))

            # Legend inside top of plot card
            d.line([(230, 304), (282, 304)], fill=RED, width=6)
            d.text((296, 290), "Force Field (seed 4)", font=get_font("med", 22), fill=BODY_TEXT)
            d.line([(592, 304), (644, 304)], fill=TITLE_BLUE, width=7)
            d.text((658, 290), "SARL (seed 4)", font=get_font("med", 22), fill=BODY_TEXT)

            # Two full-width stacked trade-off cards
            p_cards = ease_out_cubic(prog(t, 1.3, 2.2))
            if p_cards > 0.01:
                ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                a = int(255 * p_cards)
                cy_off = int((1 - p_cards) * 24)

                # Card 1: Force Field
                box1 = (60, 916 + cy_off, 1020, 1138 + cy_off)
                od.rounded_rectangle(box1, radius=18, fill=CARD_BG + (a,), outline=CARD_BORDER + (a,), width=2)
                od.text((94, 944 + cy_off), "Potential Force Field", font=f_card_t, fill=DARK_BLUE + (a,))
                draw_wrapped_text(
                    od,
                    "Smoother continuous turns (jerk 1.34–1.59 rad/s²), but traps in dense 10-person crowds (30% collision).",
                    (94, 996 + cy_off),
                    max_width=892,
                    font=f_body,
                    fill=BODY_TEXT + (a,),
                    line_spacing=1.34,
                )

                # Card 2: SARL
                box2 = (60, 1164 + cy_off, 1020, 1386 + cy_off)
                od.rounded_rectangle(box2, radius=18, fill=GREEN_BG + (a,), outline=GREEN_BORDER + (a,), width=2)
                od.text((94, 1192 + cy_off), "SARL (Attention RL)", font=f_card_t, fill=GREEN + (a,))
                draw_wrapped_text(
                    od,
                    "Social foresight with 0% collisions & 0.000 discomfort in dense crowds, at the cost of sharper discrete turns.",
                    (94, 1244 + cy_off),
                    max_width=892,
                    font=f_body,
                    fill=BODY_TEXT + (a,),
                    line_spacing=1.34,
                )
                blend_alpha(frame, ov, 1.0)

            # Closing 2-line punchline
            p_end = ease_out_cubic(prog(t, 2.4, 3.2))
            if p_end > 0.01:
                ov2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                od2 = ImageDraw.Draw(ov2)
                l1 = "Reactive Physics vs."
                l2 = "Learned Intelligence"
                bb1 = od2.textbbox((0, 0), l1, font=f_punch)
                bb2 = od2.textbbox((0, 0), l2, font=f_punch)
                od2.text(((W - (bb1[2] - bb1[0])) // 2, 1456), l1, font=f_punch, fill=TITLE_BLUE + (int(255 * p_end),))
                od2.text(((W - (bb2[2] - bb2[0])) // 2, 1524), l2, font=f_punch, fill=TITLE_BLUE + (int(255 * p_end),))
                sub = "60-second visual explainer  •  MuJoCo & PyTorch"
                fsub = get_font("med", 23)
                bbs = od2.textbbox((0, 0), sub, font=fsub)
                draw_pill(
                    od2, sub, (W // 2, 1612),
                    bg=(255, 255, 255, int(235 * p_end)),
                    fg=MUTED + (int(255 * p_end),),
                    border=CARD_BORDER + (int(255 * p_end),),
                    font_size=22, pad_x=22, pad_y=9, anchor_center=True,
                )
                blend_alpha(frame, ov2, 1.0)

            writer.append_data(np.array(frame))
            if fi == int(4.8 * FPS):
                frame.save(PREVIEW_DIR / "part5_end.png")
    finally:
        writer.close()


# -----------------------------------------------------------------------------
# Concatenate Parts with Smooth 0.25s Crossfade
# -----------------------------------------------------------------------------
def concatenate_with_crossfade(part_paths: list[Path], out_path: Path, fade_sec: float = 0.25) -> None:
    print(f"[Concat] Building {out_path.name} ({W}x{H}) with {fade_sec}s crossfades...")
    fade_n = max(1, int(round(fade_sec * FPS)))
    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    try:
        prev_tail: list[np.ndarray] = []
        for pi, pp in enumerate(part_paths):
            reader = imageio.get_reader(str(pp))
            frames = [f for f in reader]
            reader.close()
            if pi == 0:
                for f in frames[:-fade_n]:
                    writer.append_data(f)
                prev_tail = frames[-fade_n:]
            else:
                for k in range(fade_n):
                    alpha = (k + 1) / (fade_n + 1)
                    blended = ((1.0 - alpha) * prev_tail[k].astype(np.float32) + alpha * frames[k].astype(np.float32)).astype(np.uint8)
                    writer.append_data(blended)
                if pi < len(part_paths) - 1:
                    for f in frames[fade_n:-fade_n]:
                        writer.append_data(f)
                    prev_tail = frames[-fade_n:]
                else:
                    for f in frames[fade_n:]:
                        writer.append_data(f)
    finally:
        writer.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Canvas: {W}x{H} @ {FPS}fps (ITB logo REMOVED)")
    print(f"Fonts:\n  Title: {GEORGIA_PATH}\n  Body : {JOST_REG_PATH}\n  Med  : {JOST_MED_PATH}\n  Bold : {JOST_BOLD_PATH}")

    sarl_planner = SARLPlanner(weights_path=str(ROOT_DIR / "Model-Pretrained" / "sarl_weights.pt"))

    ff6_mp4, ff6_ticks, ff6_meta = record_episode(
        "ff_6_seed0", num_humans=6, seed=0, planner_mode="force_field", A_rep=7.0, B_rep=0.6
    )
    ff10_s5_mp4, ff10_s5_ticks, ff10_s5_meta = record_episode(
        "ff_10_seed5", num_humans=10, seed=5, planner_mode="force_field", A_rep=7.0, B_rep=0.6
    )
    ff10_s4_mp4, ff10_s4_ticks, ff10_s4_meta = record_episode(
        "ff_10_seed4", num_humans=10, seed=4, planner_mode="force_field", A_rep=7.0, B_rep=0.6
    )
    sarl_mp4, sarl_ticks, sarl_meta = record_episode(
        "sarl_10_seed4", num_humans=10, seed=4, planner_mode="sarl", sarl_planner=sarl_planner
    )

    ff6_vid = VideoFrames(ff6_mp4)
    ff10_s5_vid = VideoFrames(ff10_s5_mp4)
    ff10_s4_vid = VideoFrames(ff10_s4_mp4)
    sarl_vid = VideoFrames(sarl_mp4)

    p1 = OUT_DIR / "part1_hook.mp4"
    p2 = OUT_DIR / "part2_force_field.mp4"
    p3 = OUT_DIR / "part3_sarl_math.mp4"
    p4 = OUT_DIR / "part4_comparison_demo.mp4"
    p5 = OUT_DIR / "part5_closing.mp4"
    full = OUT_DIR / "full_video_60s.mp4"

    render_part1_hook(sarl_vid, p1)
    render_part2_force_field(ff6_vid, ff6_ticks, ff6_meta, ff10_s5_vid, ff10_s5_ticks, ff10_s5_meta, p2)
    render_part3_sarl_math(sarl_ticks, sarl_meta, p3)
    render_part4_comparison_demo(ff10_s4_vid, ff10_s4_ticks, sarl_vid, sarl_ticks, p4)
    render_part5_closing(ff10_s4_ticks, sarl_ticks, sarl_meta, p5)

    concatenate_with_crossfade([p1, p2, p3, p4, p5], full, fade_sec=0.25)

    print("\n=== DONE: Vertical 1080x1920 Output Summary ===")
    for p in [p1, p2, p3, p4, p5, full]:
        rd = imageio.get_reader(str(p))
        meta = rd.get_meta_data()
        rd.close()
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p.name:28s} | {mb:5.2f} MB | {meta.get('duration', 0):5.2f}s | {meta.get('size')} @ {meta.get('fps')}fps")


if __name__ == "__main__":
    main()

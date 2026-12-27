"""Render Editorial SVG Figure 8 (`assets/fig_8_latentbench_robo_track2.png`) from `benchmarks/v24_robo_platonic_action_primary.json`.

Strictly matches the editorial Playwright + SVG + Hanken Grotesk design system of
`assets/fig_1..7_*.png` (920px pure `#FFFFFF` card @ 2x DPR, minimal text, generous whitespace,
large crisp typography, and LatentLab brand colors: `#1F9D55`, `#C96442`, `#1A73E8`, `#5F6368`):
  1. Top-Left  : Primary Score (70% Action + 30% Platonic stacked rounded bars, top 10 crisp rows)
  2. Top-Right : Line Chart #1 — Multi-Horizon Rollout R² (H = 1 -> 4, 5 hero curves + ±SE ribbons)
  3. Bot-Left  : Line Chart #2 — Domain-Shift Generalization (ID -> Visual -> Semantic/Causal, 5 curves)
  4. Bot-Right : Scatter Plot  — Action Dynamics vs. Zero-Shot GenSR (r = +0.64, minimal landmark labels)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
IN_JSON = ROOT / "benchmarks" / "v24_robo_platonic_action_primary.json"
OUT_PNG = ASSETS / "fig_8_latentbench_robo_track2.png"

# Exact LatentLab brand palette matching fig_1..fig_7
C_GREEN = "#1F9D55"
C_GREEN_SOFT = "#B7E4C7"
C_TERRA = "#C96442"
C_TERRA_SOFT = "#F5CBA7"
C_BLUE = "#1A73E8"
C_BLUE_SOFT = "#AECBFA"
C_TEAL = "#0E7490"
C_TEAL_SOFT = "#A5F3FC"
C_GRAY = "#5F6368"
C_GRAY_SOFT = "#DADCE0"
C_INK = "#202124"
C_MUTED = "#5F6368"
C_GRID = "#ECEFF1"


def _font_css() -> str:
    hg = (FONTS / "HankenGrotesk.ttf").resolve().as_uri()
    jbm = (FONTS / "JetBrainsMono.ttf").resolve().as_uri()
    return f"""
    @font-face {{
      font-family: 'Hanken Grotesk';
      src: url('{hg}') format('truetype');
      font-weight: 100 900;
      font-style: normal;
    }}
    @font-face {{
      font-family: 'JetBrains Mono';
      src: url('{jbm}') format('truetype');
      font-weight: 400 800;
      font-style: normal;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: #FFFFFF;
      color: #202124;
      font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
      -webkit-font-smoothing: antialiased;
    }}
    .viz-card {{
      width: 920px;
      background: #FFFFFF;
      padding: 20px 24px 18px 24px;
    }}
    .vh {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
    }}
    .vh h3 {{
      font-size: 20.5px;
      font-weight: 800;
      letter-spacing: -0.022em;
      color: #202124;
      line-height: 1.24;
    }}
    .pill {{
      background: #E8F0FE;
      color: #1967D2;
      font-size: 12px;
      font-weight: 700;
      padding: 5px 13px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .legend {{
      display: flex;
      flex-wrap: nowrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 12px;
      margin-bottom: 16px;
      padding: 8px 14px;
      background: #F8F9FA;
      border-radius: 8px;
      border: 1px solid #ECEFF1;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11.8px;
      font-weight: 600;
      color: #202124;
      white-space: nowrap;
    }}
    .sw {{
      width: 11px;
      height: 11px;
      border-radius: 3px;
      display: inline-block;
      flex-shrink: 0;
    }}
    svg {{
      display: block;
      width: 100%;
      height: auto;
      overflow: visible;
    }}
    .src-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-top: 1px solid #E2E6EA;
      margin-top: 14px;
      padding-top: 10px;
      font-size: 12px;
      color: #5F6368;
    }}
    .src-row b {{
      color: #202124;
      font-weight: 700;
    }}
    .cap {{
      margin-top: 7px;
      font-size: 12.2px;
      line-height: 1.48;
      color: #5F6368;
    }}
    """


def _rounded_right_bar(x0: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    ww = max(2.0, w)
    rr = min(r, ww / 2.0, h / 2.0)
    return (
        f"M{x0:.2f},{y:.2f} "
        f"H{x0 + ww - rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},{rr:.2f} "
        f"V{y + h - rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 -{rr:.2f},{rr:.2f} "
        f"H{x0:.2f} Z"
    )


def _fam_colors(row: Dict[str, Any]) -> Tuple[str, str]:
    sc = str(row["scope"])
    if sc == "jepa_pretrained":
        return (C_GREEN, C_GREEN_SOFT)
    if sc == "jepa_scratch_spec":
        return (C_TERRA, C_TERRA_SOFT)
    if sc == "jepa_scratch_gen":
        return (C_BLUE, C_BLUE_SOFT)
    if sc == "vlm_ref":
        return (C_TEAL, C_TEAL_SOFT)
    return (C_GRAY, C_GRAY_SOFT)


def _clean_label(key: str) -> str:
    return {
        "lewam_dinov2_steer": "LeWAM (DINOv2)",
        "dino_wm_cem": "DINO-WM *",
        "jam_small_wam": "JAM-Small (#2)",
        "latentlab_hacali_wm": "LatentLab *",
        "vjepa2_ac_cem": "V-JEPA 2-AC *",
        "lewam_scratch_steer": "LeWAM-Scratch",
        "flow_diffusion_bc": "Flow-Diff [BC]",
        "gramreg_lewm_cem": "GramReg * (#3)",
        "wae_jepa_mem_steer": "WAE (#4)",
        "lewm_sigreg_cem": "LeWM *",
        "qwen35_vla_bc": "Qwen3.5 [VLM]",
        "vanilla_jepa_cem": "Vanilla JEPA",
    }.get(key, key)


def build_fig8_html(data: Dict[str, Any]) -> str:
    rows: List[Dict[str, Any]] = data["leaderboard"]
    by_key = {r["key"]: r for r in rows}

    # Layout constants for clean 2x2 editorial grid inside 872px SVG width
    svg_w = 872.0
    svg_h = 626.0
    parts: List[str] = []

    # =========================================================================
    # PANEL 1 (Top-Left, x: 0..420, y: 0..308): Action-First Primary Score
    # =========================================================================
    parts.append('<text x="0" y="16" font-size="14.2" font-weight="800" fill="#202124">1. Action-First Primary Score</text>')
    parts.append('<text x="0" y="33" font-size="10.8" fill="#5F6368">Dark = 70% Action &amp; Dynamics · Light = 30% Platonic</text>')

    # 10 clean, representative rows (zero clutter, generous 25px spacing)
    bar_keys = [
        "lewam_dinov2_steer",
        "dino_wm_cem",
        "jam_small_wam",
        "latentlab_hacali_wm",
        "vjepa2_ac_cem",
        "lewam_scratch_steer",
        "flow_diffusion_bc",
        "gramreg_lewm_cem",
        "wae_jepa_mem_steer",
        "qwen35_vla_bc",
    ]
    bar_rows = sorted([by_key[k] for k in bar_keys], key=lambda r: float(r["primary_score"]), reverse=True)

    bx0 = 122.0
    bmax_w = 256.0
    bmax_v = 60.0
    by0 = 48.0
    row_h = 24.8
    bar_h = 15.2
    b_bot = by0 + len(bar_rows) * row_h

    # Subtle vertical gridlines (0, 20, 40, 60)
    for tk in (0, 20, 40, 60):
        gx = bx0 + (tk / bmax_v) * bmax_w
        st = "#DADCE0" if tk == 0 else C_GRID
        parts.append(f'<line x1="{gx:.1f}" y1="{by0 - 3:.1f}" x2="{gx:.1f}" y2="{b_bot - 4:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{b_bot + 10:.1f}" text-anchor="middle" font-size="10" fill="#5F6368">{tk}</text>')

    # Best BC reference dashed line
    bc_v = float(by_key["flow_diffusion_bc"]["primary_score"])
    bc_x = bx0 + (bc_v / bmax_v) * bmax_w
    parts.append(f'<line x1="{bc_x:.1f}" y1="{by0 - 4:.1f}" x2="{bc_x:.1f}" y2="{b_bot - 4:.1f}" stroke="#80868B" stroke-width="1.1" stroke-dasharray="3,3"/>')

    for i, r in enumerate(bar_rows):
        y = by0 + i * row_h
        c_act, c_plt = _fam_colors(r)
        is_ref = r["scope"] in ("baseline_ref", "vlm_ref")
        a_w = (float(r["action_component"]) / bmax_v) * bmax_w
        p_w = (float(r["platonic_component"]) / bmax_v) * bmax_w
        tot = float(r["primary_score"])

        fw = "800" if i < 4 else ("500" if is_ref else "600")
        lbl_col = C_MUTED if is_ref else C_INK
        fstyle = ' font-style="italic"' if is_ref else ""
        parts.append(
            f'<text x="{bx0 - 8:.1f}" y="{y + 11.4:.1f}" text-anchor="end" font-size="11" font-weight="{fw}" fill="{lbl_col}"{fstyle}>{_clean_label(r["key"])}</text>'
        )
        # Light full rounded bar (total), then dark left action bar on top!
        parts.append(f'<path d="{_rounded_right_bar(bx0, y, a_w + p_w, bar_h, r=3.8)}" fill="{c_plt}"/>')
        parts.append(f'<rect x="{bx0:.1f}" y="{y:.1f}" width="{max(2.0, a_w):.1f}" height="{bar_h:.1f}" fill="{c_act}"/>')
        # Subtle white divider between Action and Platonic
        parts.append(f'<line x1="{bx0 + a_w:.1f}" y1="{y:.1f}" x2="{bx0 + a_w:.1f}" y2="{y + bar_h:.1f}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(
            f'<text x="{bx0 + a_w + p_w + 6:.1f}" y="{y + 11.6:.1f}" font-size="11" font-weight="800" '
            f'fill="{C_MUTED if is_ref else c_act}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3.2" stroke-linejoin="round">{tot:.1f}</text>'
        )

    # =========================================================================
    # PANEL 2 (Top-Right, x: 454..872, y: 0..308): LINE CHART #1 — H=1..4 Rollout R²
    # =========================================================================
    parts.append('<text x="454" y="16" font-size="14.2" font-weight="800" fill="#202124">2. Multi-Horizon Rollout R² (H = 1 → 4)</text>')
    parts.append('<text x="454" y="33" font-size="10.8" fill="#5F6368">Held-out 3D physical state decoding · Mean ± 1 SE</text>')

    p2_x0, p2_x1 = 488.0, 754.0
    p2_y0, p2_y1 = 52.0, 290.0
    p2_ymax = 40.0

    def _p2x(h: int) -> float:
        return p2_x0 + ((h - 1) / 3.0) * (p2_x1 - p2_x0)

    def _p2y(val: float) -> float:
        return p2_y1 - (max(0.0, min(p2_ymax, val)) / p2_ymax) * (p2_y1 - p2_y0)

    for yv in (0, 10, 20, 30, 40):
        yy = _p2y(float(yv))
        st = "#DADCE0" if yv == 0 else C_GRID
        parts.append(f'<line x1="{p2_x0:.1f}" y1="{yy:.1f}" x2="{p2_x1:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'<text x="{p2_x0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="10.2" fill="#5F6368">{yv}%</text>')

    for h in (1, 2, 3, 4):
        xx = _p2x(h)
        parts.append(f'<text x="{xx:.1f}" y="{p2_y1 + 16:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#5F6368">H = {h}</text>')

    # Strictly 5 hero curves -> ultra-clean, zero clutter!
    h_curves = [
        ("lewam_dinov2_steer", "LeWAM", C_GREEN, "", 2.8, 18.8),
        ("jam_small_wam", "JAM-Small", "#0D9488", "", 2.2, 14.3),
        ("vjepa2_ac_cem", "V-JEPA 2 *", "#60A5FA", "5,3.5", 2.0, 9.8),
        ("latentlab_hacali_wm", "LatentLab *", C_BLUE, "", 2.1, 5.5),
        ("vanilla_jepa_cem", "Vanilla", "#9AA0A6", "2.5,3", 1.8, 0.8),
    ]
    for key, lbl, col, dash, sw, y_lbl_val in h_curves:
        r = by_key[key]
        ys = [float(v) for v in r["rollout_r2_curve"]]
        ses = [float(v) / np.sqrt(3.0) for v in r["rollout_r2_curve_std"]]
        # Soft ±1 SE ribbon
        top_pts = " ".join(f"{_p2x(h):.1f},{_p2y(ys[h - 1] + ses[h - 1]):.1f}" for h in (1, 2, 3, 4))
        bot_pts = " ".join(f"{_p2x(h):.1f},{_p2y(max(0.0, ys[h - 1] - ses[h - 1])):.1f}" for h in (4, 3, 2, 1))
        parts.append(f'<polygon points="{top_pts} {bot_pts}" fill="{col}" fill-opacity="0.11"/>')
        # Crisp line
        line_pts = " ".join(f"{_p2x(h):.1f},{_p2y(ys[h - 1]):.1f}" for h in (1, 2, 3, 4))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{line_pts}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{da}/>')
        # White-ringed dots
        for h in (1, 2, 3, 4):
            parts.append(f'<circle cx="{_p2x(h):.1f}" cy="{_p2y(ys[h - 1]):.1f}" r="4.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.6"/>')
        # Clean end-of-line label (no crowding!)
        yl = _p2y(y_lbl_val)
        ye = _p2y(ys[-1])
        parts.append(f'<line x1="{p2_x1 + 5:.1f}" y1="{ye:.1f}" x2="{p2_x1 + 14:.1f}" y2="{yl:.1f}" stroke="{col}" stroke-width="1" stroke-opacity="0.5"/>')
        parts.append(
            f'<text x="{p2_x1 + 18:.1f}" y="{yl + 3.8:.1f}" font-size="10.8" font-weight="{"800" if key == "lewam_dinov2_steer" else "700"}" fill="{col}">{lbl} {ys[-1]:.1f}%</text>'
        )

    # Subtle horizontal row divider between Top & Bottom rows
    parts.append('<line x1="0" y1="324" x2="872" y2="324" stroke="#ECEFF1" stroke-width="1"/>')

    # =========================================================================
    # PANEL 3 (Bottom-Left, x: 0..420, y: 342..620): LINE CHART #2 — Domain Shift
    # =========================================================================
    parts.append('<text x="0" y="358" font-size="14.2" font-weight="800" fill="#202124">3. Action SR Under Domain Shift</text>')
    parts.append('<text x="0" y="375" font-size="10.8" fill="#5F6368">BC drops to 0% on semantic &amp; causal shift; WAMs retain control</text>')

    p3_x0, p3_x1 = 36.0, 296.0
    p3_y0, p3_y1 = 394.0, 594.0
    p3_ymax = 90.0

    def _p3x(idx: int) -> float:
        return p3_x0 + (idx / 2.0) * (p3_x1 - p3_x0)

    def _p3y(val: float) -> float:
        return p3_y1 - (max(0.0, min(p3_ymax, val)) / p3_ymax) * (p3_y1 - p3_y0)

    for yv in (0, 30, 60, 90):
        yy = _p3y(float(yv))
        st = "#DADCE0" if yv == 0 else C_GRID
        parts.append(f'<line x1="{p3_x0:.1f}" y1="{yy:.1f}" x2="{p3_x1:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'<text x="{p3_x0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="10.2" fill="#5F6368">{yv}%</text>')

    stage_lbls = [("In-Domain", 0), ("Visual Shift", 1), ("Sem. & Causal", 2)]
    for sl, si in stage_lbls:
        parts.append(f'<text x="{_p3x(si):.1f}" y="{p3_y1 + 17:.1f}" text-anchor="middle" font-size="10.6" font-weight="600" fill="#5F6368">{sl}</text>')

    # Strictly 5 hero curves!
    s_curves = [
        ("lewam_dinov2_steer", "LeWAM", C_GREEN, "", 2.9, 36.5),
        ("latentlab_hacali_wm", "LatentLab *", C_BLUE, "", 2.2, 26.5),
        ("lewam_scratch_steer", "LeWAM-Scr", C_TERRA, "", 2.1, 18.0),
        ("vjepa2_ac_cem", "V-JEPA 2 *", "#60A5FA", "5,3.5", 2.0, 9.5),
        ("flow_diffusion_bc", "BC Ref", C_GRAY, "3,3", 2.2, 0.5),
    ]
    for key, lbl, col, dash, sw, y_lbl_val in s_curves:
        sh = by_key[key]["shift_curve"]
        ys = [float(sh["id"]), float(sh["visual_shift"]), float(sh["semantic_causal"])]
        pts = " ".join(f"{_p3x(i):.1f},{_p3y(ys[i]):.1f}" for i in (0, 1, 2))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{da}/>')
        for i in (0, 1, 2):
            parts.append(f'<circle cx="{_p3x(i):.1f}" cy="{_p3y(ys[i]):.1f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.6"/>')
        yl = _p3y(y_lbl_val)
        ye = _p3y(ys[-1])
        parts.append(f'<line x1="{p3_x1 + 5:.1f}" y1="{ye:.1f}" x2="{p3_x1 + 14:.1f}" y2="{yl:.1f}" stroke="{col}" stroke-width="1" stroke-opacity="0.5"/>')
        parts.append(
            f'<text x="{p3_x1 + 18:.1f}" y="{yl + 3.8:.1f}" font-size="10.8" font-weight="{"800" if key in ("lewam_dinov2_steer", "flow_diffusion_bc") else "700"}" fill="{col}">{lbl} {ys[-1]:.0f}%</text>'
        )

    # =========================================================================
    # PANEL 4 (Bottom-Right, x: 454..872, y: 342..620): SCATTER PLOT (r = +0.64)
    # =========================================================================
    jepa_rows = [r for r in rows if r["is_jepa_family"]]
    xs = np.array([float(r["action_dyn"]) for r in jepa_rows])
    ys = np.array([float(r["gen_sr"]) for r in jepa_rows])
    r_val = float(np.corrcoef(xs, ys)[0, 1])

    parts.append(f'<text x="454" y="358" font-size="14.2" font-weight="800" fill="#202124">4. Dynamics vs. Zero-Shot GenSR (r = +{r_val:.2f})</text>')
    parts.append('<text x="454" y="375" font-size="10.8" fill="#5F6368">13 JEPA/WAM models · Dot size = Platonic visual alignment</text>')

    p4_x0, p4_x1 = 488.0, 864.0
    p4_y0, p4_y1 = 394.0, 594.0
    p4_xmin, p4_xmax = 12.0, 56.0
    p4_ymin, p4_ymax = 0.0, 48.0

    def _p4x(v: float) -> float:
        return p4_x0 + ((v - p4_xmin) / (p4_xmax - p4_xmin)) * (p4_x1 - p4_x0)

    def _p4y(v: float) -> float:
        return p4_y1 - ((v - p4_ymin) / (p4_ymax - p4_ymin)) * (p4_y1 - p4_y0)

    for yv in (0, 15, 30, 45):
        yy = _p4y(float(yv))
        st = "#DADCE0" if yv == 0 else C_GRID
        parts.append(f'<line x1="{p4_x0:.1f}" y1="{yy:.1f}" x2="{p4_x1:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'<text x="{p4_x0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="10.2" fill="#5F6368">{yv}%</text>')

    for xv in (15, 30, 45):
        xx = _p4x(float(xv))
        parts.append(f'<line x1="{xx:.1f}" y1="{p4_y0:.1f}" x2="{xx:.1f}" y2="{p4_y1:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{p4_y1 + 17:.1f}" text-anchor="middle" font-size="10.4" fill="#5F6368">{xv}</text>')
    parts.append(f'<text x="{(p4_x0 + p4_x1) / 2:.1f}" y="{p4_y1 + 31:.1f}" text-anchor="middle" font-size="10.4" fill="#5F6368">Action Dynamics Score (Rollout R² + Surprise)</text>')

    # Smooth OLS line + soft 95% confidence band
    slope, intercept = np.polyfit(xs, ys, 1)
    xg = np.linspace(14.0, 53.5, 40)
    yg = slope * xg + intercept
    yfit = slope * xs + intercept
    s_err = float(np.sqrt(np.sum((ys - yfit) ** 2) / max(1, len(xs) - 2)))
    ci = 1.96 * s_err * np.sqrt(1.0 / len(xs) + ((xg - xs.mean()) ** 2) / np.sum((xs - xs.mean()) ** 2))
    ci_top = " ".join(f"{_p4x(x):.1f},{_p4y(min(p4_ymax, y + c)):.1f}" for x, y, c in zip(xg, yg, ci))
    ci_bot = " ".join(f"{_p4x(x):.1f},{_p4y(max(p4_ymin, y - c)):.1f}" for x, y, c in reversed(list(zip(xg, yg, ci))))
    parts.append(f'<polygon points="{ci_top} {ci_bot}" fill="{C_GREEN}" fill-opacity="0.09"/>')
    parts.append(
        f'<line x1="{_p4x(14.0):.1f}" y1="{_p4y(max(0.0, slope * 14.0 + intercept)):.1f}" '
        f'x2="{_p4x(53.5):.1f}" y2="{_p4y(min(p4_ymax, slope * 53.5 + intercept)):.1f}" '
        f'stroke="{C_GREEN}" stroke-width="1.8" stroke-dasharray="5,4" stroke-opacity="0.8"/>'
    )

    # All 13 JEPA/WAM dots (clean white halos, size = Platonic visual alignment)
    for r in jepa_rows:
        col, _ = _fam_colors(r)
        cx = _p4x(float(r["action_dyn"]))
        cy = _p4y(float(r["gen_sr"]))
        rad = 4.6 + max(0.0, float(r["platonic_sem_vis"]) - 32.0) * 0.24
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.8" fill-opacity="0.93"/>')

    # Strictly 6 landmark labels ONLY -> clean, spacious, zero crowding!
    landmarks = [
        ("lewam_dinov2_steer", "LeWAM", -10, -2, "end"),
        ("dino_wm_cem", "DINO-WM *", -10, 4, "end"),
        ("jam_small_wam", "JAM-Small", 0, -14, "middle"),
        ("latentlab_hacali_wm", "LatentLab *", 0, -13, "middle"),
        ("vjepa2_ac_cem", "V-JEPA 2 *", 0, 17, "middle"),
        ("vanilla_jepa_cem", "Vanilla", 10, 3, "start"),
    ]
    for k, lbl, dx, dy, anchor in landmarks:
        r = by_key[k]
        col, _ = _fam_colors(r)
        cx = _p4x(float(r["action_dyn"]))
        cy = _p4y(float(r["gen_sr"]))
        fw = "800" if k in ("lewam_dinov2_steer", "dino_wm_cem", "latentlab_hacali_wm") else "700"
        parts.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" font-size="10.8" font-weight="{fw}" fill="{col}">{lbl}</text>')

    svg_html = f'<svg viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head><body>
  <div class="viz-card" id="card">
    <div class="vh">
      <h3>LatentBench-Robo Primary: Action-First Generalization</h3>
      <span class="pill">Primary · Pure 3D (P1–P6) · 3 Seeds</span>
    </div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:{C_GREEN}"></span>Pretrained WAM / JEPA</span>
      <span class="li"><span class="sw" style="background:{C_TERRA}"></span>Scratch WAM (LeWAM / GramReg / WAE)</span>
      <span class="li"><span class="sw" style="background:{C_BLUE}"></span>Scratch JEPA * (LatentLab / LeWM)</span>
      <span class="li"><span class="sw" style="background:{C_GRAY}"></span>BC &amp; VLM Reference Lines</span>
    </div>
    {svg_html}
    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v24_robo_platonic_action_primary.json · 20 Models × 3 Seeds</span>
    </div>
    <p class="cap">
      Figure 8 (Primary: Action-First Representation &amp; Generalization, arXiv:2405.07987). Evaluated on pure-3D MuJoCo (P1–P6) under locked H=4 planning without VLM tokenizers for vision JEPAs; LeWAM (DINOv2) leads overall (53.5), while reactive BC drops to 0% on semantic and causal shift.
    </p>
  </div>
</body></html>"""


def render_chart() -> Path:
    data = json.loads(IN_JSON.read_text())
    html = build_fig8_html(data)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 980, "height": 900}, device_scale_factor=2)
        page.set_content(html, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.locator("#card").screenshot(path=str(OUT_PNG))
        browser.close()
    print(f"[Rendered Editorial SVG Figure 8] -> {OUT_PNG}")
    return OUT_PNG


if __name__ == "__main__":
    render_chart()

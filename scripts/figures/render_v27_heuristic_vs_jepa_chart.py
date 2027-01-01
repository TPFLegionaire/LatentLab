"""Render Editorial Figure 9 (`assets/fig_9_heuristic_vs_jepa_both_tracks.png`).

Strictly follows the exact `fig_7_latentbench_robo_v2.png` & `fig_8_latentbench_robo_track2.png`
editorial design system (920px pure `#FFFFFF` `.viz-card` @ 2x DPR, Hanken Grotesk + JetBrains Mono,
top-right blue pill badge, `#F8F9FA` legend strip, right-rounded bars, clean `.src-row` + `.cap`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
OUT_PNG = ASSETS / "fig_9_heuristic_vs_jepa_both_tracks.png"

C_CODE = "#0E7490"
C_CODE_SOFT = "#A5F3FC"
C_GREEN = "#1F9D55"
C_GREEN_SOFT = "#B7E4C7"
C_TERRA = "#C96442"
C_TERRA_SOFT = "#F5CBA7"
C_BLUE = "#1A73E8"
C_BLUE_SOFT = "#AECBFA"
C_GRAY = "#5F6368"
C_GRAY_SOFT = "#DADCE0"
C_INK = "#202124"
C_MUTED = "#5F6368"
C_GRID = "#E8EAED"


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
      font-size: 12.2px;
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
      gap: 10px;
      margin-top: 12px;
      margin-bottom: 16px;
      padding: 8px 12px;
      background: #F8F9FA;
      border-radius: 8px;
      border: 1px solid #ECEFF1;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11.4px;
      font-weight: 600;
      color: #202124;
      white-space: nowrap;
    }}
    .sw {{
      width: 10.5px;
      height: 10.5px;
      border-radius: 3px;
      display: inline-block;
      flex-shrink: 0;
    }}
    .grid2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px 26px;
    }}
    .panel-h {{
      font-size: 14px;
      font-weight: 800;
      color: #202124;
      letter-spacing: -0.012em;
    }}
    .panel-sub {{
      font-size: 11.3px;
      color: #5F6368;
      margin-top: 2px;
      margin-bottom: 8px;
    }}
    svg {{
      display: block;
      width: 100%;
      height: auto;
      overflow: visible;
      font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    .mono {{
      font-family: 'JetBrains Mono', monospace;
    }}
    .src-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-top: 1px solid #E2E6EA;
      margin-top: 16px;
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


def _rbar(x0: float, y: float, w: float, h: float, r: float = 4.0) -> str:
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


def _palette(kind: str) -> Tuple[str, str]:
    if kind == "code":
        return C_CODE, C_CODE_SOFT
    if kind == "pt":
        return C_GREEN, C_GREEN_SOFT
    if kind == "wam":
        return C_TERRA, C_TERRA_SOFT
    if kind == "jepa":
        return C_BLUE, C_BLUE_SOFT
    return C_GRAY, C_GRAY_SOFT


def _load_data() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    t1_h = json.loads((ROOT / "benchmarks" / "v27_robo_track1_heuristic_code_policy.json").read_text())["summary"][
        "heuristic_code_policy"
    ]
    t2_h = json.loads((ROOT / "benchmarks" / "v27_robo_track2_heuristic_code_policy.json").read_text())["summary"][
        "heuristic_code_policy"
    ]
    v24 = json.loads((ROOT / "benchmarks" / "v24_robo_platonic_action_primary.json").read_text())["leaderboard"]
    v24_map = {r["key"]: r for r in v24}

    t1 = [
        {"name": "WAE (PR #4)", "sr": 79.5, "hard": 65.0, "ood": 67.1, "lat": "9.5ms", "kind": "wam"},
        {
            "name": "Heuristic Code (0-Demo)",
            "sr": float(t1_h["weighted_sr_45_55"]),
            "hard": float(t1_h["hard_sr"]),
            "ood": float(t1_h["ood_sr"]),
            "lat": f"{float(t1_h['latency_ms']):.2f}ms",
            "kind": "code",
        },
        {"name": "JAM-Small (PR #2)", "sr": 68.6, "hard": 63.9, "ood": 59.2, "lat": "21.8ms", "kind": "pt"},
        {"name": "GramReg-WAM (PR #3)", "sr": 52.7, "hard": 50.0, "ood": 44.2, "lat": "7.0ms", "kind": "wam"},
        {"name": "LeWAM (+Steer)", "sr": 45.2, "hard": 34.4, "ood": 37.9, "lat": "6.3ms", "kind": "wam"},
        {"name": "Flow-Diffusion [BC]", "sr": 43.9, "hard": 36.7, "ood": 33.3, "lat": "2.9ms", "kind": "ref"},
        {"name": "DINO-WM * (DINOv2)", "sr": 40.3, "hard": 18.3, "ood": 33.3, "lat": "6.9ms", "kind": "pt"},
        {"name": "LeWM * (SIGReg)", "sr": 34.8, "hard": 28.3, "ood": 32.5, "lat": "2.0ms", "kind": "jepa"},
        {"name": "LatentLab HA-CALI *", "sr": 25.4, "hard": 13.9, "ood": 24.6, "lat": "2.5ms", "kind": "jepa"},
    ]

    def _t2(key: str, label: str, kind: str) -> Dict[str, Any]:
        r = v24_map[key]
        ctrl = round(0.40 * float(r["gen_sr"]) + 0.15 * float(r["id_sr"]), 2)
        wm = round(float(r["primary_score"]) - ctrl, 2)
        sc = r["shift_curve"]
        return {
            "name": label,
            "primary": float(r["primary_score"]),
            "ctrl": ctrl,
            "wm": wm,
            "id": float(sc["id"]),
            "vis": float(sc["visual_shift"]),
            "sem": float(sc["semantic_causal"]),
            "kind": kind,
        }

    t2 = [
        _t2("lewam_dinov2_steer", "LeWAM (DINOv2)", "pt"),
        {
            "name": "Heuristic Code (0-Demo)",
            "primary": float(t2_h["primary_score_mean"]),
            "ctrl": float(t2_h["primary_score_mean"]),
            "wm": 0.0,
            "id": float(t2_h["id_sr_mean"]),
            "vis": float(t2_h["vis_shift_sr_mean"]),
            "sem": float(t2_h["sem_causal_sr_mean"]),
            "kind": "code",
        },
        _t2("dino_wm_cem", "DINO-WM *", "pt"),
        _t2("jam_small_wam", "JAM-Small (#2)", "pt"),
        _t2("latentlab_hacali_wm", "LatentLab *", "jepa"),
        _t2("vjepa2_ac_cem", "V-JEPA 2-AC *", "pt"),
        _t2("lewam_scratch_steer", "LeWAM-Scratch", "wam"),
        _t2("flow_diffusion_bc", "Flow-Diff [BC]", "ref"),
        _t2("qwen35_vla_bc", "Qwen3.5 [VLM]", "ref"),
    ]

    def _sc_pts(key: str) -> List[float]:
        sc = v24_map[key]["shift_curve"]
        return [float(sc["id"]), float(sc["visual_shift"]), float(sc["semantic_causal"])]

    shift_curves = [
        {
            "label": "Heuristic Code 100%",
            "pts": [float(t2_h["id_sr_mean"]), float(t2_h["vis_shift_sr_mean"]), float(t2_h["sem_causal_sr_mean"])],
            "color": C_CODE,
            "dash": False,
        },
        {
            "label": f"LeWAM {v24_map['lewam_dinov2_steer']['shift_curve']['semantic_causal']:.0f}%",
            "pts": _sc_pts("lewam_dinov2_steer"),
            "color": C_GREEN,
            "dash": False,
        },
        {
            "label": f"LatentLab * {v24_map['latentlab_hacali_wm']['shift_curve']['semantic_causal']:.0f}%",
            "pts": _sc_pts("latentlab_hacali_wm"),
            "color": C_BLUE,
            "dash": False,
        },
        {
            "label": f"LeWAM-Scr {v24_map['lewam_scratch_steer']['shift_curve']['semantic_causal']:.0f}%",
            "pts": _sc_pts("lewam_scratch_steer"),
            "color": C_TERRA,
            "dash": False,
        },
        {
            "label": "BC Ref 0%",
            "pts": _sc_pts("flow_diffusion_bc"),
            "color": C_GRAY,
            "dash": True,
        },
    ]
    return t1, t2, shift_curves


def _svg_panel1(t1: List[Dict[str, Any]]) -> str:
    W, H = 420, 248
    x0, bw = 148, 178
    rh, bh = 24.5, 15.5
    out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for tk in (0, 25, 50, 75, 100):
        tx = x0 + bw * (tk / 100.0)
        out.append(f'<line x1="{tx:.1f}" y1="0" x2="{tx:.1f}" y2="{len(t1) * rh - 2:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{tx:.1f}" y="{len(t1) * rh + 14:.1f}" text-anchor="middle" font-size="9.5" fill="{C_MUTED}">{tk}%</text>')

    for i, r in enumerate(t1):
        y = i * rh + 3
        col, _ = _palette(r["kind"])
        is_code = r["kind"] == "code"
        is_ref = r["kind"] == "ref"
        out.append(
            f'<text x="{x0 - 8}" y="{y + 11.5:.1f}" text-anchor="end" font-size="10.8" '
            f'font-weight="{"800" if is_code else "600"}" font-style="{"italic" if is_ref else "normal"}" '
            f'fill="{C_CODE if is_code else C_INK}">{r["name"]}</text>'
        )
        w = bw * (r["sr"] / 100.0)
        out.append(f'<path d="{_rbar(x0, y, w, bh)}" fill="{col}"/>')
        out.append(
            f'<text x="{x0 + w + 6:.1f}" y="{y + 11.5:.1f}" font-size="10.4" font-weight="700" fill="{col}">{r["sr"]:.1f}%</text>'
        )
        out.append(
            f'<text x="{W - 2}" y="{y + 11.5:.1f}" text-anchor="end" class="mono" font-size="9.5" '
            f'font-weight="{"700" if is_code else "400"}" fill="{C_CODE if is_code else C_MUTED}">{r["lat"]}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def _svg_panel2(t1: List[Dict[str, Any]]) -> str:
    W, H = 420, 248
    x0, bw = 148, 210
    rh = 24.5
    out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for tk in (0, 25, 50, 75, 100):
        tx = x0 + bw * (tk / 100.0)
        out.append(f'<line x1="{tx:.1f}" y1="0" x2="{tx:.1f}" y2="{len(t1) * rh - 2:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{tx:.1f}" y="{len(t1) * rh + 14:.1f}" text-anchor="middle" font-size="9.5" fill="{C_MUTED}">{tk}%</text>')

    for i, r in enumerate(t1):
        y = i * rh + 2.5
        col, soft = _palette(r["kind"])
        is_code = r["kind"] == "code"
        is_ref = r["kind"] == "ref"
        out.append(
            f'<text x="{x0 - 8}" y="{y + 12:.1f}" text-anchor="end" font-size="10.8" '
            f'font-weight="{"800" if is_code else "600"}" font-style="{"italic" if is_ref else "normal"}" '
            f'fill="{C_CODE if is_code else C_INK}">{r["name"]}</text>'
        )
        # Paired slim bars: top = Hard-5T (dark), bottom = OOD (soft)
        wh = bw * (r["hard"] / 100.0)
        wo = bw * (r["ood"] / 100.0)
        out.append(f'<path d="{_rbar(x0, y, wh, 7.5, 3.0)}" fill="{col}"/>')
        out.append(f'<path d="{_rbar(x0, y + 9.0, wo, 7.5, 3.0)}" fill="{soft}"/>')
        mx = max(wh, wo)
        out.append(
            f'<text x="{x0 + mx + 6:.1f}" y="{y + 12:.1f}" font-size="9.8" font-weight="700" fill="{col}">'
            f'{r["hard"]:.0f}/{r["ood"]:.0f}%</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def _svg_panel3(t2: List[Dict[str, Any]]) -> str:
    W, H = 420, 248
    x0, bw = 148, 224
    max_s = 65.0
    rh, bh = 24.5, 15.5
    out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for tk in (0, 20, 40, 55, 65):
        tx = x0 + bw * (tk / max_s)
        is_c = tk == 55
        dash = 'stroke-dasharray="3.5,3"' if is_c else ""
        out.append(
            f'<line x1="{tx:.1f}" y1="0" x2="{tx:.1f}" y2="{len(t2) * rh - 2:.1f}" '
            f'stroke="{C_CODE if is_c else C_GRID}" stroke-width="{1.2 if is_c else 1}" {dash}/>'
        )
        out.append(
            f'<text x="{tx:.1f}" y="{len(t2) * rh + 14:.1f}" text-anchor="middle" font-size="9.5" '
            f'font-weight="{"700" if is_c else "400"}" fill="{C_CODE if is_c else C_MUTED}">{tk}{"*" if is_c else ""}</text>'
        )

    for i, r in enumerate(t2):
        y = i * rh + 3
        col, soft = _palette(r["kind"])
        is_code = r["kind"] == "code"
        is_ref = r["kind"] == "ref"
        out.append(
            f'<text x="{x0 - 8}" y="{y + 11.5:.1f}" text-anchor="end" font-size="10.8" '
            f'font-weight="{"800" if is_code else "600"}" font-style="{"italic" if is_ref else "normal"}" '
            f'fill="{C_CODE if is_code else C_INK}">{r["name"]}</text>'
        )
        wc = bw * (r["ctrl"] / max_s)
        wwm = bw * (r["wm"] / max_s)
        if is_code:
            out.append(f'<path d="{_rbar(x0, y, wc, bh)}" fill="{col}"/>')
            out.append(
                f'<rect x="{x0 + wc + 3:.1f}" y="{y + 0.5:.1f}" width="38" height="{bh - 1:.1f}" rx="3.5" '
                f'fill="#FFFFFF" stroke="{C_MUTED}" stroke-width="1" stroke-dasharray="2.5,2"/>'
            )
            out.append(
                f'<text x="{x0 + wc + 22:.1f}" y="{y + 11.3:.1f}" text-anchor="middle" class="mono" '
                f'font-size="8.6" font-weight="700" fill="{C_MUTED}">N/A</text>'
            )
            out.append(
                f'<text x="{x0 + wc + 46:.1f}" y="{y + 11.5:.1f}" font-size="10.4" font-weight="800" fill="{col}">{r["primary"]:.1f}</text>'
            )
        else:
            out.append(f'<rect x="{x0:.2f}" y="{y:.2f}" width="{wc:.2f}" height="{bh:.2f}" fill="{col}"/>')
            out.append(f'<path d="{_rbar(x0 + wc + 1.0, y, wwm, bh)}" fill="{soft}"/>')
            out.append(
                f'<text x="{x0 + wc + wwm + 7:.1f}" y="{y + 11.5:.1f}" font-size="10.4" font-weight="700" '
                f'fill="{col}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3.5">{r["primary"]:.1f}</text>'
            )
    out.append("</svg>")
    return "\n".join(out)


def _svg_panel4(curves: List[Dict[str, Any]]) -> str:
    W, H = 420, 248
    x_l, x_r = 36, 305
    y_t, y_b = 14, 212
    xs = [x_l, 0.5 * (x_l + x_r), x_r]
    labels = ["In-Domain", "Visual Shift", "Sem. & Causal"]

    def _y(v: float) -> float:
        return y_b - (v / 100.0) * (y_b - y_t)

    out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for tk in (0, 25, 50, 75, 100):
        yy = _y(tk)
        out.append(f'<line x1="{x_l}" y1="{yy:.1f}" x2="{x_r}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{C_MUTED}">{tk}%</text>')
    for x, lb in zip(xs, labels):
        out.append(f'<text x="{x:.1f}" y="{y_b + 18:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="{C_INK}">{lb}</text>')

    # Slight vertical nudges for right-end labels to guarantee zero overlap
    y_nudges = {0: 3.5, 1: -1.5, 2: 7.5, 3: 10.5, 4: 3.5}
    for idx, c in enumerate(curves):
        pts_str = " ".join(f"{x:.1f},{_y(v):.1f}" for x, v in zip(xs, c["pts"]))
        dash = 'stroke-dasharray="4.5,3.5"' if c["dash"] else ""
        sw = 2.8 if idx == 0 else 2.2
        out.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{c["color"]}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round" {dash}/>'
        )
        for x, v in zip(xs, c["pts"]):
            out.append(
                f'<circle cx="{x:.1f}" cy="{_y(v):.1f}" r="{4.2 if idx == 0 else 3.5}" '
                f'fill="{c["color"]}" stroke="#FFFFFF" stroke-width="1.3"/>'
            )
        end_y = _y(c["pts"][-1]) + y_nudges.get(idx, 3.5)
        out.append(
            f'<text x="{x_r + 8:.1f}" y="{end_y:.1f}" font-size="10.2" font-weight="{"800" if idx == 0 else "700"}" '
            f'fill="{c["color"]}">{c["label"]}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    t1, t2, curves = _load_data()
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>{_font_css()}</style></head>
<body>
  <div class="viz-card">
    <div class="vh">
      <h3>LatentBench-Robo: Heuristic Code-Policy vs. JEPA &amp; WAMs</h3>
      <div class="pill">Track 1 &amp; Track 2 · 3 Seeds</div>
    </div>
    <div class="legend">
      <div class="li"><span class="sw" style="background:{C_CODE}"></span>Code-Policy (0-Demo · CPU)</div>
      <div class="li"><span class="sw" style="background:{C_GREEN}"></span>Pretrained WAM / JEPA</div>
      <div class="li"><span class="sw" style="background:{C_TERRA}"></span>Scratch WAM (WAE / GramReg)</div>
      <div class="li"><span class="sw" style="background:{C_BLUE}"></span>Scratch JEPA * (LatentLab / LeWM)</div>
      <div class="li"><span class="sw" style="background:{C_GRAY}"></span>BC / VLM Ref</div>
    </div>

    <div class="grid2">
      <div>
        <div class="panel-h">1. Track 1: 10-Task Closed-Loop SR Acc (%)</div>
        <div class="panel-sub">45% Simple + 55% Hard · 2.4k SFT vs. 0-Demo Code · Right = Latency</div>
        {_svg_panel1(t1)}
      </div>
      <div>
        <div class="panel-h">2. Track 1: Hard Tier &amp; OOD Generalization</div>
        <div class="panel-sub">Dark = Hard-5T (7D &amp; 14D) · Light = OOD / Unseen SR (%)</div>
        {_svg_panel2(t1)}
      </div>
      <div>
        <div class="panel-h">3. Track 2 Primary: Control vs. WM &amp; Platonic</div>
        <div class="panel-sub">Dark = Control (*55 Ceiling) · Light = Dynamics R² + Surprise + Platonic (45)</div>
        {_svg_panel3(t2)}
      </div>
      <div>
        <div class="panel-h">4. Track 2: Action SR Under Domain Shift</div>
        <div class="panel-sub">Code stays near 100% on Sem./Causal shift; neural WMs probed on dynamics</div>
        {_svg_panel4(curves)}
      </div>
    </div>

    <div class="src-row">
      <b>LatentLab</b>
      <span>benchmarks/v20–v22, v24 &amp; v27 (0-Demo Code-Policy) · Credit: Jiayi Weng (@trinkle23897)</span>
    </div>
    <div class="cap">
      Figure 9 (Heuristic Code-Policy across LatentBench-Robo Track 1 &amp; Track 2 · 3 Seeds). Using zero demos, zero weights, and strictly non-privileged observations, compact code hits 79.0% Track 1 SR (#1 Hard 72.8%, #1 OOD 77.9% @ 0.15ms CPU) and 95.8% Track 2 GenSR (52.1/55 control ceiling), while scoring N/A on world-model dynamics &amp; Platonic geometry — supporting Code (+ LLM ensembles) to replace standalone VLA/WAM policies while using Robo strictly as a probe to improve JEPA.
    </div>
  </div>
</body></html>"""

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 920, "height": 800}, device_scale_factor=2)
        page.set_content(html, wait_until="load")
        card = page.locator(".viz-card")
        card.screenshot(path=str(OUT_PNG))
        browser.close()
    print(f"Rendered {OUT_PNG} ({OUT_PNG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

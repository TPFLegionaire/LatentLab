"""Render 20-Second Pure-2D Editorial Promotional Video for LatentBench-Robo Track 2 / Primary
(`assets/latentbench_robo_track2_promo.mp4`).

Data source:
  - Reads `benchmarks/v24_robo_platonic_action_primary.json` (20 models x 3 seeds, P1-P6).

Aesthetic & Motion Design (Wenhao Chai Blog x FrontierCS x LatentLab):
  - Pure `#FFFFFF` luminous editorial canvas (`1920x1080 @ 60fps`, `20.0s` = `1,200` frames).
  - Zero simulation clutter — 100% crisp 2D architectural typography, baseline-masked reveals,
    whisper-thin hairlines, and elevated kinetic choreography.
  - Act 1 (0.00-11.55s): Deliberate, slower-paced 12-model ascending stacked bar race
    (70% Action & Dynamics + 30% Platonic), with breathing slot-#1 highlight, zero-overlap
    clipped leader transitions, and Best BC Reference sweep.
  - Act 2 (11.50-17.30s): FrontierCS-style dual-chart climax — Action SR Under Domain Shift
    (`All BC & VLM -> 0%`) alongside Rollout Dynamics vs. Zero-Shot GenSR (`r = +0.64`).
  - Act 3 (17.25-20.00s): Serene fade-out into pure white paper revealing the centered
    LatentLab Logo, tagline, and GitHub repository.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
LOGO_PNG = ASSETS / "logo_latentlab.png"
IN_JSON = ROOT / "benchmarks" / "v24_robo_platonic_action_primary.json"
OUT_MP4 = ASSETS / "latentbench_robo_track2_promo.mp4"


def _fam_palette(scope: str) -> Tuple[str, str, str, str]:
    """Return (vivid_action, soft_platonic, settled_action, text_color)."""
    if scope == "jepa_pretrained":
        return ("#168646", "#A7DFC0", "#249654", "#137333")
    if scope == "jepa_scratch_spec":
        return ("#C45B38", "#F3C1AC", "#D06E4D", "#A84423")
    if scope == "jepa_scratch_gen":
        return ("#1565D8", "#B1CEFB", "#2E78E0", "#1557B0")
    if scope == "vlm_ref":
        return ("#0E7490", "#A5E4F3", "#1E85A0", "#0C647D")
    return ("#4B5056", "#CBD2D9", "#646B73", "#374151")


def _two_line_label(key: str, fallback: str) -> Tuple[str, str]:
    labels = {
        "lewam_dinov2_steer": ("LeWAM", "DINOv2 · #1"),
        "dino_wm_cem": ("DINO-WM *", "DINOv2"),
        "jam_small_wam": ("JAM-Small", "PR #2 · DINOv3"),
        "latentlab_hacali_wm": ("LatentLab *", "HA-CALI"),
        "vjepa2_ac_cem": ("V-JEPA 2 *", "ViT-g"),
        "lewam_scratch_steer": ("LeWAM", "Scratch"),
        "flow_diffusion_bc": ("Flow-Diff", "BC Ref"),
        "gramreg_lewm_cem": ("GramReg *", "PR #3"),
        "wae_jepa_mem_steer": ("WAE", "PR #4 · 0-Reg"),
        "lewm_sigreg_cem": ("LeWM *", "SIGReg"),
        "qwen35_vla_bc": ("Qwen3.5", "VLM Ref"),
        "vanilla_jepa_cem": ("Vanilla", "JEPA Floor"),
    }
    return labels.get(key, (fallback, ""))


def _full_name(key: str, fallback: str) -> str:
    names = {
        "lewam_dinov2_steer": "LeWAM (DINOv2 · Flow Noise-Steer)",
        "dino_wm_cem": "DINO-WM * (Frozen DINOv2-S)",
        "jam_small_wam": "JAM-Small (PR #2 · DINOv3 + SigLIP)",
        "latentlab_hacali_wm": "LatentLab HA-CALI * (Scratch)",
        "vjepa2_ac_cem": "V-JEPA 2-AC * (Frozen ViT-g)",
        "lewam_scratch_steer": "LeWAM-Scratch (+Flow Noise-Steer)",
        "flow_diffusion_bc": "Flow-Diffusion (8-Step BC Ref)",
        "gramreg_lewm_cem": "LeWM + GramReg * (PR #3)",
        "wae_jepa_mem_steer": "WAE-JEPA (PR #4 · 0-Reg)",
        "lewm_sigreg_cem": "LeWM * (SIGReg No-EMA)",
        "qwen35_vla_bc": "Qwen3.5-2B Direct VLA (VLM Ref)",
        "vanilla_jepa_cem": "Vanilla JEPA (Base L2 Floor)",
    }
    return names.get(key, fallback)


def prepare_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    rows = data["leaderboard"]
    by_key = {r["key"]: r for r in rows}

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
        "lewm_sigreg_cem",
        "qwen35_vla_bc",
        "vanilla_jepa_cem",
    ]
    bar_rows_sorted = sorted([by_key[k] for k in bar_keys], key=lambda r: float(r["primary_score"]), reverse=True)
    bars: List[Dict[str, Any]] = []
    for idx, r in enumerate(bar_rows_sorted):
        mk = r["key"]
        vivid, soft, settled, tcol = _fam_palette(r["scope"])
        line1, line2 = _two_line_label(mk, r["display_name"])
        bars.append(
            {
                "rank": idx + 1,
                "key": mk,
                "name": _full_name(mk, r["display_name"]),
                "line1": line1,
                "line2": line2,
                "scope": r["scope"],
                "primary": float(r["primary_score"]),
                "action": float(r["action_component"]),
                "platonic": float(r["platonic_component"]),
                "genSr": float(r["gen_sr"]),
                "idSr": float(r["id_sr"]),
                "vivid": vivid,
                "soft": soft,
                "settled": settled,
                "tcol": tcol,
            }
        )

    shift_defs = [
        ("lewam_dinov2_steer", "LeWAM", "#168646", [], 4.8, 33.8),
        ("latentlab_hacali_wm", "LatentLab *", "#1565D8", [], 3.6, 25.4),
        ("lewam_scratch_steer", "LeWAM-Scr", "#C45B38", [], 3.2, 17.5),
        ("vjepa2_ac_cem", "V-JEPA 2 *", "#60A5FA", [9, 6], 3.0, 9.6),
        ("flow_diffusion_bc", "BC Ref", "#4B5056", [7, 6], 3.8, 1.0),
    ]
    shift_curves = []
    for key, lbl, col, dash, sw, y_lbl in shift_defs:
        sh = by_key[key]["shift_curve"]
        shift_curves.append(
            {
                "key": key,
                "label": lbl,
                "color": col,
                "dash": dash,
                "width": sw,
                "yLabel": y_lbl,
                "vals": [float(sh["id"]), float(sh["visual_shift"]), float(sh["semantic_causal"])],
            }
        )

    jepa_rows = [r for r in rows if r["is_jepa_family"]]
    xs = np.array([float(r["action_dyn"]) for r in jepa_rows])
    ys = np.array([float(r["gen_sr"]) for r in jepa_rows])
    r_val = float(np.corrcoef(xs, ys)[0, 1])
    slope, intercept = np.polyfit(xs, ys, 1)
    xg = np.linspace(14.0, 53.5, 40)
    yg = slope * xg + intercept
    yfit = slope * xs + intercept
    s_err = float(np.sqrt(np.sum((ys - yfit) ** 2) / max(1, len(xs) - 2)))
    ci = 1.96 * s_err * np.sqrt(1.0 / len(xs) + ((xg - xs.mean()) ** 2) / np.sum((xs - xs.mean()) ** 2))

    landmark_cfg = {
        "lewam_dinov2_steer": ("LeWAM", -16, -5, "right", True),
        "dino_wm_cem": ("DINO-WM *", -16, 7, "right", True),
        "jam_small_wam": ("JAM-Small", 0, -24, "center", False),
        "latentlab_hacali_wm": ("LatentLab *", 0, -23, "center", True),
        "vjepa2_ac_cem": ("V-JEPA 2 *", 0, 26, "center", False),
        "vanilla_jepa_cem": ("Vanilla", 16, 5, "left", False),
    }
    scatter_pts = []
    for r in sorted(jepa_rows, key=lambda item: float(item["action_dyn"])):
        k = r["key"]
        vivid, _, _, _ = _fam_palette(r["scope"])
        rad = 8.0 + max(0.0, float(r["platonic_sem_vis"]) - 32.0) * 0.42
        lm = landmark_cfg.get(k)
        scatter_pts.append(
            {
                "key": k,
                "x": float(r["action_dyn"]),
                "y": float(r["gen_sr"]),
                "r": round(rad, 2),
                "color": vivid,
                "landmark": (
                    {"text": lm[0], "dx": lm[1], "dy": lm[2], "align": lm[3], "bold": lm[4]} if lm else None
                ),
            }
        )

    return {
        "bars": bars,
        "bcRefScore": float(by_key["flow_diffusion_bc"]["primary_score"]),
        "shiftCurves": shift_curves,
        "scatter": {
            "rVal": round(r_val, 2),
            "slope": float(slope),
            "intercept": float(intercept),
            "xg": [round(float(v), 3) for v in xg],
            "yg": [round(float(v), 3) for v in yg],
            "ci": [round(float(v), 3) for v in ci],
            "points": scatter_pts,
        },
    }


def build_promo_html(payload: Dict[str, Any], width: int = 1920, height: int = 1080) -> str:
    hg = (FONTS / "HankenGrotesk.ttf").resolve().as_uri()
    jbm = (FONTS / "JetBrainsMono.ttf").resolve().as_uri()
    logo_b64 = base64.b64encode(LOGO_PNG.read_bytes()).decode("ascii")
    logo_uri = f"data:image/png;base64,{logo_b64}"
    data_json = json.dumps(payload, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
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
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: #FFFFFF;
  }}
  canvas {{
    display: block;
    width: {width}px;
    height: {height}px;
  }}
</style>
</head>
<body>
<canvas id="stage" width="{width}" height="{height}"></canvas>
<script>
const DATA = {data_json};
const W = {width};
const H = {height};
const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');

const LOGO_IMG = new Image();
LOGO_IMG.src = '{logo_uri}';
window.ASSETS_READY = new Promise(res => {{
  if (LOGO_IMG.complete) res();
  else LOGO_IMG.onload = () => res();
}});

// ---------------------------------------------------------------------------
// Refined Editorial Easing & Geometry Helpers
// ---------------------------------------------------------------------------
function clamp(x, a, b) {{ return Math.max(a, Math.min(b, x)); }}
function lerp(a, b, t) {{ return a + (b - a) * t; }}
function easeOutCubic(t) {{ t = clamp(t, 0, 1); return 1 - Math.pow(1 - t, 3); }}
function easeOutQuart(t) {{ t = clamp(t, 0, 1); return 1 - Math.pow(1 - t, 4); }}
function easeOutQuint(t) {{ t = clamp(t, 0, 1); return 1 - Math.pow(1 - t, 5); }}
function easeInOutCubic(t) {{
  t = clamp(t, 0, 1);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}}
function easeInOutQuart(t) {{
  t = clamp(t, 0, 1);
  return t < 0.5 ? 8 * t * t * t * t : 1 - Math.pow(-2 * t + 2, 4) / 2;
}}
function silkyRise(t) {{
  t = clamp(t, 0, 1);
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return 0.42 * easeOutQuart(t) + 0.58 * easeOutQuint(t);
}}
function softPop(t) {{
  t = clamp(t, 0, 1);
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  const c1 = 1.10;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}}
function hexToRgb(hex) {{
  const h = hex.replace('#', '');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}}
function rgba(hex, a) {{
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${{r}},${{g}},${{b}},${{a}})`;
}}
function mixHex(hexA, hexB, f) {{
  const a = hexToRgb(hexA);
  const b = hexToRgb(hexB);
  return `rgb(${{Math.round(lerp(a[0], b[0], f))}},${{Math.round(lerp(a[1], b[1], f))}},${{Math.round(lerp(a[2], b[2], f))}})`;
}}
function roundRectPath(c, x, y, w, h, r) {{
  const rr = Math.min(r, w / 2, h / 2);
  c.beginPath();
  c.moveTo(x + rr, y);
  c.lineTo(x + w - rr, y);
  c.quadraticCurveTo(x + w, y, x + w, y + rr);
  c.lineTo(x + w, y + h - rr);
  c.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  c.lineTo(x + rr, y + h);
  c.quadraticCurveTo(x, y + h, x, y + h - rr);
  c.lineTo(x, y + rr);
  c.quadraticCurveTo(x, y, x + rr, y);
  c.closePath();
}}
function roundedTopBarPath(c, x, y, w, h, r) {{
  const hh = Math.max(2, h);
  const rr = Math.min(r, w / 2, hh);
  c.beginPath();
  c.moveTo(x, y + hh);
  c.lineTo(x, y + rr);
  c.quadraticCurveTo(x, y, x + rr, y);
  c.lineTo(x + w - rr, y);
  c.quadraticCurveTo(x + w, y, x + w, y + rr);
  c.lineTo(x + w, y + hh);
  c.closePath();
}}
function drawPill(x, y, text, bg, fg, font, alignRight = false, padX = 14, padY = 6) {{
  ctx.save();
  ctx.font = font;
  const tw = ctx.measureText(text).width;
  const m = ctx.measureText(text);
  const th = (m.actualBoundingBoxAscent || 14) + (m.actualBoundingBoxDescent || 4);
  const bw = tw + padX * 2;
  const bh = Math.max(26, Math.round(th + padY * 2));
  const px = alignRight ? (x - bw) : x;
  roundRectPath(ctx, px, y, bw, bh, bh / 2);
  ctx.fillStyle = bg;
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, px + bw / 2, y + bh / 2 + 0.5);
  ctx.restore();
  return bw;
}}
// Editorial baseline-clip upward text reveal (Wenhao Chai / Keynote kinetic craft)
function drawMaskedText(text, x, y, font, fill, align, prog, clipH = 60, liftPx = 24) {{
  if (prog <= 0.002) return;
  const e = easeOutQuart(prog);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, y - clipH * 0.72, W, clipH);
  ctx.clip();
  ctx.globalAlpha *= clamp(prog * 1.4, 0, 1);
  ctx.font = font;
  ctx.fillStyle = fill;
  ctx.textAlign = align;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y + (1 - e) * liftPx);
  ctx.restore();
}}

// ---------------------------------------------------------------------------
// Crisp LatentLab Little Robot Icon
// ---------------------------------------------------------------------------
function drawRobotIcon(cx, cy, size) {{
  const s = size / 48;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(s, s);

  ctx.strokeStyle = '#111827';
  ctx.lineWidth = 3.4;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(0, -14);
  ctx.lineTo(0, -21);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(0, -23.5, 3.8, 0, Math.PI * 2);
  ctx.fillStyle = '#C45B38';
  ctx.fill();

  roundRectPath(ctx, -23, -5, 4.5, 11, 2.2);
  ctx.fillStyle = '#168646';
  ctx.fill();
  roundRectPath(ctx, 18.5, -5, 4.5, 11, 2.2);
  ctx.fillStyle = '#1565D8';
  ctx.fill();

  roundRectPath(ctx, -18, -14, 36, 28, 8.5);
  ctx.fillStyle = '#111827';
  ctx.fill();

  roundRectPath(ctx, -13.5, -8.5, 27, 16, 5);
  ctx.fillStyle = '#FFFFFF';
  ctx.fill();

  ctx.fillStyle = '#1565D8';
  ctx.beginPath();
  ctx.arc(-6, -1.5, 3.2, 0, Math.PI * 2);
  ctx.arc(6, -1.5, 3.2, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = '#111827';
  ctx.lineWidth = 2.1;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(0, 1.8, 3.6, 0.2 * Math.PI, 0.8 * Math.PI);
  ctx.stroke();

  roundRectPath(ctx, -9, 16.5, 18, 4.5, 2.2);
  ctx.fillStyle = '#4B5056';
  ctx.fill();

  ctx.restore();
}}

// ---------------------------------------------------------------------------
// 20.0s Master Timeline (Pure 2D Editorial: Slower Bars -> Climax -> Logo Outro)
// ---------------------------------------------------------------------------
const T_TOTAL = 20.0;
const MARGIN_X = 92;
const RIGHT_X = W - MARGIN_X; // 1828
const CONTENT_W = RIGHT_X - MARGIN_X; // 1736

// Act 1: 12-Model Slower Stacked Leaderboard (0.00s - 11.55s)
const ACT1_OUT_START = 11.05;
const ACT1_OUT_END = 11.58;

// Act 2: Dual-Chart Climax (11.50s - 17.30s)
const ACT2_IN_START = 11.50;
const ACT2_OUT_START = 16.65;
const ACT2_OUT_END = 17.30;

// Act 3: Pure White Fade-Out -> Centered LatentLab Logo Reveal (17.20s - 20.00s)
const ACT3_IN_START = 17.20;

// Slower, stately bar cadence: 0.71s between bars (nearly 1.5x slower & calmer!)
const BARS_DESC = DATA.bars;
const N_BARS = BARS_DESC.length;
const BARS_ASC = [...BARS_DESC].reverse();
const BAR_FIRST = 0.42;
const BAR_STEP = 0.71;
const BAR_STARTS = [];
for (let k = 0; k < N_BARS; k++) {{
  BAR_STARTS.push(BAR_FIRST + k * BAR_STEP);
}}
// Last bar (#1 LeWAM 53.5) starts at 8.23s, rises gracefully over 1.75s -> settles 9.98s -> 1.07s serene hold!

const CHART_LEFT = MARGIN_X;
const CHART_RIGHT = RIGHT_X;
const CHART_TOP = 312;
const BASELINE_Y = 896;
const CHART_H = BASELINE_Y - CHART_TOP; // 584
const MAX_VAL = 60.0;
const SLOT_W = CONTENT_W / N_BARS; // 144.67
const BAR_W = 96;

function chromeAlpha(t) {{
  const fadeIn = easeOutCubic(clamp(t / 0.42, 0, 1));
  const fadeOut = t < ACT2_OUT_START ? 1 : (1 - easeInOutCubic((t - ACT2_OUT_START) / (ACT2_OUT_END - ACT2_OUT_START)));
  return fadeIn * fadeOut;
}}

function act1Alpha(t) {{
  if (t >= ACT1_OUT_END) return 0;
  const fadeIn = easeOutCubic(clamp(t / 0.42, 0, 1));
  const fadeOut = t < ACT1_OUT_START ? 1 : (1 - easeInOutCubic((t - ACT1_OUT_START) / (ACT1_OUT_END - ACT1_OUT_START)));
  return fadeIn * fadeOut;
}}

function act2Alpha(t) {{
  if (t < ACT2_IN_START || t >= ACT2_OUT_END) return 0;
  const fadeIn = easeOutCubic((t - ACT2_IN_START) / 0.45);
  const fadeOut = t < ACT2_OUT_START ? 1 : (1 - easeInOutCubic((t - ACT2_OUT_START) / (ACT2_OUT_END - ACT2_OUT_START)));
  return fadeIn * fadeOut;
}}

function getBarState(k, t) {{
  const tStart = BAR_STARTS[k];
  if (t < tStart) {{
    return {{ visible: false, slot: 0, growth: 0, activeWeight: 0, enterAlpha: 0, exitLift: 0 }};
  }}
  const riseDur = k === N_BARS - 1 ? 1.75 : 1.42;
  const growth = silkyRise((t - tStart) / riseDur);
  const enterAlpha = easeOutCubic((t - tStart) / 0.28);

  // Calm anticipatory rightward glide so bars open slot #1 fluidly with zero overlap
  let slot = 0;
  for (let j = k + 1; j < N_BARS; j++) {{
    const slideStart = BAR_STARTS[j] - 0.24;
    if (t > slideStart) {{
      slot += easeOutQuart((t - slideStart) / 0.62);
    }}
  }}

  // Crisp non-overlapping active weight for slot #1 spotlight & right-header ticker
  let activeWeight = easeOutCubic((t - tStart) / 0.22);
  if (k < N_BARS - 1) {{
    const nextStart = BAR_STARTS[k + 1];
    // Tight velvety baton-pass right before next leader arrives (zero gap, zero overlap)
    const outStart = nextStart - 0.13;
    if (t > outStart) {{
      activeWeight *= 1 - easeInOutCubic((t - outStart) / 0.13);
    }}
  }}

  const exitLift = t < ACT1_OUT_START ? 0 : easeInOutCubic((t - ACT1_OUT_START) / (ACT1_OUT_END - ACT1_OUT_START));

  return {{ visible: true, slot, growth, activeWeight, enterAlpha, exitLift }};
}}

// ---------------------------------------------------------------------------
// Persistent Wenhao-Chai Editorial Header (0.00s - 17.30s, fades out for Finale)
// ---------------------------------------------------------------------------
function drawHeader(t, barStates) {{
  const ca = chromeAlpha(t);
  if (ca <= 0.002) return;

  const introP = clamp(t / 0.55, 0, 1);
  const introE = easeOutQuart(introP);
  const exitLift = t < ACT2_OUT_START ? 0 : -12 * easeInOutCubic((t - ACT2_OUT_START) / (ACT2_OUT_END - ACT2_OUT_START));

  ctx.save();
  ctx.globalAlpha = ca;

  // 1. Top-left LatentLab logo + quiet section index
  if (LOGO_IMG.naturalWidth > 0) {{
    const logoH = 42;
    const logoW = logoH * (LOGO_IMG.naturalWidth / LOGO_IMG.naturalHeight);
    ctx.drawImage(LOGO_IMG, MARGIN_X - 8, 36 + (1 - introE) * 10 + exitLift, logoW, logoH);
  }}

  // 2. Editorial section tag + quiet GitHub URL at top-right
  const a1 = act1Alpha(t);
  const a2 = act2Alpha(t);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.font = '500 16.5px "JetBrains Mono", monospace';
  ctx.fillStyle = '#858C94';
  const sectionTag = a2 > 0.45 ? '02 / GENERALIZATION   ·   ' : '01 / LEADERBOARD   ·   ';
  ctx.fillText(`${{sectionTag}}github.com/WayneJin0918/LatentLab`, RIGHT_X, 57 + (1 - introE) * 8 + exitLift);

  // 3. Bold Title + Robot Icon + Track 2 Pill (baseline-masked intro)
  const titleY = 120 + exitLift;
  ctx.save();
  ctx.beginPath();
  ctx.rect(MARGIN_X - 10, titleY - 38, 860, 78);
  ctx.clip();
  const titleOffset = (1 - introE) * 28;
  ctx.font = '800 50px "Hanken Grotesk", sans-serif';
  ctx.fillStyle = '#111315';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const titleTxt = 'LatentBench-Robo';
  ctx.fillText(titleTxt, MARGIN_X, titleY + titleOffset);

  const titleW = ctx.measureText(titleTxt).width;
  const robotX = MARGIN_X + titleW + 34;
  drawRobotIcon(robotX, titleY - 1 + titleOffset, 44);
  drawPill(
    robotX + 36,
    titleY - 18 + titleOffset,
    'Track 2 · Primary',
    '#E8F0FE',
    '#1967D2',
    '700 19px "Hanken Grotesk", sans-serif',
    false,
    16,
    7
  );
  ctx.restore();

  // 4. Whisper-thin Wenhao-Chai architectural rule under header (draws left-to-right)
  const ruleProg = easeOutQuart(clamp((t - 0.08) / 0.55, 0, 1));
  ctx.strokeStyle = '#EAECEF';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(MARGIN_X, 202 + exitLift);
  ctx.lineTo(lerp(MARGIN_X, RIGHT_X, ruleProg), 202 + exitLift);
  ctx.stroke();

  // 5. Left subtitle + Right dynamic callout (clipped for crisp zero-overlap transitions)
  if (a1 > 0.01) {{
    ctx.save();
    ctx.globalAlpha = a1;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 21.5px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = '#525860';
    ctx.fillText('Primary Score (70% Action & Dynamics + 30% Platonic)  ·  20 Models × 3 Seeds', MARGIN_X, 160 + (1 - introE) * 10);
    ctx.restore();

    // Clipped top-right leader ticker (strictly one clean label at a time)
    ctx.save();
    ctx.beginPath();
    ctx.rect(940, 86, RIGHT_X - 930, 108);
    ctx.clip();
    for (const item of barStates) {{
      const wa = item.st.activeWeight * a1;
      if (wa <= 0.01) continue;
      const isExiting = item.k < N_BARS - 1 && t > (BAR_STARTS[item.k + 1] - 0.13);
      const yShift = isExiting ? -(1 - item.st.activeWeight) * 18 : (1 - item.st.activeWeight) * 18;
      ctx.save();
      ctx.globalAlpha = wa;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';

      ctx.font = '800 33px "Hanken Grotesk", sans-serif';
      ctx.fillStyle = item.row.vivid;
      ctx.fillText(item.row.name, RIGHT_X, 118 + yShift);

      const liveVal = (item.row.primary * item.st.growth).toFixed(1);
      ctx.font = '700 22px "Hanken Grotesk", sans-serif';
      ctx.fillStyle = '#334155';
      if (item.k === N_BARS - 1) {{
        const liveGen = (item.row.genSr * item.st.growth).toFixed(1);
        ctx.fillText(`Primary  ${{liveVal}}   ·   Zero-Shot GenSR  ${{liveGen}}%`, RIGHT_X, 162 + yShift);
      }} else {{
        ctx.fillText(`Primary Score  ·  ${{liveVal}}`, RIGHT_X, 162 + yShift);
      }}
      ctx.restore();
    }}
    ctx.restore();
  }}

  if (a2 > 0.01) {{
    ctx.save();
    ctx.globalAlpha = a2;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 21.5px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = '#525860';
    ctx.fillText('Domain-Shift Collapse & Rollout Physics  ·  Pure 3D MuJoCo (P1–P6)', MARGIN_X, 160 + exitLift);

    const punchP = clamp((t - 13.75) / 0.55, 0, 1);
    const punchE = easeOutQuart(punchP);
    if (punchP > 0.01) {{
      ctx.globalAlpha = a2 * punchE;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.font = '800 33px "Hanken Grotesk", sans-serif';
      ctx.fillStyle = '#168646';
      ctx.fillText('World Models Hold · BC Drops to 0%', RIGHT_X, 118 + (1 - punchE) * 14 + exitLift);
      ctx.font = '600 21px "Hanken Grotesk", sans-serif';
      ctx.fillStyle = '#334155';
      ctx.fillText('Semantic & Causal Shift (P2 / P6)  ·  r = +0.64', RIGHT_X, 162 + (1 - punchE) * 14 + exitLift);
    }}
    ctx.restore();
  }}

  ctx.restore();
}}

// ---------------------------------------------------------------------------
// ACT 1: Slower, Stately 12-Model Stacked Leaderboard (0.00s - 11.58s)
// ---------------------------------------------------------------------------
function drawAct1(t, barStates) {{
  const ga = act1Alpha(t);
  if (ga <= 0.002) return;

  const exitDrop = t < ACT1_OUT_START ? 0 : 16 * easeInOutCubic((t - ACT1_OUT_START) / (ACT1_OUT_END - ACT1_OUT_START));

  ctx.save();
  ctx.globalAlpha = ga;

  // Compact inline legend strip cleanly beneath header rule
  const legY = 238;
  const legItems = [
    ['#168646', 'Pretrained WAM / JEPA'],
    ['#C45B38', 'Scratch WAM'],
    ['#1565D8', 'Scratch JEPA *'],
    ['#4B5056', 'BC Ref'],
    ['#0E7490', 'VLM Ref'],
  ];
  let lx = MARGIN_X;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  for (const [col, txt] of legItems) {{
    roundRectPath(ctx, lx, legY - 7, 14, 14, 4);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.font = '600 17.5px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = '#334155';
    ctx.fillText(txt, lx + 22, legY + 0.5);
    lx += 22 + ctx.measureText(txt).width + 32;
  }}
  ctx.textAlign = 'right';
  ctx.font = '500 17px "Hanken Grotesk", sans-serif';
  ctx.fillStyle = '#64748B';
  ctx.fillText('Solid = 70% Action & Dynamics  ·  Tint = 30% Platonic', RIGHT_X, legY + 0.5);

  // Subtle horizontal dashed gridlines sweep left-to-right on intro
  const gridSweep = easeOutQuart(clamp((t - 0.06) / 0.58, 0, 1));
  for (const v of [15, 30, 45, 60]) {{
    const y = BASELINE_Y - (v / MAX_VAL) * CHART_H;
    ctx.save();
    ctx.setLineDash([5, 7]);
    ctx.strokeStyle = '#E5E7EB';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(CHART_LEFT, y);
    ctx.lineTo(lerp(CHART_LEFT, CHART_RIGHT, gridSweep), y);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.font = '500 15.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#94A3B8';
    ctx.fillText(String(v), CHART_LEFT - 14, y);
  }}

  // Whisper-subtle vertical spotlight column behind slot #1 while rising
  for (const item of barStates) {{
    if (item.st.activeWeight > 0.02) {{
      const cx0 = CHART_LEFT + 0.5 * SLOT_W;
      const spotFade = item.k === N_BARS - 1 ? (1 - 0.45 * easeOutCubic(clamp((t - 10.0) / 0.7, 0, 1))) : 1;
      ctx.save();
      ctx.globalAlpha = ga * item.st.activeWeight * 0.048 * spotFade;
      roundRectPath(ctx, cx0 - BAR_W / 2 - 14, CHART_TOP - 10, BAR_W + 28, CHART_H + 10, 16);
      ctx.fillStyle = item.row.vivid;
      ctx.fill();
      ctx.restore();
    }}
  }}

  // Best BC reference line glides smoothly BEHIND bars (t >= 9.70s)
  const bcProg = easeOutCubic(clamp((t - 9.70) / 0.65, 0, 1));
  if (bcProg > 0.01) {{
    const bcY = BASELINE_Y - (DATA.bcRefScore / MAX_VAL) * CHART_H;
    ctx.save();
    ctx.globalAlpha = ga * bcProg;
    ctx.setLineDash([7, 6]);
    ctx.strokeStyle = '#94A3B8';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(CHART_LEFT, bcY);
    ctx.lineTo(lerp(CHART_LEFT, CHART_RIGHT, bcProg), bcY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }}

  // Crisp solid baseline sweeps left-to-right
  ctx.strokeStyle = '#1E293B';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(CHART_LEFT, BASELINE_Y);
  ctx.lineTo(lerp(CHART_LEFT, CHART_RIGHT, gridSweep), BASELINE_Y);
  ctx.stroke();

  // Draw all visible stacked bars
  for (const item of barStates) {{
    const row = item.row;
    const st = item.st;
    const cx = CHART_LEFT + (st.slot + 0.5) * SLOT_W;
    const x0 = cx - BAR_W / 2;

    const actH = (row.action / MAX_VAL) * CHART_H * st.growth;
    const pltH = (row.platonic / MAX_VAL) * CHART_H * st.growth;
    const totH = Math.max(4, actH + pltH);
    const yTop = BASELINE_Y - totH + exitDrop;

    const actFill = mixHex(row.settled, row.vivid, st.activeWeight);
    const isRef = row.scope === 'baseline_ref' || row.scope === 'vlm_ref';

    ctx.save();
    ctx.globalAlpha = ga * st.enterAlpha;

    // 1. Full rounded silhouette in soft Platonic tint
    roundedTopBarPath(ctx, x0, yTop, BAR_W, totH - exitDrop, 10);
    ctx.fillStyle = row.soft;
    ctx.fill();

    // 2. Solid bottom Action & Dynamics bar clipped inside
    ctx.save();
    roundedTopBarPath(ctx, x0, yTop, BAR_W, totH - exitDrop, 10);
    ctx.clip();
    ctx.fillStyle = actFill;
    ctx.fillRect(x0, BASELINE_Y - actH + exitDrop, BAR_W, actH);

    if (actH > 6 && pltH > 6) {{
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(x0, BASELINE_Y - actH + exitDrop - 1.25, BAR_W, 2.5);
    }}
    ctx.restore();

    // Subtle leader accent outline on #1 LeWAM
    if (item.k === N_BARS - 1 && st.activeWeight > 0.25) {{
      roundedTopBarPath(ctx, x0, yTop, BAR_W, totH - exitDrop, 10);
      ctx.strokeStyle = rgba(row.vivid, 0.32 * st.activeWeight);
      ctx.lineWidth = 2;
      ctx.stroke();
    }}

    // 3. Crisp floating tabular score with white halo
    const liveTot = (row.primary * st.growth).toFixed(1);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.font = (st.activeWeight > 0.45 ? '800 24.5px' : '700 21px') + ' "Hanken Grotesk", sans-serif';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 6;
    ctx.strokeText(liveTot, cx, yTop - 12);
    ctx.fillStyle = isRef ? '#475569' : row.tcol;
    ctx.fillText(liveTot, cx, yTop - 12);

    // 4. Below-baseline dot + crisp 2-line model label
    const dotY = BASELINE_Y + 24;
    ctx.beginPath();
    ctx.arc(cx, dotY, 5, 0, Math.PI * 2);
    ctx.fillStyle = row.vivid;
    ctx.fill();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = (isRef ? 'italic 700 18px' : '800 18.5px') + ' "Hanken Grotesk", sans-serif';
    ctx.fillStyle = st.activeWeight > 0.4 ? row.tcol : (isRef ? '#475569' : '#0F172A');
    ctx.fillText(row.line1, cx, dotY + 14);

    if (row.line2) {{
      ctx.font = '600 15px "Hanken Grotesk", sans-serif';
      ctx.fillStyle = '#64748B';
      ctx.fillText(row.line2, cx, dotY + 39);
    }}

    ctx.restore();
  }}

  if (bcProg > 0.01) {{
    const bcY = BASELINE_Y - (DATA.bcRefScore / MAX_VAL) * CHART_H;
    ctx.save();
    ctx.globalAlpha = ga * bcProg;
    drawPill(
      CHART_RIGHT,
      bcY - 36,
      `Best BC Ref · ${{DATA.bcRefScore.toFixed(1)}}`,
      '#F1F5F9',
      '#475569',
      '700 15px "Hanken Grotesk", sans-serif',
      true,
      12,
      5
    );
    ctx.restore();
  }}

  ctx.restore();
}}

// ---------------------------------------------------------------------------
// ACT 2: Dual-Chart Generalization Climax (11.50s - 17.30s)
// ---------------------------------------------------------------------------
function drawAct2(t) {{
  const ga = act2Alpha(t);
  if (ga <= 0.002) return;

  const exitLift = t < ACT2_OUT_START ? 0 : -12 * easeInOutCubic((t - ACT2_OUT_START) / (ACT2_OUT_END - ACT2_OUT_START));

  ctx.save();
  ctx.globalAlpha = ga;
  ctx.translate(0, exitLift);

  // Center hairline divider draws top-to-bottom
  const divP = easeOutQuart(clamp((t - 11.55) / 0.55, 0, 1));
  ctx.strokeStyle = '#EAECEF';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(958, 240);
  ctx.lineTo(958, lerp(240, 916, divP));
  ctx.stroke();

  // =========================================================================
  // LEFT PANEL: 1. Action SR Under Domain Shift
  // =========================================================================
  const h1P = clamp((t - 11.52) / 0.50, 0, 1);
  drawMaskedText('1. Action SR Under Domain Shift', MARGIN_X, 254, '800 28px "Hanken Grotesk", sans-serif', '#111315', 'left', h1P, 48, 20);
  drawMaskedText('In-Domain  →  Visual Shift  →  Semantic & Causal (P2 / P6)', MARGIN_X, 290, '500 18.5px "Hanken Grotesk", sans-serif', '#64748B', 'left', clamp((t - 11.60) / 0.50, 0, 1), 36, 14);

  const p1X0 = 154, p1X1 = 716;
  const p1Y0 = 346, p1Y1 = 856;
  const p1YMax = 90.0;
  const p1x = i => p1X0 + (i / 2.0) * (p1X1 - p1X0);
  const p1y = v => p1Y1 - (clamp(v, 0, p1YMax) / p1YMax) * (p1Y1 - p1Y0);

  const gSweep = easeOutQuart(clamp((t - 11.60) / 0.50, 0, 1));
  for (const yv of [0, 30, 60, 90]) {{
    const yy = p1y(yv);
    ctx.save();
    if (yv > 0) ctx.setLineDash([4, 6]);
    ctx.strokeStyle = yv === 0 ? '#1E293B' : '#E5E7EB';
    ctx.lineWidth = yv === 0 ? 1.8 : 1.3;
    ctx.beginPath();
    ctx.moveTo(p1X0, yy);
    ctx.lineTo(lerp(p1X0, p1X1, gSweep), yy);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.font = '500 16px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';
    ctx.fillText(`${{yv}}%`, p1X0 - 14, yy);
  }}

  const stageNames = ['In-Domain', 'Visual Shift', 'Sem. & Causal'];
  for (let i = 0; i < 3; i++) {{
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = '700 18px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = i === 2 ? '#111315' : '#475569';
    ctx.fillText(stageNames[i], p1x(i), p1Y1 + 18);
  }}

  // Animate 5 shift curves smoothly (11.88s - 13.78s)
  const lineProg = easeInOutCubic(clamp((t - 11.88) / 1.90, 0, 1));
  const seg1 = clamp(lineProg * 2, 0, 1);
  const seg2 = clamp((lineProg - 0.5) * 2, 0, 1);

  for (const c of DATA.shiftCurves) {{
    const x0 = p1x(0), y0 = p1y(c.vals[0]);
    const x1 = p1x(1), y1 = p1y(c.vals[1]);
    const x2 = p1x(2), y2 = p1y(c.vals[2]);

    ctx.save();
    ctx.strokeStyle = c.color;
    ctx.lineWidth = c.width;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    if (c.dash.length) ctx.setLineDash(c.dash);

    ctx.beginPath();
    ctx.moveTo(x0, y0);
    if (seg1 > 0) ctx.lineTo(lerp(x0, x1, seg1), lerp(y0, y1, seg1));
    if (seg2 > 0) ctx.lineTo(lerp(x1, x2, seg2), lerp(y1, y2, seg2));
    ctx.stroke();
    ctx.restore();

    const pts = [[x0, y0], [x1, y1], [x2, y2]];
    const dotProgs = [
      softPop(clamp((t - 11.85) / 0.28, 0, 1)),
      softPop(clamp((seg1 - 0.92) / 0.08, 0, 1)),
      softPop(clamp((t - 13.70) / 0.30, 0, 1)),
    ];
    for (let i = 0; i < 3; i++) {{
      const dp = dotProgs[i];
      if (dp <= 0.01) continue;
      ctx.save();
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], 7.0 * dp, 0, Math.PI * 2);
      ctx.fillStyle = (c.key === 'flow_diffusion_bc' && i === 2) ? '#DC2626' : c.color;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2.6;
      ctx.stroke();
      ctx.restore();
    }}

    const lblP = easeOutQuart(clamp((t - 13.75) / 0.45, 0, 1));
    if (lblP > 0.01) {{
      const yl = p1y(c.yLabel);
      const isBc = c.key === 'flow_diffusion_bc';
      ctx.save();
      ctx.globalAlpha = ga * lblP;
      ctx.strokeStyle = rgba(isBc ? '#DC2626' : c.color, 0.45);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(p1X1 + 10, y2);
      ctx.lineTo(p1X1 + 24, yl);
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.font = (c.key === 'lewam_dinov2_steer' || isBc ? '800 18px' : '700 17px') + ' "Hanken Grotesk", sans-serif';
      ctx.fillStyle = isBc ? '#DC2626' : c.color;
      ctx.fillText(`${{c.label}}  ${{c.vals[2].toFixed(1)}}%`, p1X1 + 30 + (1 - lblP) * 10, yl);
      ctx.restore();
    }}
  }}

  // Crimson highlight callout in Panel 1 (13.85s+)
  const bcCallP = clamp((t - 13.85) / 0.55, 0, 1);
  if (bcCallP > 0.01) {{
    ctx.save();
    ctx.globalAlpha = ga * easeOutCubic(bcCallP);
    const pulse = 1 + 0.11 * Math.sin((t - 13.85) * 4.2);
    ctx.beginPath();
    ctx.arc(p1x(2), p1y(0), 15 * pulse, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(220, 38, 38, 0.35)';
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.restore();

    drawMaskedText('All BC & VLM → 0%', 466, 382, '800 29px "Hanken Grotesk", sans-serif', '#DC2626', 'left', bcCallP, 48, 18);
    drawMaskedText('Strong ID (75–83%), zero causal transfer', 466, 416, '600 17px "Hanken Grotesk", sans-serif', '#475569', 'left', clamp((t - 13.95) / 0.50, 0, 1), 36, 12);
  }}

  // =========================================================================
  // RIGHT PANEL: 2. Dynamics Drives Generalization
  // =========================================================================
  const rx = 1002;
  drawMaskedText('2. Dynamics Drives Generalization', rx, 254, '800 28px "Hanken Grotesk", sans-serif', '#111315', 'left', clamp((t - 11.60) / 0.50, 0, 1), 48, 20);
  drawMaskedText('13 JEPA / WAM models  ·  Bubble size = Platonic alignment', rx, 290, '500 18.5px "Hanken Grotesk", sans-serif', '#64748B', 'left', clamp((t - 11.68) / 0.50, 0, 1), 36, 14);

  const p2X0 = 1072, p2X1 = 1808;
  const p2Y0 = 346, p2Y1 = 856;
  const xMin = 12.0, xMax = 56.0;
  const yMin = 0.0, yMax = 48.0;
  const p2x = v => p2X0 + ((v - xMin) / (xMax - xMin)) * (p2X1 - p2X0);
  const p2y = v => p2Y1 - ((v - yMin) / (yMax - yMin)) * (p2Y1 - p2Y0);

  for (const yv of [0, 15, 30, 45]) {{
    const yy = p2y(yv);
    ctx.save();
    if (yv > 0) ctx.setLineDash([4, 6]);
    ctx.strokeStyle = yv === 0 ? '#1E293B' : '#E5E7EB';
    ctx.lineWidth = yv === 0 ? 1.8 : 1.3;
    ctx.beginPath();
    ctx.moveTo(p2X0, yy);
    ctx.lineTo(lerp(p2X0, p2X1, gSweep), yy);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.font = '500 16px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';
    ctx.fillText(`${{yv}}%`, p2X0 - 14, yy);
  }}

  for (const xv of [15, 30, 45]) {{
    const xx = p2x(xv);
    ctx.save();
    ctx.setLineDash([4, 6]);
    ctx.strokeStyle = '#ECEFF1';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(xx, p2Y0);
    ctx.lineTo(xx, p2Y1);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = '500 16px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';
    ctx.fillText(String(xv), xx, p2Y1 + 14);
  }}

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.font = '600 17px "Hanken Grotesk", sans-serif';
  ctx.fillStyle = '#475569';
  ctx.fillText('Action Dynamics Score (Rollout R² + Surprise)', (p2X0 + p2X1) / 2, p2Y1 + 42);

  // OLS 95% confidence band & dashed regression sweep (12.30s - 13.65s)
  const sc = DATA.scatter;
  const regProg = easeInOutCubic(clamp((t - 12.30) / 1.35, 0, 1));
  if (regProg > 0.01) {{
    ctx.save();
    ctx.beginPath();
    ctx.rect(p2X0, p2Y0 - 6, (p2X1 - p2X0) * regProg, (p2Y1 - p2Y0) + 12);
    ctx.clip();

    ctx.beginPath();
    for (let i = 0; i < sc.xg.length; i++) {{
      const xx = p2x(sc.xg[i]);
      const yy = p2y(Math.min(yMax, sc.yg[i] + sc.ci[i]));
      if (i === 0) ctx.moveTo(xx, yy);
      else ctx.lineTo(xx, yy);
    }}
    for (let i = sc.xg.length - 1; i >= 0; i--) {{
      const xx = p2x(sc.xg[i]);
      const yy = p2y(Math.max(yMin, sc.yg[i] - sc.ci[i]));
      ctx.lineTo(xx, yy);
    }}
    ctx.closePath();
    ctx.fillStyle = 'rgba(22, 134, 70, 0.10)';
    ctx.fill();

    ctx.setLineDash([9, 7]);
    ctx.strokeStyle = 'rgba(22, 134, 70, 0.85)';
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    ctx.moveTo(p2x(14.0), p2y(Math.max(0, sc.slope * 14.0 + sc.intercept)));
    ctx.lineTo(p2x(53.5), p2y(Math.min(yMax, sc.slope * 53.5 + sc.intercept)));
    ctx.stroke();
    ctx.restore();
  }}

  // 13 JEPA/WAM bubbles pop smoothly left-to-right (12.68s - 14.15s)
  for (let i = 0; i < sc.points.length; i++) {{
    const pt = sc.points[i];
    const pT = clamp((t - (12.68 + i * 0.085)) / 0.42, 0, 1);
    const pop = softPop(pT);
    if (pop <= 0.01) continue;

    const px = p2x(pt.x);
    const py = p2y(pt.y);

    ctx.save();
    ctx.globalAlpha = ga * easeOutCubic(pT);
    ctx.beginPath();
    ctx.arc(px, py, pt.r * pop, 0, Math.PI * 2);
    ctx.fillStyle = pt.color;
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 2.8;
    ctx.stroke();
    ctx.restore();

    if (pt.landmark) {{
      const lmA = easeOutCubic(clamp((t - (13.68 + i * 0.04)) / 0.42, 0, 1));
      if (lmA > 0.01) {{
        ctx.save();
        ctx.globalAlpha = ga * lmA;
        ctx.textAlign = pt.landmark.align;
        ctx.textBaseline = 'middle';
        ctx.font = (pt.landmark.bold ? '800 18px' : '700 17px') + ' "Hanken Grotesk", sans-serif';
        ctx.fillStyle = pt.color;
        ctx.fillText(pt.landmark.text, px + pt.landmark.dx, py + pt.landmark.dy);
        ctx.restore();
      }}
    }}
  }}

  // Bold emerald correlation callout with clean white backing
  const rCallP = clamp((t - 13.98) / 0.55, 0, 1);
  if (rCallP > 0.01) {{
    const cx = p2X0 + 28;
    const cy = p2Y0 + 18;
    ctx.save();
    ctx.globalAlpha = ga * easeOutCubic(rCallP);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(cx - 10, cy - 6, 398, 92);
    ctx.restore();

    drawMaskedText(`r = +${{sc.rVal.toFixed(2)}}`, cx, cy + 26, '800 46px "JetBrains Mono", monospace', '#168646', 'left', rCallP, 62, 22);
    drawMaskedText('Rollout dynamics predicts zero-shot control', cx, cy + 66, '600 18.5px "Hanken Grotesk", sans-serif', '#475569', 'left', clamp((t - 14.08) / 0.50, 0, 1), 36, 14);
  }}

  // Quiet editorial footer (14.25s - 16.65s hold)
  const footA = easeOutCubic(clamp((t - 14.25) / 0.50, 0, 1));
  if (footA > 0.01) {{
    ctx.save();
    ctx.globalAlpha = ga * footA;
    ctx.strokeStyle = '#EAECEF';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(MARGIN_X, 954);
    ctx.lineTo(RIGHT_X, 954);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(MARGIN_X + 7, 998, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#D97706';
    ctx.fill();

    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = '800 19px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = '#111315';
    const pre = 'Open Frontier: ';
    ctx.fillText(pre, MARGIN_X + 22, 998);
    const preW = ctx.measureText(pre).width;
    ctx.font = '500 19px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = '#475569';
    ctx.fillText('P3 (En→Zh/Fr) & P4 (Panda→UR5e) remain 0.0%  —  PRs & new world models welcome', MARGIN_X + 22 + preW, 998);

    ctx.textAlign = 'right';
    ctx.font = '600 17.5px "Hanken Grotesk", sans-serif';
    ctx.fillStyle = '#64748B';
    ctx.fillText('LatentLab  ·  v24 (20 Models × 3 Seeds)  ·  Apache-2.0', RIGHT_X, 998);
    ctx.restore();
  }}

  ctx.restore();
}}

// ---------------------------------------------------------------------------
// ACT 3: Serene Editorial Fade-Out -> Centered LatentLab Logo Finale (17.20-20.00s)
// ---------------------------------------------------------------------------
function drawFinale(t) {{
  if (t < ACT3_IN_START) return;

  const pLogo = clamp((t - ACT3_IN_START) / 0.78, 0, 1);
  const eLogo = easeOutQuint(pLogo);
  const aLogo = easeOutCubic(clamp((t - ACT3_IN_START) / 0.55, 0, 1));

  // 1. Centered high-res LatentLab Logo (898x248 native -> crisp 560x155)
  if (LOGO_IMG.naturalWidth > 0 && aLogo > 0.002) {{
    const baseH = 152;
    const baseW = baseH * (LOGO_IMG.naturalWidth / LOGO_IMG.naturalHeight);
    const scale = lerp(0.94, 1.0, eLogo);
    const dw = baseW * scale;
    const dh = baseH * scale;
    const dx = (W - dw) / 2 - 12; // optical center compensation for left cube mark
    const dy = 380 - dh / 2 + (1 - eLogo) * 20;

    ctx.save();
    ctx.globalAlpha = aLogo;
    ctx.drawImage(LOGO_IMG, dx, dy, dw, dh);
    ctx.restore();
  }}

  // 2. Whisper-clean expanding editorial divider rule
  const pRule = easeOutQuart(clamp((t - 17.65) / 0.55, 0, 1));
  if (pRule > 0.005) {{
    const halfW = 140 * pRule;
    const ry = 496;
    ctx.save();
    ctx.globalAlpha = pRule;
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(W / 2 - halfW, ry);
    ctx.lineTo(W / 2 + halfW, ry);
    ctx.stroke();

    // Subtle LatentLab tri-color center jewel accent (emerald / blue / terracotta)
    const segW = 16 * pRule;
    ctx.fillStyle = '#168646';
    ctx.fillRect(W / 2 - segW * 1.6, ry - 1.5, segW, 3);
    ctx.fillStyle = '#1565D8';
    ctx.fillRect(W / 2 - segW * 0.5, ry - 1.5, segW, 3);
    ctx.fillStyle = '#C45B38';
    ctx.fillRect(W / 2 + segW * 0.6, ry - 1.5, segW, 3);
    ctx.restore();
  }}

  // 3. Baseline-masked minimalist title, tagline & URL (Wenhao Chai gallery cadence)
  drawMaskedText(
    'LatentBench-Robo  ·  Track 2',
    W / 2,
    556,
    '800 34px "Hanken Grotesk", sans-serif',
    '#111315',
    'center',
    clamp((t - 17.80) / 0.62, 0, 1),
    56,
    22
  );

  drawMaskedText(
    'Why JEPA, What JEPA  ·  Open, Reproducible World Model Benchmark',
    W / 2,
    608,
    '500 22px "Hanken Grotesk", sans-serif',
    '#525860',
    'center',
    clamp((t - 17.98) / 0.60, 0, 1),
    44,
    16
  );

  const pUrl = clamp((t - 18.18) / 0.58, 0, 1);
  if (pUrl > 0.01) {{
    const eUrl = easeOutQuart(pUrl);
    const urlText = 'github.com/WayneJin0918/LatentLab';
    const urlFont = '500 18px "JetBrains Mono", monospace';
    ctx.save();
    ctx.globalAlpha = eUrl;
    ctx.font = urlFont;
    const pillW = ctx.measureText(urlText).width + 48;
    const pillX = (W - pillW) / 2;
    const pillY = 656 + (1 - eUrl) * 14;
    roundRectPath(ctx, pillX, pillY, pillW, 42, 21);
    ctx.fillStyle = '#F8FAFC';
    ctx.fill();
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#475569';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(urlText, W / 2, pillY + 21.5);
    ctx.restore();
  }}
}}

// ---------------------------------------------------------------------------
// Master Frame Renderer
// ---------------------------------------------------------------------------
window.renderAt = function(t) {{
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, W, H);

  const barStates = [];
  if (t < ACT1_OUT_END) {{
    for (let k = 0; k < N_BARS; k++) {{
      const st = getBarState(k, t);
      if (st.visible) barStates.push({{ k, row: BARS_ASC[k], st }});
    }}
  }}

  drawHeader(t, barStates);
  drawAct1(t, barStates);
  drawAct2(t);
  drawFinale(t);
}};

window.PROMO_DURATION = T_TOTAL;
</script>
</body>
</html>
"""


def render_video(
    out_mp4: Path,
    fps: int = 60,
    width: int = 1920,
    height: int = 1080,
    preview_dir: Path | None = None,
) -> None:
    data = json.loads(IN_JSON.read_text())
    payload = prepare_payload(data)
    html = build_promo_html(payload, width=width, height=height)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        page.set_content(html, wait_until="networkidle")
        page.evaluate("Promise.all([document.fonts.ready, window.ASSETS_READY])")
        duration = float(page.evaluate("window.PROMO_DURATION"))
        total_frames = int(round(duration * fps))

        if preview_dir is not None:
            key_times = [2.80, 6.80, 10.40, 13.10, 15.60, 19.20]
            for kt in key_times:
                page.evaluate(f"window.renderAt({kt:.4f})")
                kf_path = preview_dir / f"track2_v2_kf_{kt:05.2f}s.png"
                page.screenshot(path=str(kf_path), type="png")
                print(f"[Keyframe] t={kt:.2f}s -> {kf_path}", flush=True)
            browser.close()
            return

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None

        for frame_idx in range(total_frames):
            t = frame_idx / fps
            page.evaluate(f"window.renderAt({t:.6f})")
            png_bytes = page.screenshot(type="png")
            proc.stdin.write(png_bytes)
            if (frame_idx + 1) % 120 == 0 or frame_idx == total_frames - 1:
                pct = 100.0 * (frame_idx + 1) / total_frames
                print(f"[Render] {frame_idx + 1}/{total_frames} frames ({pct:.1f}%)", flush=True)

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        browser.close()

        if ret != 0:
            print(stderr, file=sys.stderr)
            raise RuntimeError(f"ffmpeg exited with code {ret}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[Done] {IN_JSON.name} -> {out_mp4} ({size_mb:.2f} MB, {duration:.2f}s @ {fps}fps)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 20s pure-2D editorial LatentBench-Robo Track 2 promo video.")
    parser.add_argument("--out", type=Path, default=OUT_MP4, help="Output MP4 path.")
    parser.add_argument("--fps", type=int, default=60, help="Frames per second (default: 60).")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="If set, render preview keyframe PNGs instead of full MP4.",
    )
    args = parser.parse_args()
    render_video(out_mp4=args.out, fps=args.fps, preview_dir=args.preview_dir)


if __name__ == "__main__":
    main()

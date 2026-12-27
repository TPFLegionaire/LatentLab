"""Render High-Clarity Pure-3D MuJoCo Demo GIF for LatentBench-Robo Primary (Representation & Generalization).

Generates `assets/demo_robo_track2_wm_6t.gif`: a crisp 2x3 editorial grid of pure-3D MuJoCo
high-level semantic world-model rollouts (P1-P6) with ZERO 2D stickers, native 256px rendering,
live high-level skill step pills, and dither-free quantization.

Usage:
  MUJOCO_GL=egl "$LATENTBENCH_MUJOCO_PYTHON" scripts/figures/render_robo_demos_gif.py --primary-only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ASSETS = ROOT / "assets"
FONT_PATH = ASSETS / "fonts" / "HankenGrotesk.ttf"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if FONT_PATH.exists():
        f = ImageFont.truetype(str(FONT_PATH), size=size)
        try:
            f.set_variation_by_axes([750 if bold else 500])
        except Exception:
            pass
        return f
    return ImageFont.load_default()


def _draw_pill(
    base: Image.Image,
    xy: Tuple[int, int],
    text: str,
    bg_rgba: Tuple[int, int, int, int],
    fg_rgb: Tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    align_right: bool = False,
    pad_x: int = 7,
    pad_y: int = 3,
) -> None:
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + pad_x * 2, th + pad_y * 2 + 1
    x, y = xy
    if align_right:
        x = x - bw
    d.rounded_rectangle([x, y, x + bw, y + bh], radius=bh // 2, fill=bg_rgba)
    d.text((x + pad_x, y + pad_y - bbox[1]), text, fill=(*fg_rgb, 255), font=font)
    comp = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    base.paste(comp)


def _paste_rounded_pip(
    base: Image.Image,
    wr_np: np.ndarray,
    pip_px: int = 42,
    corner: str = "bl",
    label: str = "Wrist",
) -> None:
    wr = Image.fromarray(wr_np).resize((pip_px, pip_px), Image.Resampling.LANCZOS)
    w, h = base.size
    m = 7
    bx = m if "l" in corner else (w - pip_px - m)
    by = m if "t" in corner else (h - pip_px - m)

    mask = Image.new("L", (pip_px, pip_px), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, pip_px - 1, pip_px - 1], radius=6, fill=255)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle([bx - 2, by - 1, bx + pip_px + 2, by + pip_px + 3], radius=7, fill=(15, 23, 42, 70))
    od.rounded_rectangle([bx - 1, by - 1, bx + pip_px + 1, by + pip_px + 1], radius=7, fill=(255, 255, 255, 235))
    comp = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    comp.paste(wr, (bx, by), mask)

    if label:
        f_tiny = _font(8, bold=True)
        ov2 = Image.new("RGBA", comp.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(ov2)
        d2.rounded_rectangle([bx + 2, by + 2, bx + 28, by + 12], radius=3, fill=(15, 23, 42, 165))
        d2.text((bx + 5, by + 2), label, fill=(255, 255, 255, 240), font=f_tiny)
        comp = Image.alpha_composite(comp.convert("RGBA"), ov2).convert("RGB")
    base.paste(comp)


def _crop_fit(av: np.ndarray, out_w: int, out_h: int, crop: Tuple[float, float, float, float]) -> Image.Image:
    h, w = av.shape[:2]
    x0, y0, x1, y1 = crop
    sub = av[int(round(y0 * h)) : int(round(y1 * h)), int(round(x0 * w)) : int(round(x1 * w))]
    return Image.fromarray(sub).resize((out_w, out_h), Image.Resampling.LANCZOS)


def _rollout_platonic_primary(
    spec: Dict[str, Any],
    out_w: int = 272,
    out_h: int = 192,
    n_frames: int = 18,
) -> List[Dict[str, Any]]:
    from latentlab.envs.robo_platonic_suite import RoboPlatonicMacroEnv

    tk = spec["key"]
    env = RoboPlatonicMacroEnv(task_key=tk, domain="test", image_size=256, seed=42)
    raw_frames: List[Dict[str, Any]] = []
    try:
        obs0 = env.reset(seed=42, episode_idx=0)
        seq = env.optimal_skill_sequence()
        raw_frames.append({"av": obs0["agentview"], "wr": obs0["wrist"], "step_txt": "Zero-Shot Test Init", "ok": False})
        solved = False
        for step_i, sid in enumerate(seq):
            sname = spec["skill_names"][sid]
            res = env.step(sid, record_video=True)
            step_lbl = f"Step {step_i + 1}/{len(seq)}: {sname}"
            for av_f, wr_f in zip(res.video_frames, res.video_wrists):
                raw_frames.append({"av": av_f, "wr": wr_f, "step_txt": step_lbl, "ok": False})
            if res.info["success"]:
                solved = True
                for _ in range(4):
                    raw_frames.append({"av": res.agentview, "wr": res.wrist, "step_txt": step_lbl, "ok": True})
                break
        print(f"  [Primary:{tk}] macro_steps={len(seq)} vid_frames={len(raw_frames)} solved={solved}", flush=True)
    finally:
        env.close()

    idxs = np.linspace(0, len(raw_frames) - 1, n_frames).round().astype(int)
    f_pill = _font(9, bold=True)
    crop_map = {
        "platonic_color_spectrum": (0.0, 0.06, 1.0, 0.94),
        "platonic_object_transfer": (0.0, 0.04, 1.0, 0.88),
        "platonic_cross_lingual_peg": (0.0, 0.06, 1.0, 0.96),
        "platonic_cross_embodiment": (0.0, 0.06, 1.0, 0.94),
        "platonic_cross_viewpoint": (0.0, 0.06, 1.0, 0.94),
        "platonic_causal_door": (0.02, 0.06, 0.98, 0.94),
    }
    crop = crop_map.get(tk, (0.0, 0.06, 1.0, 0.94))
    pip_corner = "br" if tk in ("platonic_causal_door", "platonic_object_transfer") else "bl"
    domain_badge = {
        "platonic_color_spectrum": ("Unseen: Orange+Violet", (217, 119, 6)),
        "platonic_object_transfer": ("Unseen: Can + Cereal", (25, 103, 210)),
        "platonic_cross_lingual_peg": ("Zh/Fr + Round Nut", (180, 83, 9)),
        "platonic_cross_embodiment": ("Unseen Robot: UR5e", (25, 103, 210)),
        "platonic_cross_viewpoint": ("Unseen: +42 deg Oak", (126, 34, 206)),
        "platonic_causal_door": ("3.5x Stiff Hinge", (185, 28, 28)),
    }[tk]

    out: List[Dict[str, Any]] = []
    for fi, ridx in enumerate(idxs):
        rec = raw_frames[int(ridx)]
        img = _crop_fit(rec["av"], out_w, out_h, crop=crop)
        _draw_pill(img, (7, 7), rec["step_txt"], (15, 23, 42, 195), (255, 255, 255), f_pill)
        db_txt, db_col = domain_badge
        _draw_pill(img, (out_w - 7, 7), db_txt, (*db_col, 215), (255, 255, 255), f_pill, align_right=True)
        _paste_rounded_pip(img, rec["wr"], pip_px=42, corner=pip_corner, label="Wrist")
        status = ("SOLVED", (22, 163, 74)) if rec["ok"] else ("PLAN", (100, 116, 139))
        out.append({"img": img, "status": status, "progress": fi / max(1, n_frames - 1)})
    return out


def render_platonic_primary_grid(out_path: Path, n_frames: int = 18, fps: int = 7) -> None:
    from latentlab.envs.robo_platonic_suite import ROBO_PLATONIC_TASK_SPECS

    print(f"[GIF] Rendering Pure-3D Platonic Primary 2x3 Grid -> {out_path.name} ...", flush=True)
    vp_w, vp_h = 272, 192
    all_tasks = [_rollout_platonic_primary(s, out_w=vp_w, out_h=vp_h, n_frames=n_frames) for s in ROBO_PLATONIC_TASK_SPECS]

    pad_x, pad_y = 16, 14
    top_bar_h = 34
    card_hdr_h = 40
    card_w = vp_w
    card_h = card_hdr_h + vp_h + 3
    gap_x, gap_y = 12, 12

    w = pad_x * 2 + 3 * card_w + 2 * gap_x
    h = pad_y * 2 + top_bar_h + 2 * card_h + gap_y

    f_banner = _font(15, bold=True)
    f_pill = _font(10, bold=True)
    f_title = _font(12, bold=True)
    f_sub = _font(10, bold=False)
    f_stat = _font(9, bold=True)

    frames: List[Image.Image] = []
    for t in range(n_frames):
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        draw.text(
            (pad_x, pad_y + 2),
            "LatentBench-Robo Primary: Representation & Generalization (Pure 3D MuJoCo)",
            fill=(32, 33, 36),
            font=f_banner,
        )
        _draw_pill(
            canvas,
            (w - pad_x, pad_y + 1),
            "High-Level WM Control · Zero 2D Stickers",
            (232, 240, 254, 255),
            (25, 103, 210),
            f_pill,
            align_right=True,
        )
        draw = ImageDraw.Draw(canvas)

        for idx, spec in enumerate(ROBO_PLATONIC_TASK_SPECS):
            row, col = divmod(idx, 3)
            cx = pad_x + col * (card_w + gap_x)
            cy = pad_y + top_bar_h + row * (card_h + gap_y)

            draw.rounded_rectangle([cx, cy, cx + card_w, cy + card_h], radius=8, fill=(248, 249, 250), outline=(224, 228, 232), width=1)
            draw.rounded_rectangle([cx + 7, cy + 8, cx + 10, cy + card_hdr_h - 8], radius=2, fill=(26, 115, 232))
            draw.text((cx + 16, cy + 6), spec["short_title"], fill=(32, 33, 36), font=f_title)
            draw.text((cx + 16, cy + 22), spec["subtitle"].replace("→", "->"), fill=(95, 99, 104), font=f_sub)

            item = all_tasks[idx][t]
            st_lbl, st_col = item["status"]
            _draw_pill(canvas, (cx + card_w - 7, cy + 9), st_lbl, (*st_col, 34), st_col, f_stat, align_right=True, pad_x=6, pad_y=2)
            draw = ImageDraw.Draw(canvas)

            canvas.paste(item["img"], (cx, cy + card_hdr_h))
            py0 = cy + card_hdr_h + vp_h
            draw.rectangle([cx + 1, py0, cx + card_w - 1, py0 + 2], fill=(232, 234, 237))
            pw = int((card_w - 2) * float(item["progress"]))
            if pw > 0:
                draw.rectangle([cx + 1, py0, cx + 1 + pw, py0 + 2], fill=(26, 115, 232))
            draw.rounded_rectangle([cx, cy, cx + card_w, cy + card_h], radius=8, outline=(220, 225, 230), width=1)

        frames.append(canvas)

    q_frames = [f.quantize(colors=200, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    q_frames[0].save(out_path, save_all=True, append_images=q_frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"[GIF] Saved {out_path} ({w}x{h}, {n_frames}f @ {fps}fps, {out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-only", action="store_true")
    _ = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    render_platonic_primary_grid(ASSETS / "demo_robo_track2_wm_6t.gif")


if __name__ == "__main__":
    main()

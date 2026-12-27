# `scripts/` — CLI, Benchmarks & Figure Renderers

> **Looking to play in 30 seconds?** Start with [`examples/README.md`](../examples/README.md) or run `latentbench --play` instead of diving into full GPU reproduction scripts.

## 1. Quick Entry Point

- [`run_latentlab.py`](run_latentlab.py) — Unified local CLI (`--list`, `--summary`, `--smoke-all`).

## 2. Active Primary & Community Benchmark Runners (`scripts/repro/`)

| Track / Topic | Script | Output JSON (`benchmarks/`) |
| :--- | :--- | :--- |
| **`LatentBench-Robo` Track 2 (Primary)** | [`run_v24_robo_platonic_action_primary.py`](repro/run_v24_robo_platonic_action_primary.py) | `v24_robo_platonic_action_primary.json` |
| **`LatentBench-Robo` Track 2 (Platonic)** | [`run_v23_robo_platonic_primary.py`](repro/run_v23_robo_platonic_primary.py) | `v23_robo_platonic_primary.json` |
| **`LatentBench-Robo` Track 1 (10-Task SFT)** | [`run_v19_robo_v2_jepa_suite.py`](repro/run_v19_robo_v2_jepa_suite.py) · [`run_v20_lewam_and_lewm_sft_addon.py`](repro/run_v20_lewam_and_lewm_sft_addon.py) | `v19_robo_v2_*.json` · `v20_*.json` |
| **Community Track 1 PRs (`GramReg`, `WAE`)** | [`run_v21_jepa_gramreg_addon.py`](repro/run_v21_jepa_gramreg_addon.py) · [`run_wae_robo_v2.py`](repro/run_wae_robo_v2.py) | `v21_*.json` · `v22_wae_*.json` |
| **16-Method Anti-Collapse Zoo** | [`run_v16_anti_collapse_zoo_ablation.py`](repro/run_v16_anti_collapse_zoo_ablation.py) · [`run_v16b_hacali_attribution_ablation.py`](repro/run_v16b_hacali_attribution_ablation.py) · [`run_v21b_gramreg_anticollapse_probe.py`](repro/run_v21b_gramreg_anticollapse_probe.py) | `v16_*.json` · `v16b_*.json` · `v21b_*.json` |
| **RSI JEPA Infra (Fused Kernels)** | [`rsi_jepa_infra_bench.py`](repro/rsi_jepa_infra_bench.py) · [`verify_v25_rsi_jepa_infra.py`](repro/verify_v25_rsi_jepa_infra.py) | `v25_rsi_jepa_infra_optimization.json` |
| **Scaling Infra & Sparse MoE** | [`run_v17_infra_and_moe_preliminary_probe.py`](repro/run_v17_infra_and_moe_preliminary_probe.py) | `v17_*.json` · `v17b_*.json` |
| **3-Tier Suite & Few-Step DiT / Qwen+JEV** | [`run_v14_three_tier_sim_and_hard_suite.py`](repro/run_v14_three_tier_sim_and_hard_suite.py) · [`run_v15_fewstep_dit_and_qwen_jev.py`](repro/run_v15_fewstep_dit_and_qwen_jev.py) | `v14_*.json` · `v15_*.json` |

## 3. Figure, GIF & Promo Video Renderers (`scripts/figures/`)

- [`render_robo_track2_chart.py`](figures/render_robo_track2_chart.py) — Editorial Figure 8 (`assets/fig_8_latentbench_robo_track2.png`).
- [`render_robo_track2_promo_video.py`](figures/render_robo_track2_promo_video.py) — 20s 2D minimalist Track 2 promo video (`assets/latentbench_robo_track2_promo.mp4`).
- [`render_robo_demos_gif.py`](figures/render_robo_demos_gif.py) — Live 3D MuJoCo GIFs (`demo_robo_simple_5t.gif`, `demo_robo_hard_5t.gif`, `demo_robo_track2_wm_6t.gif`).
- [`render_v19_robo_v2_chart.py`](figures/render_v19_robo_v2_chart.py) — Track 1 Unified SFT chart (`assets/fig_7_latentbench_robo_v2.png`).
- [`render_rl_latent_space_figs.py`](figures/render_rl_latent_space_figs.py) — Figures for the *Explore RL in Latent Space* blog post.

## 4. Historical Ablation Waves (`v0.1`–`v1.3`)

Earlier diagnostic waves (`run_waveA_*` through `run_waveH_*`, `run_v03_*`–`run_v13_*`, `run_s00b_*`, `run_dm01b_*`, `run_qwen35_*`) remain in [`repro/`](repro/) for full reproducibility of every JSON entry indexed in [`docs/deep_dives/EXPERIMENT_LEDGER.md`](../docs/deep_dives/EXPERIMENT_LEDGER.md).

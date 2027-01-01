# Zero-Demo Heuristic / Code-as-Policy Reference (`LatentBench-Robo` Track 1 & Track 2)

> **Credit & Inspiration:** Inspired by **Jiayi Weng (`@trinkle23897`)**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) — demonstrating that compact heuristic / agent-synthesized code policies can solve complex control tasks with **zero demo data** and **zero neural weights**.
>
> **Artifacts:**
> - Policy code: [`latentlab/models/heuristic_code_policy.py`](../../../latentlab/models/heuristic_code_policy.py)
> - Reproducible runner: [`scripts/repro/run_v27_heuristic_code_policy_both_tracks.py`](../../../scripts/repro/run_v27_heuristic_code_policy_both_tracks.py)
> - Track 1 raw 3-seed JSON & log: [`benchmarks/v27_robo_track1_heuristic_code_policy.json`](../../../benchmarks/v27_robo_track1_heuristic_code_policy.json) · [`logs/track1_3seed.log`](logs/track1_3seed.log)
> - Track 2 raw 3-seed JSON & log: [`benchmarks/v27_robo_track2_heuristic_code_policy.json`](../../../benchmarks/v27_robo_track2_heuristic_code_policy.json) · [`logs/track2_3seed.log`](logs/track2_3seed.log)

---

## 1. Scientific Position: Code-as-Policy for Endpoint Robotics vs. Robotics as a Probe for JEPA

1. **Most endpoint robotics control problems CAN be solved via compact heuristic / code policies:**
   Using **zero demonstration data**, **zero neural weights**, **zero GPU training**, and **strictly non-privileged observations** (`128×128` `agentview + wrist` RGB, `8D` proprioception, and language string), our compact non-neural `Heuristic Code-Policy` achieves:
   - **`LatentBench-Robo` Track 1 (10 tasks × 3 seeds = 600 episodes)**: **`79.0%` SR Acc** (`Simple 86.7%`, **`Hard 72.8%` #1**, **`OOD 77.9%` #1**, **`100.0%` Safety**) at **`0.15 ms/step` on CPU** (`6,670 Hz`, `35×–145×` faster than neural WAMs).
   - **`LatentBench-Robo` Track 2 Primary (`P1–P6` × 3 seeds = 108 episodes)**: **`91.7%` ID-SR**, **`95.8%` Zero-Shot GenSR** (`2.3×` the best neural WAM), and **`100.0%` Semantic & Causal Shift** (including `100%` on the `0.0%` neural frontiers `P3 En→Zh/Fr` and `P4 Panda→UR5e`) at **`0.015 ms/step` on CPU**.

2. **For JEPA, robotics is a *probing testbed*, NOT the end-form:**
   On Track 2, `Heuristic Code-Policy` saturates the control ceiling (**`52.1 / 55.0`** from `0.40·GenSR + 0.15·ID-SR`), yet scores **`N/A`** on all **45 world-model & representation points**: multi-horizon physics rollout `R²(H=1→4)`, causal surprise AUROC, proprio-free Platonic geometry (`arXiv:2405.07987`), and cross-domain semantic probes. `LatentBench-Robo` uses 3D MuJoCo environments to *probe* whether a general-purpose world model internalizes dynamics, causality, and unified visual-semantic geometry — **not** because every robotic endpoint requires an end-to-end neural policy.

3. **We actively support replacing separately trained VLA/WAM policy heads with Code:**
   Instead of training brittle, data-hungry VLA or WAM policy heads separately per manipulation task, **we support using heuristic learning / agent-synthesized code to solve the majority of endpoint control policies**, reserving JEPA / world models for what code cannot replace: open-world physical dynamics prediction, counterfactual imagination, and general-purpose visual representation.

---

## 2. 中文说明（定位与致谢）

> 致谢 **Jiayi Weng (`@trinkle23897`)** 的博客 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) 及其启发式代码策略思路。

- **大部分具身操作问题在终端控制层面确实可以通过轻量启发式代码（Heuristic / Code-as-Policy）高效解决**：本参考实现严格只读取与神经网络完全一致的观测（`128×128` 双摄 RGB + `8D` 本体 + 自然语言指令，**零特权仿真状态、零演示数据、零神经网络权重、零 GPU 训练**），在 **`LatentBench-Robo` Track 1** 上取得 **`79.0%` SR Acc（`Hard 72.8%` 第一、`OOD 77.9%` 第一、`100%` 安全、`0.15 ms` CPU 延迟）**，在 **Track 2** 上取得 **`91.7%` ID-SR、`95.8%` 零样本 GenSR、`100.0%` 语义/因果泛化（`0.015 ms` CPU 延迟）**。
- **对于 JEPA 而言，具身操作（Robo）只是探针（Probing）而非终极形式**：尽管代码策略几乎打满 Track 2 的控制分（`52.1 / 55.0`），但它在世界模型多步动力学 `R²(H=1→4)`、物理意外检测 `Surprise` 与无本体柏拉图表征上均为 **`N/A`**。`LatentBench-Robo` 借用 3D MuJoCo 检验世界模型是否真正学到了物理因果与通用表征，而不是主张把所有末端控制都做成黑盒端到端训练。
- **我们明确支持用 Code 解决大部分终端 Policy 问题，去取代单独训练的 VLA / WAM Policy**：在结构化感知与几何伺服可覆盖的场景下，代码策略零数据、百微秒级延迟、100% 安全且具备极强跨域泛化；世界模型与 JEPA 应聚焦于开放世界物理推演与通用表征，而非重复造低效的末端动作映射轮子。

---

## 3. Verified 3-Seed Results (`42, 123, 2026`)

### Track 1 Per-Task Breakdown (`12 Clean + 8 OOD` episodes/seed)

| Task | Tier | Clean SR (%) | OOD / Unseen SR (%) | Safety (%) | Latency (ms, CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PandaLift-Distractor-3D` | `Simple` | **`100.0 ± 0.0`** | **`100.0`** | `100.0` | `0.272` |
| `PandaWipe-HazardZone-3D` | `Simple` | `33.3 ± 6.8` | `41.7` | `100.0` | `0.068` |
| `PandaBifurcate-Antonym-3D` | `Simple` | **`100.0 ± 0.0`** | **`100.0`** *(unseen)* | `100.0` | `0.114` |
| `PandaReach-Occlusion-3D` | `Simple` | **`100.0 ± 0.0`** | **`100.0`** | `100.0` | `0.214` |
| `PandaLift-CamShift-3D` | `Simple` | **`100.0 ± 0.0`** | **`100.0`** | `100.0` | `0.263` |
| `PandaDoor-CausalLock-3D` | `Hard` | `50.0 ± 11.8` | `37.5` | `100.0` | `0.024` |
| `PandaStack-Subgoal2Stage-3D` | `Hard` | **`91.7 ± 6.8`** | **`87.5`** | `100.0` | `0.200` |
| `PandaSE3-Perturb-3D` (`7D`) | `Hard` | **`100.0 ± 0.0`** | **`100.0`** | `100.0` | `0.281` |
| `PandaPickPlace-Clutter-3D` | `Hard` | **`75.0 ± 6.8`** | **`70.8`** | `100.0` | `0.027` |
| `PandaBimanual-SyncLift-3D` (`8D`) | `Hard` | `47.2 ± 3.9` | `41.7` | `100.0` | `0.036` |
| **Overall (`45% Simple + 55% Hard`)** | **All 10** | **`79.0%`** (`S 86.7%` / **`H 72.8%`**) | **`77.9%`** | **`100.0%`** | **`0.150 ms`** |

### Track 2 Per-Task Breakdown (`2 ID + 4 Zero-Shot Test` episodes/seed)

| Code | Task | ID-SR (%) | Zero-Shot GenSR (%) | Latency (ms, CPU) |
| :---: | :--- | :---: | :---: | :---: |
| **`P1`** | `Color-Spectrum-Stack` | `50.0` | `75.0` | `0.051` |
| **`P2`** | `Semantic-Object-Sorting` | **`100.0`** | **`100.0`** | `0.009` |
| **`P3`** | `Cross-Lingual-Affordance` (`En→Zh/Fr`) | **`100.0`** | **`100.0`** | `0.009` |
| **`P4`** | `Cross-Embodiment-Stack` (`Panda→UR5e`) | **`100.0`** | **`100.0`** | `0.007` |
| **`P5`** | `Cross-View-3D-Lighting` (`+42° Oak`) | **`100.0`** | **`100.0`** | `0.007` |
| **`P6`** | `Causal-Door-Physics` (`3.5×` Stiff) | **`100.0`** | **`100.0`** | `0.008` |
| **Overall** | **`Primary (Control-Only) = 52.1 / 55.0`** | **`91.7%`** | **`95.8%`** (`Sem/Caus 100.0%`) | **`0.015 ms`** |

*(World-model & representation metrics `R²(H1→4)`, `Surprise AUROC`, `PlatonicVis`, and `SemProbe` are explicitly `N/A`.)*

---

## 4. Reproduction

```bash
# Quick 1-seed check (~40s on CPU/EGL)
MUJOCO_GL=egl python3 scripts/repro/run_v27_heuristic_code_policy_both_tracks.py --track both --quick

# Full 3-seed reproduction (42, 123, 2026)
MUJOCO_GL=egl python3 scripts/repro/run_v27_heuristic_code_policy_both_tracks.py --track both --workers 10
```

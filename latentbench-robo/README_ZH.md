# `LatentBench-Robo` — Track 2 主榜（表征与泛化）+ Track 1（统一 SFT）

> [返回中文首页](../README_ZH.md) · [English](README.md) · [提交与复核规范](../docs/SUBMISSION_RULES.md)

**`LatentBench-Robo`** 基于零外部数据下载、内置脚本专家的纯 3D MuJoCo 环境评估具身世界模型与 JEPA 控制器：
- **Track 2 · Primary（`动作优先 · 表征与泛化主榜`，`20` 模型）**：参照 *The Platonic Representation Hypothesis*（[arXiv:2405.07987](https://arxiv.org/abs/2405.07987)），以 **70% 具身动作控制与多步展开动力学 + 30% 无本体柏拉图表征** 为综合主分，评测 `P1–P6`（CIELAB 颜色、物体类别、英→中/法、`Panda→UR5e`、`+42°` 视角与因果门锁物理）。
- **Track 1（`Robo-Std SFT`，`15` 模型）**：统一同预算 SFT 协议下的 **10 项 JEPA 定制 3D MuJoCo 任务（`5 Simple + 5 Hard`）**。

---

## 一、Track 2 · Primary：表征与泛化主榜（`P1–P6` · 3 Seeds · `20` 模型）

<p align="center">
  <img src="../assets/fig_8_latentbench_robo_track2.png" alt="LatentBench-Robo Primary 动作优先表征与泛化主榜" width="98%" />
</p>

<p align="center">
  <img src="../assets/demo_robo_track2_wm_6t.gif" alt="LatentBench-Robo Primary 纯 3D 任务演示 P1-P6" width="98%" /><br />
  <sub><i>纯 3D MuJoCo 高层语义控制闭环演示（<code>P1–P6</code>，零 2D 贴图）：CIELAB 颜色泛化、四物体语义分拣、英→中/法跨语言装配、Panda→UR5e 跨本体、+42° 三维视角与因果弹簧门锁物理。</i></sub>
</p>

> **动作优先评测协议（`70% 动作控制与动力学 + 30% 无本体柏拉图表征`）**：每任务锁定 `48` 条源域轨迹（`24` 条源域专家 + `24` 条无标注物理探索；BC 仅训专家演示，世界模型通过 Hindsight 目标重标定与统一 `H=4` 规划零样本泛化，`3` 种子 `42, 123, 2026`，严格零测试任务泄漏）。
> **`Primary = 0.40·GenSR + 0.15·ID-SR + 0.15·ActionDyn(0.65·H1..4 R² + 0.35·意外AUROC) + 0.15·无本体Platonic + 0.15·跨域语义探针`**。

| 分组 | 方法 | **`Primary`** | `ID-SR%` | `GenSR%` | `语义/因果%` | `TTC` | `R²(H1→4)%` | `意外%` | `无本体Plat%` | `语义探针%` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`预训练 WAM`** | **LeWAM（`DINOv2 · Flow Noise-Steer`）** | **`53.5 ± 1.4`** | **`80.5%`** | **`41.7%`** | **`29.2%`** | `+5.5%` | **`25.3%`** *(34→17)* | `99.5%` | `47.2%` | `66.7%` |
| *`代码策略参考`* | *[**Heuristic Code-Policy（`零演示 · 非神经`）**](../docs/robo/heuristic_code_policy/README.md)* | *`52.1 ± 0.0` *(控制/55)** | ***`91.7%`*** | ***`95.8%`*** | ***`100.0%`*** | *`+0.0%`* | *N/A* | *N/A* | *N/A* | *N/A* |
| **`预训练 JEPA *`** | **DINO-WM `*`（`DINOv2-S CEM`）** | **`51.2 ± 1.3`** | `77.8%` | `37.5%` | **`29.2%`** | `+1.4%` | `23.2%` *(33→14)* | **`99.6%`** | `47.1%` | `66.7%` |
| **`预训练 WAM`** | **JAM-Small（`PR #2 · DINOv3+SigLIP`, 零本体）** | **`46.1 ± 2.9`** | `72.2%` | `20.8%` | `18.8%` | `+7.0%` | `24.4%` *(**36**→15)* | `96.1%` | **`49.8%`** | **`80.6%`** |
| **`从头 JEPA *`** | **LatentLab（`HA-CALI + OpenJev *`）** | **`42.4 ± 2.8`** | `69.4%` | `29.2%` | `25.0%` | **`+20.8%`** | `15.9%` *(24→6)* | `65.0%` | `38.6%` | `63.4%` |
| **`预训练 JEPA *`** | **V-JEPA 2-AC `*`（`ViT-g` 1-Step CEM）** | **`42.2 ± 0.9`** | `66.7%` | `19.4%` | `12.5%` | `+8.3%` | `17.4%` *(28→10)* | `96.9%` | `44.2%` | `73.2%` |
| **`从头 WAM`** | **LeWAM-Scratch（`+Flow Noise-Steer`）** | **`39.8 ± 3.1`** | `69.4%` | `19.4%` | `18.8%` | `+11.1%` | `9.2%` *(11→5)* | `80.0%` | `39.9%` | `70.4%` |
| *`BC 下界参考`* | *Flow-Diffusion (`8-Step`) / MLP-BC [BC 参考]* | *`35.7` / `35.5`* | *`75–83%`* | *`18–22%`* | ***`0.0%`*** | *`+0.0%`* | *N/A* | *N/A* | *`42–48%`* | *`52–67%`* |
| **`从头 JEPA *`** | **LeWM + GramReg `*`（`PR #3 · CEM`）** | **`35.1 ± 3.4`** | `47.2%` | `19.4%` | `22.9%` | `+11.1%` | `15.6%` *(27→5)* | `44.4%` | `36.8%` | `72.2%` |
| **`从头 MBRL *`** | **TD-MPC2 `*`（`SimNorm Q-MPPI`）** | **`33.7 ± 3.6`** | `52.8%` | `22.2%` | `20.8%` | `+11.1%` | `0.0%` | `55.5%` | `33.1%` | `60.2%` |
| *`BC 下界参考`* | *ACT (`CVAE`) / Offline IQL / DDPM-10 [参考]* | *`33.2` / `29.9` / `19.8`* | *`17–69%`* | *`0–18%`* | *`0–4%`* | *`+0.0%`* | *N/A* | *N/A* | *`42–46%`* | *`48–73%`* |
| **`从头 WAM`** | **GramReg-WAM（`PR #3 · PRAG-Reflow`）** | **`33.1 ± 3.5`** | `47.2%` | `13.9%` | `14.6%` | `+13.9%` | `6.2%` *(11→2)* | `84.8%` | `40.0%` | `63.0%` |
| **`从头 WAM`** | **WAE-JEPA（`PR #4 · 0-Reg+8KB 记忆`）** | **`31.8 ± 3.1`** | `38.9%` | `15.3%` | `18.8%` | `+12.5%` | `1.3%` | `87.9%` | `42.1%` | `58.8%` |
| **`从头专才`** | **INTACT-Zero（关键点 + SigLIP）** | **`30.4 ± 2.7`** | `52.8%` | `5.5%` | `6.2%` | `+2.8%` | `12.6%` *(22→3)* | `78.5%` | `40.8%` | `58.3%` |
| **`从头 JEPA *`** | **LeWM `*`（`SIGReg` 无 EMA · CEM）** | **`28.6 ± 2.5`** | `44.4%` | `8.3%` | `10.4%` | `+5.6%` | `13.2%` *(21→7)* | `57.6%` | `37.7%` | `57.4%` |
| *`VLM 上界参考`* | *Qwen3.5-2B 直出 VLA / `+ JEV *` [VLM 参考]* | *`25.7` / `22.6`* | *`56%` / `28%`* | *`4.2%` / `1.4%`* | ***`0.0%`*** | *`+0–1.4%`* | *N/A / `3.7%`* | *N/A / `7.4%`* | *`38–40%`* | *`65–76%`* |
| **`从头基线`** | **Vanilla JEPA（`Base L2`）** | **`14.2 ± 1.4`** | `8.3%` | `1.4%` | `2.1%` | `+1.4%` | `1.4%` *(5→0)* | `43.0%` | `36.8%` | `29.6%` |

<details>
<summary><b>展开纯 3D 高层语义任务明细（<code>P1–P6</code>）与逐项零样本泛化成功率</b></summary>

| 编号 | 任务（纯 3D MuJoCo） | 训练源域 → 零样本未见目标域 | 3-Seed 实测领先结果 |
| :---: | :--- | :--- | :--- |
| **`P1`** | `CIELAB 颜色泛化` (`Stack`) | 红/黄/蓝方块 → 未见橙/紫方块 + 顺序翻转 + 8 色 CIELAB 色轮 | `DINO-WM 67%`, `LeWAM 58%`, `LatentLab 42%`, `JAM / V-JEPA2 33%` |
| **`P2`** | `物体语义泛化` (`PickPlace`) | 四物体杂物桌：牛奶+面包专家 → 零样本 4 步罐头+麦片 | `LeWAM / DINO-WM 17%`, `JAM / LatentLab / LeWAM-Scr / GramReg 8%` *(全员 BC `0%`)* |
| **`P3`** | `跨语言功能词` (`NutAssembly`) | 英文 `SquareNut→Peg1` → 未见中文/法文 `RoundNut→Peg2` | `0.0%` *(开放前沿)* |
| **`P4`** | `跨本体迁移` (`Stack`) | 白色 Franka `Panda` → 未见蓝银 `UR5e` + Robotiq 夹爪 | `0.0%` *(开放前沿)* |
| **`P5`** | `+42° 三维视角` (`Stack`) | 正面机位中性光 → `+42°` 真实三维旋转机位 + 暖光 + 橡木桌 | `LeWAM 75%`, `DINO-WM 42%`, `LatentLab / V-JEPA2 33%` |
| **`P6`** | `因果门锁物理` (`Door`) | 标准弹簧锁 → `3.5×` 高阻尼突变 + 不可逆卡锁风险 | `LeWAM / DINO-WM 100%`, `LatentLab 92%`, `GramReg / TD-MPC2 83%`, `WAE 75%` *(全员 BC `0%`)* |

</details>

- **动作优先下 `LeWAM` 全场登顶（`53.5` #1）**：同为 `DINOv2-S` 底座，**`LeWAM (+Flow Noise-Steer)`（`53.5`、`GenSR 41.7%`、`R² 25.3%`）** 在全部核心指标上超越纯 CEM 的 **`DINO-WM *`（`51.2`、`37.5%`、`23.2%`）**；从头训练对照组中，**`LeWAM-Scratch`（`39.8`）** 同样大幅领先纯 CEM **`LeWM *`（`28.6`）** **`+11.2`** 分。
- **综合权重消除预训练底座虚高**：在 `70% Action + 30% Platonic` 标尺下，单步冻结 **`V-JEPA 2-AC *`（`42.2`、`GenSR 19.4%`）** 回归合理中上位置，位于 `LeWAM (53.5)`、`DINO-WM * (51.2)`、`JAM-Small (46.1)` 与纯从头 **`LatentLab HA-CALI *`（`42.4`、`TTC +20.8%` 全场第一）** 之后；**`JAM-Small`** 以零本体拿下无本体柏拉图表征（`49.8%` / `SemProbe 80.6%`）与 `H=1` 物理保真（`35.9%`）双第一。
- **动作动力学与柏拉图表征双轮驱动（`r = +0.64` / `r = +0.49`）**：4 组反应式 BC 在源域表现强劲（`ID 69–83%`），但在语义与因果偏移（`P2/P6`）上全线跌至 **`0.0%`**；`P3`（英→中/法）与 `P4`（`Panda→UR5e`）在神经网络组保持 `0.0%` 开放前沿。
- **启发式代码策略 vs. JEPA 探针定位** *(致谢 [Jiayi Weng / `@trinkle23897`](https://trinkle23897.github.io/beating-neural-nets/))*: 零演示非神经 [`Heuristic Code-Policy`](../docs/robo/heuristic_code_policy/README.md) 取得 **`91.7%` ID-SR、`95.8%` 零样本 GenSR 与 `100.0%` 语义/因果泛化**（控制项 `52.1 / 55.0` @ `0.015 ms` CPU），但世界模型动力学与柏拉图表征项均为 **`N/A`**——印证了**大部分具身问题到终端确实可用启发式代码解决，我们支持用 Code 取代单独训练的 VLA / WAM Policy；而对 JEPA 来说，Robo 只是 Probing（探针）而非终极形式**。

---

## 二、Track 1 统一 SFT 子榜（`15` 模型 · 3 Seeds · `Robo-Std`）

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo Track 1 全员 SFT 统一排行榜" width="98%" />
</p>

> **角色标注（按架构设计本身划分，而非按做过什么任务）**：**`Baseline`** = 非 JEPA 策略基线（`Flow-Diffusion`） · **`Generalist *`** = 领域无关的通用潜空间世界模型 / JEPA 架构（`DINO-WM`、`LeWM + GramReg`、`LeWM`、`LatentLab`、`TD-MPC2`） · **`Specialist`** = 面向具身操作专项设计的架构（`WAE`、`JAM-Small`、`GramReg-WAM`、`LeWAM`、`INTACT-Zero`）。
>
> **评测权重说明**：下表全部方法均在相同预算下进行 **逐任务 SFT（Per-Task SFT）**（每任务 `2,400` 步 `seed=42` 数据 × `3` 种子 `42, 123, 2026`，单模型共 `600` 局实时 3D 闭环）。主指标 **`SR Acc (%) = 0.45 × Simple (5T) + 0.55 × Hard (5T)`**；延迟按各 JSON 实测 GPU 标注（`H200` / `RTX 6000 Ada` / `RTX 3090`）。

| 角色标注 | 方法（`*` = 通用世界模型架构） | 骨干 / 范式 | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / 未见%` | 延迟 | 来源 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Specialist`** | **WAE（`Flow-Steer` · 无正则）** *(0-Reg, 0-EMA)* | `从头 WAE-JEPA + 8KB 记忆` | 97.2% | **65.0%** | **`79.5%`** | **`67.1%`** | `9.49 ms` *(6000 Ada)* | [PR #4](https://github.com/WayneJin0918/LatentLab/pull/4) · [指南](../docs/robo/wae/README.md) · [arXiv:2612.29977](https://arxiv.org/abs/2612.29977) |
| **`Specialist`** | **WAE（`1-Shot` · 无正则）** *(0-Reg, 0-EMA)* | `从头 WAE-JEPA + 8KB 记忆` | **97.8%** | 64.4% | **`79.4%`** | **`67.1%`** | `5.26 ms` *(6000 Ada)* | [PR #4](https://github.com/WayneJin0918/LatentLab/pull/4) · [指南](../docs/robo/wae/README.md) |
| *`代码策略参考`* | *[**Heuristic Code-Policy（`零演示 · 零权重`）**](../docs/robo/heuristic_code_policy/README.md)* | *`非神经 CV + 几何伺服`* | *`86.7%`* | ***`72.8%`*** | ***`79.0%`*** | ***`77.9%`*** | ***`0.15 ms`*** *(CPU)* | [指南](../docs/robo/heuristic_code_policy/README.md) · [致谢 `@trinkle23897`](https://trinkle23897.github.io/beating-neural-nets/) |
| **`Specialist`** | **JAM-Small（`DINOv3-S + SigLIP`）** *(纯视觉+语言, 64-clip)* | `预训练 WAM (JEPA+VISReg)` | 74.4% | 63.9% | **`68.6%`** | `59.2%` | `21.8 ms` | [Mengmouxu/JAM](https://github.com/Mengmouxu/JAM) · [PR #2](https://github.com/WayneJin0918/LatentLab/pull/2) · [指南](../docs/robo/jam/README.md) |
| **`Specialist`** | **GramReg-WAM（`1-Step PRAG-Reflow`）** | `从头 GramReg WAM` | 56.1% | 50.0% | **`52.7%`** | 44.2% | `7.00 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Specialist`** | **GramReg-WAM（`+PRAG-Steer MPC`）** | `从头 GramReg WAM + MPC` | 57.2% | 48.3% | **`52.3%`** | 46.2% | `13.2 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Specialist`** | **LeWAM（`+Noise-Steer MPC`）** | `具身 WAM (JEPA+Flow)` | 58.3% | 34.4% | **`45.2%`** | `37.9%` | `6.32 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818) |
| **`Baseline`** | **Flow-Diffusion（`8-Step`）** | `非 JEPA 流扩散` | 52.8% | 36.7% | **`43.9%`** | 33.3% | `2.92 ms` | 流扩散动作分块基线 |
| **`Specialist`** | **LeWAM（`Flow-JEPA` 直出）** | `具身 WAM (JEPA+Flow)` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) |
| **`Generalist *`** | **DINO-WM `*`（冻结 `DINOv2`）** | `冻结 DINOv2-S` | 67.2% | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) |
| **`Generalist *`** | **LeWM + GramReg `*`（`KalmanBelief`）** | `从头 GramReg JEPA` | 36.1% | 38.9% | **`37.6%`** | 34.2% | `6.87 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Generalist *`** | **LeWM `*`（`SIGReg` 无 EMA）** | `从头 JEPA` | 42.8% | 28.3% | **`34.8%`** | 32.5% | **`2.00 ms`** | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `从头 JEPA` | 39.4% | 13.9% | **`25.4%`** | 24.6% | `2.53 ms` | 跨领域 JEPA（[LatentLab](https://github.com/WayneJin0918/LatentLab)） |
| **`Generalist *`** | **TD-MPC2 `*`（`SimNorm` MPPI）** | `从头 MBRL` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) |
| **`Specialist`** | **INTACT-Zero（社区版 · 语言）** | `具身关键点 JEPA` | 11.7% | 0.0% | **`5.2%`** | 5.8% | `2.84 ms` | 社区复现（[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)） |
| `Specialist` | INTACT-Zero（社区版 · 视觉目标） | `具身关键点 JEPA` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | 社区复现（Oracle 目标帧） |

<details>
<summary><b>展开 10 项任务逐项闭环成功率（Clean SR %，3-Seed 均值，15 模型）</b></summary>

| 角色 | 方法 | `干扰抓` | `禁区擦` | `反义分叉` | `黑屏遮挡` | `机位色偏` | `因果锁` *(H)* | `双段堆叠` *(H)* | `7D扰动` *(H)* | `杂物分拣` *(H)* | `14D双臂` *(H)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Specialist` | **WAE（`Flow-Steer` · PR #4）** | **100.0** | **88.9** | **100.0** *(未见 42%)* | **100.0** | 97.2 | 41.7 | **80.6** | 94.4 | 63.9 | 44.4 |
| `Specialist` | **WAE（`1-Shot` · PR #4）** | **100.0** | **88.9** | **100.0** | **100.0** | **100.0** | 41.7 | 77.8 | 94.4 | 66.7 | 41.7 |
| *`代码策略`* | *[**Heuristic Code-Policy（`零演示`）**](../docs/robo/heuristic_code_policy/README.md)* | ***100.0*** | *33.3* | ***100.0*** *(未见 100%)* | ***100.0*** | ***100.0*** | *50.0* | ***91.7*** | ***100.0*** | ***75.0*** | *47.2* |
| `Specialist` | **JAM-Small（`DINOv3-S + SigLIP` · PR #2）** | 52.8 | 86.1 | **100.0** *(未见 83%)* | 69.4 | 63.9 | 63.9 | 41.7 | **97.2** | 61.1 | **55.6** |
| `Specialist` | **GramReg-WAM（`PRAG-Reflow` · PR #3）** | 69.4 | 72.2 | **100.0** | 19.4 | 19.4 | 27.8 | 50.0 | 66.7 | **75.0** | 30.6 |
| `Specialist` | **GramReg-WAM（`+PRAG-Steer` · PR #3）** | 69.4 | 72.2 | **100.0** | 25.0 | 19.4 | 25.0 | 47.2 | 63.9 | 72.2 | 33.3 |
| `Specialist` | **LeWAM（`+Noise-Steer MPC`）** | 61.1 | 75.0 | 88.9 | 13.9 | 52.8 | **83.3** | 16.7 | 25.0 | 33.3 | 13.9 |
| `Baseline` | Flow-Diffusion（`8-Step`） | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | 25.0 | 69.4 | 19.4 | 27.8 |
| `Specialist` | **LeWAM（`Flow-JEPA`）** | 66.7 | 83.3 | 75.0 | 30.6 | 47.2 | 69.4 | 16.7 | 11.1 | 22.2 | 22.2 |
| `Generalist *` | **DINO-WM `*`（`DINOv2`）** | 69.4 | 58.3 | **100.0** | 66.7 | 41.7 | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| `Generalist *` | **LeWM + GramReg `*`（PR #3）** | 0.0 | 80.6 | **100.0** | 0.0 | 0.0 | 61.1 | 30.6 | 0.0 | 66.7 | 36.1 |
| `Generalist *` | **LeWM `*`（`SIGReg` 无 EMA）** | 2.8 | 69.4 | **100.0** | 25.0 | 16.7 | 19.4 | 27.8 | 13.9 | 66.7 | 13.9 |
| `Generalist *` | **LatentLab · HA-CALI+GRU `*`** | 8.3 | 72.2 | 75.0 | 41.7 | 0.0 | 44.4 | 0.0 | 0.0 | 25.0 | 0.0 |
| `Generalist *` | TD-MPC2 `*`（`SimNorm`） | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| `Specialist` | INTACT-Zero（语言切空间） | 0.0 | 8.3 | 50.0 *(未见 50%)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `Specialist` | INTACT-Zero（视觉目标） | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

</details>

---

## 三、Track 1 核心结论

- **`WAE (PR #4)` 100% 从头训练且零分布正则（`0-SIGReg`、`0-EMA`）刷新 Track 1 第一（`79.5%` SR Acc、`67.1%` OOD）**：通过 Action-First 热身 + 马尔可夫逆动力学锚定 + 无动作 `8 KB` 循环记忆写入，在 `30/30` 次运行中零坍缩（`CollapseGuard std ∈ [0.60, 0.68]`），拿下 `干扰抓 / 反义分叉 / 黑屏遮挡 / 机位色偏` 满贯、`双段堆叠 80.6%` 与 `7D扰动 94.4%`（`5.26–9.49 ms/step`，`100%` 安全；4-Lock 上下文与双端点披露详见 [`docs/robo/wae/README.md`](../docs/robo/wae/README.md)）。
- **`JAM-Small (PR #2)` 领跑预训练视觉 WAM（`68.6% ± 4.4%` SR、`59.2%` OOD，纯双摄 RGB + SigLIP 无本体）**：微调 `DINOv3-S/16` 后 8 层 + 双路 `VISReg`，保持 `7D扰动 97.2%`、`14D双臂 55.6%`（#1）与 `反义未见改写 83.3%`（#1，`21.8 ms/step`、`100%` 安全）。
- **`GramReg-WAM` 与 `LeWM + GramReg *` (PR #3) 推进卡尔曼 Gramian 防坍缩与单步 `PRAG-Reflow`（`52.7%` SR / `Hard 50.0%`）**：触碰保护可控性-卡尔曼 Gramian 正则 + 单步耦合 `PRAG-Reflow` 在 RTX 3090 上以 `7.00 ms` 达到 **`52.7%` SR**（`杂物分拣 75.0%` #1、`堆叠 50.0%`、`7D扰动 66.7%`，较 `LeWAM` 净增 `+7.5%`）；**`LeWM + GramReg *`** 在从头训练通用 `Generalist *` 中拿下 `Hard-5T 38.9%`（`因果锁 61.1%`、`14D双臂 36.1%`）与 `OOD 34.2%` 双第一。
- **`LeWAM (+Noise-Steer MPC)`（`45.2%`）与 `DINO-WM *`（`40.3%`）**：`LeWAM` 保持 `因果门锁` 全场第一（`83.3%`）；冻结 `DINO-WM *` 在 `Simple-5T` 达 `67.2%`。
- **`LeWM *`（`34.8% @ 2.00 ms / 500 Hz`）与 `LatentLab · HA-CALI + GRU *`（`25.4%`，`97%` OOD 留存）**：仍是速度最快的从头通用世界模型锚点（`2.00–2.53 ms`）。

---

## 四、Track 1 任务设计与评测协议（`Robo-Std`）

<p align="center">
  <img src="../assets/demo_robo_simple_5t.gif" alt="LatentBench-Robo Simple-5T 实机 MuJoCo 演示" width="98%" /><br />
  <img src="../assets/demo_robo_hard_5t.gif" alt="LatentBench-Robo Hard-5T 实机 MuJoCo 演示" width="98%" /><br />
  <sub><i>3D MuJoCo 实机闭环演示（主视角 + 右下角腕部画中画）：上排为 5 项 Simple 任务（蓝标），下排为 5 项 Hard 任务（陶土标）。</i></sub>
</p>

- **统一观测与动作**：`128×128` 独立 `agentview + wrist` 双摄 + `8D` 本体 + `CLIP-B/32` 指令嵌入 + `4D / 7D OSC_POSE / 8D 14-DoF 双臂` 动作块（`K=4`，每 `2` 步重规划）。
- **锁定 SFT 预算**：每任务 `2,400` 步离线轨迹（`78%` 内置脚本专家 + `22%` 噪声纠偏）、`540` 步更新、`3` 独立种子（`42, 123, 2026`）。

| 级别 | 任务名 | 动作维 | 探测的 JEPA 核心机制 |
| :---: | :--- | :---: | :--- |
| `Simple` | `PandaLift-Distractor-3D` | `4D` | 动态视觉干扰条 + 红色干扰块（防坍缩 / 抗方差劫持） |
| `Simple` | `PandaWipe-HazardZone-3D` | `4D` | 桌面随机猩红禁区（反事实安全规划） |
| `Simple` | `PandaBifurcate-Antonym-3D` | `4D` | 同帧起手 4 路反义指令分叉 + 未见改写 OOD |
| `Simple` | `PandaReach-Occlusion-3D` | `4D` | 周期 4 步双摄全黑窗（POMDP 潜空间想象） |
| `Simple` | `PandaLift-CamShift-3D` | `4D` | 相机外参抖动 + 动态色偏不变性 |
| **`Hard`** | `PandaDoor-CausalLock-3D` | `4D` | 非单调弹簧锁扣（`≥ 1.05 rad`）+ 不可逆卡锁 |
| **`Hard`** | `PandaStack-Subgoal2Stage-3D` | `4D` | 两阶段抓取 → 搬运 → 堆叠任务记忆 |
| **`Hard`** | `PandaSE3-Perturb-3D` | **`7D`** | `7-DoF OSC_POSE` 偏航对齐 + 局中横向冲击恢复 |
| **`Hard`** | `PandaPickPlace-Clutter-3D` | `4D` | 杂物多格跨隔板精准分拣 |
| **`Hard`** | `PandaBimanual-SyncLift-3D` | **`8D`** | `14-DoF` 双臂同步协同抓举重锅 |

---

## 五、快速测试、社区自报分数与复核规范

> [!IMPORTANT]
> **社区自报分数强制复核规则（完整细则见 [`docs/SUBMISSION_RULES.md`](../docs/SUBMISSION_RULES.md)）：**
> 每次通过 PR / Issue 汇报自测分数时，**必须**同步提交以下材料以便维护者与社区复核（Verify）：
> 1. **完整 3-Seed 运行日志（Logs，`42, 123, 2026`）**：包含实际执行的完整 CLI 命令、git commit SHA、GPU 型号、总耗时及逐任务/逐种子 `CollapseGuard` 与评测输出。
> 2. **逐任务/逐种子细节 JSON（`benchmarks/<version>_<method>.json`）**：落盘为新的版本化 JSON（禁止覆盖历史文件），包含 `sr_per_seed`、`ood_or_unseen_sr`、`safety_compliance`、`step_latency_ms`、`collapse_guard`、模型来源及 4-Lock 公平协议披露。
> 3. **可复现脚本与方法说明**（`scripts/repro/run_<method>.py` + `docs/robo/<method>/README.md`），且本地 `ruff check` 与 `pytest -v tests/` 全部通过。

```bash
# 快速单任务验证（--quick：< 2 分钟，1 seed，900 步，零外部下载）
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode worker --task panda_door_causal --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out /tmp/robo_quick.json

# 复现 Primary（动作优先表征与泛化主榜 P1-P6）并重绘 图 8 / 纯 3D 演示 GIF
python3 scripts/repro/run_v24_robo_platonic_action_primary.py --mode coordinator --gpus 0,1,2,3 --mj-python "$LATENTBENCH_MUJOCO_PYTHON"
python3 scripts/figures/render_robo_track2_chart.py
python3 scripts/figures/render_robo_demos_gif.py --mj-python "$LATENTBENCH_MUJOCO_PYTHON"

# 复现 Track 1：PR #3 (GramReg) / PR #4 (WAE) 并重新渲染图 7
python3 scripts/repro/run_v21_jepa_gramreg_addon.py --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out /tmp/v21_gramreg.json
python3 scripts/repro/run_wae_robo_v2.py --quick --tasks panda_lift_distractor panda_stack_2stage
python3 scripts/figures/render_v19_robo_v2_chart.py
```

**开放社区认领**：`VLA-JEPA` · `WorldVLA` · `LeRobot (ACT / Diffusion)` · `OpenPI (π0)` · `DreamZero` · `NWM` · 单权重 10 任务联合通才。

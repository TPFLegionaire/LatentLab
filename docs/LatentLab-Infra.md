# LatentLab-Infra：用 ResearchBoost 范式对全家族 JEPA 做本地 RSI 系统优化（Blog #3 选题预备与实测蓝图）

> **文档定位：** LatentLab 系列第三篇技术长文（**Blog #3**）的选题预备、架构蓝图与本地首轮 RSI（Recursive Self-Improvement）实测账本。  
> **系列承接：**
> - **Blog #1** [`Why JEPA, What JEPA`](../posts/why-jepa-what-jepa.html)：回答 JEPA 的不可替代生态位与 15 种防坍缩/三阶段训练配方；
> - **Blog #2** [`Explore RL in Latent Space`](../posts/explore-rl-in-latent-space.html)：回答潜空间强化学习的流形探索、机制探针与并行搜索边界；
> - **Blog #3（本文预备）** **`LatentLab-Infra`**：参考 **[`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent)**（*"ResearchBoost: RSI starts with Infra"*）方法论，系统回答：**为什么 JEPA 的训练与推理基建和 LLM 完全不同？如何用带严格等价验证的 RSI 闭环把全部 JEPA 模型榨出 1.5×–50× 加速？**
>
> **可复现代码与原始账本：**
> - 核心内核与运行时加速库：[`latentlab/infra/jepa_kernels.py`](../latentlab/infra/jepa_kernels.py) · [`latentlab/infra/moe_jepa.py`](../latentlab/infra/moe_jepa.py) · [`latentlab/infra/rl_infra.py`](../latentlab/infra/rl_infra.py) · [`latentlab/infra/pretrain_infra.py`](../latentlab/infra/pretrain_infra.py)
> - 冻结基准与 A-B-A + N0/N1/N2 等价验证脚本：[`scripts/repro/rsi_jepa_infra_bench.py`](../scripts/repro/rsi_jepa_infra_bench.py) · [`scripts/repro/verify_v25_rsi_jepa_infra.py`](../scripts/repro/verify_v25_rsi_jepa_infra.py)
> - 完整原始 JSON 账本：[`benchmarks/v25_rsi_jepa_infra_optimization.json`](../benchmarks/v25_rsi_jepa_infra_optimization.json)

---

## 一、核心立意：为什么 "RSI Starts with JEPA Infra"？

在 [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent) 提出的 **"RSI starts with Infra"** 范式中，AI 在自主发现新算法或新架构之前，最先应该掌握的是**对自身研发基础设施（训练循环、算子融合、定制 Triton 内核、推理规划器）的自主性能工程优化**——原因极其务实：
1. **反馈稠密且可验证**：系统优化的加速比（`ms` / `steps/s` / 显存）是确定性、秒级可测的，并且可以通过冻结的 **分级等价验证器（N0 逐位/机器精度 → N1 统计与配对种子轨迹 → N2 下游单测与控制语义）** 彻底杜绝“破坏数值收敛换提速”的 Reward Hacking。
2. **乘数效应**：把 JEPA 训练和潜空间想象加速 `2×–10×`，等于直接把科研团队的 GPU 探索预算放大 `2×–10×`。

### 为什么不能直接套用 LLM Infra（Megatron / vLLM / SGLang）？

通过对 LatentLab 内全部 **10 大类 JEPA 模型** 在 NVIDIA H200 (`PyTorch 2.10.0+cu126`, `Triton 3.4.0`) 上做 `torch.profiler` 剖析，我们发现 **JEPA 世界模型有 6 个 LLM Infra 完全没有的特有系统病灶**：

| # | JEPA 特有系统病灶 | Profiler 实测铁证（H200 Baseline） | 根因与 LLM 的本质差异 |
| :---: | :--- | :--- | :--- |
| **1** | **CPU 发射饥饿 + `compute_loss()` 逃逸 `torch.compile`** | `HazardAwareHJEPA` 3 步：`Self CPU = 175.15 ms` vs `Self CUDA = 66.15 ms`（**GPU 62.2% 时间空转**，`2,218` 次内核发射/步） | `torch.compile(model)` 只包装 `forward()`；JEPA 多头世界模型全靠 `compute_loss()` 串联在线编码、EMA 目标编码、多步展开与 `HA-CALI` 读出，且返回 dict 含 6–8 个 `.item()` 强制同步。 |
| **2** | **反坍缩正则（`SIGReg`）显存与 SFU 爆炸** | `(8192, 256), M=128` 一次 `epps_pulley_sigreg` 吃 `184–208 MB` 显存、`0.87–2.96 ms` | LLM 只有交叉熵；12+ 个 JEPA 模型每步都要算 Epps-Pulley 特征函数，朴素实现每步 H2D 分配 `t_pts` 并物化 `(N, M, 4)` 张量、做 `4×` 超越函数 `cos/sin`。 |
| **3** | **双网络 EMA 逐张量同步税** | 50 次 `update_ema()` 耗 **`27.8–30.4 ms`**（`555 µs/次`），8 个 JEPA 类全部用 Python `for` 循环 | LLM 训练无动量教师；JEPA 在线编码器与 EMA 目标编码器每步同步几十个小参数张量，Python 循环发射开销比实际算力大 `50×`。 |
| **4** | **稀疏 MoE 预测器的“同步雪崩”与 AMP 暗坑** | `MoEActionJEPA` 5 次 512 世界前向触发 **`255` 次 `cudaStreamSynchronize`**（**51 次/步**），`where/nonzero/item` 占 CPU 32% | 朴素 Python 专家循环 `if match.any().item(): torch.where(match)` 每次都打断 GPU 流水线；而换上 Hopper `torch._grouped_mm` 后，PyTorch 2.10 AMP `autocast` 不会自动将其转为 BF16，在 `LayerNorm` 后直接触发 Dynamo 崩溃。 |
| **5** | **潜空间 RL（`Latent-GRPO`）重算与 CUDAGraph 别名陷阱** | `rollout_groups` 每步 `.item()` 阻塞，且丢弃 `pz_traj` 导致 GRPO 更新重跑 `H` 遍世界模型 + 2 遍 Actor + 4 次 `.item()` | 像素/LLM RL 受环境/解码瓶颈主导，而 JEPA `2,048` 并发想象全驻留 GPU SRAM（亚毫秒级），任何一次 `.item()` 或重复前向都会让吞吐腰斩；启用 `reduce-overhead` CUDAGraph 后若不显式 `cudagraph_mark_step_begin() + clone()`，后续 rollout 会静默覆写 Replay Buffer。 |
| **6** | **321M+ 宏尺度多步展开的“编译爆炸 vs 推理融合”二律背反** | 对 `321.1M` `LatentLabWorldModel` 编译外层 `compute_loss` 展开 `64+` 层卡死 Inductor `>5 min`；但推理 KV-Cache 按块编译仅 `1.30×`，整段编译达 **`7.60×`** | LLM 预训练是单次并行前向，而 JEPA 训练包含自回归多步展开 + 反事实前向；训练期必须**按 Block 编译**（3 秒完成，`2.51×` 提速），推理期 KV-Cache 则应**整段编译 `predict_next`** 跨层融合。 |

---

## 二、参考 ResearchBoost-Agent 搭建的本地 RSI-Infra 闭环协议

我们严格复现了 ResearchBoost-Agent 的四大铁律，全部固化在 [`scripts/repro/rsi_jepa_infra_bench.py`](../scripts/repro/rsi_jepa_infra_bench.py) 与 [`scripts/repro/verify_v25_rsi_jepa_infra.py`](../scripts/repro/verify_v25_rsi_jepa_infra.py) 中：

1. **冻结 10 家族基准套件（不可在优化中篡改目标）**：覆盖 LatentLab 全部 JEPA 族系（共享 `SIGReg`、共享 `EMA`、`MicroJEPA`、`HazardAwareHJEPA`、`MinimalOpenJEPA [LeWM/EB-JEPA]`、`MoEActionJEPA`、`Pretrain 1024-tok ViT`、`Latent-GRPO 2048w`、`321.1M Macro KV-Cache`、`Robo-V2 LeWAM 双摄 128²`）。
2. **共享集群防噪声 A-B-A 交叉计时协议（`Baseline → Candidate → Baseline`）**：
   - 本地 4× H200 节点在实验期间存在同机其他容器的动态负载干扰（实测外部占用达 `65%–98%`）。我们在 Round 2 实测中当场抓到“未修改的 `plan_cem_l2` 延迟从 `50.4 ms` 漂到 `98.2 ms`”的噪声陷阱；
   - 因此最终验证严格执行同进程背靠背 **`A1 (Baseline) → B (Candidate) → A2 (Baseline)`**，以 `(A1 + A2)/2` 为基线、同步报告 `aba_drift_pct`，并要求 `speedup > max(1.02, 1 + 2 × rel_std)` 才允许 `KEEP`。
3. **三级数值等价门禁（严防 Reward Hacking）**：
   - **N0（FP32 精确等价）**：无损算子融合/内核重写必须满足 `loss_abs_diff < 1e-5`、`grad_max_abs < 1e-5`、`grad_cosine > 0.999999`；
   - **N1（BF16 / 编译轨迹等价）**：输出余弦 `> 0.999` + **3 随机种子（`42, 123, 2026`）40 步配对训练收敛与 `CollapseGuard` 健康度对比**；
   - **N2（系统与接口等价）**：`ruff check` 零报错 + 全量 `pytest -v tests/`（33/33 全部通过）+ 零破坏外部 repro 脚本兼容（例如保留 `ens.adapters` 供 `v17/v18` 在线校准脚本访问）。
4. **单假设隔离与全量 `WORK_LOG`（如实记录失败与 `DISCARD`）**：每轮只改一个瓶颈，失败与负优化完整入账并深挖根因。

---

## 三、本地 RSI 完整迭代 `WORK_LOG`（Round 0 → Round 8，含真实 `DISCARD` 复盘）

| 轮次 | 优化假设与改动开关 | 目标家族 | A-B-A 实测变化（H200） | 等价验证（N0 / N1 / N2） | 裁决 | 关键工程洞察（Blog #3 干货） |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **R0** | **基线剖析 (`torch.profiler`)** | 全 10 家族 | 锁定基线表 + 抓出 CPU 发射 62% 空转与 MoE 51 次/步同步 | 冻结 `r0_baseline.json` | `BASE` | **先 Profile 再动代码**：H200 上小/中尺度 JEPA 的第一敌人不是算力，是 Python 发射与 `.item()` 同步。 |
| **R1a** | 自定义 Triton Epps-Pulley SIGReg（单段 4-CTA 前向 + `.item()` 反向） | `W1`（12+ 模型） | `0.868 → 1.364 ms`（**`0.64×` 变慢!**），VRAM `-17.4%` | N0: `diff=7.3e-12` ✓ | **`DISCARD`** | **经典反面教材**：`M=128, BLOCK_M=32` 只启动 4 个 CTA，H200 上 128/132 SM 空转（3% 利用率）+ 反向 `.item()` 引入全流同步！ |
| **R1b** | **Split-N 128-CTA Triton SIGReg**（`cos/sin` 倍角递推省 4× SFU + GPU 指针传 `grad_out` 零同步反向） | `W1`（12+ 模型） | **`1.58–2.96 → 0.363 ms` (`4.36×–8.12×`)**，VRAM `-15.4%` | N0: `loss_diff=1.45e-11`, `grad_max=2.03e-13`, `cos=1.0` ✓ | **`KEEP`** | $t \in \{0.5, 1, 1.5, 2\}$ 用 $c_2 = c_1^2 - s_1^2$ 等精确递推把超越函数减至 1/4，Split-N 填满 132 SM，不物化 `(N,M,4)` 张量。 |
| **R2** | **全库 8 类 EMA 统一 `foreach_ema_update_`**（缓存参数表 + `torch._foreach_lerp_`）+ `HazardAwareHJEPA` 池化/子目标去重 | `W2, W3, W4, W5` | `W2`: **`27.75 → 0.554 ms` (`50.06×`)**，单次 `555 µs → 11.1 µs` | N0: `param_max=1.49e-8` ✓；`step1_loss` 逐位一致 ✓ | **`KEEP`** | 额外发现：小 `ConvSpatialEncoder` 上把 `B=64` 三帧强行 `torch.cat` 成 `B=192` 的内存拷贝在 eager 下与分次相当（`4.24 vs 4.13 ms`），编译后收益更大。 |
| **R3** | **Hopper 原生 `torch._grouped_mm` 稀疏 MoE (`GroupedSwiGLUExperts`)** + 零同步 `bincount` 路由 + 融合 QKV-SDPA | `W6` (`TODO-MOE-1`) | 512w 分发：**`3.07×` (FP32) / `6.27×` (BF16)**（2.30 ms）；`cudaStreamSynchronize`: **`51 → 0`** | N0: `fwd_max=0.0`, `bwd_max=0.0` ✓；单测 4/4 ✓ | **`KEEP`** | 重大 PyTorch 2.10 踩坑：**`torch._grouped_mm` 不在 AMP 自动转型白名单**，在 FP32 `LayerNorm` 后必须显式 `.to(torch.get_autocast_dtype("cuda"))`，否则 Dynamo 报错。 |
| **R4a** | `PessimisticEnsemblePredictor` 改 `torch.bmm` 批处理 + 缓存 `pz_traj` 消除 GRPO 重算 + 粗放 `torch.compile` | `W8` (`TODO-RL-1`) | FP32 批处理提速 `1.40×`，GRPO 更新 `11.53 → 2.46 ms`；但编译态 rollout **`3.89 → 5.51 ms` (`0.71×` 倒退!)** | N0: `unc_max=7.45e-9` ✓ | **`PARTIAL DISCARD`** | 根因定位：`_get_batched_weights` 中读取 `p._version` 导致每步触发 `torch.compile` 图断裂与重复 `stack`！ |
| **R4b** | 修复 `_version` 图断裂 + `reduce-overhead` CUDAGraph + **`cudagraph_mark_step_begin() + clone()` 防缓冲覆写** + 合并 GRPO 4 次 `.item()` 为 1 次 D2H | `W8` (`TODO-RL-1`) | `W8a`: **`2.68×–24.33×`**（安全克隆 **`4.52M` 步/秒**，原位 **`20.68M` 步/秒**）；`W8b`: **`3.83×–9.64×`** (`8.19 → 2.14 / 0.85 ms`) | N0: `unc_max=7.45e-9` ✓；修复 CUDAGraph Replay 覆写异常 ✓ | **`KEEP`** | `v17` 基准是 `871.5k` 想象步/秒，现已突破 **`4.52M–20.68M` 步/秒（`5.2×–23.7×`）**！ |
| **R5** | **零同步 `SpatioTemporalBlockMasker`**（CPU 采样标量块坐标消除 12 次 GPU `.item()`）+ 缓存 `AsyncEMATargetUpdater` + 编译 BF16 1024-tok ViT | `W7` (`TODO-PRE-1`) | **`75.69 → 24.23 ms` (`3.12×`)**，VRAM `-22.3%`（`5.00 → 3.89 GB`） | N1 + 单测通过 ✓ | **`KEEP`** | 掩码生成器里 `torch.rand(1, device=cuda).item()` 是极其隐蔽的训练步级停顿源。 |
| **R6** | **`CompiledJEPATrainRunner`**（精准编译 `compute_loss` + `is_compiling()` 守卫零 `.item()` + BF16 + `channels_last` + `fused=True` AdamW）+ **`CompiledCEMPlanner`** | `W3, W4, W5, W6b, W10a` | `W3`: **`2.12×`** (`-43.6%` VRAM)；`W4`: **`1.47×–1.89×`** (`-29.0%` VRAM)；`W5a`: **`2.70×`**；`W5b CEM`: **`3.63×–4.39×`**；`W6b`: **`2.07×`**；`W10a`: **`1.38×`** | N1 3-Seed 40 步：`loss diff = 1.28%`，`CollapseGuard` 一致 ✓ | **`KEEP`** | 必须编译 `compute_loss` 而非 `model`；冷编译一次性 `~38s`，约 55 步即可完全摊薄。 |
| **R7** | **Macro `321.1M` 分块编译（训练）vs 全段编译（KV 推理）** + `W10b` `LeWAM` 单样本推理测试 | `W9, W10b` | `W9a 训练`: **`2.51×`**（`334 → 133 ms`, `-23.3%` VRAM, 3 秒完成编译）；`W9b KV`: 分块 `1.30×` vs 整段 **`7.60×`**（`182.7 → 24.0 ms`）；`W10b`: `4.20 → 6.28 ms` (**`0.67×`**) | `W9b` N1 `cos = 0.999992` ✓；`W10b` 性能门禁未过 ✗ | **`W9 KEEP / W10b DISCARD`** | **双律并现**：① 321M+ 多步训练必须分块编译防 Dynamo 爆炸，KV 推理必须整段编译跨层融合；② `B=1` 小步数 ODE 循环切忌零散编译子模块，必须整循环 CUDAGraph 捕获。 |

---

## 四、全家族 10 大 JEPA 优化效果总览（A-B-A 实测汇总）

> 原始数据完整归档于 [`benchmarks/v25_rsi_jepa_infra_optimization.json`](../benchmarks/v25_rsi_jepa_infra_optimization.json)（硬件：`NVIDIA H200`，`PyTorch 2.10.0+cu126`，`Triton 3.4.0`）。

| 编号 | JEPA 家族 / 模块 | 阶段 | A-B-A Baseline | RSI Candidate | **实测加速比** | **显存变化** | 等价校验结果 | 状态 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`W1`** | `epps_pulley_sigreg` *(12+ 模型共享)* | 训练损失 (F+B) | `1.58–2.96 ms` | **`0.363 ms`** | **`4.36× – 8.12×`** | **`-15.4%`** | N0: `ΔL=1.5e-11`, `cos=1.0` | **`KEEP`** |
| **`W2`** | `update_ema` × 50 *(8 类 EMA JEPA)* | 目标网同步 | `27.75 ms` | **`0.554 ms`** | **`50.06×`** | `0.0%` | N0: `Δθ_max=1.5e-8` | **`KEEP`** |
| **`W3`** | `MicroJEPAWorldModel` *(6L, B=64)* | 完整训练步 | `56.66 ms` | **`26.73 ms`** | **`2.12×`** | **`-43.6%`** | N1 + N2 (33/33) | **`KEEP`** |
| **`W4`** | `HazardAwareHJEPA` *(HA-CALI+GRU+Jump)* | 完整训练步 | `37.84 ms` | **`25.77 ms`** | **`1.47× – 1.89×`** | **`-29.0%`** | N1 3-Seed: `ΔL=1.28%` | **`KEEP`** |
| **`W5a`** | `MinimalOpenJEPA` *(`LeWM` 无 EMA)* | 完整训练步 | `27.62 ms` | **`10.23 ms`** | **`2.70×`** | **`-29.5%`** | N1 + N2 | **`KEEP`** |
| **`W5b`** | `MinimalOpenJEPA` *(`CEM-L2`, H=6 N=128)* | 闭环规划推理 | `66.60 ms` | **`18.37 ms`** *(空闲 `13.4 ms`)* | **`3.63× – 4.39×`** | **`-15.9%`** | N1 + CUDAGraph 安全克隆 | **`KEEP`** |
| **`W6a`** | `MoEActionJEPA` *(`E=8, K=2`, 512w 分发)* | 稀疏路由内核 | `16.14 ms` | **`5.38 ms`** *(空闲 `2.30 ms`)* | **`3.00× – 6.27×`** | `+9.4%` | N0: `fwd=0.0`, `bwd=0.0` | **`KEEP`** |
| **`W6b`** | `MoEActionJEPA` *(叠加 Grouped-GEMM 后)* | 完整训练步 | `142.98 ms` | **`68.91 ms`** | **`2.07×`** *(叠加后 ~`4×`)* | **`-19.3%`** | N1 + AMP 修复 | **`KEEP`** |
| **`W6c`** | `MoEActionJEPA` *(叠加 Grouped-GEMM 后)* | 512 世界推演 | `44.12 ms` | **`31.38 ms`** | **`1.41×`** *(叠加后 ~`4.5×`)* | **`-37.8%`** | N1 + 0 同步 | **`KEEP`** |
| **`W7`** | `Pretrain Infra` *(1024-tok ViT + Mask + EMA)* | 视频预训练步 | `75.69 ms` | **`24.23 ms`** | **`3.12×`** | **`-22.3%`** | N1 + 0 掩码同步 | **`KEEP`** |
| **`W8a`** | `VectorizedLatentImaginationEnv` *(2048w×H6)* | 潜空间 RL 想象 | `7.29–14.46 ms` | **`2.72 ms`** *(原位 `0.594 ms`)* | **`2.68× – 24.3×`** | `-1.5%` | N0: `Δunc=7.5e-9`；**`4.52M–20.68M` 步/秒** | **`KEEP`** |
| **`W8b`** | `LatentGRPOTrainer` *(2048w×H6 更新)* | GRPO 策略更新 | `8.19 ms` | **`2.14 ms`** *(无指标 `0.85 ms`)* | **`3.83× – 9.64×`** | `-0.7%` | N0 轨迹缓存 + 1-Pass Actor | **`KEEP`** |
| **`W9a`** | `LatentLabWorldModel` *(`321.1M` 宏模型)* | 多步 AR 训练 | `333.97 ms` | **`132.93 ms`** | **`2.51×`** | **`-23.3%`** | 分块编译 3s 完成 | **`KEEP`** |
| **`W9b`** | `LatentLabWorldModel` *(`321.1M` KV-Cache)* | 6 步 KV 推演 | `182.68 ms` | **`24.03 ms`** *(整段编译)* | **`7.60×`** *(分块 `1.30×`)* | **`-20.5%`** | N1: **`cos = 0.999992`** | **`KEEP`** |
| **`W10a`** | `LeWAMWorldActionModelV2` *(双摄 `128²`)* | 具身 SFT 训练 | `12.69 ms` | **`9.16 ms`** | **`1.38×`** | **`-6.4%`** | N1 + N2 | **`KEEP`** |
| **`W10b`** | `LeWAMWorldActionModelV2` *(`B=1` Steer-16)* | 8 步 ODE 推理 | `4.20 ms` | `6.28 ms` | `0.67×` | `0.0%` | 零散子模块编译过载 | **`DISCARD`** |

### N1 3-Seed 配对训练收敛与 `CollapseGuard` 审计（`HazardAwareHJEPA`，40 步 × 3 Seeds）

| 随机种子 | FP32 Step-1 Loss | BF16 编译 Step-1 | FP32 Step-40 Loss | BF16 编译 Step-40 | 终态相对差 | FP32 `Std / eRank` | BF16 `Std / eRank` | 稳态 40 步墙钟提速 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` *(含首次冷编译)* | `1.23254` | `1.23241` | `0.58808` | `0.61116` | `3.92%` | `0.535 / 9.60` | `0.532 / 8.90` | *(冷编译 `38.7s`)* |
| `123` *(热缓存)* | `1.35687` | `1.35591` | `0.57483` | `0.57863` | **`0.66%`** | `0.548 / 8.05` | `0.557 / 7.15` | **`2.03×`** (`1.34 → 0.66s`) |
| `2026` *(热缓存)* | `1.36983` | `1.36948` | `0.58624` | `0.58180` | **`0.76%`** | `0.578 / 8.46` | `0.600 / 9.39` | **`2.12×`** (`1.39 → 0.66s`) |
| **3-Seed 均值** | `1.31975` | `1.31927` | **`0.58305`** | **`0.59053`** | **`1.28%`** | `0.554 / 8.70` | `0.563 / 8.48` | **`2.08×`** *(热态)* |

> 全部 3 个种子均无 `Fake-eRank` 坍缩（`fake_erank_trap = False`），Step-1 精度差 `< 0.04%`，3-Seed 终态 Loss 均差仅 **`1.28%`**；单次 `~38s` Inductor 冷编译成本在标准 5,000 步训练中占比 `< 1%`。

---

## 五、JEPA 训练与推理系统优化 Cookbook（实战铁律清单）

这部分是 **Blog #3 的核心实用章节**，直接给训练/部署 JEPA 世界模型的工程师一套可抄作业的系统手册：

### Part A · JEPA 训练优化 7 条军规

1. **用 Split-N + 三角递推 Triton 内核取代朴素 `SIGReg` / `VICReg`**
   - 任何涉及高维表征分布正则的 JEPA（`LeWM / LeJEPA / HA-CALI / MoE-JEPA`）都应避免物化 `(N, M, K)` 中间张量，利用网格点倍角递推把超越函数压到 1/4，并在大 GPU（H100/H200 132 SM）上沿样本维 `Split-N` 切分 CTA，反向直接从设备指针读取 `grad_out`，杜绝隐式同步。
2. **所有动量编码器强制使用缓存参数表的 `torch._foreach_lerp_`**
   - 不要在 `update_ema()` 里写 Python `for p_o, p_t in zip(...)`，也不要每步重新构造 `list(model.parameters())`。单内核 `foreach_lerp_` 直接把 EMA 同步加速 **`50×`**，超大规模模型（1B+）进一步叠加副 CUDA Stream (`AsyncEMATargetUpdater`) 与前向/数据加载零气泡重叠。
3. **永远编译 `compute_loss` 而非 `model`，并给大于 100M 的多步 AR 模型自动切分块编译**
   - 小/中尺度 JEPA（`<100M`）：编译 `compute_loss` 整图，并用 `if torch.compiler.is_compiling(): return tot, {}` 屏蔽日志字典里的 `.item()` 同步；
   - 宏尺度多步 AR JEPA（`321M / 1.1B / 3.8B`）：切忌编译外层多步展开循环，改为逐 `TransformerBlock` 编译（编译时间从 `>5 min` 降至 `~3 s`，训练仍提速 **`2.51×`**、省显存 **`23.3%`**）。
4. **BF16 混合精度黄金边界：前向 TensorCore BF16 + 损失与 `SIGReg` 强制 FP32**
   - `Conv2d` 视觉茎干转 `channels_last`（NHWC）+ `AdamW(fused=True)` + `clip_grad_norm_(..., foreach=True)`，同时确保 `epps_pulley_sigreg`、`SmoothL1` 与 `QK-Norm` 在 FP32 下归约，实测显存直降 **`22%–44%`** 且 3-Seed 终态 Loss 偏差仅 `1.28%`。
5. **稀疏 MoE-JEPA 彻底消灭 Python 专家循环与 `nonzero/where` 同步**
   - 采用 `argsort(flat_e)` + `bincount` 零同步重排 + Hopper 原生 **`torch._grouped_mm`**（双次分组 GEMM 完成 SwiGLU）；
   - **必踩避坑**：在 `torch.amp.autocast(bfloat16)` 下必须手动把 `torch._grouped_mm` 的输入与权重转型至 `torch.get_autocast_dtype("cuda")`。
6. **Latent-GRPO 想象-更新零重算管线**
   - `PessimisticEnsemblePredictor` 把 `K` 个正交适配器堆叠成 3D 张量做 `torch.bmm`，并利用方差平移不变性 $\text{Std}_k(p_{\text{base}} + 0.15\Delta_k) = 0.15\,\text{Std}_k(\Delta_k)$ 省掉 `(K, B, D)` 广播加法；
   - `rollout_groups` 顺手缓存 `pz_traj (B*G, H, D)`，使 `LatentGRPOTrainer` 跳过 `H` 次世界模型重算，并把 `H` 步拍平为单次 `(B*G*H, D)` 前向同时产出 `log_prob` 与闭式对角高斯 `KL`（**Actor 前向减少 `2H×`**），最后把 4 个标量日志合并为单次 4 元素 D2H 传输。
7. **面向 1B–3.8B 预训练的数据与通信基建**
   - 掩码生成（`SpatioTemporalBlockMasker`）严禁在 GPU 上做标量 `.item()` 随机采样；
   - 小微批 FSDP2 必须通过 `DistributedIsotropyReducer` 先跨 DP Rank 带梯度 `AllGather` 再逐空间位去中心化算 `SIGReg`，防止高维秩饥饿与位置编码假方差。

### Part B · JEPA 推理与规划优化 6 条军规

1. **单世界 CEM-L2 规划（`CompiledCEMPlanner`）**：权重转 BF16 + `torch.compile(mode="reduce-overhead")` CUDAGraph 捕获，把 `H=6, N=128, iters=3` 规划从 `66.6 ms` 压至 `13.4–18.4 ms`（`3.6×–4.4×`）。
2. **安全使用 CUDAGraph 的两条红线**：每次 replay 前调用 `torch.compiler.cudagraph_mark_step_begin()`；凡是要留存给下游（如 Replay Buffer / 控制队列）的输出张量必须在返回前 `.clone()`，彻底根除静默内存覆写。
3. **512 并发世界并行规划（`BatchedFleetJEPAPlanner`）**：将 `(W=512, N=32, H=6)` 拍平为单批 `(16384, 64, D)` + 静态缓冲 CUDAGraph + 向量化 `OpenJevConstraintJudge` 护栏，用单卡算力跑出 `401×` 于 `1.03B DiT` 的多步反事实规划吞吐。
4. **321M+ 宏尺度 KV-Cache 推演**：与训练期相反，推理期应**整段编译 `predict_next`（而非分块编译）**——实测在 `321.1M` 模型上把 6 步 KV 推演从 `182.7 ms` 压到 **`24.0 ms`（`7.60×` 加速，余弦 `0.999992`）**。
5. **警惕 `B=1` 小步数 ODE 的“零散编译负优化”**：如 `W10b` 实测所示，`LeWAM` 单样本 8 步 Euler ODE 仅对内部子模块编译会因 8 次跨图守卫与 autocast 开销反慢至 `0.67×`；小 Batch 多步流匹配/扩散头必须把**完整 ODE 循环 + 静态噪声缓冲**作为一个整体捕获进单一 CUDAGraph。
6. **System-2 × System-1 异步双频运行时**：`5 Hz` VLM（如 `Qwen3.5-2B`）低频编译自然语言子目标与约束参数向量 `hazard_xyr`，`200–500 Hz` 编译态 CUDAGraph JEPA 高频闭环执行，彻底解耦语义思考与物理实时控制。

---

## 六、Blog #3（`LatentLab-Infra`）文章大纲与可视化配图规划

### 建议标题
- **中文标题**：`LatentLab-Infra：当 RSI 从基建开始——我们用自动性能闭环把 10 类 JEPA 训推榨出 1.5×–50× 加速`
- **英文标题**：`LatentLab-Infra: RSI Starts with JEPA Infra — Systematic Training & Planning Acceleration Across 10 World Model Families`

### 章节结构（延续 Blog #2 广受好评的“问题 → 现场抓包 → 修复 → 实测与反例”工程叙事）
1. **引言：为什么做 JEPA 的人都该先看一眼 Profiler？**（展示 H200 62% CPU 空转火焰图 + 致敬 `ResearchBoost-Agent`）
2. **第一幕：搭建防作弊的 RSI-Infra 裁判机**（10 家族冻结套件 + 共享节点 A-B-A 抓噪声实战 + N0/N1/N2 三级等价门禁）
3. **第二幕：反坍缩与动量教师的底层手术**（R1a 4-CTA 踩坑 → R1b Split-N 倍角递推 Triton SIGReg `8.12×`；R2 `foreach_ema` `50×`）
4. **第三幕：驯服 `torch.compile`、Hopper `Grouped-GEMM` 与 MoE 同步雪崩**（R3 `51 → 0` 同步 + PyTorch 2.10 AMP 暗坑；R6 `compute_loss` 编译逃逸；R7 321M 训练分块 `2.51×` vs 推理整段 `7.60×`）
5. **第四幕：把潜空间 RL 推上 2,000 万步/秒与 CUDAGraph 内存陷阱**（R4a `_version` 断裂 → R4b 轨迹缓存 + CUDAGraph 别名防护）
6. **第五幕：诚实的负优化清单（什么情况下千万别瞎编译？）**（`W10b` `B=1` ODE `0.67×`、小 Batch `torch.cat` 拷贝权衡、38 秒冷编译摊薄公式）
7. **第六幕：面向 1B–3.8B 与千卡集群的 Wave 2 Infra 开放路线图**

### 计划制作 5 张高信息密度交互/静态配图
- **Fig 1（总览英雄图）**：10 大 JEPA 家族 A-B-A 加速比与显存降幅双轴哑铃图（突出 `50×` EMA、`24×` RL、`8.1×` SIGReg、`7.6×` 321M KV、`6.3×` MoE Grouped-GEMM，并灰色标出 `W10b 0.67× DISCARD`）。
- **Fig 2（H200 火焰图对比）**：`HazardAwareHJEPA` 与 `MoEActionJEPA` 优化前后的 CPU 发射 / `cudaStreamSynchronize` / CUDA TensorCore 时间占比堆叠条形图。
- **Fig 3（RSI 演进轨迹图）**：模拟 `ResearchBoost` 风格的 `Round 0 → Round 8` 瀑布/轨迹图，清晰标注 `R1a (0.64×) → R1b (8.12×)` 与 `R4a (0.71×) → R4b (24.3×)` 的“诊断-反杀”拐点。
- **Fig 4（Split-N Triton SIGReg 与 Grouped-GEMM 算子解剖图）**：左侧画 `(N,M,4)` 显存物化消除 + 倍角递推寄存器流，右侧画零同步 `argsort + bincount + torch._grouped_mm` 专家流水线。
- **Fig 5（N1 3-Seed 等价审计图）**：FP32 Eager vs BF16 Compiled 在 3 个随机种子上的 40 步 Loss 曲线叠加带 + `CollapseGuard (mean_std, eRank)` 散点一致性图。

---

## 七、Wave 2 · 后续深度 RSI-Infra 开放攻关 TODO（Blog #3 正式发布前可选扩展）

- [ ] **`INFRA-W2-1 [Triton Fused AdaLN + QK-Norm]`**：把 `AdaLNSpatialBlock` / `AdaLNTransformerBlock` 中的 `LayerNorm + tanh(scale)*h + shift` 与 `RMSNorm(Q, K)` 融合为单个 Triton 内核，进一步压缩 `W3 / W4 / W9` 的中间激活写回带宽。
- [ ] **`INFRA-W2-2 [Hopper FP8 (TransformerEngine / torchao)]`**：在 `321.1M` 与 `1.1B` 宏尺度 JEPA 上探索 FP8 GEMM + FP32 预测损失/SIGReg，验证在 N1 3-Seed `CollapseGuard` 下的数值边界。
- [ ] **`INFRA-W2-3 [W10b 整循环 CUDAGraph ODE 捕获]`**：将 `LeWAMWorldActionModelV2.sample_chunk` 的完整 8 步 Euler ODE + 16 候选噪声转向捕获为单张 CUDAGraph，把 `W10b` 从 `0.67× DISCARD` 逆转为 `>2.5× KEEP`。
- [ ] **`INFRA-W2-4 [FlexAttention 变长视频 Tubelet 打包]`**：结合 PyTorch 2.10 `torch.nn.attention.flex_attention` 落地 `TODO-PRE-1`，消除多分辨率/多帧率视频混合预训练的 Padding 浪费。
- [ ] **`INFRA-W2-5 [4× H200 FSDP2 + EP + Async-EMA 实测扩展曲线]`**：基于 `DistributedIsotropyReducer` 与 `AsyncEMATargetUpdater` 在本地 4× H200 上实测 `Action-JEPA-1.1B-Dense` 与 `MoE-Action-JEPA-3.8B-A1.1B` 的弱/强扩展效率与跨卡 `SIGReg` 通信占比。
- [ ] **`INFRA-W2-6 [全自动 ResearchBoost-Agent 循环接入]`**：把 `verify_v25_rsi_jepa_infra.py` 封装为标准的 `bench.py time / bench.py check` 冻结裁判接口，让外部 Coding Agent 可直接对 LatentLab 任意新社区 PR 模型（`WAE / JAM / GramReg`）自动执行多小时 RSI 优化并生成 PR。

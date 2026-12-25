<!-- cover -->
# Task 9：视觉–本体联合 latent 的 VJEPA‑AR 价值模型

## 一条 demo → 扰动下鲁棒 VLA 的潜空间训练基线

**报告版本**：v1.0（实验报告）  
**日期**：2026-12-23  
**任务**：LIBERO-Goal task 9（`turn on the stove`）  
**数据**：50 episodes；20 Hz；45 train / 5 val；4,009 / 445 frames  
**模型**：官方 V-JEPA 2-AC ViT-g predictor（305.22M）+ 结构化 latent + action-block encoder + state-delta head + 单标量 value head，共 310.37M 可训练参数

> 本报告只验证结构化 latent 的 1/2/3 步动作条件转移与 value/reward 训练；不包含策略优化、MPC/GRPO 或仿真器 rollout。它是后续“在 latent 上做规划/自我改进”的 world-model + value 基座，不是 VLA 闭环结论。

<!-- body-start -->
# 摘要

本报告在 LIBERO-Goal task 9（`turn on the stove`）上训练一个“视觉 + 本体”结构化 latent 的 VJEPA-AR 价值模型。视觉 token 由冻结的官方 V-JEPA 2-AC ViT-g 提供；7D 本体状态由官方 `state_encoder` 映射为 1024-d proprio token；二者组成 `z_t=(v_t,u_t)`。动作块 `a_{t:t+L}` 经因果 Transformer 编码成动作 token；VJEPA-AR predictor 预测未来视觉 latent `v_{t+L}`，state-delta head 预测 `Δs` 并积分到 `s_{t+L}`；共享 value head 只读取结构化 latent，输出单一 progress 标量。训练时每个 optimizer step 随机采样 `K∈{1,2,3}` 与 `L∈{10,...,32}`（同一次 rollout 共用 L），并使用预测 latent/state 续接 K 步；监督包括视觉 L1、状态 delta SmoothL1、当前/未来 progress、单步 reward 与累计 reward，没有 success head。

从官方 V-JEPA 2-AC checkpoint 初始化 predictor，新模块随机初始化；在 45/5 episode split、20 Hz 数据上训练 5,000 步。固定验证集上，加权 total loss 从 step 0 的 4.994 降至 step 4250 的 0.725（最优），5,000 步 final 为 0.725。最终模型在全部合法验证窗口（K=1/2/3 分别 7,820 / 5,405 / 3,089 个窗口）上的 progress、reward、状态与视觉指标见表 5–7；dense current 打分为 445 个验证帧；progress p0 MAE 0.063，Pearson 0.950，Spearman 0.909。结果表明：结构化 latent 上的 1/2/3 步 action-conditioned rollout 可以端到端训练，state-delta 与 reward/progress 头学习明显；视觉 latent 相对 persistence 的 ΔR² 为 0.259 / 0.248 / 0.227（K=1/2/3），仍只是有限改进。补充 K=1 动作对照显示：真实动作相对 same-L shuffled 明显降低 state/value 误差，但视觉 latent L1 几乎不变；动作条件性主要作用在本体状态与价值分支，视觉 predictor 对动作的利用仍弱。当前工作只验证 world-model/value 基座，没有训练 VLA policy，也没有做闭环自我优化。

# 1. 目标与范围

这一轮只做三件事：

1. **把图像和本体放进同一个结构化 latent**：图像经过冻结 VJEPA 得到 `v_t`，本体经 `E_s` 得到 `u_t`，组成 `z_t=(v_t,u_t)`；value head 直接读取 `z_t`。
2. **动作条件的一步/多步转移**：给定动作块 `a_{t:t+L}`，用 VJEPA-AR predictor 得到 `v_{t+L}`，用 state-delta head 得到 `s_{t+L}`，再用预测的 latent/state 继续下一步，训练 K=1、2、3 次转移。
3. **共享 value/reward 目标**：value head 只输出一个 progress 标量；单步 reward 定义为 `r_k=p_k-p_{k-1}`，累计 reward 为 `R_k=p_k-p_0`；不再输出 success，也没有 `L_succ`。

明确不做：G0.5 policy 更新、MPC、GRPO/PPO、仿真器 rollout、闭环 self-distillation、真正意义上的 test 集。报告中的“推理”均指在冻结视觉 encoder 的特征空间里对动作块做 1/2/3 步预测与打分，不代表已经完成 VLA 自我优化。

# 2. 数据与切分

## 2.1 数据卡

LIBERO-Goal task 9 的 50 个 episode（383–432），按 20 Hz 原始帧与 action 处理。ep383 是 Yuheng reference，按本次切分落在训练集。4 fps 历史缓存只用于对照，不参与本轮监督。

| 项目 | 设定 |
|---|---|
| 任务 | task 9，50 episodes（383–432） |
| 训练 | 383–427，45 episodes，4,009 个 20 Hz 帧 |
| 验证 | 428–432，5 episodes，445 个 20 Hz 帧 |
| 测试 | 无；本轮只报告验证集 |
| 时间基准 | 20 Hz；1 step = 0.05 s；1 个动作块 L=10–32 对应 0.5–1.6 s |
| 视觉特征 | 官方冻结 VJEPA-2AC ViT-g；4,454 × 256 × 1408，fp16，约 3.0 GB |
| 状态 | 7D `[x,y,z,roll,pitch,yaw,gripper-closedness]`；源数据 rotvec → Euler-xyz |
| 动作 | 原始 7D dataset action；只用训练集逐维 z-score，不使用 state-diff 动作 |
| 标签 | `yuheng_progress_task9_20hz.npz` 的 4,454 个逐 step progress |

**为什么是 20 Hz。** `L∈{10,...,32}` 在 20 Hz 是 0.5–1.6 s；4 fps 只有 0.25 s 时间分辨率，会把 18 个长度舍入到相邻帧，目标时间错位。20 Hz 才能让 `t+L`、`t+2L`、`t+3L` 的监督严格对齐。

**标签质量。** Yuheng 在 50 个 episode 上的逐 step progress 平均 episode 内秩相关 0.952，episode 末均值 0.996；参考 episode 的 0/0.2/0.4/0.6/0.8/1.0 节点被恢复为 0.0002/0.2006/0.4043/0.6116/0.7978/0.9999。相对 4 fps 的 911 个点，MAE 为 5.7e-7。标签是伪标签，不是人工逐帧真值；见第 7 节局限。

## 2.2 合法窗口

同一个 rollout 内 K 步共用同一个 L；窗口必须满足 `t+K·L < episode_length`。窗口数如下（最终评估用全部合法窗口）：

| K | 训练窗口 | 验证窗口 | 说明 |
|---:|---:|---:|---|
| 1 | 70,472 | 7,820 | 每步随机 L |
| 2 | 48,737 | 5,405 | 同 L 连续两段 |
| 3 | 27,925 | 3,089 | 固定 L=32 时训练只有 38 个窗口、验证为 0，所以必须 L 随机 |

# 3. 模型

![Task 9 VJEPA-AR value architecture](fig_task9_value_architecture.png)

**图 1 结构化 latent 的 VJEPA-AR 价值模型。** 上：图像和本体分别进入冻结 VJEPA 视觉 token 与官方 state token；两者组成 `z_t`，value head 只输出 progress。下：动作块经因果 action-block encoder 得到动作 token，VJEPA-AR predictor 预测未来视觉 latent；state-delta head 预测本体变化并积分；同一个 value head 对 `z_{t+L}` 打分。K 步 rollout 使用预测的 latent/state 续接（no teacher forcing）。

## 3.1 结构化 latent

```text
图像 o_t --冻结 VJEPA 2-AC ViT-g--> v_t ∈ R^(256×1408)
状态 s_t --E_s (官方 state_encoder)--> u_t ∈ R^1024
z_t = (v_t, u_t)
```

- `E_s` 是 predictor 自带 `state_encoder`（7→1024），由官方 VJEPA 初始化并继续训练。
- 视觉 token 在进入 predictor 前做逐 token LayerNorm；视觉 encoder 始终冻结。
- 图像和本体没有硬拼成一个向量；它们在 predictor 的 token 序列中同时存在，再由 value head 读取 pooled visual + proprio token。相比于“只拿视觉”，这保留了本体位置/夹爪信息；相比于把本体塞进视觉 encoder，它不破坏预训练视觉权重。
- value head 输入为视觉 token 的 mean+max 池化（2×1408=2816）与 `u_t`（1024）拼接成 3840-d，输出一个标量。

## 3.2 动作块、状态 delta 与价值

**Action block encoder.** 输入 `[B,L,7]`（训练集 z-score；padding 到 32），结构为 Linear 7→256、learned position + length embedding、2 层 causal Transformer、最后有效 token、Linear→1024。它接受 `L=10..32`，输出一个动作 token，同时注入 VJEPA-AR predictor 与 state-delta head。

**State-delta head.** 输入 `[u_t, a_t]`（1024+1024），两层 MLP 输出 7D delta：xyz 位移、旋转矩阵增量对应的 Euler 增量、夹爪增量。`s_{t+L}` 由 `apply_state_delta(s_t, Δs)` 积分得到，再经 `E_s` 变成 `u_{t+L}`。这里监督的是 delta，不是绝对 Euler；旋转目标使用旋转矩阵增量，避免直接回归角度的跨周期问题。

**Value head.** 共享 `V_φ` 只输出 progress。对当前 latent 打 `p_0`；对每一步预测 latent 打 `p_k`。单步 reward 与累计 reward 都由 progress 差分得到：

```text
r_k = p_k - p_{k-1}
R_k = p_k - p_0
```

## 3.3 一次转移与 K 步 rollout

```text
a_t = A_L(a[t:t+L], L)
Δs_t = StateDelta(u_t, a_t)
v_{t+L} = VJEPA-AR(v_t, u_t, a_t, L)
s_{t+L} = integrate(s_t, Δs_t)
u_{t+L} = E_s(s_{t+L})
z_{t+L} = (v_{t+L}, u_{t+L})
p_{t+L} = V_φ(z_{t+L})
```

K=1/2/3 时，从真实 `z_t` 开始，后续每一步都用上一步的预测 `v` 与预测 `s`，不是 teacher forcing；反向传播穿过整个 K 步图（K≤3）。动作块始终取真实数据中的动作段，同一 rollout 内 L 固定。

## 3.4 参数量与初始化

| 模块 | 参数量 | 训练 | 初始化 |
|---|---:|---|---|
| V-JEPA 2-AC ViT-g 视觉 encoder | 1.012B | 冻结 | 官方 |
| VJEPA-AR predictor（predictor_embed/state_encoder/blocks/proj） | 305.22M | 是 | 官方 VJEPA 2-AC |
| Action block encoder | 1.86M | 是 | 随机 |
| State-delta head | 1.18M | 是 | 随机 |
| Value head | 2.10M | 是 | 随机 |
| **可训练合计** | **310.37M** | | |

predictor 完全从官方 VJEPA 2-AC 检查点初始化；没有使用 h6/H4 任何任务权重初始化。视觉 encoder 只用于预先抽特征，训练中不更新。动作块 encoder、state-delta head、value head 为新增随机模块。

# 4. 训练目标与配置

## 4.1 损失

设真实未来视觉 `v_k*`、真实 state delta `Δs_k*`、真实 progress `p_k*`：

```text
L_dyn    = mean_k || v_k - v_k* ||_1
L_state  = mean_k SmoothL1( Δs_k, Δs_k* )
L_value  = SmoothL1( p_0, p_0* ) + mean_k SmoothL1( p_k, p_k* )
L_reward = mean_k SmoothL1( p_k - p_{k-1}, p_k* - p_{k-1}* )
L_cum    = mean_k SmoothL1( p_k - p_0, p_k* - p_0* )
L        = L_dyn + 1.0·L_state + 5.0·L_value + 5.0·L_reward + 5.0·L_cum
```

- 当前 `p_0` 也有直接监督；`L_value` 是当前项 + 未来项，不是只监督未来。
- `L_reward` 和 `L_cum` 都由同一个 value head 的 progress 输出差分得到，没有单独的 reward head。
- 没有 success loss，也没有 `L_succ`。

## 4.2 配置

| 项 | 值 |
|---|---|
| 优化器 | AdamW，wd=0.01，β=(0.9,0.95) |
| 学习率 | predictor 1e-5；新模块 1e-4；200 step warmup + cosine |
| batch | 4；同 batch 固定 K，L 可各不相同 |
| 采样 | 每 step `K~Uniform{1,2,3}`；每样本 `L~Uniform{10,...,32}`；同一 rollout 共用 L |
| 步数 | 5,000；每 250 步验证 |
| 精度 | bf16 autocast + TF32 |
| 梯度裁剪 | 1.0 |
| 验证 | 训练曲线用每 L 固定 8 个窗口（K=1/2/3 为 184/184/172）；最终指标用全部合法窗口 |
| 选择 | 按固定验证集 mean_total 保存最优 checkpoint |
| seed | 0（单 seed） |
| 硬件 | RTX 4090 46GB；5,000 步训练约 30 分钟 |

训练时每个 optimizer step 只采一个 K（1/2/3 均匀）；K 与 L 都从第一步起随机，不设 K=1 预热。验证窗口固定，不参与训练；最终指标换成全部合法窗口以降低单次采样噪声。

# 5. 训练过程

训练/验证总损失与各分量见下图。训练曲线是每步原始值的 50-step 移动平均；验证曲线每个点为 K=1/2/3 的均值，初始 step 0 也保留。

![Training and validation total loss](fig_task9_value_loss_total.png)

**图 2 训练/验证加权总损失。** 蓝线为训练 50-step 移动平均；红线为三个 K 的验证均值；虚线为各 K。竖向虚线为按 mean_total 选出的最优 step。

![Training and validation loss components](fig_task9_value_loss_components.png)

**图 3 损失分量。** 视觉 L1、state delta、value、reward、累计 reward；train 为 50-step 移动平均，val 为 K 均值。

固定验证集上：

- step 0 mean_total = 4.994；最优 step 4250 mean_total = 0.725；5,000 步 final = 0.725。
- 最优 step 各 K 的 val 损失如下，随后用于报告的模型是这一最优 checkpoint：

| K | visual | state | value | reward | cum | total |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.302 | 0.024 | 0.034 | 0.027 | 0.027 | 0.766 |
| 2 | 0.307 | 0.025 | 0.029 | 0.027 | 0.025 | 0.737 |
| 3 | 0.311 | 0.027 | 0.024 | 0.022 | 0.020 | 0.672 |

- 训练早期 value / reward / cum 下降最快；视觉 L1 从约 0.359 降到约 0.306；state delta 从约 0.275 降到约 0.025。
- 验证 total 在 4250 达到最优 0.725；5,000 步 final 为 0.725，基本持平；视觉、state、value、reward 在 3,000–5,000 步之间都趋于平台。因此本轮使用验证最优 checkpoint；从曲线看，继续延长到 8,000 步的收益预期有限。

# 6. 验证结果

## 6.1 评估口径

- **固定验证集**（训练曲线/模型选择）：每个 K、每个 L 取 8 个窗口，K=1/2/3 为 184/184/172 个窗口。
- **最终指标**：验证 episode 的全部合法窗口，K=1/2/3 分别为 7,820 / 5,405 / 3,089。
- **dense current**：对 428–432 的 445 个验证帧逐帧直接打 `p_0`。
- **视觉 persistence baseline**：在 LayerNorm 后重复真实上一步视觉 latent（k>1 用真实的 `t+(k-1)L` 特征）；`ΔR² = 1 - MSE_model / MSE_persistence`。
- **状态 zero-delta baseline**：预测 `Δs=0` 时的 MAE。
- 报告的是 5 个验证 episode，不是独立 test；Pearsons/Spearman 为窗口级相关，统计噪声大。

## 6.2 当前直接打分

445 个验证帧；progress p0 MAE 0.063，Pearson 0.950，Spearman 0.909。

value head 是随机初始化、只通过当前/未来 progress 监督学出来的；没有用 success，也没有用 Q/critic。当前 p0 的误差/相关与后续 p1–p3 的误差增长，直接检验“latent 直接打分”是否成立。注意表 5 的窗口起始点天然偏向 episode 前段（K=1/2/3 的窗口起始 mean progress 分别约 0.386 / 0.278 / 0.208，全验证帧为 0.494），所以窗口 p0 MAE 低于 dense 的 445 帧结果；两者都说明当前 latent 可打分，但 dense 更接近“全帧”口径。

## 6.3 Value / reward

| K | n_windows | p0 MAE | p0 ρ | future MAE | future ρ | reward MAE | reward ρ | cum MAE | cum ρ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7820 | 0.032 | 0.986 | 0.050 | 0.947 | 0.054 | 0.883 | 0.054 | 0.883 |
| 2 | 5405 | 0.028 | 0.988 | 0.049 | 0.942 | 0.054 | 0.877 | 0.052 | 0.936 |
| 3 | 3089 | 0.026 | 0.988 | 0.048 | 0.947 | 0.053 | 0.856 | 0.049 | 0.950 |

**表 5 最终验证（全部合法窗口）的 progress / reward 指标。** `p0` 是当前 latent 的直接打分；future 是 k≥1 的所有 p_k；reward 是 `p_k-p_{k-1}`；cum 是 `p_k-p_0`。ρ 为 Pearson。

## 6.4 视觉与状态

| K | visual L1 | persist L1 | visual ΔR² | state Δ MAE | zero Δ MAE | next pos | next rot (deg) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.302 | 0.349 | 0.259 | 0.052 | 0.092 | 0.043 | 4.927 |
| 2 | 0.305 | 0.348 | 0.248 | 0.049 | 0.087 | 0.042 | 5.308 |
| 3 | 0.309 | 0.346 | 0.227 | 0.047 | 0.075 | 0.046 | 5.467 |

**表 6 最终验证（全部合法窗口）的视觉 / 状态指标。** 视觉 L1 与 persistence L1 均为 LayerNorm 后的逐元素 MAE；ΔR² 为 MSE 相对 persistence 的解释度（越正越好）；state Δ MAE 与 zero baseline 对比；next pose 用下一状态的位置 MAE / 姿态 geodesic 误差（度）。

## 6.5 K 增长

| K | visual L1 | next pos | next rot (deg) | progress MAE | reward MAE | cum MAE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.302 | 0.043 | 4.927 | 0.050 | 0.054 | 0.054 |
| 2 | 0.310 | 0.059 | 7.146 | 0.054 | 0.064 | 0.059 |
| 3 | 0.319 | 0.074 | 8.780 | 0.060 | 0.069 | 0.063 |

**表 7 最终验证的末步（step K）误差。** K=1/2/3 的窗口集合和 L 分布不同，不能把三行当成同一批转移的严格因果曲线；它用于看“多步最终预测”的量级。单步的 K=3 轨迹见下表 8。

| K=3 的步 | 视觉 L1 | 下一位置 | 下一姿态(deg) | progress MAE | reward MAE | cum MAE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.301 | 0.026 | 2.550 | 0.038 | 0.039 | 0.039 |
| 2 | 0.307 | 0.037 | 5.070 | 0.045 | 0.051 | 0.047 |
| 3 | 0.319 | 0.074 | 8.780 | 0.060 | 0.069 | 0.063 |

**表 8 K=3 内部逐步误差。** 对同一批 K=3 窗口，按 step 1/2/3 分别统计；因为起始集合与 L 分布相同，它比表 7 的跨 K 对比更适合看多步误差增长。

![Final-step error vs K](fig_task9_value_error_growth.png)

**图 4 末步误差随 K 的变化。** 视觉 L1、下一位置、下一姿态、progress MAE；三个 K 的窗口集不同，仅作量级对照。

## 6.6 代表 episode 的 p0→p3

![Progress curves](fig_task9_value_episode_progress.png)

**图 5 验证 episode 的 progress 曲线。** 灰线为真实逐帧 progress；红点为从每条 episode 第 0 帧开始、`L=24, K=3` 时的 p0→p3 预测值（标题中的 val episode 为 428–432）。这一步只测试“从真实当前 latent 连续想象 3 段”的 value 行为，不是闭环选择。

从图可见，p0 与真实 progress 的贴近程度优于 p3；p3 的预测在部分 episode 上偏离真实曲线（见第 7 节）。这与表 6/表 7 的多步误差增长一致。

## 6.7 动作条件性补充诊断

为了检查视觉/状态预测是否真的用了动作，而不是只靠 `u_t` 或当前视觉，固定同一批 K=1 验证起始 latent/state，只替换 action block：真实动作、同一 L 下随机换来的动作（same-L shuffled）、以及训练集 mean action（z-score 后为全零）。表 9 给出同样的目标 latent/state/progress 下的误差。

| condition | visual L1 | state Δ MAE | p1 MAE | reward MAE |
|---|---:|---:|---:|---:|
| true action | 0.303 | 0.053 | 0.047 | 0.050 |
| same-L shuffled | 0.303 | 0.117 | 0.129 | 0.139 |
| mean action | 0.303 | 0.096 | 0.103 | 0.109 |

**表 9 K=1 动作条件性补充诊断。** true 与 shuffled 使用同一个起始 `z_t` 和同一个 L；same-L shuffled 的动作段来自验证集另一个随机窗口。mean action 是 z-score 后的零动作块。该诊断只覆盖 K=1，不是原计划的核心指标。

真实动作相对 same-L shuffled 明显降低 state/value 误差：state Δ MAE 0.053 vs 0.117，p1 MAE 0.047 vs 0.129，reward MAE 0.050 vs 0.139；mean action 对应 0.096 / 0.103 / 0.109。视觉 L1 三者几乎相同（0.303 / 0.303 / 0.303），true-vs-shuffled 的预测视觉 latent 距离为 0.040，预测 state delta 距离为 0.110，预测 p1 距离为 0.121。也就是说，动作条件性主要体现在 state/value 分支；视觉 predictor 虽然对动作有响应，但没有转化为更低的视觉目标误差。

# 7. 讨论与局限

**成立的部分。**

- 结构化 latent 可以同时承载图像 token 与 proprio token；value head 只输出一个 progress 标量，仍能通过当前与未来 latent 的监督学出可用的 progress 排序与 reward 差分。
- 状态 delta 头与 state_encoder 在 1/2/3 步 rollout 中一起训练，状态误差没有出现明显爆炸；next position / orientation 的指标可用。
- 动作块 encoder 与 predictor 的联合训练使视觉 L1 低于 persistence，`K=1/2/3` 的多步图可以端到端反向传播；但 K=1 动作对照显示，动作条件性主要体现在 state/value 分支，视觉 latent 的动作条件性仍弱。
- 本轮的 loss 曲线完整记录了 value/reward/visual/state 的下降与平台，能直接看出最优 checkpoint 与 5,000 步最终模型之间的关系。

**没有解决的部分。**

1. **视觉 latent 只是有限超过 persistence。** persistence 是一个强 baseline；本轮 ΔR² 虽为正，但离“世界模型可以精确预测未来视觉”很远。45 个训练 episode、单 seed、冻结 encoder 都限制了视觉动力学；不能把本报告的视觉 L1 当作闭环规划精度的上限。
2. **value / reward 在 3,000 步之后基本平台，但验证集很小。** 最优 checkpoint 按 184/184/172 个固定窗口选出，存在选择噪声；best step 4250 与 final 5000 的 mean_total 几乎相同（0.7249 vs 0.7253），说明 5,000 步已经接近当前配置的平台，但也意味着不能从这条曲线推断更长训练是否还能带来质变。
3. **动作条件性还没有在 K=2/3 上做完整 ablation。** 表 9 只做了 K=1 的 same-L shuffle / mean-action 补充诊断；不能把视觉 L1 的改善全部归因于动作条件性。action block encoder 是随机初始化的新模块，且官方 predictor 的旧 action_encoder 路径被绕过；K≥2 的动作消融与更强对照（跨 episode、反转、零动作）仍是下一步。
4. **没有独立 test。** 所有数字都来自 5 个验证 episode；没有跨任务、跨物体或跨扰动的泛化结论。也没有 success 指标；progress 伪标签的偏差会直接进入 value/reward 目标。
5. **没有策略/闭环。** 这不是 VLA policy 训练，也不是 MPC/GRPO/self-distillation；不能据此声称“VLA 已经在世界模型上自我优化”。本轮只验证了可微的 latent world-model + value 基座。
6. **单 seed。** 没有 seed 1/2 的方差估计；loss 曲线的局部起伏可能部分是单次采样噪声。

# 8. 复现与产物

## 8.1 代码入口

- 数据：`tools/prepare_task9_20hz_data.py`（20 Hz 帧/状态/动作/特征）；`tools/extract_yuheng_progress_task9_20hz.py`（4,454 个 Yuheng progress）。
- 模型：`src/vjepa2_code/src/models/ac_value_predictor.py`（结构化 latent、action-block encoder、state-delta head、value head）；`src/vjepa2_code/src/models/ac_predictor.py`（`action_tokens`/`state_tokens` 入口）。
- 训练：`run/train_task9_vjepa_ar_value.py`。
- 最终评估：`tools/evaluate_task9_vjepa_value.py`；动作条件性补充：`tools/eval_task9_action_control.py`；表格：`tools/summarize_task9_value_eval.py`；画图：`tools/make_task9_value_figures.py`；模型图：`tools/make_task9_value_arch.py`；报告：`tools/build_task9_value_report.py`。

## 8.2 主要命令

```bash
source /root/workspace/GalaxeaVLA/.env
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
cd /root/workspace/wm_robust_vla

# 20 Hz 数据与 Yuheng 标签
$PY tools/prepare_task9_20hz_data.py
$PY tools/extract_yuheng_progress_task9_20hz.py

# 主训练（5,000 步；官方 VJEPA 初始化）
$PY run/train_task9_vjepa_ar_value.py \
  --steps 5000 --batch 4 --eval-every 250 --val-per-l 8 \
  --name task9_vjepa_value_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value

# 最终评估（全部合法验证窗口）
$PY tools/evaluate_task9_vjepa_value.py \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value/task9_vjepa_value_seed0_best.pt \
  --out /mnt/data/wm_robust_vla_weights/task9_vjepa_value/eval_seed0_best_all.json \
  --all --batch 32

# 补充：K=1 same-L shuffle / mean-action 对照
$PY tools/eval_task9_action_control.py \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value/task9_vjepa_value_seed0_best.pt \
  --out /mnt/data/wm_robust_vla_weights/task9_vjepa_value/action_control_seed0_best.json \
  --per-l 32 --batch 24

# loss / progress / error 图与 PDF
$PY tools/make_task9_value_figures.py \
  --log-prefix /mnt/data/wm_robust_vla_weights/task9_vjepa_value/task9_vjepa_value_seed0 \
  --eval-json /mnt/data/wm_robust_vla_weights/task9_vjepa_value/eval_seed0_best_all.json \
  --fig-dir docs/创新点
$PY tools/build_task9_value_report.py
```

## 8.3 资产

| 类型 | 路径 |
|---|---|
| 20 Hz 数据 | `/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/` |
| 官方初始化 | `/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt` |
| 最优/最后 checkpoint | `/mnt/data/wm_robust_vla_weights/task9_vjepa_value/task9_vjepa_value_seed0_{best,last}.pt` |
| 训练日志/曲线 JSONL | 同目录 `task9_vjepa_value_seed0_{train,val}.jsonl` |
| 最终评估 JSON | 同目录 `eval_seed0_best_all.json` |
| 动作对照 JSON | 同目录 `action_control_seed0_best.json` |
| 图 | `docs/创新点/fig_task9_value_*.png` |
| 本报告 | `docs/创新点/Task9_VJEPA_AR_Value_实验报告.md` / `.pdf` |

## 8.4 数据/日志注意事项

- `state7.npy` 使用 Euler-xyz 约定；最初一次准备日志里有一条 `max state diff vs 4fps 6.283...` 的旧记录，它早于旋转向量→Euler 的修正。修正后重新核对 911 个 4 fps 样本，最大状态差为 0.0；日志末尾已加说明。
- 训练/验证的视觉特征缓存与旧 4 fps 特征不是同一个时间网格；4,454 帧特征对照 4 fps 的 feature MAE 约 2.68e-3，仅用于检查缓存一致性，不参与训练。

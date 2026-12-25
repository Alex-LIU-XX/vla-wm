# Task 9：视觉+本体 latent、VJEPA-AR 多步转移与价值预测

**状态**：已执行（5,000 步训练完成；结果见 [`Task9_VJEPA_AR_Value_实验报告.md`](Task9_VJEPA_AR_Value_实验报告.md)）  
**范围**：LIBERO-Goal task 9（`turn on the stove`）；50 个 episode，45 训练 / 5 验证；20 Hz；只训练 V-JEPA-AC 的世界模型与价值头，不改 G0.5 / 不做 MPC/GRPO/仿真器 rollout。  
**相关方案**：`docs/创新点/实验方案_v0.5.md` 的 E1；本计划按“图像+本体进入同一 latent、1/2/3 次转移均打分、逐 step 奖励”做单任务首版。

**已完成的实现与实验**：`src/vjepa2_code/src/models/ac_value_predictor.py` 新增 action-block encoder、state-delta head、value head 和 `rollout`；`ac_predictor.py` 新增 `action_tokens` / `state_tokens` 入口。20 Hz 数据/特征与 Yuheng 标签已就绪；使用官方 VJEPA predictor 初始化、单输出 progress 价值头完成 5,000 步主训练和 K=1/2/3 全部合法窗口评估；K=1 的 same-L shuffle / mean-action 补充诊断也已完成。结果与 loss 曲线见实验报告。

## 0. 一句话方案

冻结 V-JEPA 2-AC 视觉编码器；把图像 token 与本体 proprio token 合成 **结构化 latent** `z_t=(v_t,u_t)`；动作块经因果 action-block encoder 得到动作 token；VJEPA-AR 预测下一视觉 latent 与下一本体状态，从而得到 `z_{t+L}`；共享价值头对当前和每一步预测 latent 打分。训练 1/2/3 步 rollout，用真实未来 latent、状态、progress 和逐段 reward 做监督。

## 1. 数据与切分

| 项目 | 设定 |
|---|---|
| 任务 | task 9，50 episodes（383–432） |
| 训练 | 383–427（45 episodes，4,009 个 20 Hz 帧） |
| 验证 | 428–432（5 episodes，445 个 20 Hz 帧） |
| 测试 | 无（本轮只有验证集；如需 test 需再切分） |
| 参考帧 | ep383 是 Yuheng reference，按本切分在训练集 383–427 内；验证 428–432 不含 reference |
| 时间基准 | 20 Hz raw frame/action；1 step = 0.05 s |
| 动作块 | VLA chunk 最大 32 steps；训练采样 `L ~ Uniform{10,...,32}`，长度条件化 |
| 标签 | `yuheng_progress_task9_20hz.npz` 的 4,454 个逐 step progress（逐帧 glow-success 不参与本轮监督） |
| 特征 | 先抽取 task 9 的 20 Hz 外部相机 VJEPA-2AC 特征；4,454×256×1408，约 3.0 GB |
| 状态/动作 | 从原始 parquet 抽 20 Hz 7D state 与 7D action；action 用训练集逐维 z-score；state 保留原尺度 |
| 初始化 | 完全从官方 VJEPA 2-AC 检查点初始化 predictor；value head / action block encoder / state delta head 随机 |

**为什么不用 4 fps**：`L∈[10,32]` 在 20 Hz 是 0.5–1.6 s，只有 20 Hz latent 能严格对齐 `t+L`；4 fps 会把 18 个长度舍入到最近帧，目标时间错位。现有 4 fps 特征与 reward-head 结果保留做历史对照，本计划不复用其标签作训练目标。

**“输入的动作取值为 10–32”的理解**：本计划把它解释为 **动作块长度 L∈{10,...,32}**（最大 32，对应 1.6 s），不是 7D 动作向量的数值范围。若你指的是动作数值范围，请纠正。

**数据窗口数（同一 rollout 内各步采用同一 L）**：

| 转移步数 K | 训练窗口 | 验证窗口 |
|---:|---:|---:|
| 1 | 70,472 | 7,820 |
| 2 | 48,737 | 5,405 |
| 3 | 27,925 | 3,089 |

注意：固定 `L=32` 时，K=3 只有训练 38 个窗口、验证 0 个，无法从 75–119 step 的 task9 episode 里得到有效监督。因此必须按 `L∈[10,32]` 采样；这也解释了“最大 32”与“输入长度 10–32”的统一关系。若你要求 K=3 也用 32，需要更长轨迹或跨 episode 拼接，不建议。

## 2. 模型

### 2.1 结构化 latent

```
图像 o_t --冻结 VJEPA 2-AC--> v_t ∈ R^(256×1408)
状态 s_t --E_s (state_encoder)--> u_t ∈ R^1024
z_t = (v_t, u_t)
```

- `E_s` 就是 predictor 的 `state_encoder`（7→1024），来自官方 VJEPA 2-AC 初始化并训练。
- 视觉 token 在送入 predictor 前做逐 token LayerNorm。
- 当前 latent 与未来 latent 都是 `(visual tokens, proprio token)` 的结构化组合；价值头同时读取两部分。
- 说明：严格意义上的图像编码器仍是 VJEPA；本体通过 predictor 自己的 state encoder 变成 proprio token。若要求把 7D 状态硬塞进图像 encoder 权重，需要额外的跨模态 adapter；本计划建议先用这个结构化 latent，避免破坏预训练视觉权重。

### 2.2 Action block encoder

- 输入：`[B, L, 7]`（原始 7D action，训练集 z-score；padding 到 32，带长度）。
- 结构：Linear 7→256 + learned position + length embedding + 2 层 causal Transformer + 最后有效 token + Linear→1024。
- 输出：一个 1024-d action token，连同长度一起注入 predictor 和 state delta head。
- 支持 `L=10,...,32`；不使用 4 fps 的 net state change 单向量。

### 2.3 一次转移

```
a_{t:t+L} --A_L--> a_t (1024)
v_{t+L} = VJEPA-AR( v_t, u_t, a_t, L )        # 256×1408
Δs = StateDeltaHead(u_t, a_t)                  # 7D
s_{t+L} = integrate(s_t, Δs)                   # xyz/rotation-matrix delta/gripper
u_{t+L} = E_s(s_{t+L})                         # 1024
z_{t+L} = (v_{t+L}, u_{t+L})
```

- VJEPA-AR 复用原始 305M predictor 的 attention blocks / predictor_embed / predictor_norm / predictor_proj；新增 `action_tokens`、`state_tokens` 入口，绕过旧 action_encoder 的 7D 输入的路径。
- 当前视觉内容由 VJEPA 给出；当前本体由 `u_t` 给出；动作由 action block encoder 给出；视觉预测在 predictor 内，身体状态由 state delta head 预测。
- 已将训练目标拆成“视觉动力学 + 本体动力学 + 奖励”。

### 2.4 价值 / 奖励头

- 共享头 `V_φ`：输入 `pool(v)`（256 个视觉 token 的 mean+max，2816-d）与 `u`（1024-d），拼接为 3840-d。
- 只输出一路：`progress`（0–1）。这是“写一个价值模块”，不是另外训练一个 Q/critic；本轮不输出 success。
- 当前直接打分：`V_φ(z_t)`。
- 每次转移后的分数：`V_φ(z_{t+kL})`。
- 奖励定义：
  - 单步奖励：`r_k = p_k - p_{k-1}`
  - 累计奖励：`R_k = p_k - p_0`
- 价值头随机初始化；奖励 `r_k = p_k - p_{k-1}`，累计 `R_k = p_k - p_0`。

## 3. 多步打分与训练目标

### 3.1 1/2/3 次转移

对每个训练样本，采样 `K∈{1,2,3}` 与 `L∈{10,...,32}`，从 episode 的 `t` 开始，使用真实动作块序列：

```
A_1 = a[t : t+L]
A_2 = a[t+L : t+2L]    (K≥2)
A_3 = a[t+2L : t+3L]   (K≥3)
```

从真实 `z_t` 开始，**用预测的 latent/state 继续下一步**（不是 teacher forcing）：

```
z_0 = z_t
for k=1..K:
    z_k = Transition(z_{k-1}, A_k)
    p_k = V_φ(z_k)
```

这使“一次/二次/三次转移”的分数都在训练图中。反向传播穿过 K 步（K≤3）；action block encoder、state delta head、value head、predictor 都参与梯度。

### 3.2 损失

设真实未来视觉 `v_k*`、真实 state delta `Δs_k*`、真实 progress `p_k*`。

```
L_dyn   = mean_k || v_k - v_k* ||_1
L_state = mean_k SmoothL1( Δs_k, Δs_k* )
L_value = SmoothL1(p_0, p_0*) + mean_k SmoothL1(p_k, p_k*)
L_reward = mean_k SmoothL1(p_k - p_{k-1}, p_k* - p_{k-1}*)
L_cum   = mean_k SmoothL1(p_k - p_0, p_k* - p_0*)
L = L_dyn + 1.0*L_state + 5.0*(L_value+L_cum) + 5.0*L_reward
```

- 当前 p_0 也监督（“当前 latent 直接打分”）；k≥1 监督未来。
- 目标值 `v_k*` 取冻结编码器的真实未来 20 Hz latent；`p_k*` 用逐 step Yuheng progress。
- `L_reward` 直接监督“这次转移的 reward”，`L_cum` 监督“当前到第 k 步的累计 reward”。
- 训练首版全梯度（不 stop-gradient），用于验证奖励梯度是否让 predictor 保留/强化任务相关维度；后续再把 stop-gradient 作为对照。

### 3.3 采样和验证

- 每个 optimizer step 先采样 K（1/2/3 均匀），再在 K 对应的合法窗口里采样 `(episode,t,L)`；同一个 batch 采用同一个 K，L 可各不相同。K 从训练第一步起就是随机的，不固定为 3。
- 验证集每个 K 固定窗口集合，报告 K=1/2/3 的 loss 与指标；不用于调测试集。
- 训练曲线：total、L_dyn、L_state、L_value、L_reward、L_cum，train/val 分开；无 success / L_succ。

## 4. 训练配置（初版）

| 项 | 值 |
|---|---|
| 初始化 | predictor=官方 VJEPA-2AC；value / action / state head 随机 |
| 冻结 | VJEPA 视觉 encoder；其余 predictor / state encoder / action encoder / state head / value head 训练 |
| 优化器 | AdamW，base predictor lr=1e-5，新模块 lr=1e-4，wd=0.01，β=(0.9,0.95) |
| 调度 | 200 step warmup + cosine；grad clip 1.0 |
| batch | 4（K=3 如 OOM 降 2；必要时 activation checkpoint） |
| 步数 | 5,000 步；最优 step 4250，final 5000 基本持平，未继续延长 |
| 精度 | bf16 autocast, TF32 |
| 验证 | 每 250 步；保存 val total 最优；报告时给完整曲线 |
| seed | 先 seed 0；单 seed 通过后再补 seed 1/2 |
| 日志 | 每 step 写 JSONL（每 50 步打印）；损失曲线最终进报告 |

## 5. 评测与最终报告

**核心指标（每个 K 分开）**

- visual latent：L1、MSE、相对 persistence 的 ΔR²；
- state delta：MAE / 旋转误差分解（xyz、roll/pitch/yaw、gripper）；
- value：progress MAE / Pearson / Spearman；
- reward：单步 `r_k` 与累计 `R_k` 的 MAE / 相关；
- current 直接打分：p_0 MAE / Pearson / Spearman；
- 1/2/3 步误差增长曲线（是否随 K 明显漂移）。

**最终报告**（训练结束后生成 Markdown + PDF）：

1. 数据卡（50/45/5、4,454 帧、4,009/445 帧、20 Hz、动作版本）；
2. 模型结构图与参数量；
3. 训练/验证 loss 曲线（total + 各分量）；
4. K=1/2/3 的表：visual/state/value/reward；
5. 代表 episode 的 p_0→p_1→p_2→p_3 曲线与真实 progress 对比；
6. 失败案例、局限（伪标签、5 条 val、无 test、encoder 冻结）；
7. 日志/权重路径。

**产物路径**：特征与数据缓存放 `/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/`；权重放 `/mnt/data/wm_robust_vla_weights/task9_vjepa_value/`；报告放 `docs/创新点/`。

## 6. 风险与备选

- **多步梯度不稳定**：可降 batch、加 activation checkpoint，或对 K≥2 加 teacher forcing（仅在主配置不稳定时启用）。
- **状态头预测误差大**：state delta 用旋转矩阵增量，不用绝对 Euler 回归；如果仍差，退回只监督未来 state token。
- **价值头短期捷径**：当前 p_0 和未来 p_k 分开监督；打乱标签/只看当前帧作为后续对照。首版先跑主模型。
- **20 Hz 特征成本**：task9 4,454 帧 ext-only 约 3.0 GB、几十秒；训练受 token 数而非帧数限制。
- **5 条验证集**：统计噪声大；报告同时给窗口级指标和 episode 级概览，不把它包装成泛化结论。

## 7. 已确认设置

- 切分：训练 383–427，验证 428–432；无独立 test。ep383 是 reference，按该切分在训练集中。
- 动作：原始 7D dataset action，训练集逐维 z-score；不使用 state-diff 动作。
- latent：VJEPA visual tokens + predictor.state_encoder 的 proprio token；VJEPA 视觉 encoder 冻结。
- 动作长度：每个 rollout 随机采 `L∈{10,...,32}`，同一次 rollout 的 K 步共用这个 L。
- K：每个 training step 随机采样 K∈{1,2,3}，不是固定 K=3。
- 价值头：只输出一个 progress 标量；reward = progress 差分，不输出 success。
- 初始化：完全从官方 VJEPA 2-AC 检查点开始，不用 h6/H4 任务权重初始化。

**执行结果**：训练脚本 `run/train_task9_vjepa_ar_value.py`；评估脚本 `tools/evaluate_task9_vjepa_value.py`；动作对照 `tools/eval_task9_action_control.py`。最优验证点 step 4250（mean_total 0.7249），5,000 步 final 0.7253；报告见 [`Task9_VJEPA_AR_Value_实验报告.md`](Task9_VJEPA_AR_Value_实验报告.md)（PDF 同目录）。权重与 final 评估 JSON 在 `/mnt/data/wm_robust_vla_weights/task9_vjepa_value/`。

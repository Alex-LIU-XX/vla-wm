# Task 9 v2：确定性 state、官方动作 token 与 K=0..6 随机转移

**状态**：已执行（5,000 步 v2 主训练完成；报告见 [`Task9_VJEPA_AR_Value_v2_实验报告.md`](Task9_VJEPA_AR_Value_v2_实验报告.md)）  
**范围**：LIBERO-Goal task 9；50 episodes，45 训练 / 5 验证；20 Hz；只训练 latent world model + 单标量 value head，不改 VLA policy，不做 MPC/GRPO/仿真器 rollout。  
**输入要求**：`state` 和 `latent` 与 `action` 一起进入模型；给定当前 state 与 action，下一 state 是确定的；`K` 是随机数，不限于 1–3，包含 `K=0`；`K=0` 直接用当前 latent + state 打分。

## 1. v1 暴露的四个问题

1. **state 需要靠 head 预测**：v1 的 `state_delta_head` 从 `[u_t,a_t]` 回归 `Δs`，再把 `s` 积分到下一时刻。即使预测不错，它仍是可学习、有误差的状态分支；用户要求的状态转移是确定的。
2. **动作语义错位**：v1 的 action 是原始 normalized `action7`，而官方 V-JEPA 2-AC 的 action encoder 是在 DROID **state-delta** 动作上训练的。对 task9 数据：
   - 原始 action7 与真实 1-step `Δs` 只是高相关（xyz 约 0.78–0.95），不是严格相等；
   - 4fps `action_droid` 与 5-step 状态差精确相等；
   - 因此“动作→下一 state”要严格成立，必须用 state-delta 动作。
3. **动作 token 尺度失配**：v1 的 action-block token 范数约 18.4，而官方 action_encoder 单步 token 范数约 0.015；官方 predictor 从未见过范数 18 的 action token。视觉分支动作条件性弱，可能与此有关。
4. **K 只覆盖 1–3，没有 K=0**：当前 p0 只在 K≥1 rollout 内部被监督，没有单独的“直接打分”分支；长于 3 步的 rollout 也没有训练。

## 2. v2 改动

### 2.1 确定性 state 转移

把动作改成 **20 Hz DROID state-delta**：

```text
a_t = state_delta(s_t, s_{t+1}) = [xyz diff, rotation-matrix diff Euler, gripper diff]
s_{t+L} = integrate(s_t, a_t, ..., a_{t+L-1})
```

不再有 `state_delta_head`。给定当前 `s_t` 与 action block，下一 state 由确定性的旋转矩阵复合/位置求和/夹爪积分得到；在 4,404 个训练转移上验证，一步状态闭合最大误差 `1.8e-7`。`s_{t+L}` 经官方 `state_encoder` 变成 `u_{t+L}`，是被输入/计算的确定性 state token，不是预测出来的 state latent。

### 2.2 官方 action encoder + action-block residual

- 对 action block 先做 DROID 复合，得到 net 7D delta；
- `net_token = predictor.action_encoder(net_action)`：直接复用官方 action encoder；
- `block_token = A_L(action_norm, L)`：新 action-block encoder 保留序列信息；
- `action_token = net_token + gate * block_token`；`gate` 初始化为 `0.001`，因为官方 token 范数约 0.015，而 block token 约 18。这样初始时官方动作分支是主表示，block 序列信息按需增长。

视觉 predictor 仍接收 `v_t`、`u_t` 和 `action_token`，输出 `v_{t+L}`；不再有 state head。

### 2.3 K=0 与 K=0..6

- 每个 optimizer step 先采 `K~Uniform{0,1,...,6}`；
- `K=0`：只用当前 `z_t=(v_t,u_t)` 直接打 `p_0`，不经过 predictor/action；
- `K>0`：同一 rollout 采 `L~Uniform{10,...,32}`，K 步共用 L；后续步用预测的 `v` 但 state 用确定性积分；
- 训练窗口（K>0）和 K=0 帧数：

| K | 训练窗口 | 验证窗口 |
|---:|---:|---:|
| 0 | 4,009 帧 | 445 帧 |
| 1 | 70,472 | 7,820 |
| 2 | 48,737 | 5,405 |
| 3 | 27,925 | 3,089 |
| 4 | 15,034 | 1,654 |
| 5 | 8,061 | 884 |
| 6 | 4,090 | 445 |

K=7 训练只有 1,834 个窗口、K≥8 更稀疏；本轮先到 K=6。

## 3. 损失

state 不再有监督损失（确定性积分）。其余沿用 v1：

```text
L_dyn    = mean_k || v_k - v_k* ||_1
L_value  = SmoothL1(p_0,p_0*) + mean_k SmoothL1(p_k,p_k*)
L_reward = mean_k SmoothL1(p_k-p_{k-1}, p_k*-p_{k-1}*)
L_cum    = mean_k SmoothL1(p_k-p_0, p_k*-p_0*)
L        = L_dyn + 5*(L_value + L_reward + L_cum)
```

K=0 时 `L = 5*L_value(p_0)`。没有 state loss、没有 success loss。

## 4. 训练配置

| 项 | 值 |
|---|---|
| 初始化 | predictor=官方 V-JEPA 2-AC；action block / value head / action gate 随机；action encoder 官方 |
| 可训练参数 | 309.18M（比 v1 少 1.18M state-delta head） |
| 优化器 | AdamW，base predictor lr=1e-5，新模块 lr=1e-4，wd=0.01，β=(0.9,0.95) |
| 调度 | 200 step warmup + cosine |
| batch | 4 |
| 步数 | 5,000；每 250 步验证 |
| 精度 | bf16 autocast + TF32；state 积分强制 float32 |
| 验证 | 训练曲线用 K=0 全 445 帧 + K=1..6 每 L 8 个窗口；最终用全部合法窗口 |
| seed | 0 |
| 硬件 | RTX 4090 46GB |

## 5. 最终评估

- dense current（445 帧）与 K=0 直接打分；
- K=1..6 全部合法窗口：progress / reward / cum、visual L1/MSE/ΔR²；
- state closure error（应接近 0）；
- K=1 action control：true / same-L shuffled / mean action，报告 state error、p1/reward、visual L1；
- 与 v1 的 K=1..3 + dense current 对照；
- 代表 episode 的 p0→p3（K=3, L=24）。

报告只保留 Markdown，不生成 PDF。

**执行结果（2026-12-24）**：5,000 步训练完成，最优验证 step 4000（mean_total 0.6572；final 0.6613）；K=0 dense p0 MAE 0.052 / Pearson 0.972；K=1..6 state closure 约 1e-7；K=1 动作对照 true state error 约 3e-8，shuffled/mean 为 0.281/0.263。K=1..3 的 future/reward 没有超过 v1，视觉动作条件性仍弱。完整结果见 [`Task9_VJEPA_AR_Value_v2_实验报告.md`](Task9_VJEPA_AR_Value_v2_实验报告.md)（Markdown，无 PDF）。

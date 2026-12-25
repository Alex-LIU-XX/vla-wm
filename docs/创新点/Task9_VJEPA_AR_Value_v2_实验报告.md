# Task 9 v2：确定性 state、官方动作 token 与 K=0..6 随机转移

**日期**：2026-12-24  
**任务**：LIBERO-Goal task 9（`turn on the stove`）；50 episodes，45 训练 / 5 验证；20 Hz  
**状态**：v2 训练完成；只用 Markdown 报告，不生成 PDF。

## 摘要

本轮按“state 与 latent + action 一起输入，预测下一个 latent；下一 state 由当前 state + action 确定，不再学习 state 预测；K 随机且可为 0，K=0 直接打分”的要求，重新实现了 VJEPA-AR 价值模型并训练 5,000 步。v2 去掉 `state_delta_head`，把动作改为 20 Hz DROID state-delta；下一 state 用确定性的旋转复合/位置求和/夹爪积分得到（一步闭合最大误差约 1.8e-7）。给定动作块后，下一 state 不再需要学习；官方 VJEPA predictor 的 action encoder 首次被用于 action block 的 net action token，并通过一个小的 learnable 残差接入新 action-block encoder。K 从 `{0,...,6}` 均匀采样，K=0 只对当前 `z_t` 打分；L 仍为 `{10,...,32}` 随机，same L within a rollout。

固定验证集上，加权 total loss 从 step 0 的 8.538 降至 step 4000 的 0.657，5,000 步 final 为 0.661。最终模型在 K=0 的 445 个验证帧上 p0 MAE 0.052、Pearson 0.972、Spearman 0.929；K=1..6 的 progress / reward / visual 与状态闭合指标见表 3–5。v1→v2 的对照见表 7。主要结论：确定性 state 与 K=0 直接打分都能稳定训练；K=0 dense p0 改善，state closure 到 0；但 K=1..3 的 future/reward 没有同步超过 v1，视觉 predictor 的动作条件性仍然是弱项。

## 1. 为什么改

v1（5,000 步、K=1..3、学习 state-delta head、native action7）有三个与本轮要求直接冲突的地方：

1. **state 仍由 head 预测**：v1 用 `[u_t,a_t]` 回归 `Δs`，再积分到下一 state；用户要求 state+action 直接确定下一 state，不应学一个 state predictor。
2. **动作语义不对齐确定性转移**：v1 的 `action7` 是 normalized VLA 命令；它与真实 1-step `Δs` 只是高相关（xyz 约 0.78–0.95），不是严格相等。能严格满足 `s_t + action = s_{t+1}` 的是 DROID/2-AC 的 **state-delta** 动作。把 `action7` 当作确定 state 转移会引入不可消除的误差。
3. **K 只到 3，且没有 K=0**：当前 p0 只在 K≥1 的 rollout 里被监督，没有“直接打分”训练分支；长于 3 步的 rollout 也没有训练。

## 2. v2 改动

### 2.1 确定性 state

```text
a_t = state_delta(s_t, s_{t+1}) = [xyz diff, rotation-matrix diff Euler, gripper diff]
s_{t+L} = integrate(s_t, a_t, ..., a_{t+L-1})
u_{t+L} = E_s(s_{t+L})
```

- 不再有 `state_delta_head`；没有 state loss。
- 给定 action block，下一 state 是确定性函数；在 4,404 个训练转移上验证状态闭合最大误差 1.8e-7。
- 下一 state 仍经官方 `state_encoder` 变成 `u_{t+L}`，但它由确定的 `s_{t+L}` 计算，不是学出来的 state latent。
- state 积分强制在 float32 下做；否则 bf16 autocast 的微小旋转误差会在 ±π 附近翻转 Euler 分支，造成大的表观状态跳变。

### 2.2 官方 action encoder + action-block residual

- 对 action block 做 DROID 复合，得到 net 7D delta；
- `net_token = predictor.action_encoder(net_action)`：直接使用官方 action encoder；
- `block_token = A_L(action_norm, L)`：新因果 Transformer 保留动作序列信息；
- `action_token = net_token + gate * block_token`，gate 初始化为 `0.001`。原因是官方 action token 的范数只有约 0.015，而 v1 的新 block token 范数约 18；直接相加会让新 block token 完全压倒官方动作分支。
- 视觉 predictor 仍以 `v_t, u_t, action_token` 为输入，输出 `v_{t+L}`。

### 2.3 K=0..6

- 每个 optimizer step 先采 `K~Uniform{0,...,6}`；
- K=0：只用当前 `z_t=(v_t,u_t)` 直接打 `p_0`，不经过 predictor/action；
- K>0：同一 rollout 采样 `L~Uniform{10,...,32}`，K 步共用 L；视觉用预测值，state 用确定性积分；
- 训练窗口（K>0）与 K=0 帧：

| K | 训练窗口 | 验证窗口 |
|---:|---:|---:|
| 0 | 4,009 帧 | 445 帧 |
| 1 | 70,472 | 7,820 |
| 2 | 48,737 | 5,405 |
| 3 | 27,925 | 3,089 |
| 4 | 15,034 | 1,654 |
| 5 | 8,061 | 884 |
| 6 | 4,090 | 445 |

**表 1 K=0..6 的训练/验证样本数。** K=0 是帧数（所有帧，不要求未来窗口）；K>0 是合法窗口数。

K≥7 的训练窗口已很稀疏（K=7 为 1,834），本轮先到 6。

## 3. 损失与训练配置

```text
L_dyn    = mean_k || v_k - v_k* ||_1
L_value  = SmoothL1(p_0,p_0*) + mean_k SmoothL1(p_k,p_k*)
L_reward = mean_k SmoothL1(p_k-p_{k-1}, p_k*-p_{k-1}*)
L_cum    = mean_k SmoothL1(p_k-p_0, p_k*-p_0*)
L        = L_dyn + 5*(L_value + L_reward + L_cum)
```

K=0 时 `L = 5*L_value(p_0)`。没有 state loss、没有 success loss。

| 项 | 值 |
|---|---|
| 初始化 | predictor=官方 V-JEPA 2-AC；action block / value head / gate 随机；action encoder 官方 |
| 可训练参数 | 309.18M（v1 310.37M；少了 1.18M state-delta head） |
| 优化器 | AdamW，base predictor lr=1e-5，新模块 lr=1e-4，wd=0.01，β=(0.9,0.95) |
| 调度 | 200 step warmup + cosine |
| batch | 4 |
| 步数 | 5,000；每 250 步验证 |
| 精度 | bf16 autocast + TF32；state 积分 float32 |
| 验证 | 训练曲线用 K=0 全 445 帧 + K=1..6 每 L 8 个窗口；最终用全部合法窗口 |
| seed | 0 |
| 硬件 | RTX 4090 46GB；训练约 48 分钟 |

**表 2 v2 训练配置。**

## 4. 训练曲线

![v2 total loss](fig_task9_value_v2_loss_total.png)

**图 1 v2 训练/验证总损失。** 训练 total 为 50-step 移动平均；验证为 K=0..6 的 mean_total；竖线为最优 step。

![v2 loss components](fig_task9_value_v2_loss_components.png)

**图 2 v2 损失分量。** 视觉 L1、value、reward、cumulative reward；训练和验证都只统计 K>0（K=0 没有 visual/reward/cum；它的 p0 见第 5 节）。

固定验证集：step 0 mean_total = 8.538；最优 step 4000 mean_total = 0.657；5,000 步 final = 0.661。最优 step 的 K=0..6 val 损失如下：

| K | visual | value | reward | cum | total |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 | 0.024 | 0.000 | 0.000 | 0.121 |
| 1 | 0.311 | 0.042 | 0.033 | 0.033 | 0.852 |
| 2 | 0.315 | 0.031 | 0.029 | 0.027 | 0.753 |
| 3 | 0.318 | 0.031 | 0.032 | 0.027 | 0.767 |
| 4 | 0.318 | 0.027 | 0.025 | 0.026 | 0.710 |
| 5 | 0.321 | 0.023 | 0.025 | 0.022 | 0.670 |
| 6 | 0.324 | 0.026 | 0.030 | 0.026 | 0.729 |

## 5. 当前直接打分（K=0）

K=0 对 428–432 的全部 **445** 个验证帧逐帧直接打分：p0 MAE **0.052**，Pearson **0.972**，Spearman **0.929**。K=0 的验证 value loss 为 **0.024**（最优 step；SmoothL1），对应 total 5×value。

K=0 不是额外的小修补：它有独立的 4,009/445 帧采样，和 K>0 的 p0 监督一起，使“当前 latent 直接打分”成为显式的训练分支。K>0 窗口起点天然偏向 episode 前段，所以它们的 p0 与全帧 dense p0 不应直接混在一起比较。

## 6. K=1..6 结果（全部合法窗口）

### 6.1 value / reward

| K | n | p0 MAE | p0 ρ | future MAE | future ρ | reward MAE | reward ρ | cum MAE | cum ρ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7820 | 0.038 | 0.980 | 0.058 | 0.941 | 0.065 | 0.839 | 0.065 | 0.839 |
| 2 | 5405 | 0.029 | 0.987 | 0.055 | 0.936 | 0.059 | 0.865 | 0.058 | 0.927 |
| 3 | 3089 | 0.024 | 0.988 | 0.053 | 0.944 | 0.057 | 0.848 | 0.055 | 0.943 |
| 4 | 1654 | 0.021 | 0.988 | 0.050 | 0.950 | 0.054 | 0.831 | 0.053 | 0.946 |
| 5 | 884 | 0.017 | 0.986 | 0.050 | 0.953 | 0.055 | 0.793 | 0.052 | 0.946 |
| 6 | 445 | 0.014 | 0.982 | 0.050 | 0.954 | 0.057 | 0.743 | 0.053 | 0.946 |

**表 3 最终验证的 progress / reward。** p0 是当前 latent 分数；future 是 k≥1 的所有 p_k；reward 是 `p_k-p_{k-1}`；cum 是 `p_k-p_0`；ρ 为 Pearson。

### 6.2 visual 与 state 闭合

| K | visual L1 | persist L1 | visual ΔR² | closure mean | closure max |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.312 | 0.349 | 0.220 | 0.00000003 | 0.00000173 |
| 2 | 0.314 | 0.348 | 0.217 | 0.00000003 | 0.00000221 |
| 3 | 0.316 | 0.346 | 0.204 | 0.00000003 | 0.00000226 |
| 4 | 0.318 | 0.343 | 0.188 | 0.00000003 | 0.00000226 |
| 5 | 0.321 | 0.341 | 0.172 | 0.00000003 | 0.00000226 |
| 6 | 0.323 | 0.339 | 0.158 | 0.00000003 | 0.00000226 |

**表 4 最终验证的 visual / state。** 视觉 L1/persistence 均为 LayerNorm 后的逐元素 MAE；ΔR² 为相对 persistence 的 MSE 解释度；state closure 是确定性积分得到的 `s_{t+kL}` 与真实 `s_{t+kL}` 的绝对误差（true action 下应接近 0）。

### 6.3 K 的末步误差

| K | visual L1 | progress MAE | reward MAE | cum MAE | closure |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.312 | 0.058 | 0.065 | 0.065 | 0.00000003 |
| 2 | 0.319 | 0.066 | 0.073 | 0.071 | 0.00000004 |
| 3 | 0.327 | 0.072 | 0.080 | 0.078 | 0.00000006 |
| 4 | 0.333 | 0.076 | 0.082 | 0.082 | 0.00000007 |
| 5 | 0.340 | 0.084 | 0.093 | 0.090 | 0.00000008 |
| 6 | 0.345 | 0.094 | 0.113 | 0.100 | 0.00000009 |

**表 5 K=1..6 的末步误差。**

![v2 K metrics](fig_task9_value_v2_k_metrics.png)

**图 3 末步误差随 K 的变化。** K=1..6；窗口集合与 L 分布不同，只作量级对照。

### 6.4 代表 episode

![v2 episode progress](fig_task9_value_v2_episode_progress.png)

**图 4 验证 episode 的 progress 曲线。** 灰线真实逐帧 progress；红点从 episode 第 0 帧开始、`L=24, K=3` 的 p0→p3 预测。

## 7. 动作条件性

| condition | state closure | p1 MAE | reward MAE | visual L1 |
|---|---:|---:|---:|---:|
| true action | 0.00000003 | 0.057 | 0.062 | 0.313 |
| same-L shuffled | 0.28149295 | 0.163 | 0.175 | 0.314 |
| mean action | 0.26343987 | 0.238 | 0.236 | 0.308 |

**表 6 K=1 动作对照。** true action、same-L shuffled、mean action；对同一批起始 latent/state 只换 action。state closure 在 true action 下为 0（确定性），shuffled/mean 则产生真实的状态误差。

true action 的 state closure 为 **0.00000003**（确定性），shuffled 为 **0.281**，mean action 为 **0.263**；p1 MAE 分别为 **0.057 / 0.163 / 0.238**；reward MAE 分别为 **0.062 / 0.175 / 0.236**。true action 的视觉 L1 比 shuffled 低 0.0017，但 mean action 的视觉 L1 为 0.308（true 为 0.313，shuffled 为 0.314）；三者差异很小或 mean 不差于 true，视觉动作条件性仍弱/不稳定，不能算作视觉预测收益。

**补充 opposite / random 测试**（`L=10..32`，7,820 个窗口，K=1）：correct / opposite / random 的 p1 MAE 为 **0.058 / 0.401 / 0.165**；correct 优于 opposite / random 的窗口占 **93.4% / 80.3%**；但 visual L1 为 **0.312 / 0.311 / 0.313**，correct 的视觉优势仅约 52% / 55% 窗口，几乎不可分。state/visual 交换探针显示，把目标 state 换成真实 state 后，动作引起的 p1 偏差大幅消失；保留错误 state、只换真实视觉则偏差仍在。结论：**value 打分的动作信号是真实存在的，但主要来自确定性 state 分支；visual latent 分支没有学会动作条件下的未来预测。** 详见 [`Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md`](Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md)。

## 8. 与 v1 的对照

**dense current (445 frames)**

| model | p0 MAE | Pearson | Spearman |
|---|---:|---:|---:|
| v1 | 0.063 | 0.950 | 0.909 |
| v2 | 0.052 | 0.972 | 0.929 |

**K=1..3 metrics (all valid windows)**

| K | model | future MAE | future ρ | reward MAE | reward ρ | cum MAE | cum ρ | visual L1 | visual ΔR² |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | v1 | 0.050 | 0.947 | 0.054 | 0.883 | 0.054 | 0.883 | 0.302 | 0.259 |
| 1 | v2 | 0.058 | 0.941 | 0.065 | 0.839 | 0.065 | 0.839 | 0.312 | 0.220 |
| 2 | v1 | 0.049 | 0.942 | 0.054 | 0.877 | 0.052 | 0.936 | 0.305 | 0.248 |
| 2 | v2 | 0.055 | 0.936 | 0.059 | 0.865 | 0.058 | 0.927 | 0.314 | 0.217 |
| 3 | v1 | 0.048 | 0.947 | 0.053 | 0.856 | 0.049 | 0.950 | 0.309 | 0.227 |
| 3 | v2 | 0.053 | 0.944 | 0.057 | 0.848 | 0.055 | 0.943 | 0.316 | 0.204 |

**K=1 action control**

| model | condition | state error | p1 MAE | reward MAE | visual L1 |
|---|---|---:|---:|---:|---:|
| v1 | true | 0.053 | 0.047 | 0.050 | 0.303 |
| v1 | shuffled | 0.117 | 0.129 | 0.139 | 0.303 |
| v1 | mean_action | 0.096 | 0.103 | 0.109 | 0.303 |
| v2 | true | 0.000 | 0.057 | 0.062 | 0.313 |
| v2 | shuffled | 0.281 | 0.163 | 0.175 | 0.314 |
| v2 | mean_action | 0.263 | 0.238 | 0.236 | 0.308 |

**表 7 v1 vs v2（K=1..3 与 dense current，全部合法窗口）。** v1 用 native action7 + learned state-delta head + K=1..3；v2 用 state-delta action + deterministic state + official action encoder + K=0..6。注意动作对照里的 v1 “state error”是 learned delta MAE，v2 是确定性的 state closure；两者不是同一个量，只作量级对照。

## 9. 结论与局限

**结论**

1. **确定性 state 可以严格落地**：state-delta action + 旋转/位置/夹爪积分，在 4,404 个训练转移上闭合到 1.8e-7；K=0..6 的 state closure 仍在 1e-7 量级。去掉 state head 没有让 state 爆掉，但 K=1..3 的 future/reward 没有超过 v1，说明“state 更精确”没有自动转化为“多步 value 更准”。
2. **K=0 直接打分有效**：K=0 的 dense p0 与 K>0 的 p0 都能学；这使 value head 的当前 latent 监督不再依赖“至少 rollout 一步”。
3. **K 可以扩展到 0..6**：更长 horizon 的视觉/进度误差会增长，但训练和评估稳定；K=6 的 4,090 个训练窗口可用。
4. **动作在 state/value 侧严格有效，在视觉 latent 侧仍然弱**：K=1 action control 中 true action 的 state closure 为 1e-8，而 shuffled/mean 有 0.26–0.28 的 state error；p1/reward 也明显变差；但 true action 的视觉 L1 与 shuffled/mean 差异很小（true 0.313、shuffled 0.314、mean 0.308，mean 甚至略好）。新增 opposite/random 测试（L=10..32）进一步确认：p1 MAE 0.058/0.401/0.165，correct 优于 opposite/random 的窗口占 93.4%/80.3%；visual L1 0.312/0.311/0.313，几乎不可分。state/visual 交换探针显示 value 动作信号主要来自 state。视觉 predictor 的动作条件性仍未成立。
5. v1→v2 的 p0、future progress、reward 指标对比见第 8 节；v2 的 K 范围更宽，不能只看 total 标量。

**局限**

- 只有 5 个验证 episode，没有独立 test；progress 是 Yuheng 伪标签；单 seed。
- v2 的 K=0..6 不是所有可能的 K；K≥7 窗口少，未训练。
- 视觉动作条件性仍弱；动作扰动测试目前是单步 K=1，尚未做 K=2..6 的 action-shuffle/opposite 消融，也没有换动作 token 的对比实验。
- 没有训练 VLA policy、没有 MPC/GRPO、没有闭环自我优化。
- 报告不生成 PDF；只保留 Markdown 和图片。

## 10. 复现与资产

- 数据/动作：`tools/build_task9_action_delta.py`（20 Hz state-delta；`action_delta.npy`）。
- 模型：`src/vjepa2_code/src/models/ac_value_predictor_v2.py`。
- 训练：`run/train_task9_vjepa_value_v2.py`。
- 评估：`tools/evaluate_task9_vjepa_value_v2.py`；动作对照：`tools/eval_task9_action_control_v2.py`。
- 汇总结论：`tools/summarize_task9_value_v2_eval.py`；v1/v2 对照：`tools/compare_task9_v1_v2.py`；图：`tools/make_task9_value_v2_figures.py`。
- 权重/评测：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v2/`。
- 验证集逐帧 viewer：`results/task9_value_v2_viewer/index.html`（ep 428–432 的 445 帧；每帧 p0 + p1..p6；视频同步；L 可选 1/8/10/16/24/32；L=1 是逐帧诊断、L=8 是短块诊断，二者均在训练外（训练用 L=10..32）；含 state 坐标轴、K=1 动作扰动测试与 latent 差距曲线/16×16 token 热图；`bash scripts/serve_task9_v2_viewer.sh 8766`）。
- 动作扰动测试：`docs/创新点/Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md`；评测 `tools/eval_task9_action_perturbation_v2.py`、`tools/probe_task9_action_pathway_v2.py`；数据 `results/task9_value_v2_viewer/action_perturbation.json`。
- v3 纯 latent 后续（state FiLM 融进 latent，process 只读 latent，latent→latent 转移）：`docs/创新点/Task9_VJEPA_AR_Value_v3_实验报告.md`。

# Task 9 v3 诊断：未来 latent 为什么对动作区分不开

**现象**：在 viewer 上，correct / opposite / random 的未来 latent 差距曲线很接近；即使是随机动作，预测出的 latent 也与正确动作相近。

**结论**：这**不是随机动作预测得准**，而是 v3 学到的动作效应几乎只作用于 **token-mean（全局 shift）**；每个 token 去掉均值后的 **token-deviation（视觉模式）** 对动作几乎完全不变。加上未来 state 的 latent readout 仍然很差，所以直观上三个动作的 latent 看起来几乎一样。

## 1. 直接测量

固定 L=24、K=1、全部 325 个验证窗口，比较：

- `z_correct`：真实动作；
- `z_random`：另一个验证窗口的同 L 动作块；
- `z_opposite`：逐元素取反 `-a`；
- `z_target`：真实 `s+L` latent。

| 量 | 数值 |
|---|---:|
| correct L1 to target | **0.1172** |
| random L1 to target | 0.1540 |
| opposite L1 to target | 0.1768 |
| correct vs random L1 | 0.0948 |
| correct vs random cosine | **0.9909** |
| correct vs target cosine | 0.9541 |
| random vs target cosine | 0.9464 |
| correct 更近的窗口比例 vs random | 75.7% |

`correct-random` 的 cosine 高达 0.9909；随机动作和正确动作的预测 latent 在余弦意义下几乎是同一个点。作为参考，L=24 的无动作 current baseline L1 是 0.2447；random 已经拿到了 correct 相对 persistence 改善的约 71%，correct 相对 random 的额外改善只有 0.037 L1。

## 2. 动作效应几乎都在 token-mean

把 latent 拆成：

```
z = mean(z) + (z - mean(z))
  = global component + token-deviation component
```

L=24 时：

| 动作 | token-mean L1 to target | token-deviation L1 to target |
|---|---:|---:|
| correct | **0.0757** | **0.0738** |
| random | 0.1212 | **0.0738** |
| opposite | 0.1476 | **0.0738** |

三者的 **token-deviation 误差完全相同（0.0738）**。动作只改变了 token-mean。

再看 correct 与 random 的动作效应：

| 动作效应 | L=10 | L=16 | L=24 | L=32 |
|---|---:|---:|---:|---:|
| mean component Δ | 0.0540 | 0.0929 | 0.0947 | 0.0730 |
| deviation component Δ | 0.0037 | 0.0020 | 0.0032 | 0.0037 |
| deviation / mean | 6.9% | 2.2% | 3.4% | 5.1% |

**约 93–98% 的动作效应集中在全局 mean；token 级视觉模式几乎不受动作影响。** 这直接解释了为什么未来 latent 看起来“动作分不开”。

![v3 latent action diagnosis](fig_task9_value_v3_latent_action_diagnosis.png)

## 3. state 信息在预测 latent 中也没有被保住

用训练集 latent 拟合的 Ridge state probe（当前 z 上 R²=0.9997、MAE=0.0042）去读预测 latent：

| latent 来源（L=24） | state probe MAE |
|---|---:|
| 当前 latent（p0） | 0.0042 |
| 真实 target latent | 0.0046 |
| correct 预测 latent | 0.2455 |
| random 预测 latent | 0.2850 |
| opposite 预测 latent | 0.3250 |

当前 latent 的 state 可读性几乎完美，但一步 latent transition 后 state readout 误差放大到 **~0.25**。随机动作和正确动作的 state 误差只有 0.04 的差；模型主要学到了“平均的 future latent”，动作带来的 state 变化和视觉变化都没有被精确预测。

## 4. 根因

1. **训练目标只有正确动作**：训练时只把 `z_pred` 拉向 `z_true`，没有“随机/反向动作应该更差”的负样本监督。模型可以用“复制当前 + 预测平均变化”把 L1 降下来，动作分支可以偷懒。
2. **L1 被 persistence/视觉模式主导**：当前 latent 本身就能解释大部分 future latent；随机动作和正确动作都共享相同的视觉偏差地板。只优化 L1，模型优先学“平均视觉 + 平均 state”，而不是学动作的 token 级差异。
3. **global state 融合给了全局捷径**：`z_t` 的 state 是加到所有 token 的全局分量，动作很容易只学一个 global mean shift；token deviations 不需要动作解释。
4. **action token 没有深入到 token 级**：v3 用一个 action token 走 predictor blocks，再做 residual latent head；action token norm 为 29.9（latent token norm 35.4，并不小），但训练目标没有要求它改变 token pattern；action_gate 的官方 residual 也只有 0.016，贡献很小。模型有动作输入，但没有 token 级动作监督。
5. **latent target 没有反事实标签**：数据里只有“真实动作 → 真实未来”；没有“随机动作 → 真实未来图像”，模型无法直接学到随机动作未来应该是什么样。只有 ranking/contrastive 或真正的 counterfactual 数据才能补上这个监督。

## 5. 解决办法（按性价比排序）

### A. 动作对比/排序损失（最直接，建议先做）

对同一个 start，生成 correct 和 negative（opposite/random）预测，要求 correct 更接近真实 target：

```text
L_rank     = relu(m + d(z_corr, z_target) - d(z_neg, z_target))
L_rank_dev = relu(m + d_dev(z_corr, z_target) - d_dev(z_neg, z_target))
```

- `d_dev` 只比较去均值后的 token deviations，专门惩罚“视觉模式对动作不敏感”。
- negative 可用 opposite + random；每个 start 多跑一次 transition（或只对 K=1 分支做）。
- margin `m` 建议 0.02–0.05（L1 尺度）。
- 这不能给出随机动作的真实未来，但能把“正确动作应更好”变成显式监督。

### B. state readout 辅助损失

加一个小 state decoder，从预测 latent 读 7D next state：

```text
L_state = SmoothL1(decode(z_pred), s_target) + SmoothL1(decode(z_current), s_current)
```

- 过程头仍然只读 latent，state 不作为 process 输入；state 只作为训练辅助信号。
- 当前 state probe 已经 R²=0.9997，说明编码器能编码 state；问题在 transition 没保住它。这个 loss 直接修 transition 的 state 保留。
- 可同时给 opposite/random 一个 **state ranking**：correct 的 decoded state 应更接近真实 next state。

### C. per-token action conditioning

现在 action 只是 predictor 序列里的一个 condition token；建议加一条 token 级动作通路：

```text
h = ACBlocks([action_token, mean(z), z])
h = h * (1 + gamma(action_token)) + beta(action_token)   # per-token FiLM
delta = latent_head(h)
```

或一个 action cross-attention / gated residual adapter，让 action 直接调制每个 visual token，而不只影响 global mean。这样才可能改变 token-deviation。

### D. loss 重新加权 / 分解

当前 `L_total = 1*L_latent + 5*(value+reward+cum)`，latent 只占约 18% 的 loss。可尝试：

```text
L_latent = w_mean * L1(mean(z_pred), mean(z_target))
         + w_dev  * L1(dev(z_pred),  dev(z_target))
```

- `w_dev` 单独强调 token 级视觉模式；不要只用整体 L1，否则 dev 误差会被 mean 误差掩盖。
- 加动作 rank 后，`w_dev` 可以配合 `w_rank_dev` 一起用。
- 可先把 latent weight 从 1 提到 2–3 做消融；但纯提权不一定改变动作盲，rank/state 更关键。

### E. hard negatives / 数据

- random block 从别的窗口抽，可能不少随机块与真实动作“平均效果”相近；可做 hard negative mining：优先选择 **net state delta 或 latent target 距离更大**的随机块。
- 更根本的是：如果任务环境可交互，生成 **counterfactual rollouts**（同一 start 下执行 random/opposite 动作，拿真实未来图像/state），直接监督 `z_random` 的去向；这比 ranking 更真。
- 当前只有 45 条训练 episode 和单 seed，模型 312M；增加数据/seed 也有帮助，但不是主要矛盾。

### F. 如果允许改 latent 结构

可以给 latent 增加一个 **state slot**（仍只把整个 latent 喂给 process head），让 state 在 latent 内有独立通道，并让 action 显式更新这个 slot；这接近之前的方案 A。它更容易保住 state，但**不会自动解决视觉 token 的动作条件性**，所以仍需要 rank/state loss。

## 6. 建议的 v3.1 最小实验

保留 v3 的 pure-latent 接口不变，只加：

1. `L_rank` + `L_rank_dev`（opposite + random 各取一个 negative，K=1 分支）；
2. state readout 辅助 loss；
3. transition 后 per-token action FiLM；
4. 诊断指标：correct-random cosine、mean/dev 分解、state probe MAE、correct 更近窗口比例。

目标不是让 random 的 p1 变差（v3 已经做到 correct p1 更好），而是让 **token-deviation 和 state readout 真正对动作敏感**。这套改动可以基于当前 v3 checkpoint 微调，不需要从零训练。

# Task 9 v3.3 规模化训练：82,454 帧、Yuheng 分支过程分与 8×L20X DDP 30k 步

**日期**：2026-12-26  
**目的**：在 task9 成功 demo + 1,000 个反事实分支点（70,000 帧）+ 100 条随机轨迹（8,000 帧）上，用 Yuheng 4B dense progress 训练 raw-action V-JEPA 世界模型；在 8×L20X DLC 节点上把每卡 batch 放大到 48、训练 30,000 步，观察验证收敛，并检查 G0.5 离线动作排序与闭环 MPC。

> **重要更新（500 点扩展验证，2026-12-26）**：后续在 24 条 G0.5 rollout 的 500 个有效分支点上重测，v3.3 `best.pt`（23k）Top-1 **67.4%**、Pairwise **77.3%**、Spearman **0.355**、选中 `correct` **76.2%**；Top-1 低于 always-correct 的 **73.4%**。本报告 §6 的 8 点 7/8 是 **pilot**，不能作为主要结论。完整 500 点结果见 [`Task9_G05_动作打分_500点扩展验证.md`](Task9_G05_动作打分_500点扩展验证.md)。

## 1. 结论

1. **30k 步 8 卡训练完成**：阿里云 PAI-DLC 单节点 8×L20X，每卡 batch 48（全局 384）、branch batch 12（全局 96），30,000 步；作业 `dlc1qtohzfu528ea` 状态 Succeeded，无 NaN/OOM。训练总墙钟约 8.6 h（step 0 初始验证 + 30 次验证，val 每 1k 步）。
2. **同一验证口径下相对 step 0 明显改善**（step 0 就是 v3.2 raw-scratch best；`val_per_l=32`，2300 branch val triplet）：
   - val `mean_core` 0.6794 → **0.3496**；best **0.3221 @ 23k**；
   - val `mean_total` 0.7625 → **0.3709**；
   - branch `match_full` 0.6896 → **0.9566**；best 0.9569 @ 26k；
   - random held-out K=1/2 latent L1 0.1806/0.1766 → **0.0219/0.0212**，明显低于 persistence 0.096/0.106。
3. **收敛判断**：branch `match_full` 与 random 已进入平台（最后 5 次 branch full 极差 0.0007）；val `mean_core` 在 23k 后围绕 0.34–0.35 波动（最后 5 次极差 2.46%），train total 最后 1k 仍约 0.205（继续缓降）。按“val mean_core 连续 4 次 <1%”尚未严格通过，但验证已无明确下降趋势。**不建议默认继续到 50k**；优先用验证选出的 best checkpoint，若要验证更长训练可另开 50k 对照。
4. **关键负结果：token-deviation 仍没有被学出来**。branch `match_dev` 从 step 0 的 0.3336 到 30k 的 0.3335，始终是 1/3 chance；branch full 的提升体现在 mean/global latent 与 ranking，而不是逐 token 动作差异。corr_dev 虽从 0.0382 降到 0.0047，但三种分支之间的 dev 差异不足以支持匹配。这一点与 v3.1 的 token-deviation 诊断一致，规模数据没有自动解决它。
5. **G0.5 离线排序：8 点 pilot 已被 500 点扩展验证下调**：原 8 点 `scale_best_core`（23k）Top-1 7/8、Pairwise 21/23、Spearman 0.650，但 24 条 rollout/500 点重测仅为 **Top-1 67.4%、Pairwise 77.3%、Spearman 0.355**，Top-1 **低于 always-correct 73.4%**，且 8 点结果可在旧 10 点上精确复现而非实现故障。8 点只覆盖 577/578/580 三条轨迹、样本小且偏容易；完整结果见 500 点报告。
6. **闭环 MPC（仅作下游参考）**（G0.5 AR 20k policy + task9 初始状态 45/46/47，3 个）：v3.3 `best.pt`（23k）平均 **113.0 步**（113/126/100），全部 3/3 成功；与 C2 state-δ 113.3 步相当，慢于旧 raw fine-tune 108.7 与 raw from-scratch 109.7 步。MPC 不作为打分准确率的判据；离线打分以 500 点报告为准，不能把 8 点 7/8 当成 RL 正证据。

![loss](fig_task9_v33_scale_loss_total.png)

## 2. 训练设置

### 2.1 数据

| 数据 | 规模 | 说明 |
| --- | ---: | --- |
| 成功 demo | 50 eps / 4,454 steps | train 45 eps（383–427），val 5 eps（428–432） |
| 反事实分支 | 1,000 点 / 70,000 帧 | 50 条成功 demo 各 20 个点；每点 3 类 × 23 个 L（10..32） |
| 随机轨迹 | 100 eps × 80 步 / 8,000 帧 | 覆盖 task 外状态/动作 |
| 合计 | **82,454 帧** | demo + 78,000 新帧 |

- branch train/val 按 episode 切：900 / 100 个点，对应 **20,687 / 2,300 个有效 triplet**（13 个点因轨迹末尾不足 L 无效）。
- random 1000–1079 train / 1080–1099 val。
- 原始采集帧已修正 robosuite `agentview_image` 的 180° 翻转；branch start frame 与 demo 同帧直接 MAD 7.78，翻转后 73.55。
- 新数据目录 71.6 GB（feature 56.2 GB + raw 15.3 GB）；本训练读取离线 fp16 feature、state7、raw OSC action 与 progress，不做在线编码。

### 2.2 过程分

所有过程分统一由 Yuheng 4B dense progress 生成，参考帧为 LIBERO demo ep383 的 raw step 0/15/30/45/60/75，参考 progress 0..1。

- branch 70k：`branch_progress.npy [1000,3,23]`、`branch_start_progress.npy [1000]`；
- random 8k：`random_progress.npy [8000]`；
- 质量检查：correct/opposite/random 平均 0.548/0.168/0.398；`Δp>0` 比例 94.4%/12.0%/75.0%；start progress 与 demo 步号的 episode 内 Spearman 均值 0.975。
- 本训练把 branch/random 的 Yuheng progress 直接用于 value/reward/cum loss（weight 各 5）。

### 2.3 模型与优化

- 模型：`ACValuePredictorV31`（326.2M 可训练参数）；官方 V-JEPA 2-AC predictor 初始化；raw 7D OSC action；`use_token_film=True`、三个 adapter（token/channel/centered）均关闭（其输出参数保持零初始化）。
- 起点：v3.2 raw-scratch best（`task9_vjepa_value_v32_raw_scratch_seed0_best.pt`）；`task9_20hz` + `task9_v33_scale` 数据。
- 损失：`L_latent = mean + 2.5*dev`；`5*(value+reward+cum)`；`rank=1`、`rank_dev=2`（margin 0.02）；`0.5*state_readout`。
- DLC 8 卡：每卡 batch 48、branch batch 12；source 概率 demo/branch/random = 0.50/0.35/0.15；30k 步；warmup 500；AdamW base LR 5e-6 / new LR 5e-5；seed 0；GC freeze。
- 验证：step 0 与每 1,000 步；`val_per_l=32`；branch 验证 2,300 个 triplet；random 验证固定 16 个 K=1/K=2 窗口。checkpoint 每 2,500 步保存。
- 与最初单卡计划的差异：全局 batch 16 → 384（每卡 48）；branch batch 4 → 12；eval 间隔 500 → 1,000（实测单次 eval 约 240–255 s）。LR 没有按 global batch 放大，是保守选择；因此“30k 步”的样本预算远大于原计划。
- 训练数据实际覆盖：demo 14,977 步、branch 10,532 步、random 4,491 步；约 5.75M demo window、1.01M branch group（3.03M 条 branch 序列）、1.72M random window 被采样。

## 3. 训练曲线

![loss components](fig_task9_v33_scale_loss_components.png)

- train total（rolling mean）在 demo/random/branch 上都持续下降；最后 1k 步均值 0.2048（demo/random/branch 分别约 0.18/0.09/0.31）。
- 最后 1k 步分项均值：latent 0.0662、value 0.0072、reward 0.0069、cum 0.0064、rank 0.0008、rank_dev 0.0130、state 0.0185。
- 总步时 `step_sec` 均值 0.769 s（demo 0.95、branch 0.50、random 0.81 s）；纯训练计时合计约 6.41 h；剩余约 2 h 是 31 次完整验证。

![val branch](fig_task9_v33_scale_val_branch.png)

- branch full 从 0.6896 快速上升，20k 后进入 0.95+ 平台；branch dev 始终在 0.333（chance）。
- branch corr/opp/rand 的 own-target L1 都下降，corr 与 opp 很接近，random 略高；三种分支之间的 token-deviation 差异仍不足以支持 dev 匹配。
- token-deviation L1 也下降到约 0.005–0.008，但三种分支间差异仍不足以让 dev 匹配超过 chance。

![val random](fig_task9_v33_scale_val_random.png)

- held-out random K=1/2 latent L1 持续下降至 ~0.021 并在 26k 后基本平；persistence 在 ~0.10。
- 说明模型已经能预测随机轨迹的下一步 latent，而不是只拟合 demo 的成功模式。

## 4. 验证结果

### 4.1 主要指标随训练步数

| step | val mean_core | val mean_total | branch full | branch dev | branch corr_l1 | random K1 L1 | random K2 L1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0（v3.2 best） | 0.6794 | 0.7625 | 0.6896 | 0.3336 | 0.1525 | 0.1806 | 0.1766 |
| 1,000 | 0.6164 | 0.6876 | 0.7337 | 0.3330 | 0.1352 | 0.1561 | 0.1539 |
| 5,000 | 0.4540 | 0.4995 | 0.8079 | 0.3342 | 0.0879 | 0.1034 | 0.0860 |
| 10,000 | 0.4799 | 0.5168 | 0.8793 | 0.3341 | 0.0521 | 0.0607 | 0.0535 |
| 15,000 | 0.4634 | 0.4893 | 0.9340 | 0.3336 | 0.0407 | 0.0407 | 0.0373 |
| 20,000 | 0.3613 | 0.3846 | 0.9505 | 0.3338 | 0.0326 | 0.0283 | 0.0275 |
| 23,000（best core） | **0.3221** | **0.3438** | 0.9511 | 0.3333 | 0.0294 | 0.0230 | 0.0228 |
| 26,000（best branch） | 0.3440 | 0.3647 | **0.9569** | 0.3336 | 0.0285 | 0.0219 | 0.0215 |
| 30,000（last） | 0.3496 | 0.3709 | 0.9566 | 0.3335 | 0.0280 | 0.0219 | 0.0212 |

### 4.2 step 30,000 的 K 分解

| K | core_total | total | value | reward | cum | state | rank | rank_dev |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0685 | 0.0698 | 0.0137 | 0 | 0 | 0.0026 | 0 | 0 |
| 1 | 0.4838 | 0.5184 | 0.0310 | 0.0286 | 0.0286 | 0.0331 | 0.0004 | 0.0088 |
| 2 | 0.4477 | 0.4753 | 0.0274 | 0.0274 | 0.0251 | 0.0407 | 0.0001 | 0.0035 |
| 3 | 0.4053 | 0.4302 | 0.0231 | 0.0261 | 0.0216 | 0.0442 | 0.0001 | 0.0013 |
| 4 | 0.3354 | 0.3564 | 0.0189 | 0.0211 | 0.0174 | 0.0398 | 0.0000 | 0.0005 |
| 5 | 0.3350 | 0.3556 | 0.0181 | 0.0218 | 0.0172 | 0.0408 | 0.0000 | 0.0001 |
| 6 | 0.3712 | 0.3907 | 0.0189 | 0.0269 | 0.0186 | 0.0389 | 0.0000 | 0.0000 |

- K=1 的 core 最高，K=4/5 较低；K 增大时 rank_dev 项趋近 0，但在 dev 指标上并没有转化为匹配能力。
- K0 的 progress/value 误差 0.0137，state 0.0026（state readout 是对机器人 7D state，不是炉灶 qpos）。
- branch match_dev 0.3335 与 30k 的 K0..6 mean_core 改进并存，说明目前优势主要是全局 latent / mean progress 与全体动作排序。

## 5. 收敛判断

- **已经稳定的指标**：branch `match_full` 最后 5 次（26k–30k）0.9569/0.9562/0.9568/0.9565/0.9566，极差 0.0007；random K1/K2 从 26k 起基本不降。
- **仍未严格满足原判据的指标**：val mean_core 最后 5 次 0.3440/0.3514/0.3464/0.3525/0.3496，极差 2.46%；有 ±1% 级波动。最佳在 23k，之后没有明确突破。
- train total 从 25k 的约 0.214 降到 30k 的约 0.205，仍在缓降，但验证不再同步改善；在当前数据规模下更像是已进入平台/轻微过拟合，而不是明显欠训练。
- 因此建议：**保留 30k 结果，以下游表现选择 best；默认不继续 50k**。若要做 50k，建议作为独立实验并用验证/G0.5/MPC 对比，不要覆盖本次结果。

## 6. G0.5 离线动作排序（8 点 pilot）

> 以下 8 点 pilot 保留作历史记录；主结论以 [`Task9_G05_动作打分_500点扩展验证.md`](Task9_G05_动作打分_500点扩展验证.md) 的 500 点结果为准。

### 6.1 结果

| 训练 step / checkpoint | Top-1 | Pairwise | Spearman Δp |
| --- | ---: | ---: | ---: |
| 2,500 | 5/8 | 19/23 | 0.394 |
| 5,000 | 7/8 | 21/23 | 0.605 |
| 7,500 | 6/8 | 19/23 | 0.560 |
| 10,000 | 7/8 | 20/23 | 0.595 |
| 12,500 | 7/8 | 20/23 | 0.546 |
| 15,000 | 7/8 | 20/23 | 0.396 |
| 17,500 | 7/8 | 20/23 | 0.586 |
| 20,000 | 6/8 | 19/23 | 0.576 |
| 22,500 | 7/8 | 20/23 | 0.633 |
| **23,000 / best core** | **7/8** | **21/23** | **0.650** |
| 25,000 | 6/8 | 19/23 | 0.552 |
| **26,000 / best branch** | **5/8** | **18/23** | **0.482** |
| 27,500 | 5/8 | 18/23 | 0.386 |
| 30,000 / last | 5/8 | 18/23 | 0.410 |

旧基线（同一 G0.5 分支集，8 个 informative 点）：v3.2 raw-scratch best_core 5/8、19/23、0.541；v3.2 raw-scratch best_branch 5/8、19/23、0.598；C2 raw direct（state-delta checkpoint 用 raw 动作）5/8、19/23、0.646；C2 oracle state-delta 7/8、21/23、0.640。

### 6.2 打分准确率

| 口径 | 结果 | 说明 |
| --- | ---: | --- |
| Top-1 true-best | **7/8（87.5%）** | 选出真实 qpos 最高的动作 |
| Pairwise | **21/23（91.3%）** | 同一状态内两两排序 |
| 选中 G0.5 correct | 5/8（62.5%） | 只选 G0.5 原动作，不一定最优 |
| correct vs opposite | 8/8 | 三动作两两比较 |
| correct vs random | 7/8 | 三动作两两比较 |
| opposite vs random | 6/7 | 三动作两两比较 |
| Spearman Δp | **0.650** | 预测增量与真实 qpos 增量的秩相关 |

- 8 个 informative 点中，真实最优为 `correct` 的有 6 个，模型选中 5 个；真实最优为 `random` 的有 2 个，模型 2/2 选中。**模型不是简单偏爱 correct**：在 577:70、577:80 两个点，真实 qpos 是 random 更高，模型都正确把 random 排第一。
- 错误集中在两个点：578:80 真实 correct 0.383 > opposite 0.247 > random 0.209，模型预测 correct 0.699 > random 0.672 > opposite 0.535（opposite/random 顺序反）；580:90 真实 correct 0.322 > random 0.139 > opposite 0.054，模型预测 random 0.832 > correct 0.691 > opposite 0.457（Top-1 错）。
- **绝对分数没有校准**：p 均值 0.653 vs 真实 qpos 均值 0.217，平均绝对误差 0.437；p 范围 0.457–0.992，qpos 范围 −0.005–0.525。模型学到的是同一状态内候选动作的相对排序尺度，不能把 p 直接当真实进度或 reward 数值。
- 另外，按所有 10 点计算为 Top-1 9/10、Pairwise 25/28；其中包含 2 个真实 qpos 极差 <0.05 的无信息点，主口径仍采用 8 个 informative 点。
- 当前每个状态只有 1 条 G0.5 动作，另外 2 条是构造的 opposite/random；**尚未验证“同一状态下多个 G0.5 采样候选”之间的排序**。这里的高 Top-1 也不能推广到候选更接近、更难区分的情形。

![G0.5 ranking](fig_task9_v33_scale_g05_ranking.png)

### 6.3 解读

- **G0.5 排序在训练中期达到最好，后期回落**：step 5k–22.5k 大多数为 7/8、20/23–21/23；step 23k `best_core` 达到 7/8、21/23、0.650，优于 v3.2 raw-scratch 与 C2 raw direct，并追平 C2 oracle state-delta 的 Top-1/Pairwise；step 25k 后跌至 5/8、18/23。
- **排序最佳点与 val mean_core 最佳点一致（23k），但与 branch full 最佳点（26k）不一致**：`best_branch` 的 0.9569 没有转化成 G0.5 排序（5/8、18/23、0.482）。这说明“未来 latent 拟合更好”不等于“动作排序更好”；下游选择应看动作比较，而不是只看 branch full。
- **样本很小**：只有 10 个 G0.5 点/8 个 informative、23 个有效 pair；从 5/8 到 7/8 只是 2 个分支点，不能作为强统计结论。step 23k 的 0.650 与 C2 oracle 的 0.640、C2 raw direct 的 0.646 数值接近，不能声称显著超过 C2。
- 由于排序在训练后期变差，如果用于 G0.5 排序，推荐 **23k 的 `best.pt`**；不要用最后 30k checkpoint。



## 7. task9 闭环 MPC（参考）

> MPC 仅作下游参考，不用来判断打分准确率；离线打分准确率与排序拆解见 §6.2。

### 7.1 方法

- 环境：task9（LIBERO-Goal task 7，turn on the stove），G0.5 AR 20k policy server，初始状态 45/46/47，`max_steps=300`，10 步 action chunk，5 个候选动作；MPC 选择世界模型预测 next-progress 最大的候选。
- 对比：G0.5 baseline、C2 state-delta MPC、raw fine-tune MPC、raw from-scratch MPC（均为历史结果）；新模型主比较用 `best.pt`（step 23k），另补测 step 5k、best_branch（26k）与 step30k，观察训练阶段对控制的影响。

### 7.2 结果

| 方法 / checkpoint | init 45 | init 46 | init 47 | 平均步数 | 成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G0.5 baseline | 106 | 150 | 110 | 122.0 | 3/3 |
| C2 state-δ MPC | 97 | 140 | 103 | 113.3 | 3/3 |
| raw fine-tune MPC | 97 | 126 | 103 | 108.7 | 3/3 |
| raw from-scratch MPC | 106 | 119 | 104 | 109.7 | 3/3 |
| **v3.3 best (23k)** | 113 | 126 | 100 | **113.0** | 3/3 |
| v3.3 step 5k | 102 | 135 | 104 | 113.7 | 3/3 |
| v3.3 best_branch (26k) | 113 | 129 | 99 | 113.7 | 3/3 |
| v3.3 last (30k) | 113 | 126 | 99 | 112.7 | 3/3 |

![MPC](fig_task9_v33_scale_mpc.png)

### 7.3 解读

- 所有方法均 3/3 成功；v3.3 最好的是 30k（112.7 步），但只比 23k best 少 0.3 步、比 raw-scratch 多 3 步，3 个初始状态的差异不足以区分这些 checkpoint。
- 与旧模型相比，v3.3 的优势没有出现在闭环 MPC 中：`best.pt` 113.0 步，仍慢于 raw fine-tune（108.7）与 raw from-scratch（109.7）；与 C2（113.3）相当。具体到初始状态：47 是 v3.3 最好（99–100 步，旧方法 103–110），45 是 v3.3 最差（113 步，旧 raw 97–106），46 在中间（126–135 步）。
- **闭环控制没有得到与离线指标一致的收益**。最可能的原因是：当前动作选择只依赖 process head 的 next-progress 标量，而 v3.3 的改进主要来自验证 global latent/mean 拟合与 branch full；branch `match_dev` 仍为 chance，模型并没有学会 token-level 动作差异。也不排除小样本（3 个初始状态、单个 policy）和候选动作设计的噪声。
- 结论：**在 G0.5 控制任务上，v3.3 没有超过旧的 raw-scratch**；需要谨慎把离线 val 提升当作控制收益。下一步应直接优化动作排序目标/候选选择，而不是仅增大 next-latent 训练规模。



## 8. 结论与限制

### 支持什么

- 82,454 帧（含 70k Yuheng branch progress）与 8×L20X DDP 30k 训练是稳定有效的：val mean_core 0.6794→0.3496（best 0.3221@23k），branch full 0.6896→0.9566（best 0.9569@26k），random K=1/2 L1 降到约 0.021。
- 训练后期在 val 上已基本进入平台；500 点扩展验证中 `best.pt`（23k）Top-1 67.4%、Pairwise 77.3%、Spearman 0.355，高于 v3.2 raw-scratch 和 C2 raw direct 的 Top-1/Pairwise，但 Top-1 低于 always-correct 73.4%，Spearman 也未超过 C2 raw direct。
- 若继续做下游 G0.5 排序实验，建议使用 step 23k 的 `best.pt`；但在 500 点上它还不能作为 top-1 选择器，不能默认优于 G0.5 原动作。

### 还需要注意

1. **token-deviation 仍是核心未解问题**：branch match_dev 始终 0.333（chance），K 越大 rank_dev 越接近 0；v3.3 的规模训练没有解决 v3.1 的 token-level 动作区分问题。
2. **闭环参考没有提升**：MPC 平均 113.0 步（best）没有超过旧 raw-scratch 109.7 / raw fine-tune 108.7；3 个初始状态的差异有限，且当前候选动作/控制策略相同。这不能用来否定离线排序，但说明离线排序提升也不会自动转化为控制收益。
3. **验证噪声与 best 选择**：val mean_core 在 23k 后波动没有继续显著改善；训练 total 仍在缓降，30k 的验证 best 不是 last。下游使用应明确选哪个 checkpoint，不要默认用 last。
4. **G0.5 候选协议仍不能代表真实 rerank**：500 点已覆盖 24 条 rollout，但每个状态仍只有 1 条 G0.5 动作，另外 2 条是构造的 opposite/random；尚未验证同一状态下多个 G0.5 采样候选之间的排序。500 点结果已显示 Top-1 低于 always-correct，8 点不能外推。
5. **训练预算很大**：全局 batch 384 × 30k 步约采样 5.75M demo window、1.01M branch group、1.72M random window；这已经是对 20k/70k 数据的多轮覆盖。LR 没有按 global batch 放大，故比较是“规模+步数”的组合效应，不是单独的 batch 效应。
6. **环境变慢/硬件**：8×L20X 单节点；固定 demo K=6 的 B48 活跃 GPU 利用率约 74%，混合源约 42%；eval rank0-only 255 s/次。性能细节与负结果在 `docs/perf/task9_v33_8gpu_training_2026-12-26.md`。

### 建议的后续顺序

1. 用 `best.pt`（23k）作为 v3.3 下游默认 checkpoint；保留 `best_branch.pt` 作为 branch-full 对照。
2. 针对 token-deviation 设计直接目标（dev ranking、qpos/Δqpos head、动作对/三元组），不要只扩大 next-latent 数据。
3. 先扩展 G0.5 离线排序：更多轨迹/分支点，并在同一状态用 G0.5 生成 top-k 候选或对 correct 做小幅扰动，检验模型在更接近候选之间的排序；当前 3 候选构造协议不能代表真实 rerank 难度。
4. 若继续训练，先做 50k 对照并锁定 eval 选择标准；同时评估更小 global batch / 更高 LR 的独立实验，而非直接续跑当前 run。


## 9. 资产与复现

- 本报告：`docs/创新点/Task9_VJEPA_AR_Value_v33_scale实验报告.md`
- 图：
  - `fig_task9_v33_scale_loss_total.png`
  - `fig_task9_v33_scale_loss_components.png`
  - `fig_task9_v33_scale_val_branch.png`
  - `fig_task9_v33_scale_val_random.png`
  - `fig_task9_v33_scale_g05_ranking.png`
  - `fig_task9_v33_scale_mpc.png`
- 训练数据：`/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz`、`task9_v33_scale`
- 权重：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/`
  - `task9_vjepa_value_v33_scale_seed0_best.pt`（step 23k，best core）
  - `..._best_branch.pt`（step 26k）
  - `..._step{2500..30000}.pt`、`..._last.pt`
- 训练日志：`..._train.jsonl`、`..._val.jsonl`、`dlc_train.log`、`gpu_metrics.csv`、`..._config.json`
- G0.5 排序：`results/g05_task9_action_scoring/scale_*_scoring.json`
- MPC：`results/g05_task9_action_scoring/mpc_v33_scale_best/`、`mpc_v33_scale_step5000/`、`mpc_v33_scale_best_branch/`、`mpc_v33_scale_step30000/`
- 代码：`run/train_task9_vjepa_value_v31.py --raw-action`；DLC 启动 skill 见 `docs/guides/dlc-training/SKILL.md`；性能报告见 `docs/perf/task9_v33_8gpu_training_2026-12-26.md`。

### 最小复现命令

```bash
cd /root/workspace/vla-wm
bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_scale_8gpu --name wm-v33-scale-8gpu
# 等价关键参数：8×L20X / 每卡 batch48 / branch12 / 30k / eval1000 / save2500 / LR 5e-6,5e-5
```

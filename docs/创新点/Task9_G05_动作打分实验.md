# Task 9 G0.5 动作打分实验：世界模型能不能给 G0.5 的动作排序？

**日期**：2026-12-24  
**目的**：验证“用 task9 v3.1 世界模型给 G0.5 候选动作打分，供后续 MPC / RL 使用”的第一步是否成立。  
**范围**：G0.5 AR 20k base、task9（`turn on the stove`）的 3 条机器人初态扰动轨迹、10 个反事实分支点；不做策略更新，不做在线 RL。

> **500 点扩展验证（2026-12-26）**：同一打分器在 24 条 rollout、500 个有效点上的 Top-1 为 67.4%、Pairwise 77.3%、Spearman 0.355，Top-1 低于 always-correct 73.4%；本文的 7/8、21/23、0.650 是 8 点 pilot，不能作为主结论。详见 [`Task9_G05_动作打分_500点扩展验证.md`](Task9_G05_动作打分_500点扩展验证.md)。

## 1. 实验设计

### 1.1 问题

前面的 v3.1 实验说明：

- A 的 K=6 progress MAE 最好；
- C2 的 branch 动作区分和 K=1 latent 更好；
- C6 的 branch dev 更好，但过程分数没有提升。

如果世界模型的用途是“给 G0.5 的动作打过程分”，那么关键指标不是 branch dev，也不是单纯 MAE，而是：

> 对同一状态下的多个候选 G0.5 动作块，世界模型预测的过程分数能否把真实进展更高的动作排在前面。

### 1.2 G0.5 rollout

- 策略：G0.5 AR 20k base（`.../libero_g05_ar_20k_bs32_20261221/last.pt`）；
- 任务：LIBERO-plus task9 的 3 个机器人初态扰动任务（task_id 577 / 578 / 580）；
- 动作：chunk 32，执行步长 10；用 20 Hz 记录帧、EEF 状态、7D 动作；
- 结果：3 条轨迹全部成功打开炉灶；
- 真实过程标签：仿真器 `flat_stove_1_button` 关节角 `qpos`（连续、与模型无关）。qpos 从约 0 起，任务成功阈值约 0.5。

三条轨迹长度 124 / 204 / 106 步；qpos 在约第 60 / 75 / 90 步开始上升。

### 1.3 反事实分支

在 qpos 开始上升的阶段选 10 个分支点：

```text
577: t=60,70,80,90
578: t=60,70,80,90
580: t=80,90
```

每个分支点：

- **correct**：G0.5 原轨迹接下来 10 步动作；
- **opposite**：把这段 7D 动作逐元素取反；
- **random**：从另一条轨迹取一段等长 10 步动作。

对 opposite/random，恢复分支起点的 MuJoCo state 与 OSC controller goal/orientation 状态后执行 10 步；correct 分支使用 G0.5 原始轨迹（避免重放误差）。

> **注意**：G0.5 策略实际只产生 correct 这一条动作块；opposite 和 random 是为了反事实评估**由我们构造**的，不是 G0.5 采样出来的。这里的“同一个分支起点”也不是任务的原始初始状态，而是同一条 rollout 中第 t 步的中间状态（同一图像、机器人 state 和炉灶 qpos）。

分支起点的真实 qpos、10 步后的真实 qpos 均记录在 `branch_qpos.npy`。扣除 2 个真实 qpos 极差 <0.05 的无信息点（578:60、580:80）后，主指标在 **8 个有真实动作差异的分支点（24 条分支）** 上计算。

### 1.4 世界模型打分

世界模型输入：

- 分支起点图像编码 + state7；
- 分支 10 步的**实际状态增量 action_delta**（由分支状态计算，归一化同 v3.1 demo 训练）；
- 输出：10 步后的过程分数 p。

打分的模型：

- A：`task9_vjepa_value_v31_algo_seed0_best.pt`
- C2：`task9_vjepa_value_v31_cf_dev_seed0_last.pt`
- C2 best-branch：`..._best_branch.pt`
- C4：`task9_vjepa_value_v31_cf_channel_seed0_last.pt`
- C6：`task9_vjepa_value_v31_cf_centered_dev_seed0_last.pt`

注意：这里用的是**分支真实 states 导出的 state-delta**，是动作表示对齐后的 oracle 版本；不是 G0.5 原始 OSC 指令直接输入。

### 1.5 指标

- **Top-1 true-best**：同一分支点内，预测 p 最高的动作是否等于真实 qpos 最高的动作；随机 1/3。
- **Pairwise**：同一分支点内三个动作两两比较，真实 qpos 更高时预测 p 是否也更高；随机 0.5。
- **Spearman Δp vs Δqpos**：跨分支点，预测的过程增量与真实 qpos 增量的秩相关。
- 同时报告 all 10 点和 8 个有信息点；另报告“是否选中 correct 原始动作”。

## 2. 结果

![G0.5 action scoring](fig_task9_g05_action_scoring.png)

| 模型 | Top-1 true-best（10 点） | Top-1 true-best（8 点） | Pairwise（8 点） | Spearman Δ（8 点） | Spearman Δ（10 点） |
|---|---:|---:|---:|---:|---:|
| A | 0.300 | 0.250 | 0.522 | 0.120 | 0.029 |
| **C2** | 0.700 | **0.875** | **0.913** | 0.640 | 0.516 |
| C2 best-branch | 0.700 | 0.875 | 0.913 | **0.646** | **0.525** |
| C4 | 0.700 | 0.875 | 0.913 | 0.638 | 0.516 |
| C6 | 0.700 | 0.875 | 0.913 | 0.644 | 0.518 |

8 个有信息点（24 条分支）上：

- C2：Top-1 **7/8 = 0.875**，Pairwise **21/23 = 0.913**，Spearman Δp **0.640**；
- C2/C4/C6 结果几乎一致，说明这一能力主要来自 C 系列的反事实训练，而不是 C6 的 centered dev adapter；
- A：Top-1 2/8，Pairwise 12/23，Spearman Δp 0.12，基本接近随机排序。

### 2.1 动作排序细节

C2 在 8 个有信息点上对真实最优动作 Top-1 7/8，唯一错误是 (578, 90)：

- 真实：correct 0.387 > random 0.325 > opposite 0.315；
- 预测：random 0.812 > correct 0.770 > opposite 0.668。

也就是说，模型在真实差距只有 0.062 时会被更晚的 random 动作块误导。

另外，有两个点真实上 random 动作块比 G0.5 correct 动作更好：

- (577, 70)：correct 0.224，random 0.432；
- (577, 80)：correct 0.302，random 0.525；
- C2 都正确地把 random 排到第一。

这说明模型不是简单地“偏爱 correct”，而是对动作—未来关系做出了真实的相对判断。

C2 选出 correct 动作的比例是 5/8（0.625）；低于 Top-1 true-best 0.875，因为上述两个点真实最优动作不是 correct。

## 3. 解读

### 3.1 支持什么

- **C 系列世界模型确实学到了可用于给 G0.5 动作排序的过程信号**：8 个点、24 条分支上，Top-1 7/8，Pairwise 21/23，Spearman Δp 0.64；
- **A 不适合作为打分器**：A 的 K=6 progress MAE 虽然最好，但在 G0.5 动作排序上接近随机。这再次说明“过程分数 MAE 小”不等于“能比较动作”；
- **C2 比 C6 更适合作为 RL 的起点**：C6 的 branch dev 提升没有转化为更好的 G0.5 动作排序；
- 反事实数据在源 demo 上训练后，能迁移到 3 条机器人初态扰动 G0.5 轨迹上；这是向扰动场景 RL 的正面信号。

### 3.2 还不够什么

- **动作接口需要进一步实验**：这里给世界模型的是 branch 真实 states 导出的 state-delta；真实部署时 G0.5 输出的是 7D OSC 指令。后续[动作接口实验](Task9_G05_动作接口实验.md)发现：监督训练的 raw→delta adapter 在反事实分支上失败，但 **raw G0.5 动作直接输入（按 demo raw 统计归一化）反而接近 oracle**：C2 Top-1 5/8、Pairwise 19/23、Spearman 0.646。因此 action adapter 不再是前置阻塞项。
- **counterfactual 分支的还原误差**：OSC controller 有 goal/orientation 历史；即使恢复 sim state 与 controller goal，重新执行 correct chunk 仍会和原轨迹有偏差（例如 577:60 重放 qpos 0.022 vs 原轨迹 0.103）。因此 opposite/random 分支是“近似反事实”，不是严格同控制器历史的在线分支；下一步应在线分支或使用可 clone 的环境。
- **样本量小**：3 条 G0.5 轨迹、10 个分支点、8 个有信息点；结论是 pilot，不是最终统计。
- **过程分数绝对尺度**：预测 p 的均值约 0.61–0.63，真实 qpos 均值约 0.17；两者不在同一尺度。本实验只主张**动作排序**，不主张绝对 calibration。
- **没有验证 reward hacking 和闭环**：模型能离线排序不等于 RL 不会利用模型误差。还需要在线 MPC / 带 KL 的小步 RL 和终局成功 reward。

## 4. 结论

> **在 action state-delta 对齐的 oracle 设定下，C2 世界模型可以给 G0.5 的 10 步候选动作排序：8 个有信息分支点上 Top-1 7/8、Pairwise 21/23、Spearman Δp 0.64；A 接近随机。**
>
> 这支持“世界模型可以作为 G0.5 的过程打分器”的方向。后续[动作接口实验](Task9_G05_动作接口实验.md)表明 raw G0.5 动作可以直接输入并保留排序能力；但**还不能直接开 RL**：counterfactual 分支的控制器历史、样本量和闭环 reward hacking 仍未验证。

## 5. 下一步（建议顺序）

1. **闭环 MPC**：用 raw G0.5 action 直接输入世界模型（demo raw 统计归一化），对同一状态的多个候选 chunk 打分并执行 top-1；raw direct 已经在离线排序上接近 oracle。
2. **更多 G0.5 轨迹**：至少 20–30 条、50+ 分支点；并按 episode 划分 train/val，避免同一轨迹泄漏。
3. **在线分支**：在同一 live env 上分支，或保存完整 simulator/controller 状态，减少 counterfactual 误差。
4. **MPC 小闭环**：在当前 G0.5 动作 chunk 附近采样多个候选，世界模型按预测 Δp 排序，执行 top-1，验证真实 qpos/成功率是否提升。
5. **RL（GRPO/PPO）**：先用预测 Δp + 终局成功 reward，小 KL、短训练、固定奖励模型；每组候选奖励方差过低时丢弃。

> **闭环结果**：见[闭环 MPC 实验](Task9_G05_闭环MPC实验.md)。C2 MPC 在 3 个初始状态上平均 122.0→113.3 步；但固定候选 2/4 对照说明当前过程分数还不足以稳定选出最优动作幅度，建议先做候选排序校准，再进入 RL。

## 6. 复现与资产

- G0.5 checkpoint：`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt`
- 采集 G0.5 轨迹：`tools/collect_g05_task9_trajectories.py`
- 采集反事实分支：`tools/collect_g05_task9_branches.py`
- 世界模型打分：`tools/score_g05_task9_actions.py`
- 汇总和作图：`tools/analyze_g05_action_scoring.py`
- 轨迹数据：`results/g05_task9_action_scoring/rollouts/`
- 分支数据：`results/g05_task9_action_scoring/branches/`
- 结果：`results/g05_task9_action_scoring/scoring_results.json`、`summary.json`
- 图：`docs/创新点/fig_task9_g05_action_scoring.png`
- 世界模型：`src/vjepa2_code/src/models/ac_value_predictor_v31.py`
- 现有 v3.1 结果与报告：`docs/创新点/Task9_VJEPA_AR_Value_v31_*`

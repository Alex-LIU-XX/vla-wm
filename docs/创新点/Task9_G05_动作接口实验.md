# Task 9 G0.5 动作接口实验：raw action、oracle state-delta 与学习到的 adapter

**日期**：2026-12-24  
**目的**：回答上一份 G0.5 报告留下的问题——世界模型打分时，应该输入 G0.5 原始 OSC 动作，还是输入分支 state-delta，还是先用一个学习到的 action adapter 把 raw action 映射成 state-delta？

## 1. 结论

**结论先说：**

1. **训练一个“raw action → state-delta”的监督 adapter 并不工作。** 用 demo 或 G0.5 轨迹训练 chunk adapter，都会在 G0.5 counterfactual 分支上严重掉点；
2. **把 raw G0.5 动作直接输入世界模型，反而明显更好。** 用 demo 的 raw-action 统计量归一化后，C2 的 Top-1 为 5/8、Pairwise 19/23、Spearman Δp 0.646；
3. **raw direct 已经接近 oracle state-delta 的排序能力**：C2 oracle 是 Top-1 7/8、Pairwise 21/23、Spearman 0.640。二者的 Spearman 基本相同，raw direct 的 Top-1 低 2 个点；
4. **A 对 raw action 也明显变好**：A 的 oracle 只有 Top-1 2/8、Pairwise 12/23；raw direct 达到 Top-1 5/8、Pairwise 20/23；
5. 因此，上一份报告的“先训练 action adapter”建议需要修正：**当前世界模型的 raw action 接口本身可用，优先级应转向闭环 MPC 和更多 G0.5 数据，而不是继续拟合 state-delta adapter。**

![G0.5 action interface](fig_task9_g05_action_interface.png)

## 2. 实验设计

沿用上一份报告的 G0.5 task9 pilot：

- 3 条 G0.5 AR 20k 轨迹（577 / 578 / 580）；
- 10 个反事实分支点，每个点 3 个动作（correct / opposite / random），L=10；
- 去掉 2 个真实 qpos 极差 <0.05 的点，主指标在 8 个有信息点（24 条分支）上；
- 真实标签：仿真器 `flat_stove_1_button` qpos 的 10 步变化。

比较四种世界模型动作输入：

1. **oracle state-delta**：由分支真实 states 导出的 7D state-delta；
2. **raw G0.5 action**：把 G0.5 的 7D OSC 动作块直接输入世界模型；输入归一化使用 demo 的 raw action 均值和方差（不使用 G0.5 标签）；
3. **demo delta adapter**：用 45 条 demo 的 raw action → state-delta 训练一个 chunk MLP（10×7 → 10×7），再在 G0.5 分支上使用；
4. **G0.5 LOO delta adapter**：只用 G0.5 另外两条轨迹的 correct action 训练，留一条轨迹做测试，再在测试轨迹的分支上使用。

世界模型：A、C2、C6。指标：Top-1 true-best、Pairwise、Spearman Δp。

## 3. 结果

| 动作表示 | C2 Top-1 | C2 Pairwise | C2 Spearman | A Top-1 | A Pairwise | A Spearman |
|---|---:|---:|---:|---:|---:|---:|
| oracle state-delta | **0.875** | **0.913** | 0.640 | 0.250 | 0.522 | 0.120 |
| **raw G0.5 action** | 0.625 | 0.826 | **0.646** | **0.625** | **0.870** | **0.573** |
| demo delta adapter | 0.500 | 0.783 | 0.457 | 0.375 | 0.783 | 0.448 |
| G0.5 LOO delta adapter | 0.500 | 0.696 | 0.353 | 0.500 | 0.565 | 0.064 |

### 3.1 C2：raw direct 接近 oracle，adapter 明显掉点

- C2 oracle：Top-1 7/8，Pairwise 21/23，Spearman 0.640；
- C2 raw direct：Top-1 5/8，Pairwise 19/23，Spearman 0.646；
- C2 demo adapter：Top-1 4/8，Pairwise 18/23，Spearman 0.457；
- C2 G0.5 LOO adapter：Top-1 4/8，Pairwise 16/23，Spearman 0.353。

值得注意的是：**raw direct 的 Spearman 与 oracle 相同，但 Top-1 下降了 2 个点**。这说明 raw action 保留了动作影响的相对排序信息，但在少数点上会出现峰值判断错误。

### 3.2 A：raw direct 几乎把排序能力找回来了

A 的 oracle 分数很低，但 raw direct 达到：

- Top-1 5/8；
- Pairwise 20/23；
- Spearman 0.573。

这说明 A 的 world model 并不是“不会用动作”，而是它之前使用 state-delta normalization 的代表性不足；直接输入 raw action 时，动作信息反而更容易被利用。

### 3.3 为什么 supervised adapter 失败

chunk adapter 的 state-delta 拟合结果：

| 训练数据 | 评估数据 | state-delta R²（7D 平均） |
|---|---|---:|
| 45 demos | demo val chunks | **0.800** |
| 45 demos | G0.5 rollout chunks | **-0.077** |
| 45 demos | G0.5 branch chunks | **-0.114** |
| G0.5 2 条轨迹（LOO） | 留出轨迹 branch chunks | **-0.396** |
| 45 demos + 每步当前 state（诊断） | G0.5 branch chunks | **-0.030** |

结论是：

- demo 内部 raw action → state-delta 可以拟合（R² 0.80）；
- 在 G0.5 rollout 上 position 尚可（R²≈0.81–0.94），但一到 counterfactual 分支，position 也失效，rotation/gripper 更严重；
- raw action 到实际 state-delta 之间不是“无状态映射”，而受 OSC controller 的当前 goal、姿态、接触历史影响；
- **既然 raw action 直接输入世界模型已经能保留排序，就没必要强行先预测 state-delta。**

## 4. 解释

### 4.1 raw action 为什么能直接用

世界模型仍然使用 `action_block_encoder` 和 official action encoder 两条动作路径；official action encoder 接收的是原始动作块。因此即使世界模型训练时使用的是 state-delta，raw action 序列中仍包含：

- 运动方向与幅度；
- 夹爪开合；
- 动作块的时间顺序；

这些信息足以让 C2/A 对动作的“相对影响”做排序。raw action 的数值尺度与 demo raw action 相近，按 demo raw 统计量归一化后即可使用。

### 4.2 这对手工设计动作块有什么启示

- 不需要先训练一个 7D state-delta 回归器；
- raw action 直接作为世界模型输入，保留更多原始动作语义；
- 如果之后需要更精确的物理 rollout，再考虑让动作 encoder 端到端学习 raw action，而不是监督拟合 state-delta。

## 5. 限制

- 仍然只有 3 条 G0.5 轨迹、10 个分支点、8 个有信息点；
- raw direct 使用 demo raw action 统计量做归一化；该统计量来自 45 条 demo，不是 G0.5 标签，但仍是源域统计；
- Top-1 仍有 2 个点下降；绝对 p 的 calibration 仍未验证；
- 没有闭环 MPC、没有 RL；本实验只是离线排序；
- counterfactual 分支的 controller history 仍有近似误差（见上一份报告）。

## 6. 下一步

1. **闭环 MPC**：同一状态用 G0.5 生成多个候选 chunk（或对当前 chunk 做局部扰动），世界模型用 raw action 打分，执行 top-1，看真实 qpos/成功率是否高于 G0.5；
2. 增加 G0.5 轨迹和分支点；
3. 若 MPC 有效，再进入 GRPO/PPO，用 Δp + 终局成功 reward；
4. raw action 接口已经可用，**action adapter 不再是 RL 的前置阻塞项**。

> **后续结果**：闭环 MPC 已经跑完，见[闭环 MPC 实验](Task9_G05_闭环MPC实验.md)。C2 MPC 在 3 个 base task9 初始状态上全部成功，平均 122.0→113.3 步（−7.1%）；但固定候选 2/4 对照表明大部分提升可以由动作缩放启发式复现，当前 `value_next` 还不足以稳定选出幅度最优的动作。
>
> **再后续**：由于 oracle state-delta 只能诊断、不能部署，已经直接做了一版 raw-action 训练（v3.2），见 [v3.2 raw-action 实验](Task9_VJEPA_AR_Value_v32_raw_action实验.md)。它在推理端只接收 raw OSC 动作，但本次从源域微调的试点没有提升 G0.5 的排序 Spearman。

## 7. 资产

- 报告：`docs/创新点/Task9_G05_动作打分实验.md`、本报告
- 图：`fig_task9_g05_action_interface.png`
- 数据与结果：`results/g05_task9_action_scoring/`
  - `raw_action_scoring_results.json`
  - `adapter_scoring_results.json`
  - `loo_adapter_scoring_results.json`
  - `action_adapter_metrics.json`
  - `action_adapter_g05_loo_metrics.json`
  - `action_adapter_step_metrics.json`
- 代码：
  - `tools/train_g05_action_adapter.py`
  - `tools/train_g05_action_adapter_loo.py`
  - `tools/train_g05_step_adapter.py`
  - `tools/score_g05_raw_actions.py`
  - `tools/score_g05_with_adapter.py`
  - `tools/score_g05_with_loo_adapter.py`
  - `tools/analyze_g05_action_interface.py`

# Task 9 G0.5 闭环 MPC 实验：C2 过程分数能否改善动作选择？

**日期**：2026-12-25  
**问题**：上一份报告已经确认 raw G0.5 action 可以直接输入 v3.1 世界模型，并在离线反事实分支上获得不错的排序。现在把它放进闭环：G0.5 每个 chunk 给出 5 个局部变体，C2 用 raw action 打 `value_next`，执行 top-1。它能否在真实环境中比 G0.5 baseline 用更少的步数把炉灶打开？这个提升究竟来自世界模型，还是来自候选动作本身？

## 1. 结论

**先给结论：**

1. **C2 MPC 在 3 个初始状态上全部成功，平均控制步从 122.0 降到 113.3（−7.1%）。** 三个初始状态分别减少 9、10、7 步；
2. **但这不是“世界模型已经学会了过程控制”的充分证据。** C2 在 35 次决策中有 30 次选择了候选 2（xyz 目标 ×1.15），5 次选择候选 4（旋转目标 ×1.15）。一个不看世界模型、永远执行候选 2 的固定策略，在 45、47 上分别得到 97、103 步，步数和 MPC 完全一样；它只在 46 上卡住（171 步）；
3. **更强的固定对照出现：永远执行候选 4（旋转 ×1.15）时，三个状态是 100 / 110 / 90 步，平均 100.0 步。** 这比 C2 MPC 的 113.3 步还少 13.3 步（−11.8%），比 G0.5 baseline 少 22.0 步（−18.0%）；
4. **C2 的过程分数确实能“看到一点东西”：在 46 上，固定候选 2 卡在 qpos≈0.33 时，C2 在第 100/110/130 步改选候选 4，把 171 步拉回 140 步。** 但它没有从一开始就选候选 4，因此仍比静态候选 4 的 110 步慢 30 步；
5. **当前 C2 的 `value_next` 还不是一个可以直接用于 RL 的“好过程分数”。** 它对 action 的缩放幅度不敏感：35 次决策里，最大候选与次大候选的分差中位数只有 0.0062，21/35 次低于 0.01，候选曲线几乎重合。它能区分“哪一支在正确方向上”，但不足以稳定地区分“同方向但幅度不同”的动作。

**一句话**：闭环 MPC 有效果，但当前这批初始状态上，效果大部分可以由一个很简单的动作放大启发式复现；唯一明显的世界模型收益是 46 上的一次“卡住后的改选”。需要先把这个过程分数校准到能稳定选出更优动作，再谈 RL。

## 2. 实验设置

### 2.1 任务与环境

- 任务：LIBERO-Goal `turn on the stove`，base LIBERO task 7；
- 初始状态：`ts.get_task_init_states(7)` 的索引 45、46、47；
- 每个 episode 先把机械臂保持 10 步再开始；
- 最大 300 个控制步；成功判据为 LIBERO 环境自身的 `done`（炉灶旋钮 `flat_stove_1_button` qpos 越过 0.5）；
- 仿真环境：GalaxeaVLA venv，robosuite 1.4.0 / MuJoCo 3.3.2；
- 策略：G0.5 AR 20k checkpoint，10 步 chunk，10 步后重规划；
- 世界模型：task9 v3.1 C2（`task9_vjepa_value_v31_cf_dev_seed0_last.pt`），从 raw action 直接读，按 demo raw action 统计量归一化。

### 2.2 候选动作

每个决策点，G0.5 先给出一个 10 步 `right_ee_pose` chunk，然后构造 5 个局部变体；gripper 始终使用当前命令：

| 候选 | 变换 |
|---|---|
| 0 | 原始 chunk |
| 1 | xyz 通道 ×0.85 |
| 2 | xyz 通道 ×1.15 |
| 3 | 旋转通道 ×0.85 |
| 4 | 旋转通道 ×1.15 |

C2 对五个候选分别做 10 步 rollout，取 `value_next` 最大的候选执行。这里没有随机采样，也没有 ensemble。

### 2.3 对照

- **G0.5 baseline**：直接执行原始 chunk；
- **C2 MPC**：五个候选里按 C2 `value_next` 选；
- **固定候选 2**：永远执行候选 2，不调用世界模型；
- **固定候选 4**：永远执行候选 4，不调用世界模型。

固定候选 2/4 不是“新方法”，它们是用来拆解 MPC 收益的控制实验。如果固定候选能复现 MPC，那么 MPC 的收益就不能归因于世界模型。

### 2.4 环境核对

这一步很重要：`eval_plus_env.sh` 默认把 `libero_goal` 指向 LIBERO-plus 的任务表，那里 task 7 不是 `turn on the stove`，如果直接这样跑，成功判据会变成抽屉任务。本报告所有结果都在 base LIBERO task 7 下重新跑过，日志里打印了 `task7=turn on the stove`。不同 venv 的 robosuite 版本也不同（plus 环境 1.4.1，本报告主环境 1.4.0），因此闭环比较统一使用 GalaxeaVLA venv。临时产生的 plus/版本混杂结果已用 `*_WRONG_plus_open_drawer`、`*_plus_sim` 标记，不进入本报告。

## 3. 闭环结果

![G0.5 MPC qpos curves](fig_task9_g05_mpc.png)

上图：前三个子图是三个初始状态的炉灶旋钮 qpos 曲线，虚线是成功阈值 0.5；左下是每个状态的成功步数，中下是平均值，右下是 C2 在 MPC 中的候选选择次数。

### 3.1 主结果

| 初始状态 | G0.5 baseline | C2 MPC | 固定候选 2 | 固定候选 4 |
|---|---:|---:|---:|---:|
| 45 | 106 | **97** | 97 | 100 |
| 46 | 150 | 140 | 171 | **110** |
| 47 | 110 | 103 | 103 | **90** |
| 平均 | 122.0 | 113.3 | 123.7 | **100.0** |
| 成功 | 3/3 | 3/3 | 3/3 | 3/3 |

所有方法在三个状态上全部成功，所以这里只能比较控制步，不能比较成功率。每个 episode 最多 300 步。

- 对 G0.5 baseline，MPC 在 45/46/47 上分别减少 9/10/7 步，平均 −8.7 步（−7.1%）；
- 固定候选 2 在 45/47 上和 MPC 完全相同，但在 46 上从 150 步恶化到 171 步；
- 固定候选 4 在 46/47 上明显快于 MPC，在 45 上略慢于 MPC，平均仍快 13.3 步。

### 3.2 qpos 曲线

- **45**：baseline 在 70 步后开始快速抬升，106 步成功；MPC 与固定候选 2 在 97 步几乎同时达到阈值；固定候选 4 为 100 步，三者很接近；
- **46**：固定候选 2 在 120–160 步之间反复停在 0.33–0.42 附近，最后 171 步才成功；MPC 在 100 步后改选候选 4，把曲线重新拉起来，140 步成功；固定候选 4 从开始就保持更快的上升，110 步成功；
- **47**：固定候选 4 从约 70 步开始领先，90 步成功；MPC 和固定候选 2 都在 103 步成功；baseline 110 步。

### 3.3 选择序列

C2 的 35 次决策：

- 候选 2：30 次；
- 候选 4：5 次（46 上第 100/110/130 步；47 上第 90/100 步）；
- 候选 0、1、3：0 次。

也就是说，当前 C2 的主要行为是“默认放大 xyz，遇到停顿偶尔放大旋转”。它没有学会在 46 一开始就选择更快的候选 4。

## 4. 过程分数曲线分析

![G0.5 MPC score curves](fig_task9_g05_mpc_scores.png)

本实验没有训练过程，因此没有 loss 曲线；上图给出每个决策点的 C2 `value_next` 曲线（每个子图是一个初始状态，横轴是决策步，星号是被选中的候选）。

### 4.1 候选之间的分差很小

35 次决策的统计：

- 最大候选分 − 次大候选分：中位数 **0.0062**，最大 0.0373，最小 0.00017；
- 21/35 次的最大-次大差小于 0.01；
- 五个候选的分数极差中位数只有 0.0162。

所以候选曲线在图上几乎重合。C2 能做选择，但经常是在很小的数值差上做选择，信号很弱。

### 4.2 46 上为什么“晚改选”

46 的前 90 步，C2 给候选 2 的分数一直高于候选 4：候选 4 − 候选 2 的差从第 0 步的 −0.005，到第 30 步的 −0.038；直到第 100 步才转为正（+0.0062）。但真实环境中，固定候选 4 从第 0 步开始就更快地接近成功。

这说明当前过程分数有一个具体偏差：**它偏向“当前预测进展更平滑”的候选 2，而不是“长期接触/旋转更有利”的候选 4。** 在一个 10 步的短视野里，较大的旋转可能不会立刻带来更大的 `p_next`，但它可以避免后面的接触停滞。C2 的分数看到了后者的一部分（否则它不会在 100 步后改选），但还不够早。

### 4.3 这算不算“好的过程分数”

要分两层看：

- **离线反事实分支上**，C2 的 raw action 排序是有效的（Top-1 5/8、Pairwise 19/23、Spearman 0.646）；它能在 correct/opposite/random 分支里认出 correct；
- **闭环动作幅度选择上**，C2 当前只能做到“卡住后恢复”，不能稳定地从头选出更优的幅度；在 45/47 上也没有超过最简单的固定候选 4。

所以，当前 `value_next` 更像是一个“局部方向/进展信号”，还不是 RL 所需的“同状态动作排序 + 长期回报”信号。用它直接做 GRPO/PPO 的 process reward，风险偏高。

## 5. 局限

1. **样本量很小**：只有 3 个初始状态、3 条 G0.5 轨迹；baseline 全部成功，成功率没有区分度；
2. **差异不显著**：三个状态上的步数方差很大（baseline 106–150，固定候选 2 97–171），均值差 8–22 步不能当作统计结论；
3. **候选族是人工设计的**：只有 xyz/旋转的 0.85、1.15 两个尺度，没有随机方向、没有大范围动作，也没有触觉/接触反馈；
4. **只测了 C2**：没有测 C6、A 或 ensemble；上一份报告里 C2 和 C6 的 raw action 指标很接近，但闭环选择未必相同；
5. **没有外部扰动**：同任务、同任务描述、同环境，不能说明“扰动下的鲁棒性”；
6. **固定候选 4 是一个控制，不是推荐部署的方法**：它恰好在这三个状态上好，不代表对其他任务/其他初始状态通用；它的价值在于暴露当前过程分数的不足。

## 6. 下一步

### 6.1 近期：把过程分数校准到“动作幅度选择”

最直接的实验是构造一个**闭环动作排序数据集**：

1. 在若干决策状态（不只 3 个初始状态）下，对所有 5 个候选分别执行 10/20 步；
2. 记录真实 qpos 增量、是否进入接触、最终是否成功；
3. 用这些标签训练/校准一个候选 ranker，目标可以是 `success-to-go`、`qpos 增量 + 成功`，而不是只预测下一 latent；
4. 在留出的初始状态上比较：C2 `value_next`、校准后的 ranker、固定候选 4、固定候选 2、baseline。

这一步能在离线/半闭环层面回答“过程分数需要什么形状”，避免直接进入 RL 烧算力。

### 6.2 中期：扩大初始状态和任务

- 先用 base LIBERO 的 50 个 task9 初始状态，筛出 baseline 会失败或明显慢的状态，再比较 MPC/固定候选；现在 45/46/47 都成功，评估价值有限；
- 之后加入 LIBERO-plus 的扰动任务，或者图像/位置扰动，把“鲁棒”真正纳入指标；
- 候选族加入随机方向和更大幅度的动作，避免只测“变大更好”的单调族。

### 6.3 如果过程分数校准通过，再进入 RL

现在还不建议直接 GRPO/PPO。更合理的顺序是：

1. 校准候选 ranker；
2. 在固定初始状态上验证 top-1/成功步数；
3. 再加扰动和更多状态；
4. 最后才用过程分数 + 终局成功 reward 做 RL。

## 7. 资产

- 报告：`docs/创新点/Task9_G05_闭环MPC实验.md`
- 图：
  - `docs/创新点/fig_task9_g05_mpc.png`
  - `docs/创新点/fig_task9_g05_mpc_scores.png`
- 结果：
  - `results/g05_task9_action_scoring/mpc_vs_baseline/`（baseline + MPC）
  - `results/g05_task9_action_scoring/mpc_vs_baseline_fixed2/`（固定候选 2）
  - `results/g05_task9_action_scoring/mpc_vs_baseline_fixed4/`（固定候选 4）
  - `results/g05_task9_action_scoring/mpc_analysis_summary.json`
- 代码：
  - `run/run_g05_task9_mpc.py`
  - `tools/analyze_g05_mpc.py`
  - `configs/libero_base_config/config.yaml`

### 复现命令

```bash
cd /root/workspace/wm_robust_vla
source /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222/config/eval_plus_env.sh
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

$PY run/run_g05_task9_mpc.py --mode baseline --task_ids 45,46,47 --init_mode base \
  --out_dir results/g05_task9_action_scoring/mpc_vs_baseline
$PY run/run_g05_task9_mpc.py --mode mpc --task_ids 45,46,47 --init_mode base \
  --out_dir results/g05_task9_action_scoring/mpc_vs_baseline
$PY run/run_g05_task9_mpc.py --mode fixed --fixed_choice 2 --task_ids 45,46,47 --init_mode base \
  --out_dir results/g05_task9_action_scoring/mpc_vs_baseline_fixed2
$PY run/run_g05_task9_mpc.py --mode fixed --fixed_choice 4 --task_ids 45,46,47 --init_mode base \
  --out_dir results/g05_task9_action_scoring/mpc_vs_baseline_fixed4
python tools/analyze_g05_mpc.py
```

注意：`run_g05_task9_mpc.py` 会在启动时强制设置 base LIBERO 配置，避免 `eval_plus_env.sh` 的任务表污染。

# Task 9 v3.2 raw-from-scratch：从官方 V-JEPA 权重开始，只用 raw action 训练世界模型

**日期**：2026-12-25  
**目的**：回应“不要用 C2 state-delta 初始化，完全用 raw action 重新训练”的要求。本实验从官方 V-JEPA 2-AC predictor 开始，随机初始化 task9 新 heads，只用 raw 7D OSC action 训练；不加载 v3 / v3.1 / C2 的 task9 state-delta 权重。

## 1. 结论

1. **raw-from-scratch 训练完成**：3000 步，demo / random-arm / 真实反事实分支全部使用 raw action，训练中没有 oracle state-delta，也没有 C2 / v3 的 task9 权重初始化；
2. **训练是有效的，但 val latent 明显低于 state-delta 预训练模型**：
   - val mean core 1.854 → 0.681；
   - branch full 0.419 → 0.703（best 0.716）；
   - 对比：C2 state-delta 预训练模型 val core 0.529、branch full 0.957；
3. **G0.5 raw 排序仍可用**：Top-1 5/8、Pairwise 19/23、Spearman 0.598，优于 raw 微调版的 0.584，低于 C2 的 0.646；
4. **闭环 MPC 上 raw-from-scratch 已经超过 C2 state-delta 模型**：
   - baseline：122.0 步
   - C2 state-δ MPC：113.3 步
   - raw fine-tune MPC：108.7 步
   - raw-from-scratch MPC：**109.7 步**
   - 三者均为 3/3 成功；
5. 所以结论是：**raw action 从头训练是可行的；latent 预测指标不如 state-delta 预训练，但闭环动作选择已经和 raw 微调版接近，并优于 C2 的 113.3 步。** 不过只有 3 个初始状态、1 个 seed，仍属 pilot。

![raw scratch ranking](fig_task9_v32_raw_scratch_ranking.png)

## 2. 训练设置

- 初始化：官方 `vjepa2-ac-vitg.pt` predictor；
- **不加载** `task9_vjepa_value_v3*`、`task9_vjepa_value_v31*` 的 task9 state-delta 权重；
- 模型：`ACValuePredictorV31`，新 heads 随机初始化；
- 动作：raw 7D OSC action；
- 数据：45 条 demo + 40 条 random-arm + 2065 个 branch triplet；
- 训练：3000 steps，batch 4，lr_base 1e-5，lr_new 1e-4；
- 权重：latent mean 1.0、dev 2.5、rank_dev 2.0、rank_dev margin 0.02；
- 动作归一化：demo train raw action 的 mean/std；
- 训练/验证都没有 oracle state-delta 输入。

## 3. 训练曲线

![raw scratch loss](fig_task9_v32_raw_scratch_loss_total.png)

- train demo loss 从约 11.6 快速下降到 1 左右；branch loss 从约 4.0 下降到 0.9–1.0；random loss 从约 1.8 下降到 0.5；
- val mean core 1.854 → 0.681；val mean total 2.020 → 0.768；
- 1500 步之后 val 有波动，2250–3000 步基本在 0.68–0.72 之间，尚未达到 C2 的 0.53；
- 与 raw 微调版相比，训练曲线起点高得多（1.8 vs 0.7），说明从官方权重重新学习 task9 状态表征确实更难。

![raw scratch branch](fig_task9_v32_raw_scratch_val_branch.png)

- branch full 从 0.419 → 0.703，best branch 0.716；
- 但 full 低于 C2 的 0.957，说明 raw action 从零学习 10–32 步 latent 转移的难度较大；
- 由于最终用途是动作排序而不是 latent 重建，不能只用 branch full 判断模型好坏。

## 4. G0.5 raw-action 排序

| 模型 | 初始化 | Top-1 | Pairwise | Spearman Δp |
|---|---|---:|---:|---:|
| C2 | state-delta 预训练 | 5/8 | 19/23 | **0.646** |
| v3.2 raw fine-tune | C2 → raw 1000 steps | 5/8 | 19/23 | 0.584 |
| v3.2 raw from scratch | 官方 V-JEPA → raw 3000 steps | 5/8 | 19/23 | 0.598 |

- Top-1 和 Pairwise 三个模型完全一样；
- raw-from-scratch 的 Spearman 0.598 略高于 raw 微调版 0.584，但仍低于 C2 的 0.646；
- 说明“粗粒度动作排序”在 raw-from-scratch 下可以学出来；细粒度排序仍有差距。

## 5. task9 闭环 MPC

![raw scratch MPC](fig_task9_v32_raw_scratch_mpc.png)

| 初始状态 | G0.5 baseline | C2 state-δ MPC | raw fine-tune MPC | raw from-scratch MPC |
|---|---:|---:|---:|---:|
| 45 | 106 | 97 | **97** | 106 |
| 46 | 150 | 140 | 126 | **119** |
| 47 | 110 | 103 | **103** | 104 |
| 平均 | 122.0 | 113.3 | **108.7** | 109.7 |
| 成功 | 3/3 | 3/3 | 3/3 | 3/3 |

- raw-from-scratch 平均 109.7 步，比 C2 少 3.7 步（−3.2%），比 baseline 少 12.3 步（−10.1%）；
- 它比 raw 微调版慢 1.0 步，但两者只差 3 个状态上的 1 步，不能区分；
- 在 46 上 raw-from-scratch 是 119 步，四个方法里最好；在 45 上是 106 步，和 baseline 相同，明显慢于 raw 微调版的 97 步；
- 这说明 raw-from-scratch 学到的控制信号与 raw 微调版不同，不能简单认为“微调版一定更好”。

## 6. 结论与限制

### 支持什么

- **不看 state-delta 初始化、只靠 raw action，就能训练出可用的世界模型**；
- 它在 G0.5 排序上保持 Top-1 5/8、Pairwise 19/23；
- 在 task9 闭环 MPC 上已经能与 raw 微调版接近，并超过 C2 state-delta 模型的平均步数；
- 这是一次真正的 raw-from-official-base 训练，不再依赖 C2 的 task9 state-delta 权重。

### 还需要注意

1. **初始化是官方 V-JEPA AC predictor，不是随机网络**；这是合理的预训练底座，但不等于“从随机权重训练”；
2. 只训练了 3000 步、一个 seed；val latent 仍未达到 C2 水平；
3. 闭环只有 3 个初始状态，9 个 episode；不能当作统计结论；
4. 还没有验证 raw-from-scratch 的跨任务 few-shot；task0 实验是从 C2 链微调的；
5. 还没有把训练目标改成 action ranking/qpos head/终局回报；当前仍是 next-latent + progress。

## 7. 下一步

1. 把 raw-from-scratch 模型用于 task0 few-shot，验证“从零 raw 底座 + 少量新任务数据”的跨任务路线；
2. 延长训练（5000–6000 步）或降低新 heads lr，观察 branch full 和 val core 是否继续提升；
3. 加入更强的动作排序目标：
   - 用 G0.5/新任务候选动作的真实 Δqpos 做 pairwise/listwise ranking；
   - 加 qpos/Δqpos head；
   - 加终局 success-to-go；
4. 在更多初始状态和更多任务上验证闭环；
5. 只有过程分数稳定后，再进入 G0.5 的 RL。

## 8. 资产

- 报告：`docs/创新点/Task9_VJEPA_AR_Value_v32_raw_scratch实验.md`
- 图：
  - `fig_task9_v32_raw_scratch_ranking.png`
  - `fig_task9_v32_raw_scratch_mpc.png`
  - `fig_task9_v32_raw_scratch_loss_total.png`
  - `fig_task9_v32_raw_scratch_loss_components.png`
  - `fig_task9_v32_raw_scratch_val_branch.png`
  - `fig_task9_v32_raw_scratch_val_random.png`
- 模型：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/`
- 结果：
  - `results/g05_task9_action_scoring/raw_action_v32_scratch_scoring.json`
  - `results/g05_task9_action_scoring/mpc_raw_scratch/`
  - `results/g05_task9_action_scoring/raw_scratch_mpc_summary.json`
- 代码：
  - `run/train_task9_vjepa_value_v31.py --raw-action --init-v3 ""`
  - `tools/analyze_v32_raw_scratch.py`
  - `tools/score_g05_raw_actions_ckpt.py`

### 复现命令

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

# 从官方 V-JEPA predictor 开始，raw action only
$PY run/train_task9_vjepa_value_v31.py \
  --raw-action --init-v3 "" \
  --steps 3000 --batch 4 --eval-every 250 --val-per-l 8 --skip-init-eval \
  --use-random --random-prob 0.1 --use-branch --branch-prob 0.5 --branch-batch 2 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --lr-base 1e-5 --lr-new 1e-4 \
  --name task9_vjepa_value_v32_raw_scratch_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch
```

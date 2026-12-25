> **2026-12-25 追加修正**：本文 task0 使用的是 `clip(-qpos/0.145, 0, 1)` 的 progress 标签，这一口径已被修正。后续按 LIBERO task0 demo 参考帧 + Yuheng dense progress 重做，且只重训 raw-scratch 底座，见 [task0 Yuheng progress 修正报告](Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md)。本文保留为 qpos-progress 的消融记录。
>
# Task 9 v3.2 跨任务 few-shot 试点：task9 预训练 → 3 条 task0 轨迹微调 → 用于 G0.5 闭环选择

**日期**：2026-12-25  
**最终目标**：在一个任务 A 上训练世界模型；到新任务 B 时只用少量数据微调；然后用世界模型给 G0.5 的候选动作打分，改善 G0.5 的闭环执行。

本实验是这条路线的最小可行性验证：

- 任务 A：task9 `turn on the stove`
- 任务 B：task0 `open the middle drawer of the cabinet`
- 世界模型：v3.2 raw-action（task9 预训练），并比较两种底座：
  - C2-chain raw fine-tune
  - raw-from-scratch
- 新任务数据：仅 3 条 G0.5 轨迹用于微调
- 验证：7 个 held-out 初始状态（3–9），G0.5 + 5 候选 MPC

## 1. 结论

1. **few-shot 微调是可行的**：用 3 条 task0 G0.5 轨迹、400 步微调，从 task9 世界模型得到一个 task0 可用模型；
2. **7 个 held-out 状态，4 个方法全部成功**，平均步数：
   - G0.5 baseline：**136.7**
   - task9 v3.2 raw zero-shot：**131.3**
   - C2-chain → task0 few-shot：**128.0**
   - raw-scratch → task0 few-shot：**127.4**
   - raw scratch few-shot 比 baseline 少 **9.3 步（−6.8%）**，比 zero-shot 少 **3.9 步（−3.0%）**，比 C2-chain few-shot 只少 0.6 步；
3. **增益不稳定**：raw-scratch few-shot 相对 baseline 只有 4/7 个状态更快，相对 C2-chain few-shot 3/7 更快；最初只看 3、4 两个状态时 few-shot 平均 121.0、zero-shot 141.0，扩到 7 个状态后效果缩小很多；
4. **零样本也不是“完全不行”**：task9 zero-shot 平均 131.3，已经好于 baseline 136.7；微调只是在零样本基础上小步改善；
5. **过程分数还没有校准好**：C2-chain few-shot 的 p 范围约 [−0.004, 0.052]，raw-scratch few-shot 的 p 范围约 [0.006, 0.078]，真实 progress 是 [0,1]；绝对尺度都塌缩了；
6. 因此这是一个**有限正向、但还不稳定的 pilot**：raw-from-scratch few-shot 的平均值最好，但相对 C2-chain few-shot 的优势只有 0.6 步，不能算稳定超越；离“可靠地优化 G0.5”还有距离。

![task0 few-shot expanded](fig_task9_task0_fewshot_expanded.png)

## 2. 实验设置

### 2.1 任务与初始状态

- 任务 B：base LIBERO goal task0 `open the middle drawer of the cabinet`；
- 抽屉关节：`wooden_cabinet_1_middle_level`；
- 进度标签：`progress = clip(-qpos / 0.145, 0, 1)`；
  - qpos≈0 表示关闭；
  - qpos≈−0.145 表示到达 LIBERO 的成功阈值；
  - 用 `−qpos` 是因为抽屉开启时关节角为负；
- G0.5 轨迹：10 个初始状态 0–9，全部成功；
  - 微调：init 0 / 1 / 2；
  - 扩展验证：init 3–9（共 7 个 held-out 状态）；
- few-shot 数据目录只包含 0–4 的 632 帧（train 367，val 265）；init 5–9 是后来为扩展验证额外采集的，不参与微调；
- 每条约 115–197 步；init 6 的 baseline 特别慢（197 步），是任务难点。

### 2.2 世界模型微调

- 起点：两个 task9 raw-action 底座：
  - C2-chain v3.2 raw fine-tune `best_branch`；
  - v3.2 raw-from-scratch `best_branch`；
- 数据：task0 的 3 条 G0.5 轨迹；
- 输入：图像特征 + 机器人 state7 + **raw 7D OSC action**；
- 监督：未来图像/state 的 latent、progress、state readout；
- 优化：400 steps，batch 2，lr_base 5e-6，lr_new 5e-5；
- 全部使用 raw action，不使用 oracle state-delta；
- val：C2-chain few-shot mean core 0.334 / total 0.384；raw-scratch few-shot mean core 0.562 / total 0.640。C2-chain 的 latent/progress loss 更低，但 raw-scratch 的闭环平均步数略好。

### 2.3 闭环 MPC

沿用 task9 的 5 候选：

```text
0：原始 chunk
1：xyz ×0.85
2：xyz ×1.15
3：旋转 ×0.85
4：旋转 ×1.15
```

世界模型对每个 10 步候选预测 `value_next`，执行最高分候选；每 10 步重规划。G0.5 原始 action 仍由同一个策略服务器提供。

## 3. 训练曲线

![task0 few-shot loss](fig_task9_task0_fewshot_loss_total.png)

- 从 task9 模型开始，task0 的初始 train loss 约 5；60–80 步内快速下降，最终约 0.3–0.4；
- val mean total 0.542 → 0.384，val mean core 0.452 → 0.334；
- 400 步后 val 仍在下降，说明 3 条轨迹上的 few-shot 还没有完全收敛；
- 由于只有 3 条训练轨迹，one seed、400 步的结论是 pilot，不是最终结果。

![task0 few-shot components](fig_task9_task0_fewshot_loss_components.png)

### raw-from-scratch 底座 few-shot

![task0 scratch few-shot loss](fig_task9_task0_fewshot_scratch_loss_total.png)

- 从 raw-scratch 底座开始时，初始 train total 约 3.7；
- val mean total 1.639 → 0.640，val mean core 1.502 → 0.562；
- 400 步后 val 基本平台（200/300/400 步 core 约 0.56），没有达到 C2-chain few-shot 的 0.334；
- 但 closed-loop 平均步数反而略好（127.4 vs 128.0），说明 latent/progress loss 与闭环动作选择不完全一致。

## 4. 过程分数校准

在 held-out init 3/4 上，对当前帧的 latent 直接读 `process(z)`：

| 模型 | progress MAE | RMSE | Spearman | p 范围 |
|---|---:|---:|---:|---|
| task9 v3.2 raw zero-shot | 0.287 | 0.338 | 0.490 | 0.032–0.688 |
| C2-chain → task0 few-shot | **0.076** | 0.215 | **0.526** | −0.004–0.052 |
| raw scratch → task0 few-shot | 0.091 | **0.208** | 0.505 | 0.006–0.078 |
| 真实 progress | — | — | — | 0–1 |

few-shot 模型的 MAE 更低，但原因是它把绝大多数帧都预测成接近 0；真实抽屉轨迹里大部分时间也确实还没打开。这个结果说明：

- 当前进度头的绝对尺度没有学好；
- MAE 低不等于可以当 RL 奖励；
- 用它的 `p` 做 MPC 时，候选之间的排序仍可能带来可用信号，但不能把 `p` 的绝对值当成功概率。

## 5. 闭环结果

| 初始状态 | G0.5 baseline | task9 v3.2 zero-shot | C2-chain few-shot | raw scratch few-shot |
|---|---:|---:|---:|---:|
| 3 | 140 | 132 | **126** | 130 |
| 4 | 123 | 150 | **116** | 121 |
| 5 | **122** | 124 | 133 | 134 |
| 6 | 197 | 139 | 139 | **124** |
| 7 | 121 | **120** | 122 | 128 |
| 8 | 128 | 133 | 127 | **123** |
| 9 | 126 | **121** | 133 | 132 |
| 平均 | 136.7 | 131.3 | 128.0 | **127.4** |
| 成功 | 7/7 | 7/7 | 7/7 | 7/7 |
| 比 baseline 快 | — | 5/7 | 4/7 | 4/7 |

- raw-scratch few-shot 平均 127.4，是四种方法里最低，但只比 C2-chain few-shot 的 128.0 少 0.6 步；
- per-state 不稳定：raw-scratch few-shot 相对 baseline 只有 4/7 更快；相对 C2-chain few-shot 只有 3/7 更快（6、8、9），在 3、4、5、7 上更慢；
- raw-scratch 在 init 6 上把步数从 C2-chain 的 139 压到 124；但 C2-chain 在 3、4、7 上更快；
- init 6 的 baseline 是 197 步的异常慢样本；zero-shot/few-shot 都把它压下来，说明**跨任务动作先验本身就有帮助**；
- 所有方法都成功，仍然只能比较步数，不能比较成功率。

## 6. 结论与限制

### 支持什么

- 跨任务 few-shot 微调世界模型是可行的；
- 3 条轨迹、400 步能改变闭环选择，7 个 held-out 状态的平均步数从 136.7 → 127.4（raw-scratch 底座）；
- 干净 raw-from-scratch 底座也完成了 task0 few-shot，平均 127.4，略优于 C2-chain 的 128.0；
- 接口只用 raw action，没有 oracle；
- 这为“任务 A 预训练 → 任务 B 少量数据微调 → 优化 G0.5”的路线提供了有限正向信号；
- 零样本 task9 模型在 task0 上也能把平均步数从 136.7 降到 131.3，说明跨任务动作先验本身已经有用。

### 还不能说明什么

1. **验证状态仍只有 7 个**：per-state 胜负是 4/7 vs baseline，raw-scratch few-shot 对 C2-chain few-shot 只有 3/7 更快，增益不稳健；下一步至少需要 20–30 个 held-out 初始状态；
2. **只有 1 个 seed、1 个新任务**：不能说明跨多个任务的泛化；
3. **过程分数绝对尺度坍塌**：C2-chain few-shot p 约 0.05，raw-scratch few-shot p 约 0.08，真实 progress 0–1，不能直接作为 RL 奖励；
4. **微调只用了 3 条轨迹且没有分支排序数据**：当前 few-shot 主要靠轨迹 latent/progress 监督，不是“动作幅度排序”监督；
5. **task0 成功判据是抽屉开度，progress 很稀疏**：前 80% 的帧 progress≈0，容易让 progress head 学成常数；
6. **G0.5 没有真正训练**：这里只是 MPC 候选选择，不是 PPO/GRPO；离“优化 G0.5 模型”还差 RL 阶段。

## 7. 下一步

建议按顺序：

1. **扩大 task0 验证集**：至少 10–20 个 held-out 初始状态，确认 few-shot 增益不是一两个状态；
2. **再加 1–2 个任务**：例如 task 5 `push plate` 或 task 1 `put bowl on stove`，用同样协议；
3. **改进进度头**：
   - 对 progress>0 的帧做 oversampling / 加权；
   - 用 Δprogress 或 success-to-go 作为辅助标签；
   - 或加 qpos head，直接预测真实开度；
4. **加入 task0 分支动作排序数据**：同状态、多候选、真实 qpos 变化，训练 pairwise/listwise ranking；
5. **更多微调步数**：当前 val 还未收敛；
6. **RL 阶段**：只有过程分数校准稳定后，才进入 PPO/GRPO；先用 KL 约束和小学习率。

## 8. 资产

- 报告：`docs/创新点/Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md`
- 图：
  - `fig_task9_task0_fewshot_expanded.png`
  - `fig_task9_task0_fewshot_mpc.png`（初始 2 状态版本，保留作对比）
  - `fig_task9_task0_fewshot_loss_total.png`
  - `fig_task9_task0_fewshot_loss_components.png`
  - `fig_task9_task0_fewshot_scratch_loss_total.png`
  - `fig_task9_task0_fewshot_scratch_loss_components.png`
- 数据：`/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot/`
- 模型：
  - C2-chain：`/mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot/`
  - raw scratch：`/mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_scratch/`
- 结果：`results/g05_task0_fewshot/`
- 代码：
  - `tools/collect_g05_libero_task.py`
  - `tools/prepare_task0_fewshot.py`
  - `tools/analyze_task0_fewshot.py`
  - `run/run_g05_task9_mpc.py`（已泛化 task_index/qpos/joint/checkpoint 参数）

### 复现命令

```bash
cd /root/workspace/wm_robust_vla
source /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222/config/eval_plus_env.sh
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

# 采集 task0 G0.5 轨迹
$PY tools/collect_g05_libero_task.py --task_index 0 --init_ids 0,1,2,3,4 \
  --qpos_joint wooden_cabinet_1_middle_level \
  --output_dir results/g05_task0_fewshot/rollouts

# 构建 few-shot 数据
source /root/workspace/GalaxeaVLA/.env
$PY tools/prepare_task0_fewshot.py

# few-shot 微调
$PY run/train_task9_vjepa_value_v31.py --raw-action \
  --data-dir /mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot \
  --data31-dir /mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot \
  --steps 400 --batch 2 --eval-every 100 --val-per-l 4 --skip-init-eval \
  --lr-base 5e-6 --lr-new 5e-5 \
  --resume /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw/task9_vjepa_value_v32_raw_seed0_best_branch.pt \
  --name task0_open_drawer_fewshot \
  --out-dir /mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot

# raw-from-scratch 底座 few-shot
$PY run/train_task9_vjepa_value_v31.py --raw-action --init-v3 "" \
  --data-dir /mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot \
  --data31-dir /mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot \
  --steps 400 --batch 2 --eval-every 100 --val-per-l 4 --skip-init-eval \
  --lr-base 5e-6 --lr-new 5e-5 \
  --resume /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/task9_vjepa_value_v32_raw_scratch_seed0_best_branch.pt \
  --name task0_open_drawer_fewshot_scratch \
  --out-dir /mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_scratch
```

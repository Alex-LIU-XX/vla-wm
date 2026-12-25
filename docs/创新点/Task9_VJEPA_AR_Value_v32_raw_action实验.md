# Task 9 v3.2 raw-action 世界模型试点：从 state-delta 预训练改到可部署 raw action 输入

**日期**：2026-12-25  
**动机**：v3.1 训练时使用 world model 侧更容易拿到的 `state-delta`，而真实部署时 G0.5 只输出 raw 7D OSC 动作。oracle state-delta 只能作为离线诊断参照，不应该成为训练或部署接口。本实验直接把 raw action 作为训练输入，验证世界模型能否在不用 oracle 的情况下工作。

## 1. 结论

1. **raw-action 训练已经跑通**：demo、random-arm、真实反事实分支三类数据都改用 raw 7D OSC action，训练和推理都不再使用 oracle state-delta；
2. **训练本身是有效的**：从 C2 初始化、用 raw action 微调 1000 步，val mean core 从 0.702 降到 0.554；val total 从 0.780 降到 0.615；branch full 从 0.804 提升到 0.822；val 在 800 步后基本平台；
3. **raw model 在 G0.5 8 点 raw-action 排序上没有提升**：Top-1 仍为 5/8、Pairwise 仍为 19/23；Spearman Δp 从 C2 zero-shot 的 0.646 降到 0.549–0.584；
4. 这说明“接口改成 raw action”是可行的，但**仅靠源域 raw-action 微调，还没有解决 G0.5 候选动作排序**。下一步需要更直接的动作排序/闭环数据，而不是只优化 next-latent 预测；
5. 这版模型是从 **C2（state-delta 预训练）微调**得到的，所以它是“raw 训练 + raw 推理”的接口试点，但仍带有 state-delta 初始化先验；完全从官方 VJEPA/AC 权重开始的 raw-from-scratch 版本是下一步。

![v3.2 raw ranking](fig_task9_v32_raw_ranking.png)

## 2. 数据与训练

### 2.1 训练数据

| 数据 | 数量 | raw action 来源 |
|---|---:|---|
| 20Hz demos | 45 train + 5 val episodes / 4,454 帧 | `data/task9_demo_actions.npz`，按 383–432 拼接，gripper 转成 sim 的 ±1 |
| 随机机械臂 | 4,000 帧 | `task9_v31/raw/random_actions_sim.npy` |
| 真实反事实分支 | 100 分支点 × 3 分支 × 10–32 步 | `task9_v31/raw/branch_actions_sim.npy` |

- 动作归一化使用 **demo train raw action 的 mean/std**，不再使用 state-delta 的统计；
- 训练、验证和推理都只输入 raw action；
- oracle state-delta 只保留在之前的诊断报告里，本实验不使用。

### 2.2 模型与训练超参

- 模型：`ACValuePredictorV31`，从 `task9_vjepa_value_v31_cf_dev_seed0_last.pt` 初始化；
- 训练：raw action 模式下继续微调 1000 steps；
- batch 4，eval every 200，val_per_l 8；
- random_prob 0.1，branch_prob 0.5，branch_batch 2；
- latent mean weight 1.0，dev weight 2.5，rank_dev weight 2.0，rank_dev_margin 0.02；
- lr_base 5e-6，lr_new 5e-5；
- 训练日志、验证日志和 checkpoint：

```text
/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw/
  task9_vjepa_value_v32_raw_seed0_{best,last,best_branch}.pt
```

### 2.3 Loss 与验证曲线

![v3.2 raw loss](fig_task9_v32_raw_action_loss_total.png)

- train total 中，demo loss 从约 1.5 快速下降到 0.55 左右；branch loss 从约 0.66 缓慢下降到 0.54；random loss 基本在 0.33 附近；
- val mean total 0.780 → 0.615（−21%），val mean core 0.702 → 0.554（−21%）；
- 800 步之后 val 基本不再下降，1000 步略回升；best core 在 800 步；
- 降幅主要来自动作接口从 state-delta 到 raw action 的重新适配；并不是 seed 或学习率问题。

![v3.2 raw components](fig_task9_v32_raw_action_loss_components.png)

![v3.2 raw val branch](fig_task9_v32_raw_action_val_branch.png)

- branch full 0.804 → 0.822，dev 0.336 基本不变；
- 与 C2 的 val branch full 0.957、dev 0.336 相比，raw model 的 full 更低。这符合直觉：raw OSC 指令不直接等于实际 state-delta，未来 latent 更难从原始动作精确预测；
- action gate 稳定在 0.025 左右，说明模型没有把官方 raw action 残余路径简单关掉。

## 3. G0.5 raw-action 排序结果

![v3.2 raw ranking](fig_task9_v32_raw_ranking.png)

评价数据仍是 G0.5 task9 的 8 个有信息分支点、24 条分支；模型输入是 raw G0.5 10 步动作块；标签是真实 Δqpos。

| 检查点 | Top-1 | Pairwise | Spearman Δp |
|---|---:|---:|---:|
| C2（state-delta 预训练，raw 推理） | 5/8 | 19/23 | **0.646** |
| v3.2 raw last | 5/8 | 19/23 | 0.549 |
| v3.2 raw best core | 5/8 | 19/23 | 0.548 |
| v3.2 raw best branch | 5/8 | 19/23 | 0.584 |

解读：

- **Top-1 和 Pairwise 完全保持**：raw 训练没有破坏“能不能选出真实最优动作”的粗粒度能力；
- **Spearman 下降**：24 条分支的 Δp 和 Δqpos 的全局秩相关变差，说明过程分数的绝对相对关系没有保持；
- **best branch checkpoint 的 Spearman 0.584 最好**，但仍低于 C2 的 0.646；
- 8 个点、24 条分支的样本很小；1–2 个分支换序就会显著改变 Spearman，所以这更像是“没有可测提升”，而不是“明显变差”。

## 4. 为什么 raw 训练没有带来排序提升

### 4.1 next-latent 目标和动作排序目标不完全一致

这次训练仍主要优化：

- 未来 latent 的重建；
- process progress；
- branch latent action ranking。

它没有直接优化“同一状态下哪个 10 步动作的真实 Δqpos 最大”。G0.5 的 8 点分支是外部评测，不是训练目标。

### 4.2 raw action 本身信息不足

同一个 raw OSC 指令在不同 controller goal、姿态、接触下会得到不同实际 state-delta。模型需要从当前 latent 推断这些，而不是像 state-delta 那样直接知道“实际效果”。因此 raw model 的 branch full 0.822 低于 C2 的 0.957；这并不说明 raw 接口不可用，而是它更难精确预测未来 latent。

### 4.3 训练分布和 G0.5 分布不同

训练分支来自 demo 的真实反事实；G0.5 是另一个策略、带机器人初态扰动、动作尺度不同。raw 训练的 1000 步主要在适应源域；还不足以跨到 G0.5。

### 4.4 初始化仍有 state-delta 先验

v3.2 从 C2 微调，虽然训练/推理输入是 raw，但权重带有 state-delta 先验。这个版本验证了 raw 输入训练的可行性，但不是完全独立的“raw from scratch”模型。

## 5. 结论

> raw action 作为训练和推理接口是可行的。它不会破坏 G0.5 的 coarse action ranking，但本次源域微调没有提升 G0.5 的排序 Spearman；因此下一步不是继续盲目加 step，而是要把训练目标改成更直接的动作排序，并加入 G0.5/闭环候选数据。

> **raw-from-scratch 结果**：后续已从官方 V-JEPA predictor 出发、完全不加载 C2/v3 state-delta 权重，重新训练了 3000 步 raw-action 模型，见[raw-from-scratch 实验](Task9_VJEPA_AR_Value_v32_raw_scratch实验.md)。它的闭环 MPC 平均 109.7 步，接近本报告 raw 微调版的 108.7 步，并优于 C2 的 113.3 步。

## 6. 下一步

1. **raw from scratch**：从官方 VJEPA/AC 权重直接开始 raw-action 训练，去掉 C2 的 state-delta 先验，确认性能差距来自接口还是来自初始化；
2. **直接优化动作排序**：把 G0.5 的候选排序/闭环 qpos 变化做成训练目标，而不是只优化 next-latent；
3. **扩充 G0.5 原始动作分支**：当前只有 8 个点、24 条分支；至少 50–100 个分支点后再判断 Spearman；
4. **闭环验证**：用 v3.2 raw checkpoint 跑同样 5 候选 MPC，对比 baseline 和 C2 MPC；当前只做了离线排序；
5. **更多 seed**：这次是一个 seed、1000 步，先做一个重复实验确认趋势。

## 7. 资产

- 报告：`docs/创新点/Task9_VJEPA_AR_Value_v32_raw_action实验.md`
- 图：
  - `fig_task9_v32_raw_ranking.png`
  - `fig_task9_v32_raw_action_loss_total.png`
  - `fig_task9_v32_raw_action_loss_components.png`
  - `fig_task9_v32_raw_action_val_branch.png`
  - `fig_task9_v32_raw_action_val_random.png`
- 结果：
  - `results/g05_task9_action_scoring/raw_action_v32_scoring.json`
  - `results/g05_task9_action_scoring/v32_raw_summary.json`
- 代码：
  - `tools/build_task9_v31_raw_actions.py`
  - `tools/score_g05_raw_actions_ckpt.py`
  - `tools/analyze_task9_v32_raw.py`
  - `run/train_task9_vjepa_value_v31.py --raw-action`
- 数据：
  - `/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/demo_raw_action_sim.npy`
  - `/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta_raw_action.json`

### 复现命令

```bash
cd /root/workspace/wm_robust_vla
python tools/build_task9_v31_raw_actions.py
source /root/workspace/GalaxeaVLA/.env
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

$PY run/train_task9_vjepa_value_v31.py \
  --raw-action --steps 1000 --batch 4 --eval-every 200 --val-per-l 8 \
  --skip-init-eval --use-random --random-prob 0.1 \
  --use-branch --branch-prob 0.5 --branch-batch 2 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --lr-base 5e-6 --lr-new 5e-5 \
  --resume /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_dev_seed0_last.pt \
  --name task9_vjepa_value_v32_raw_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw

$PY tools/score_g05_raw_actions_ckpt.py \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw/task9_vjepa_value_v32_raw_seed0_best_branch.pt \
  --name v32_raw_best_branch \
  --out results/g05_task9_action_scoring/raw_action_v32_scoring.json
```

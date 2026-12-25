# Task 9 v3.1-B：加入随机机械臂轨迹（数据扩充）

**目标**：在 A 的训练配方上，加入 40 条训练随机机械臂轨迹（25% 采样概率），检验“纯随机数据扩充”能否改善动作条件 dynamics，尤其是 v3 的全局 mean 捷径和随机轨迹上弱于 persistence 的问题。

**结论（先说）**：随机数据显著改善了**随机轨迹**和**反事实分支的整体/mean 匹配**：held-out 随机轨迹的 K=1 latent L1 在 L=10/32 上分别为 0.0590/0.0842，均优于 persistence（0.0842/0.1548）；branch full match 从 A 的 0.565 提到 **0.712**。但 **token-deviation 匹配仍然是 1/3**。随机数据能扩展动作/状态支撑，但没有负向真实未来标签，仍然教不会 token-level 动作模式。

> 说明：B 与 C 并行训练时为了给 C 腾出 GPU，在 1,250 step 提前停止（A 为 2,500 step）。本报告主表使用 val-core best 的 step 1,000 checkpoint；`_best_branch.pt` 在 step 1,250（branch full 0.726）。因此 B 的 progress 指标没有完全收敛，比较时需要注意步数差异。

## 1. 训练配置

- 与 A 相同的模型/损失/初始化（v3 best），`K=0..6`、`L=10..32`、batch 4、seed 0。
- 新数据：随机机械臂 50 条 × 80 步，训练使用 episode 1000–1039（40 条，3,200 帧）；random 采样概率 0.25，其余 demo。
- 随机数据没有 Yuheng progress，只参与 latent / state / rank 损失，不参与 value/reward/cum。
- 同时开启 `--use-branch --branch-prob 0`：**只把反事实分支作为验证集**，不参与训练，这样可以直接观察 B 对真实负向未来的泛化。
- 1,250 steps，约 1,068 s（与 C 并行；单跑会更快）。

## 2. Loss 曲线

![B loss total](fig_task9_v31_rand_loss_total.png)

![B loss components](fig_task9_v31_rand_loss_components.png)

- 训练由 demo / random 两个 source 组成；random 的 latent 损失在初期较高，随训练下降。
- val mean core 从 0.500 降到 **0.468**（core-best，step 1,000）；由于提前停止，尚未达到 A 的 0.437。
- 验证集 branch/random 曲线见下：branch full match 从 0.435 升到 **0.726**（branch-best，step 1,250），random K=1 从 0.154 降到约 0.06。

![B val branch](fig_task9_v31_rand_val_branch.png)

![B val random](fig_task9_v31_rand_val_random.png)

## 3. Demo 与动作对照

| 指标 | A (2,500) | B (core-best, 1,000) |
|---|---:|---:|
| dense p0 MAE | **0.0511** | 0.0535 |
| K=1 progress MAE | **0.0517** | 0.0534 |
| K=6 progress MAE | **0.0878** | 0.0972 |
| K=1 latent L1 | **0.0770** | 0.0884 |
| K=1 reward MAE | **0.0595** | 0.0660 |

| 动作对照均值 (L=10..32) | A | B |
|---|---:|---:|
| correct p1 MAE | **0.0517** | 0.0536 |
| correct latent L1 | **0.0781** | 0.0901 |
| opposite p1 MAE | **0.1410** | 0.1557 |
| random p1 MAE | **0.1261** | 0.1263 |
| correct 优于 opposite | 0.827 | 0.829 |
| correct 优于 random | 0.764 | 0.766 |

![B K metrics](fig_task9_v31_rand_k_metrics.png)

![B action control](fig_task9_v31_rand_action_control.png)

B 的 demo/动作对照没有超过 A（步数少一半、且随机数据分走了采样），但差距不大。

## 4. 真实反事实分支

| 指标 | v3 | A | B |
|---|---:|---:|---:|
| target match full | 0.436 | 0.565 | **0.712** |
| target match token-mean | 0.474 | 0.600 | **0.741** |
| target match token-deviation | 0.333 | 0.333 | **0.333** |
| correct latent L1 | 0.1037 | **0.0674** | 0.0802 |
| opposite latent L1 | 0.2678 | 0.2363 | **0.1698** |
| random latent L1 | 0.1534 | **0.1048** | 0.1124 |
| correct token-dev L1 | 0.0567 | 0.0363 | 0.0416 |
| opposite token-dev L1 | 0.0808 | 0.0489 | 0.0571 |
| random token-dev L1 | 0.0817 | 0.0511 | 0.0601 |
| state readout MAE (correct) | — | **0.0315** | 0.0405 |
| state readout MAE (opposite) | — | 0.1597 | **0.1034** |
| state readout MAE (random) | — | 0.0887 | **0.0772** |

![B branch](fig_task9_v31_rand_branch.png)

随机数据把 branch full/mean 匹配提高到 0.712/0.741，但 token-deviation **精确停在 1/3**。这与 A 的结论一致：随机/正向数据只会强化全局 mean 的动作效应。

## 5. 随机轨迹上的泛化

| L | v3 K=1 | A K=1 | B K=1 | persistence |
|---:|---:|---:|---:|---:|
| 10 | 0.1201 | 0.0934 | **0.0590** | 0.0842 |
| 16 | 0.1639 | 0.1198 | **0.0872** | 0.1091 |
| 24 | 0.1875 | 0.1435 | **0.0865** | 0.1466 |
| 32 | 0.2242 | 0.1830 | **0.0842** | 0.1548 |

![B random](fig_task9_v31_rand_random.png)

这是本实验最直接的收益：v3 在随机轨迹上甚至**差于 persistence**，A 有改善但仍差于 persistence，B 在 L≥10 全部**优于 persistence**。说明随机数据确实补上了非任务动作/状态区域的 dynamics。

## 6. 结论与局限

- **随机数据有用**：扩展了状态/动作覆盖，改善随机轨迹泛化和反事实分支的 mean/full 匹配。
- **仍没解决 token-deviation**：没有负向未来监督，随机数据只能告诉模型“这些动作也真实存在”，不能告诉模型“在这个 start 上执行负向动作的 token pattern 是什么”。
- **步数/资源**：B 在 1,250 step 提前停止；K6/progress 尚未收敛，后续可在更多算力下补到 2,500 step。
- **数据覆盖**：随机轨迹没有覆盖 demo 的大 yaw 旋转，因此它不是任务分布的替代品。

## 7. 复现

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env
/root/workspace/GalaxeaVLA/.venv/bin/python run/train_task9_vjepa_value_v31.py \
  --steps 1250 --batch 4 --eval-every 250 --val-per-l 8 \
  --use-random --random-prob 0.25 \
  --use-branch --branch-prob 0 \
  --name task9_vjepa_value_v31_rand_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31

bash scripts/eval_task9_v31_run.sh \
  /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_rand_seed0_best.pt rand

/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_v31_training_figures.py \
  --run task9_vjepa_value_v31_rand_seed0 --tag rand
/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_v31_eval_figures.py \
  --eval results/task9_value_v31/eval_rand_all.json \
  --action results/task9_value_v31/action_control_rand.json \
  --branch results/task9_value_v31/branch_rand.json \
  --random results/task9_value_v31/random_rand.json --tag rand
```

- 权重：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_rand_seed0_best.pt`（val-core best，step 1,000；`_best_branch.pt` 为 step 1,250）
- 结果：`results/task9_value_v31/*_rand.json`
- 日志：`logs/train_task9_value_v31_rand_seed0_fix.log`

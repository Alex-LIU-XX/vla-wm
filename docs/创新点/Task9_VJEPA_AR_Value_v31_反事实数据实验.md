# Task 9 v3.1-C：真实反事实分支数据（随机 + 反事实）

**目标**：把“同一仿真 start 下执行 correct / opposite / random 动作块的真实未来”直接作为训练目标，检验真实负向未来监督能否把 v3 的 token-deviation 动作区分度拉起来。

**结论（先说）**：C 把**整体/mean 动作匹配、state readout、随机轨迹**都做到了很强：branch full match **0.941**、mean match **0.962**（L≥26 时接近 1.0），correct 的 latent L1 降到 0.062；state readout MAE 0.020–0.038；随机轨迹 K=1 全面优于 persistence。但 **token-deviation 匹配仍然是 1/3**：真实反事实数据+同等权重的 mean/dev loss 仍没有把 token-level 动作模式学出来。需要 C2/C3 的 dev 加权和 token-level adapter 继续追。

## 1. 训练配置

- 在 A 的模型/损失基础上，采样混合为：demo 0.5、random 0.2、branch 0.3。
- 反事实数据：train 90 个分支点、2,065 个 (start, L, branch) triplet；val 10 点、230 triplet；branch batch 2。
- 2,500 steps、batch 4、`L=10..32`、`K=0..6`、seed 0、base LR 1e-5 / new LR 1e-4；训练 2,044 s（约 34 分钟，中途与 B 并行）。
- 模型 326.24M；接口仍是 latent-only。

## 2. Loss 曲线

![C loss total](fig_task9_v31_cf_loss_total.png)

![C loss components](fig_task9_v31_cf_loss_components.png)

- 训练由 demo / random / branch 三个 source 组成；branch 的 latent 损失初期最高，随训练持续下降。
- val mean core 从 0.500 降到 **0.472**（step 2,500）；best branch match **0.941**（step 2,500）。
- branch loss 的 mean/dev 都在下降，但验证集 `rank_dev` 一直贴着 margin，token-deviation 排序目标没有饱和。

![C val branch](fig_task9_v31_cf_val_branch.png)

![C val random](fig_task9_v31_cf_val_random.png)

## 3. Demo 与动作对照

![C K metrics](fig_task9_v31_cf_k_metrics.png)

| 指标 | A (2,500) | C (2,500) |
|---|---:|---:|
| dense p0 MAE | **0.0511** | 0.0533 |
| K=1 progress MAE | **0.0517** | 0.0541 |
| K=6 progress MAE | **0.0878** | 0.0979 |
| K=1 latent L1 | 0.0770 | **0.0765** |
| K=1 reward MAE | **0.0595** | 0.0640 |

| 动作对照均值 (L=10..32) | A | C |
|---|---:|---:|
| correct p1 MAE | **0.0517** | 0.0554 |
| correct latent L1 | **0.0781** | 0.0784 |
| opposite p1 MAE | **0.1410** | 0.1499 |
| random p1 MAE | **0.1261** | 0.1281 |
| correct 优于 opposite | 0.827 | 0.825 |
| correct 优于 random | 0.764 | **0.780** |

C 在分支/随机数据上更强，但 demo core 和动作对照 p1 略逊于 A。原因之一是 C 的采样有 50% 分给 random/branch，demo 的 value/process 训练步数只有 A 的一半；另一个可能原因是 C 的 mean 匹配非常强，process head 对均值更敏感。

![C action control](fig_task9_v31_cf_action_control.png)

## 4. 真实反事实分支（核心）

| 指标 | v3 | A | B | C |
|---|---:|---:|---:|---:|
| target match full | 0.436 | 0.565 | 0.712 | **0.941** |
| target match token-mean | 0.474 | 0.600 | 0.741 | **0.962** |
| target match token-deviation | 0.333 | 0.335 | 0.333 | **0.333** |
| correct latent L1 | 0.1037 | 0.0674 | 0.0802 | **0.0615** |
| opposite latent L1 | 0.2678 | 0.2363 | 0.1698 | **0.0857** |
| random latent L1 | 0.1534 | **0.1048** | 0.1124 | 0.0910 |
| correct token-dev L1 | 0.0567 | **0.0363** | 0.0416 | 0.0385 |
| opposite token-dev L1 | 0.0808 | **0.0489** | 0.0571 | 0.0537 |
| random token-dev L1 | 0.0817 | **0.0511** | 0.0601 | 0.0544 |
| state readout MAE (correct) | — | 0.0315 | 0.0405 | **0.0196** |
| state readout MAE (opposite) | — | 0.1597 | 0.1034 | **0.0305** |
| state readout MAE (random) | — | 0.0887 | 0.0772 | **0.0376** |

![C branch](fig_task9_v31_cf_branch.png)

C 的 branch full/mean 匹配几乎到了上限（L≥26 时 full match≈1.0），correct-vs-negative 的 latent L1 差距也很大（0.062 vs 0.086/0.091）。state readout 从 A 的 0.03–0.16 降到 0.02–0.04。**但 token-deviation 匹配依旧是 0.333**，且三支的 token-dev L1 都在 0.04–0.055，差异不足以让 argmin 稳定选中自己的 target。

这与 C 的 branch loss 观察一致：mean loss 下降得比 dev loss 快；模型用 global shift 就能大幅降低整体 L1，token-deviation 的梯度被 mean 主导。

## 5. 诊断

- 线性 Ridge state probe：R²=0.9995、MAE=0.0046；state 信息仍在。
- L=24 action effect：`action_mean_l1=0.1149`，`action_dev_l1=0.0046`；dev/mean 只有 4.0%。也就是说，分支训练把 mean 动作效应做得更强，但 token-dev 动作效应反而比 A（0.0093）还小。
- correct 更近窗口比例 87.7%（A 79.7%）；主要收益仍来自 mean。
- 随机轨迹 K=1 latent L1（L=10/16/24/32）为 **0.0473/0.0771/0.0654/0.0677**，全部优于 persistence（0.0916/0.1178/0.1641/0.1754）。

## 6. 结论

1. **真实反事实数据非常有效**：把 branch full match 从 A 的 0.56 推到 0.92，state readout 和随机轨迹也大幅改善；这证明数据里的动作信号是可学的。
2. **但没有自动解决 token-deviation**：同样权重下，模型仍然选择“mean/global shift”作为最省力的解。这是优化/结构问题，不是数据不足。
3. **下一步**：C2 加大 token-deviation loss 权重、C3 加 per-token action cross-attention adapter；见后续报告/本节末尾。

## 7. 复现

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env
/root/workspace/GalaxeaVLA/.venv/bin/python run/train_task9_vjepa_value_v31.py \
  --steps 2500 --batch 4 --eval-every 250 --val-per-l 8 \
  --use-random --random-prob 0.2 \
  --use-branch --branch-prob 0.3 --branch-batch 2 \
  --name task9_vjepa_value_v31_cf_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31

bash scripts/eval_task9_v31_run.sh \
  /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_seed0_best_branch.pt cf

/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_v31_training_figures.py \
  --run task9_vjepa_value_v31_cf_seed0 --tag cf
/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_v31_eval_figures.py \
  --eval results/task9_value_v31/eval_cf_all.json \
  --action results/task9_value_v31/action_control_cf.json \
  --branch results/task9_value_v31/branch_cf.json \
  --random results/task9_value_v31/random_cf.json --tag cf
```

- 权重：`task9_vjepa_value_v31_cf_seed0_best_branch.pt`（step 2,500）
- 结果：`results/task9_value_v31/*_cf.json`
- 日志：`logs/train_task9_value_v31_cf_seed0_fix.log`

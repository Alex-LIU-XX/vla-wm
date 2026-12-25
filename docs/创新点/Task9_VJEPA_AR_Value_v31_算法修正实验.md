# Task 9 v3.1-A：token 级动作条件、动作排序与 state 读出（原数据）

**目标**：v3 诊断发现未来 latent 的动作效应 93–98% 落在 token-mean，token-deviation 与 state readout 对动作不敏感。本实验**先不改数据**，只在 v3 的 pure-latent 接口上加入四类修正，测量它们各自把问题解决到什么程度。

**结论（先说）**：A 在原始 45 条 demo 上把 dense p0、K=1/K=6 progress、latent L1、动作对照、state readout 都显著改善；但**真实反事实分支的 token-deviation 动作匹配仍然只有 1/3（随机水平）**。这为下一阶段加入反事实数据（C）提供了直接动机。

## 1. 改动

保持 v3 的接口完全不变：

```text
z_t = encode(image_t, state_t)            # 256 × 1024, image + state FiLM
progress = process_head(pool(z_t))        # 只读 latent
z_{t+L} = transition(z_t, action_block)   # 不输入 state
```

新增：

1. **分解 latent 损失**：`L_latent = L1(mean(z), mean(z')) + L1(z-mean(z), z'-mean(z'))`，显式约束 token-mean 与 token-deviation。
2. **动作排序损失**：对同一 start、同一目标，correct 应比 opposite/random 更近；同时加 **token-deviation 版本**：
   ```text
   L_rank     = relu(m + d(z_corr,z*) - d(z_neg,z*))
   L_rank_dev = relu(m_dev + d_dev(z_corr,z*) - d_dev(z_neg,z*))
   ```
   `m=0.02`, `m_dev=0.01`；negatives 为 `-a` 和另一训练窗口的 action block。
3. **state readout 辅助头**：从 `pool(z_pred)` 解 8 维连续 state 表示 `[x,y,z,sin(roll),cos(roll),pitch,yaw,grip]`，权重 0.5；不参与推理。
4. **per-token action FiLM**：AC blocks 后，用 action token 生成通道级 `gamma/beta`，逐 token 调制 visual tokens（零初始化，初始等价于 v3）。

初始化自 v3 best（`task9_vjepa_value_v3_seed0_best.pt`），新模块随机；其余训练配置与 v3 相同：2,500 steps、batch 4、`L=10..32`、`K=0..6`、seed 0、AdamW、base LR 1e-5 / new LR 1e-4。可训练参数 316.80M，训练 1,945 s（约 32 分钟）。

## 2. Loss 曲线

![A loss total](fig_task9_v31_algo_loss_total.png)

![A loss components](fig_task9_v31_algo_loss_components.png)

- val mean core 从初始 0.500 降到 **0.437**（step 2,500）；mean total（含 rank/state）从 1.621 降到 0.448。
- state readout 损失从 2.31 快速降到约 0.04；训练 rank_dev 从 0.010 降到约 0.006。
- `rank` 训练损失降到约 0.004；`rank_dev` **在验证集仍接近 margin 0.010**，说明 token-deviation 的排序目标没有被完全满足。

## 3. Demo 验证

| 指标 | v3 | v3.1-A |
|---|---:|---:|
| dense p0 MAE | 0.0559 | **0.0511** |
| K=1 progress MAE | 0.0527 | **0.0517** |
| K=6 progress MAE | 0.0986 | **0.0878** |
| K=1 latent L1 | 0.1132 | **0.0770** |
| K=1 persistence L1 | 0.2157 | 0.2025 |
| K=1 reward MAE | 0.0641 | **0.0595** |

![A K metrics](fig_task9_v31_algo_k_metrics.png)

## 4. 动作对照（K=1, L=10..32）

| variant | v3 p1 MAE | A p1 MAE | v3 latent L1 | A latent L1 |
|---|---:|---:|---:|---:|
| correct | 0.0545 | **0.0517** | 0.1150 | **0.0781** |
| opposite | 0.1587 | 0.1410 | 0.1636 | 0.1791 |
| random | 0.1315 | 0.1261 | 0.1469 | 0.1397 |

- correct 优于 opposite 的窗口比例 80.6% → **82.7%**；优于 random 76.2% → **76.4%**。
- correct 的 latent L1 大幅下降，opposite 的 latent L1 反而变大：动作条件更尖锐。

![A action control bar](fig_task9_v31_algo_action_control.png)

![A action control curves](fig_task9_v31_algo_action_control_curves.png)

## 5. 真实反事实分支（验证集 230 个 triplet）

| 指标 | v3 | A |
|---|---:|---:|
| target match full | 0.436 | **0.565** |
| target match token-mean | 0.474 | **0.600** |
| target match token-deviation | 0.333 | **0.335** |
| correct latent L1 | 0.1037 | **0.0674** |
| opposite latent L1 | 0.2678 | 0.2363 |
| random latent L1 | 0.1534 | **0.1048** |
| correct token-dev L1 | 0.0567 | **0.0363** |
| opposite token-dev L1 | 0.0808 | **0.0489** |
| random token-dev L1 | 0.0817 | **0.0511** |
| state readout MAE (correct) | — | **0.0315** |
| state readout MAE (random) | — | 0.0887 |
| state readout MAE (opposite) | — | 0.1597 |

![A branch](fig_task9_v31_algo_branch.png)

**关键观察**：A 把整体/mean 的动作区分度做出来了（match full 0.565，mean 0.600），甚至把每个分支的 token-deviation **误差**都压低了；但 token-deviation 的**匹配准确率仍然只有 0.335（接近 1/3）**。也就是说，token-deviation 预测变“更接近平均未来”，但没有学到“哪个动作对应哪个 token pattern”。

## 6. 诊断：action effect 仍主要在 mean

L=24 的 v3 diagnostic 对比（验证集）：

| 量 | v3 | v3.1-A |
|---|---:|---:|
| correct L1 to target | 0.1172 | **0.0798** |
| random L1 to target | 0.1540 | 0.1458 |
| correct 更近窗口比例 | 75.7% | **79.7%** |
| `action_mean_l1` | 0.0947 | **0.1207** |
| `action_dev_l1` | 0.0032 | **0.0093** |
| `action_dev / action_mean` | 3.4% | 7.7% |

A 把 token-deviation 的动作效应从 3.4% 提升到 7.7%，方向正确但幅度仍小；这也解释了为什么 branch token-dev matching 仍是随机水平。

线性 Ridge state probe（`pool(z)` → 7D）在 A 上为 R²=0.9992、MAE=0.0060；但对**预测 latent** 的 Ridge probe 仍然很差（correct MAE≈0.273），而训练出的 state readout 头在分支验证集上只有 0.031。说明 state 信息仍在 latent 里，但不再是简单线性可读；需要 state readout 头/非线性读出。推理时仍然不输入 state，process 仍只读 latent。

## 7. 结论

1. **算法层面能修的部分**：分解 loss + token FiLM + ranking + state readout，在不动数据的情况下显著改善 latent 转移、state 保持、progress 和动作对照。
2. **算法单独修不了的部分**：token-deviation 的动作匹配仍是 0.335（接近 1/3）。负样本 ranking 只能告诉模型“随机动作应该更差”，但没有告诉它“随机动作的 token pattern 应该长什么样”。
3. **下一步**：需要真实反事实数据（同一 start、执行 negative action 的真实未来）直接监督 token-deviation；这正是 v3.1-C 实验。

## 8. 复现

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env

# 训练
/root/workspace/GalaxeaVLA/.venv/bin/python run/train_task9_vjepa_value_v31.py \
  --steps 2500 --batch 4 --eval-every 250 --val-per-l 8 \
  --name task9_vjepa_value_v31_algo_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31

# 全量评测
bash scripts/eval_task9_v31_run.sh \
  /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_algo_seed0_best.pt algo

# 图
/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_v31_training_figures.py \
  --run task9_vjepa_value_v31_algo_seed0 --tag algo
/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_v31_eval_figures.py \
  --eval results/task9_value_v31/eval_algo_all.json \
  --action results/task9_value_v31/action_control_algo.json \
  --branch results/task9_value_v31/branch_algo.json \
  --random results/task9_value_v31/random_algo.json --tag algo
```

- 模型：`src/vjepa2_code/src/models/ac_value_predictor_v31.py`
- 训练：`run/train_task9_vjepa_value_v31.py`
- 权重：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_algo_seed0_best.pt`（step 2500）
- 结果：`results/task9_value_v31/*_algo.json`
- 训练日志：`logs/train_task9_value_v31_algo_seed0.log`

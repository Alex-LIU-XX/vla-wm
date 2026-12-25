# Task 9 v3.1 跟踪实验：token-deviation 为什么仍然学不会

> **方向修正后重跑**：本报告所有数字都来自修正 180° 方向后的 VJEPA 特征，并重新训练/评测的 C/C2/C3/C4/C6。旧方向下的 B/C/C2–C6 权重已作废。A 只用原始 demo 特征，不受影响。修正过程见[数据采集报告](Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md) §1。

**背景**：C 已经把真实反事实分支的 full/mean 匹配做到 0.941/0.962，但 token-deviation 匹配仍停在 1/3 附近。本报告记录 C2–C6 的跟踪实验：dev 加权、scalar adapter、channel adapter、centered adapter（mean/rank 关闭）以及 centered adapter（dev L1 保留）。目标是回答“token-deviation 到底能不能被动作条件化”。

**结论（先说）**：

1. 单纯加 dev loss 权重（C2）能压低所有分支的 dev 绝对误差，但不能让“正确动作”在三个候选动作里胜出；dev 匹配只从 0.333 到 0.336。
2. 加 scalar/channel token adapter（C3/C4）把 full/mean 推到 0.974/0.983 和 0.970/0.978，但 dev 只到 0.344。adapter 的主要作用仍是全局/通道级 shift，而不是 token 级动作模式。
3. 把 adapter 的门控**去均值**、关闭 mean 和 rank loss、只保留 dev L1，并冻结其余参数（C6），dev 匹配从 0.344 提到 **0.365**；opposite 的 dev 误差从 0.0388 增到 0.0537，correct 保持 0.0296；full/mean 0.970/0.978 不变。
4. 结论仍偏负面：0.365 只比 1/3 高 0.032。token-deviation 通道确实被动作信息触碰到，但距离“三支清晰分开”还很远。方向修正后的 C6 为 0.365，与旧方向的 0.367 接近，说明这一结论是稳健的。

## 1. 实验矩阵（修正方向后）

| 实验 | 初始化 | 关键改动 | steps | branch full | branch mean | **branch dev** | dense p0 | K1 latent |
|---|---|---|---:|---:|---:|---:|---:|---:|
| C | v3 | 反事实 branch 0.3 | 2500 | 0.941 | 0.962 | 0.333 | 0.0533 | 0.0765 |
| C2 | C best-branch | dev weight 2.5, rank_dev 2 | 1200 | 0.958 | 0.973 | 0.336 | 0.0533 | 0.0704 |
| C3 | C2 last | + scalar token adapter | 1200 | 0.974 | 0.983 | 0.344 | 0.0543 | 0.0705 |
| C4 | C3 last | + channel adapter（冻结其余） | 800 | 0.970 | 0.978 | 0.344 | 0.0543 | 0.0716 |
| **C6** | C4 last | centered adapter，**mean/rank 关闭**，冻结其余 | 600 | 0.970 | 0.978 | **0.365** | 0.0543 | 0.0717 |

> 原 C5（centered adapter，mean loss 仍开）是旧方向下一段中途诊断，重训链没有包含它；为避免混用方向，图/表只保留已重训并完整评测的 C2/C3/C4/C6，C5 不进入本报告结论。

![dev tracking](fig_task9_v31_dev_tracking.png)

C6 的 dev 匹配在 200/400/600 step 分别为 0.364/0.365/0.365，很快平台；full 从 0.970 保持不变，说明 centered adapter 没有破坏 mean/global。

## 2. C2：dev 加权微调

- 从 C 的 best-branch 出发，`latent_dev_weight=2.5`、`rank_dev_weight=2`、`rank_dev_margin=0.02`、branch 采样 0.5。
- branch dev 误差：correct 0.0385→0.0324，opposite 0.0537→0.0435，random 0.0544→0.0452；correct L1 0.0615→0.0524；state readout 0.0196→0.0153。
- branch full/mean 从 0.941/0.962 提到 0.958/0.973；dev 匹配 0.333→0.336，几乎没有变化。**误差变小，但不是“按动作分开”的变小**。

![C2 loss](fig_task9_v31_cfdev_loss_total.png)

![C2 branch](fig_task9_v31_cfdev_branch.png)

## 3. C3/C4：token adapter 主要还是在改 mean

- C3 加 scalar-gate token adapter：branch full 0.974、mean 0.983、dev 0.344；demo core 略变差（dense 0.0543，K1 latent 0.0705，K1 progress 0.0566，C2 为 0.0552）。
- C4 把 scalar 换成 channel-wise gate，并冻结其余参数只训 adapter：branch full 0.970、mean 0.978、dev 仍 **0.344**；correct/opposite/random dev 误差 0.0293/0.0388/0.0408 与 C3 完全一致。
- 说明这些 adapter 的梯度主要找到了“全局/通道级 shift”解：full/mean 变化很大，token-deviation 仍然没有按动作分开。

![C3 loss](fig_task9_v31_cfadapter_loss_total.png)

![C4 loss](fig_task9_v31_cfchannel_loss_total.png)

![C4 branch](fig_task9_v31_cfchannel_branch.png)

## 4. C6：centered + dev L1 才有真实 dev 信号

C6 在 C4 的基础上：

- 门控变成 `gate = sigmoid(q(x)·k(a))`，再减去 token 维均值：`gate -= gate.mean(token)`；
- 冻结除 centered adapter 外的全部参数；
- 关闭 mean/rank：`latent_mean_weight=0`、`rank_weight=0`；保留 dev L1（`latent_weight=1, latent_dev_weight=1`）和 `rank_dev=5`，branch 采样 1.0；
- 没有 demo/random 采样，只训练反事实分支。

结果：

| 指标 | C4 初始 | C6 (200) | C6 (400) | C6 (600) |
|---|---:|---:|---:|---:|
| branch full match | 0.970 | 0.970 | 0.970 | **0.970** |
| branch mean match | 0.978 | — | — | **0.978** |
| branch dev match | 0.344 | 0.364 | 0.365 | **0.365** |
| correct dev L1 | 0.0293 | 0.0295 | 0.0296 | 0.0296 |
| opposite dev L1 | 0.0388 | 0.0549 | 0.0546 | **0.0537** |
| random dev L1 | 0.0408 | 0.0422 | 0.0442 | 0.0442 |
| state readout MAE (correct) | 0.0137 | — | — | **0.0137** |

![C6 loss](fig_task9_v31_cfcentered_loss_total.png)

![C6 branch](fig_task9_v31_cfcentered_branch.png)

C6 的 dev 匹配提升主要来自 **opposite 被推远**，correct 保持不变；random 仍常被误判。full/mean/state 都没有退化，说明零均值门控确实隔离出了 token-deviation 通道。按 L 看，dev match 从 L=10..24 的 0.30–0.37 缓慢升到 L=30 的 0.467；而 full 从 L=20 起已经是 1.0。dev 的改善主要在大 L，整体仍未学出稳定的三支区分。代价是 demo action control 的 correct p1 从 C4 的 0.0601 到 0.0603（基本持平），K1 latent 0.0716 到 0.0717；C6 是一个诊断性实验，不是最终性能最优模型。

## 5. 为什么 dev 仍然难

把 C6 的 branch dev 预测距离矩阵打印出来（行=预测动作，列=目标动作）：

```text
correct  [0.0296, 0.0393, 0.0410]
opposite [0.0499, 0.0537, 0.0581]
random   [0.0333, 0.0423, 0.0442]
```

矩阵平均上，opposite 和 random 预测行到 correct 目标的 dev 距离仍小于到各自目标的距离；也就是说多数 (start, L) triplet 还是把候选动作判成了 correct。0.365 只比 1/3 高 0.032，准确说只是少数 triplet 开始分开。

![branch dev explained](fig_task9_v31_branch_dev_explained.png)

图：A 把 latent 拆成 token-mean 和 token-dev；B 只用 dev 做三选一的 C6 平均距离矩阵；C 的 C6 full/mean/dev 匹配率对比；D 是 C/C2/C3/C4/C6 的 branch dev 匹配率。注意 B 是平均矩阵（三行都更接近 correct），实际 match 是逐个 triplet 统计；C2 的 dev 绝对误差下降但 match 几乎不动，说明“误差变小”不等于“三个动作能被区分开”。

可能原因：

1. 绝对 dev L1 的主体是“当前视觉 pattern 的延续”，动作引起的 dev 变化是叠在上面的小量；优化器优先学会复制 base pattern。
2. 视觉 latent 的 dev 空间维度高（256×1024），动作 token 经过 24 层 AC blocks 后，对每个 token 的调制仍以全局分量为主。
3. 现有 branch loss 对 dev 只做 L1，缺少“同一 start 三个动作的 dev 必须互相不同”的对比约束；`rank_dev` 的 margin 2% 不足以压过 base pattern 的重建。
4. 真实 target dev 的 correct-vs-negative 差异平均只有约 0.087（L=10..32），而模型 dev 误差约 0.03–0.05；要让 argmin 稳定正确，误差需要显著低于 pairwise 差异，当前还差一截。
5. C6 只调整 centered adapter，容量有限；它能把 opposite 推远，但很难把 random 和 correct 也稳定拉开。

## 6. 下一步

- 改用 **per-token contrastive dev loss**：同一 start 的 correct/opposite/random 三个 dev 之间加 margin ranking / triplet，而不是只做 L1。
- 增加 branch 数据密度（每条 demo 更多分支点、更多 start），提高 dev pairwise 差异的统计量。
- 在架构上把 mean 与 dev 的预测解耦（例如显式 `mean_head` + `dev_head`），避免 mean 的梯度主导共享 trunk。
- 评估时同时报告 per-class confusion matrix，而不只看平均 match；当前 random 分支是主要混淆来源。
- 继续方向修正后的基线，确保所有数据训练实验共用同一套 11,000 帧特征。

## 7. 复现

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env

# C2→C3→C4→C6 修正方向后的重训链（实际执行脚本）
bash scripts/rerun_task9_v31_followups_fix.sh

# C6 单独训练（等价命令）
python run/train_task9_vjepa_value_v31.py --resume <C4_last> \
  --steps 600 --batch 4 --eval-every 200 --val-per-l 8 \
  --use-random --random-prob 0 --use-branch --branch-prob 1.0 --branch-batch 2 \
  --latent-weight 1.0 --latent-mean-weight 0 \
  --rank-weight 0 --rank-dev-weight 5 --rank-dev-margin 0.02 \
  --token-adapter --channel-adapter --centered-adapter \
  --freeze-except-centered-adapter --lr-base 5e-6 --lr-new 5e-4 \
  --name task9_vjepa_value_v31_cf_centered_dev_seed0

bash scripts/eval_task9_v31_run.sh <C6_last> cfcentered
```

- 模型：`src/vjepa2_code/src/models/ac_value_predictor_v31.py`
- 训练：`run/train_task9_vjepa_value_v31.py`
- 重训链：`scripts/rerun_task9_v31_followups_fix.sh`
- C6 权重：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_centered_dev_seed0_last.pt`
- 结果：`results/task9_value_v31/*_cfdev.json`、`*_cfadapter.json`、`*_cfchannel.json`、`*_cfcentered.json`
- 图：`fig_task9_v31_dev_tracking.png`、`fig_task9_v31_cfdev_branch.png`、`fig_task9_v31_cfadapter_branch.png`、`fig_task9_v31_cfchannel_branch.png`、`fig_task9_v31_cfcentered_branch.png`

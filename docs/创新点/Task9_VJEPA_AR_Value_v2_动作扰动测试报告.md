# Task 9 v2 动作扰动测试报告

**测试问题：** 模型是真正学到了动作条件，还是发生了坍塌 / 偷懒？

**设置：** 验证集 episode 428–432；单步转移 `K=1`；动作块长度 `L=1..32`（训练分布 `L=10..32`，`L=1` 与 `L=8` 是训练外诊断）；每个合法窗口一个 transition。比较三种动作：

- **correct**：真实的 7D DROID state-delta 动作块；
- **opposite**：对真实动作块的每个元素取反 `-a`；
- **random**：从另一个验证窗口抽取的同长度动作块（不是高斯噪声，保持数据分布）。

`p1` 是目标帧 `t` 的 value 打分；`true` 是 Yuheng progress。`visual L1` 是预测视觉 latent 到真实未来 latent 的距离。state 由扰动动作确定性积分，不是学习出来的。完整结果见 `results/task9_value_v2_viewer/action_perturbation.json`；逐帧查看见 viewer 最下方的“动作扰动测试”和“latent 差距”。

## 结论

1. **value 分支没有坍塌。** 在训练分布 `L=10..32`（7,820 个窗口）上，correct 的 `p1 MAE` 为 **0.0578**，opposite 为 **0.4007**，random 为 **0.1651**；correct 比 opposite 更接近真实 progress 的窗口占 **93.4%**，比 random 占 **80.3%**。opposite 还会把 mean `p1` 从 0.625 拉到 0.223，说明模型确实在读动作方向，而不是输出一个与动作无关的常数。
2. **visual latent 分支的动作条件很弱。** 同一批训练分布窗口上，`visual L1` 分别为 correct **0.3120**、opposite **0.3113**、random **0.3135**，三者几乎相同；correct 在 visual L1 上优于 opposite / random 的窗口比例只有 **52.0% / 54.6%**，接近抛硬币。视觉预测本身仍比 persistence baseline 好（0.3120 vs 0.3491，约 10.6%），但没有利用动作把视觉 latent 推得更准。
3. **value 的动作敏感性主要来自 state 分支，而不是预测视觉 latent。** 诊断性 state/visual 交换探针显示：把目标 state 换成真实 state 后，L=24 的 opposite 引起的 `p1` 偏差从 0.462 降到 0.073；反过来保留错误 state、只把视觉换成真实未来视觉，偏差仍有 0.478。
4. **所以：不是整体坍塌；value 打分确实学到了动作条件，但 visual world-model 分支对动作“偷懒/不敏感”。** 如果目标是让 VJEPA latent 本身做动作条件下的未来预测，这个视觉分支还需要专项改进；如果只关心 value 打分，当前动作信号是真实存在的。

## 训练分布内的主结果

### value 打分（`p1`）

| L | n | correct MAE | opposite MAE | random MAE | mean p1 c / o / r | correct 更优 opp / rand |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (OOD) | 440 | 0.0660 | 0.0770 | 0.0609 | 0.505 / 0.464 / 0.503 | 56.8% / 48.6% |
| 8 (OOD) | 405 | 0.0665 | 0.1429 | 0.0907 | 0.583 / 0.415 / 0.590 | 71.4% / 61.2% |
| 10 | 395 | 0.0563 | 0.2165 | 0.1022 | 0.540 / 0.341 / 0.532 | 88.6% / 74.9% |
| 16 | 365 | 0.0555 | 0.3204 | 0.1402 | 0.601 / 0.273 / 0.606 | 91.2% / 78.4% |
| 24 | 325 | 0.0578 | 0.4693 | 0.1944 | 0.641 / 0.179 / 0.649 | 97.5% / 81.5% |
| 32 | 285 | 0.0675 | 0.6020 | 0.2134 | 0.709 / 0.099 / 0.712 | 96.5% / 85.6% |

`L=1` 和 `L=8` 明显弱于训练分布内的 action 分离度；`L=8` 仍能看到方向信号，但不应把它当作训练分布内结论。

### visual latent

| L | correct visual L1 | opposite | random | persistence | correct visual 更优 opp / rand |
|---:|---:|---:|---:|---:|---:|
| 1 (OOD) | 0.2727 | 0.2739 | 0.2742 | 0.2314 | 54.3% / 53.4% |
| 8 (OOD) | 0.3067 | 0.3080 | 0.3074 | 0.3324 | 53.1% / 50.9% |
| 10 | 0.3043 | 0.3049 | 0.3050 | 0.3364 | 61.0% / 58.7% |
| 16 | 0.3108 | 0.3103 | 0.3119 | 0.3464 | 50.1% / 56.2% |
| 24 | 0.3128 | 0.3120 | 0.3145 | 0.3530 | 41.2% / 54.8% |
| 32 | 0.3176 | 0.3197 | 0.3192 | 0.3593 | 46.0% / 52.6% |

### 聚合

| 范围 | n | p1 MAE c / o / r | correct 更优 opp / rand | visual L1 c / o / r | visual 更优 opp / rand |
|---|---:|---:|---:|---:|---:|
| `L=10..32`（训练） | 7,820 | **0.0578 / 0.4007 / 0.1651** | 93.4% / 80.3% | **0.3120 / 0.3113 / 0.3135** | 52.0% / 54.6% |
| `L=1..7`（OOD） | 2,975 | 0.0684 / 0.1032 / 0.0732 | 62.1% / 52.5% | 0.3020 / 0.2999 / 0.3034 | 51.0% / 51.7% |
| `L=8`（OOD） | 405 | 0.0665 / 0.1429 / 0.0907 | 71.4% / 61.2% | 0.3067 / 0.3080 / 0.3074 | 53.1% / 50.9% |

![p1 MAE vs L](fig_task9_action_perturb_p1_mae.png)

![visual latent L1 vs L](fig_task9_action_perturb_visual_l1.png)

## 动作敏感性来自哪一支？

诊断性交换（不是训练行为，仅用于定位）：

- **visual-oracle**：保留模型预测的视觉 latent，只把 state token 换成真实目标 state；
- **state-oracle**：保留模型预测的 state，只把视觉 latent 换成真实未来视觉。

| L | 动作 | 正常 p1 偏差 vs correct | 换真 state 后（visual 动作效应） | 换真 visual 后（state 动作效应） |
|---:|---|---:|---:|---:|
| 24 | opposite | 0.4620 | 0.0725 | 0.4777 |
| 24 | random | 0.1997 | 0.0612 | 0.1537 |
| 32 | opposite | 0.6097 | 0.0318 | 0.6164 |
| 32 | random | 0.1931 | 0.0419 | 0.1833 |

L=24/32 时，动作引起的 value 变化在“给真 state”后大部分消失，在“给真 visual”后仍然存在。这支持结论 3：**value 的动作条件主要是确定性 state 积分 + value head 的贡献；预测视觉 latent 的动作条件很弱。**

## latent 差距可视化

viewer 最下方新增了两个层次的 latent 差距可视化，都按 `当前帧 s → 目标 s+L` 对齐：

1. **时间曲线**：每个 start frame 的下一 latent 与真实 `s+L` latent 的 L1 距离；四条线分别是 `current`（无动作 persistence baseline）、`correct`、`opposite`、`random`。鼠标/竖线可同步视频帧。
2. **16×16 token 误差热图**：当前帧的 256 个 VJEPA visual tokens，每个 token 的颜色是该 token 到真实 `s+L` latent 的 L1（1408 维平均）；四张图共用当前帧色标，颜色越深误差越大。`current` 是无动作 baseline，另外三张是三种动作预测。

![latent gap example](fig_task9_latent_gap_example.png)

**例（L=24，val ep 428，s=30）**：`current` L1=0.353，`correct` 0.308，`opposite` 0.309，`random` 0.307。`current` 的 token 误差图明显更深；三种动作的 token 误差图几乎看不出差别，说明视觉 latent 的误差主要不是由动作方向决定的。

更几何的 latent 空间视图（PCA/UMAP 散点、token 云轨迹）也可以做，但它回答的是“点云形状/聚类”，热图回答的是“误差在视觉空间的哪里”；当前 viewer 先落地 L1 曲线 + token 热图。16×16 网格是 256 个 visual token 的原始空间排列。

## 复现

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env

# 全 L=1..32 的 correct/opposite/random 汇总
/root/workspace/GalaxeaVLA/.venv/bin/python tools/eval_task9_action_perturbation_v2.py

# 动作路径交换探针
/root/workspace/GalaxeaVLA/.venv/bin/python tools/probe_task9_action_pathway_v2.py

# 重生成 viewer 中的逐帧动作扰动数据
/root/workspace/GalaxeaVLA/.venv/bin/python tools/build_task9_value_v2_viewer.py

# 图
/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_action_perturb_figures.py
/root/workspace/GalaxeaVLA/.venv/bin/python tools/make_task9_latent_gap_figure.py
```

**限制：** 这是单步 `K=1` 测试；随机动作块来自验证集，不是纯高斯动作；没有独立 test；state/visual 交换探针只是诊断，不是模型原本的训练分布。`L=1/8` 是训练外，结论以 `L=10..32` 为主。

**逐帧查看：** `results/task9_value_v2_viewer/index.html` 最下方“动作扰动测试”和“latent 差距：当前帧 s → 目标 s+L”；可切换 `L`、当前帧、是否正确/反动作/随机动作曲线，并查看当前 L 的汇总表与 16×16 token 热图。Markdown 报告不生成 PDF。

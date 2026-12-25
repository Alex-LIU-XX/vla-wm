# Task 9 v3.1 数据采集：随机机械臂轨迹 + 真实反事实分支

**目的**：v3 的诊断表明，动作效应几乎只落在 latent 的 token-mean，token-deviation 和 state readout 基本不随动作变化。根因之一是离线数据只有“正确动作 → 正确未来”，没有“同一 start 下执行其它动作会到哪里”的真实监督。本实验在 LIBERO-Goal task 9（`turn on the stove`）上补充两类数据：

1. **随机机械臂轨迹**：50 条从任务初始状态出发、由平滑随机控制器驱动的 20 Hz 轨迹；
2. **真实反事实分支**：在 50 条 demo 的两个时间点，从**同一个仿真状态**分别执行 correct / opposite / random 动作块，记录 L=10..32 的真实未来帧和状态。

两类数据都只用于 latent transition / state 辅助训练；模型接口（图像+state → latent、latent+action → next latent、process 只读 latent）保持不变。


> **方向修正说明（重要）**：robosuite 的 `agentview_image` 与原始 LIBERO demo 视频相差 180°（上下 + 左右）。最初采集脚本直接保存了 `agentview_image`，导致 v3.1 早期数据/图中的机械臂与场景上下颠倒。发现后已做三件事：
> 1. `tools/collect_task9_v31_data.py` 的 `frame256()` 统一做 `img[::-1, ::-1]`；
> 2. 对已采集的 4,000 帧随机轨迹和 7,000 帧分支帧原地做 180° 旋转；
> 3. 重新计算 state/action（不变）与 VJEPA 特征，并用修正后的特征重训 B/C 以及 C2/C3/C4/C6；A 只使用原始 demo 特征，不受影响。
>
> 复核结果：修正后 B 的 branch full/mean 为 0.712/0.741，C 为 0.941/0.962；C6 的 dev match 为 0.365。旧方向 C6 权重直接在修正特征上评测只有 0.346，但用修正数据从 C 重新训练后回到 0.365，说明 centered adapter 的 dev 提升不是方向伪影。旧 B/C/C2–C6 权重已作废并备份在 `/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31_before_orientation_fix/`；本报告及后续报告中的指标均为重训后的最终版本。
>
> ![orientation fix](fig_task9_v31_orientation_fix.png)
>
> 原始 collected / corrected / original demo 三者的空间方向对比见上图：修正后与 demo 视频一致（ep428，branch b=23 的 start 帧）。

## 1. demo 复现与初始状态对齐

LIBERO 原始 task 9 有 50 个 79 维初始状态。demo 从 10 步 open-gripper no-op 之后开始，且 dataset 的 gripper 动作约定与仿真相反（dataset 1=open，仿真 -1=open）。我们先按 no-op 后状态筛选 8 个候选初始状态，再用前 20 步 demo 动作回放，选出误差最小的初始状态。

| 项目 | 数值 |
|---|---:|
| 初始状态映射 episode 数 | 50 |
| 前 20 步回放平均 state MAE | **0.00122** |
| 全长 correct 分支 action delta vs 原 demo MAE | **0.00136** |
| 分支 correct / opposite / random 有效率 (L=10..32) | 1.000 / 0.993 / 0.991 |

回放误差只有毫米级，说明反事实分支的 start 与 demo 轨迹基本一致；动作约定（20 Hz state delta）也与 v3 训练完全一致。

## 2. 随机机械臂数据

- 50 个初始状态 × 80 步，共 **4,000 帧**（20 Hz，512 渲染后 resize 到 256）。
- 平滑随机控制器：xyz / 旋转用 OU 过程（自相关 0.8），gripper 每 20–30 步切换 open/close。
- 划分：40 条训练 episode（1000–1039），10 条验证 episode（1040–1049）。

![data coverage](fig_task9_v31_data_coverage.png)

**覆盖差异**（训练集范围）：

| 维度 | 45 demos | 50 random |
|---|---|---|
| EEF x | [-0.461, -0.163] | [-0.397, -0.066] |
| EEF y | [-0.016, 0.242] | [-0.148, 0.141] |
| EEF z | [0.922, 1.188] | [1.004, 1.310] |
| yaw | [-0.250, 1.255] | [-0.311, 0.386] |
| mean \|gripper delta\| | 0.00779 | **0.02997** |

随机数据显著扩展了 z 高度、y 方向和 gripper 动作，但**没有覆盖 demo 的大 yaw 旋转**。因此它更适合检验“非任务轨迹上的动作条件 dynamics”，不能替代任务 demo 的精细操作分布。

## 3. 真实反事实分支

### 3.1 采集方式

- 对 50 条 demo 每条选 2 个分支点（约 25% 和 50% 时间位置，保证后面还有 32 步）。
- 每个分支点从同一个仿真状态执行 3 个动作块：
  - **correct**：demo 的后续动作；
  - **opposite**：逐元素取反 `-a`；
  - **random**：另一条 episode 的 32 步动作块。
- 每个动作块滚动 32 步，在 **L=10..32 的每个整数步**记录真实未来图像与 8 维 state；action 用相邻 state 的 20 Hz DROID state-delta 重新计算。
- 共 **100 个分支点**、**7,000 帧**（1 个 start + 3×23 个 target），train 90 点 / val 10 点；train triplets 2,065，val 230。

![branch example](fig_task9_v31_branch_example.png)

### 3.2 分支确实在状态层面分叉

![branch divergence](fig_task9_v31_branch_divergence.png)

以 correct 为参照，correct 与 negative 的 state 差异随 L 增大：

| L | EEF 距离 (m) | Euler 平均差 (rad) | gripper 差 |
|---:|---:|---:|---:|
| 10 | 0.107 | 0.927 | 0.521 |
| 16 | 0.155 | 1.031 | 0.482 |
| 24 | 0.204 | 1.118 | 0.474 |
| 32 | **0.225** | **1.163** | 0.474 |

这说明反事实数据不是“换了个动作标签”，而是真正把机器人带到了不同的未来状态。

### 3.3 真实 target latent 的动作效应

用共享 encoder 编码真实 target 后，计算 correct 与 opposite/random 真实未来 latent 的距离（验证集 10 个分支点）：

| L | 整体 latent L1 | token-mean L1 | token-deviation L1 |
|---:|---:|---:|---:|
| 10 | 0.197 | 0.163 | 0.081 |
| 16 | 0.258 | 0.230 | 0.086 |
| 24 | 0.325 | 0.300 | 0.089 |
| 32 | **0.378** | **0.356** | 0.086 |

![true latent action effect](fig_task9_v31_true_latent_action_effect.png)

真实未来 latent 的 correct-vs-negative 差异远大于 v3 预测 latent 的 correct-vs-negative 差异（v3 在 L=24 的预测 cosine 差只有约 0.99 对应的极小位移；见诊断报告）。这说明**数据里有足够强的反事实信号**，问题在模型没有把它学出来，而不是数据本身无差异。整体差异主要来自 token-mean，token-deviation 的真实差异稳定在约 0.086，说明视觉模式也确有动作相关信息。

## 4. 数据文件与复现

```bash
cd /root/workspace/wm_robust_vla

# 1) demo 初始状态匹配（LIBERO venv）
LIBERO_CONFIG_PATH=$PWD/configs/libero_plus_config \
  /root/workspace/LIBERO-plus/.venv/bin/python tools/map_task9_demo_init.py

# 2) 采集随机轨迹 + 反事实分支（LIBERO venv，约 10 分钟）
LIBERO_CONFIG_PATH=$PWD/configs/libero_plus_config \
  /root/workspace/LIBERO-plus/.venv/bin/python tools/collect_task9_v31_data.py

# 3) 计算 state7/action_delta + 冻结 VJEPA 特征（Galaxea venv）
source /root/workspace/GalaxeaVLA/.env
/root/workspace/GalaxeaVLA/.venv/bin/python tools/prepare_task9_v31_data.py
```

- raw：`/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/raw/`（2.1 GB）
- 预处理：`/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/`（9.5 GB）
- 统计：`results/task9_v31_data_stats.json`
- 复现：`tools/map_task9_demo_init.py`、`tools/collect_task9_v31_data.py`、`tools/prepare_task9_v31_data.py`、`tools/analyze_task9_v31_branch_latent.py`

## 5. 局限

- 随机轨迹的控制器是平滑随机游走，不是任务专家；它扩展了状态覆盖，但不代表任务成功分布。
- 分支只在每条 demo 的 2 个时间点采集，L 最大 32；更长时域和更多分支点可以后续扩展。
- 随机/分支数据没有 Yuheng progress 标签，训练时只用于 latent/state 目标，不用于 value/reward/cum。
- 初始状态对齐依赖 50 个 LIBERO 初始状态；对 LIBERO-Plus 的其它 task 变体需要重新匹配。

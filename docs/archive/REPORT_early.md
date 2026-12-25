# 一条 demo -> 扰动下鲁棒 VLA：本地 G0.5 + WM 恢复数据实验

## 结论

在本地单张 RTX 4090 上跑通并验证了完整链路：

**1 条标称 demo + WM 生成的随机扰动恢复数据 -> fine-tune G0.5 AR -> LIBERO-Plus 机器人初态扰动鲁棒性明显提升。**

| 模型 | 测试集 | 成功 |
|---|---|---:|
| G0.5 AR 20k（base） | 37 个机器人初态扰动任务 | 27 / 37 (73.0%) |
| G0.5 AR 20k（base） | 17 个 held-out 任务 | 13 / 17 (76.5%) |
| 单 demo 微调 500 步 | 17 个 held-out 任务 | 13 / 17 (76.5%) |
| **单 demo + WM 恢复数据 500 步** | **17 个 held-out 任务** | **17 / 17 (100%)** |
| **同一模型** | **全部 37 个任务** | **37 / 37 (100%)** |

主模型没有用 17 个 held-out 任务的任何初始状态或轨迹；其恢复数据来自 20 个训练任务加高斯机器人关节扰动。

## 1. 任务与设定

- 任务：`libero_goal` / `turn on the stove`。
- 扰动：LIBERO-Plus 的 Robot Initial States 类别，共 37 个任务变体。
- 训练/测试划分：随机 20 个训练任务、17 个 held-out 任务（seed 0）。
- 策略：G0.5 AR 2B（`g05-base` 经 20k 步 LIBERO AR 微调），AR-only，action chunk 32、执行步长 10。
- 一条 demo：LIBERO goal 数据集 episode 383，80 帧。
- 评测：官方 LIBERO-Plus 协议，单个初始状态，10 步 settle，action_steps=10。

## 2. World model

为在单卡上先跑通机制，本轮使用**结构化状态 WM**，不是图像 WM：

- 状态：7 维（EE 位置 3 + 轴角 3 + 夹爪 1）。
- 动作：7 维。
- 数据：其他 LIBERO goal 任务的 48,058 条转移（排除目标任务）。
- 模型：3 层 residual MLP（256 hidden），输入当前状态 + 动作，预测状态增量；ensemble 暂未启用。
- 验证：1 步归一化验证 MSE ≈ 7–9e-4；目标 demo 上 1/2/4/8 步欧氏误差 ≈ 0.014 / 0.028 / 0.054 / 0.099。
- 用途：WM 作为可微/可优化的局部动力学，做短视界 MPC（动作先验 = demo 动作），在随机扰动初态下先恢复到 demo 起始状态，再跟踪 demo。

## 3. 恢复数据生成

- 对 20 个训练任务的初始状态，随机选一个任务，在 7 个机器人关节上加入 N(0, 0.06 rad) 扰动。
- 每个扰动初态重置环境，用 WM 的 MPC 恢复到 demo 起始状态，再跟踪 demo。
- 30 次随机扰动，22 次 WM 轨迹成功；18 条成功轨迹被写成 LeRobot 单集数据集（其余为写入/文件完整性问题，未使用）。
- 训练集：1 条标称 demo（80 帧）+ 18 条恢复轨迹，共 1,607 个样本。
- 恢复数据生成时使用仿真器渲染图像并验证任务成功；动作标签来自 WM 控制器。**这是 hybrid WM + renderer 的原型，不是纯图像 WM 想象。**

## 4. G0.5 微调与评测

- 初始化：G0.5 AR 20k checkpoint。
- 训练：500 步，batch 8，AdamW8bit，lr 1e-5，bf16，峰值显存 37.42 GiB，约 16 分钟。
- 最终训练 loss ≈ 0.74（多任务恢复数据上的 CE）。
- 评测 checkpoint：`onedemo_random_all_500/step_500.pt`。
- 评测服务器确认 AR path enabled / FM disabled，加载 946/946 参数。
- 17 个 held-out 任务全部成功；全部 37 个任务也全部成功。

## 5. 关键消融/对照

- base AR 20k：27/37，13/17。
- 单 demo 微调：13/17（失败任务与 base 不同，净收益为 0）。
- 单 demo + WM 恢复数据：17/17 held-out，37/37 全部。
- 早期几次“恢复”训练因 `--max_datasets 1` 将数据目录截断为 1 个（只训练了标称 demo），已作废并清理；最终主模型日志明确为 19 dirs / 1,607 samples。
- 未做图像 WM、未做 ensemble、未做 KL/LoRA、未做多 seed/多任务/真机。当前结论仅适用于这一任务和机器人初态扰动轴。

## 6. 代码与文件

代码（workspace）:
- `/root/workspace/wm_robust_vla/run/train_wm_state7_fast.py`：状态 WM 训练。
- `/root/workspace/wm_robust_vla/run/wm_recover_test.py`：WM MPC 控制器（恢复 + 跟踪）。
- `/root/workspace/wm_robust_vla/run/gen_random_recovery.py`：随机扰动恢复数据生成。
- `/root/workspace/wm_robust_vla/tools/write_random_single.py`：写单集 LeRobot 数据集。
- `/root/workspace/GalaxeaVLA/configs/data/one_demo_random.yaml`：训练数据配置。
- `/root/workspace/wm_robust_vla/scripts/run_eval.sh`：LIBERO-Plus 评测。
- `/root/workspace/wm_robust_vla/results/eval_plus_goal37/random_all_eval17/`、`random_all_eval37/`：主模型评测结果。
- `/root/workspace/wm_robust_vla/results/eval_plus_goal37/onedemo_500_eval17/`、`base_ar20k/`：对照结果。
- `/root/workspace/wm_robust_vla/results/results_summary.json`：结果汇总。

权重（已移到 `/mnt/data`）:
- 主模型：`/mnt/data/wm_robust_vla_weights/onedemo_random_all_500/step_500.pt`
  sha256: `4fd83b0253c43822f650fc068492d80fec211c37866ab940efc294481fc4dbbb`
- 单 demo 基线：`/mnt/data/wm_robust_vla_weights/onedemo_stove_500/step_500.pt`
- base AR 20k：`/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/checkpoints/step_20000.pt`

## 7. 下一步

1. 将状态 WM 换为图像/视觉 latent WM（DINO/SigLIP 特征 + object keypoints），验证 action-controllability 和多步误差。
2. 增加任务与扰动轴：抓放、开门、相机视角、物体布局、语言改写；多 seed。
3. 用 KL-to-base 或 LoRA 替代全量微调，降低对 base 行为的破坏；做恢复数据量/噪声强度/是否用 WM 的消融。
4. 把恢复数据生成从“仿真 + WM”推进到“纯 WM 想象/规划”，并评估真机迁移。

## 8. 下一步基础实验（本轮新增）

### 8.1 视觉 latent WM

目标：用图像 latent 替代 7D 状态，验证“图像 WM”是否可行。

- 编码器：冻结 DINOv2 ViT-L/14（`vit_large_patch14_reg4_dinov2.lvd142m`），LIBERO goal 全量 52,895 帧、双相机。
- 两种表征：
  1. 全局特征（2×1024），PCA 降到 64/128/256 维；
  2. 4×4 空间池化 token（2×16×1024），PCA 每相机 128 维。
- 动力学：输入当前 latent + proprio + action，预测下一帧 latent 增量；按 episode 划分 train/val，排除目标任务。
- 结果（验证集，特征增量 MSE；persistence 为“预测下一帧=当前帧”）：

| 表征 | 最优验证 MSE | persistence MSE | 相对提升 ΔR² |
|---|---:|---:|---:|
| 全局 2048 维 MLP | 0.337 | 0.235 | 负（比 persistence 差） |
| 全局 PCA 64 | 0.4256 | 0.4287 | 0.007 |
| 全局 PCA 128 | 0.2845 | 0.2897 | 0.018 |
| 全局 PCA 256 | 0.1820 | 0.1858 | 0.020 |
| 4×4 空间 PCA 256 | 0.6744 | 0.6827 | 0.012 |

- Action sensitivity（actual vs zero action 的预测差异）≈ 5.8e-4，很小。
- 目标 demo 上 1/2/4/8 步特征误差均大于 persistence；cosine 从 0.94 降到 0.57。
- 结论：**当前 DINO 全局/浅空间特征不是可用的视觉 WM**。特征被静态场景主导，动作/接触引起的可预测动态太弱。需要更对象中心/交互中心的视觉表征（object keypoints、patch-level motion、video WM），或直接用 G0.5 视觉 token 空间；单纯 DINO 特征 + MLP 不足以做规划。

### 8.2 跨扰动轴评测

主模型只训练了机器人初态扰动，检验它是否顺带获得其他鲁棒性。按 turn_on_the_stove 的 7 个 LIBERO-Plus 扰动类各抽 5 个任务（共 35 个）：

| 扰动类 | base AR 20k | 主模型（单 demo + WM 恢复） |
|---|---:|---:|
| Background Textures | 5/5 | 5/5 |
| Robot Initial States | 5/5 | 5/5 |
| Camera Viewpoints | 5/5 | 5/5 |
| Language Instructions | 3/5 | 3/5 |
| Sensor Noise | 4/5 | 4/5 |
| Objects Layout | 5/5 | 4/5 |
| Light Conditions | 5/5 | 5/5 |
| **合计** | **32/35 (91.4%)** | **31/35 (88.6%)** |

结论：主模型的提升**集中在机器人初态轴**（37/37 vs 27/37），没有带来普适的跨轴提升；在物体布局/噪声上略降，语言指令仍是共同短板（3/5）。这符合“WM 只恢复机器人状态”的设计，但也说明要成为通用鲁棒 VLA，还需要针对相机、物体、语言等轴的数据/训练。

### 8.3 第二任务余量检查

`put_the_cream_cheese_in_the_bowl` 的 47 个机器人初态扰动任务，base AR 20k 已 42/47（89.4%），余量太小，未继续做恢复训练；作为“任务选择”证据保留。

## 9. 总判断

- **能 work 的部分**：在机器人初态扰动这个轴上，单条 demo + WM 随机扰动恢复数据 + G0.5 AR 微调，能把 held-out 17 个任务从 13/17 提到 17/17，全部 37 个任务 37/37；状态 WM 是有效且便宜的局部动力学。
- **不能夸大的部分**：这是单任务、单扰动轴、单 seed、仿真结果；WM 是状态空间 + 仿真渲染，不是纯图像 WM；视觉 latent WM 基本失败；跨轴没有普适提升（31/35 vs base 32/35）；语言轴仍弱。
- **下一步优先级**：对象中心/交互中心的视觉 WM（而不是 DINO 全局特征）→ 跨轴混合恢复数据（相机/物体/语言）→ KL-to-base/LoRA 防漂移 → 多任务、多 seed、真机。

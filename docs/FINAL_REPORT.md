# 一条 demo → 扰动下的鲁棒 VLA

## 本地 G0.5 + 世界模型恢复数据实验报告

**版本**：1.2  
**日期**：2026-12-22  
**实验平台**：单张 NVIDIA RTX 4090（46 GB），G0.5 AR 2B，LIBERO / LIBERO-Plus  
**报告范围**：本地仿真验证，不含真机

---

## 摘要

本报告验证一个具体问题：**给定一条标称专家 demo，能否用学习到的世界模型（WM）生成扰动下的恢复数据，从而把一个自回归 VLA 微调成对扰动更鲁棒的控制策略。**

我们在 LIBERO 的 `turn on the stove` 任务上，用 LIBERO-Plus 的 37 个机器人初态扰动任务评测：

- base G0.5 AR 20k：27/37（73.0%）；17 个 held-out 任务 13/17（76.5%）；
- 只用一条 demo 微调：held-out 13/17（76.5%）；
- **一条 demo + 18 条 WM 生成的随机扰动恢复轨迹，微调 500 步：held-out 17/17（100%），全部 37 个任务 37/37（100%）。**

主模型没有用 17 个 held-out 任务的初始状态或轨迹；恢复数据来自 20 个训练任务的初始状态，加上 7 个机器人关节的 N(0, 0.06 rad) 高斯扰动，由状态 WM 的 MPC 控制器生成。

同时完成了以下边界/追加实验：

1. **视觉 latent WM（DINOv2）**：全局特征、PCA 特征、4×4 空间特征都只比 persistence 好 0.7–2.0% ΔR²，原始 2048 维 MLP 甚至比 persistence 更差。**朴素 DINO 视觉 WM 目前不可用。**
2. **跨扰动轴**：在 7 个扰动类各 5 个任务上，主模型 31/35（88.6%），base 32/35（91.4%）。提升集中在机器人初态轴；相机、光照、背景大致持平，语言仍是共同短板（3/5），物体布局上主模型 4/5（base 5/5）。

本版（1.2）追加第 9–10 节：V-JEPA 2.1 视频 clip 特征在域内实现了动作条件预测（ΔR² 0.217），但目标域迁移仍弱（1-step 0.066），未进入 latent MPC；AR/FM 同数据对照显示，调好学习率后 FM 同样达到 17/17，**AR 没有稳健优势**。第 10 节进一步训练完整 FM（39 条恢复、1000 步）并做 17/37/35/132 验证：FM 大幅超过 FM base，但 AR main 仍在 37 和 132 上更强。

**总体结论**：该方法在“单任务、机器人初态扰动”条件下是成立的，且效果很强；但它还不是通用鲁棒 VLA。真正的瓶颈是**视觉/对象中心的世界模型**和**跨轴数据**，不是当前的状态 WM 或 RL 算法。

---

## 1. 研究问题与边界

### 1.1 问题

给定：

- 一个预训练的自回归 VLA（G0.5 AR 2B）；
- 一条标称专家轨迹（一条 demo，80 帧）；
- 一个在大量非专家、同本体轨迹上训练的状态世界模型；

训练一个策略，使其在机器人初始状态偏离标称 demo 时仍能完成任务。

### 1.2 为什么选这个设定

- 单条 demo 的模仿学习在分布偏移下容易出现协变量偏移；
- 真机 RL 昂贵，而单纯用 BC 无法覆盖扰动后的状态；
- 如果 WM 能作为廉价的局部动力学，在 WM 中生成“从扰动初态恢复到标称轨迹”的数据，就可以用监督微调的方式把恢复能力写进 VLA；
- 这回避了“在 WM 里做完整想象 RL”的观测接口问题：**恢复动作由 WM 控制器生成，VLA 只做监督学习**。

### 1.3 边界

- 单任务：`libero_goal` 的 `turn on the stove`；
- 单扰动轴：LIBERO-Plus Robot Initial States；
- 单 seed、仿真、无真机；
- WM 是 7 维状态模型，不是图像 WM；
- 恢复数据生成时使用仿真器渲染图像并验证任务成功；动作标签来自 WM 控制器。**这是 hybrid WM + renderer 的原型。**

---

## 2. 方法

### 2.1 总体流程

```text
                    ┌──────────────────────────────┐
1 条标称 demo ─────>│    state world model (7D)    │
(80 frames)         │  (EE pos + axis-angle + grip)│
                    └──────────────┬───────────────┘
                                   │ MPC + demo action prior
20 个训练任务的初始状态 ───────────┤
+ N(0, 0.06 rad) 关节扰动          ▼
                          18 条恢复轨迹
                                   │
1 条 demo + 18 条恢复轨迹 ─────────┴──> G0.5 AR 2B fine-tune 500 steps
                                                │
                                                ▼
                                        held-out 17 任务评测
```

### 2.2 策略：G0.5 AR

- 模型：G0.5，Qwen3.5-2B 单流自回归 VLA；
- 动作：27 维统一动作空间，R1-Lite 上使用头 + 双腕相机、6 帧历史；
- 本次评测：LIBERO AR-only checkpoint，动作 chunk 32，执行步长 10；
- 训练：从 20k 步 LIBERO AR checkpoint 继续微调 500 步，batch 8，AdamW8bit，lr 1e-5，bf16，峰值显存 37.42 GB。

### 2.3 状态世界模型

为在单卡上先验证机制，本轮使用**结构化状态 WM**：

- 状态：7 维，EE 位置（3）+ 轴角（3）+ 夹爪（1）；
- 动作：7 维；
- 训练数据：其他 9 个 LIBERO goal 任务的 48,058 条转移，排除目标 `turn on the stove`；
- 结构：3 层 residual MLP（256 hidden），输入当前状态 + 动作，预测状态增量；
- 验证：1 步归一化 MSE ≈ 8.9e-4；在目标 demo 上 1 / 2 / 4 / 8 步状态误差约为 0.014 / 0.028 / 0.054 / 0.099。

![State WM multi-step error](../results/figures/fig5_wm_error.png)

### 2.4 WM 恢复控制器

给定当前状态 s 和参考 demo 状态序列 s*：

1. **恢复阶段**：目标 s*_0；用 WM 做短视界 MPC（H=3，20 次 Adam 迭代），动作先验为 demo 动作；目标是最小化预测状态与 demo 起始状态的加权距离；
2. **跟踪阶段**：对每个 demo 时间步，用 MPC 跟踪 s*_{t+1..t+3}，动作先验为 demo 动作；只执行第一步；
3. 控制器只使用 7 维状态和动作，不使用图像；图像由仿真器渲染后交给 VLA。

### 2.5 随机扰动恢复数据

- 从 20 个训练任务中随机选任务，读取其初始状态；
- 在 7 个机器人关节上加入 N(0, 0.06 rad) 扰动；
- 重置环境、放置 10 步、调用 WM 控制器恢复并跟踪 demo；
- 30 次随机扰动，WM 控制器成功 22 次；18 条成功轨迹写入 LeRobot 单集数据集（其余为写入/完整性问题，已剔除）；
- 训练集：1 条标称 demo（80 帧）+ 18 条恢复轨迹，共 1,607 个样本；
- 训练/测试任务划分：随机 20 个训练任务与 17 个 held-out 任务（seed 0）。

### 2.6 G0.5 微调

- 数据配置：`configs/data/one_demo_random.yaml`，19 个 dataset 目录（1 条标称 demo + 18 条恢复）；
- 500 步，batch 8，lr 1e-5，AdamW8bit，bf16；
- 训练日志：19 dirs / 1,607 samples；峰值 37.42 GB；约 16 分钟；最终 CE ≈ 0.74；
- 最终权重：`onedemo_random_all_500/step_500.pt`。

![Training loss](../results/figures/fig4_train_loss.png)

---

## 3. 实验协议

- 评测基准：LIBERO-Plus，`turn on the stove` 的 Robot Initial States 类别，共 37 个任务变体；
- 每个任务一个官方初始状态；10 步 settle；`action_steps=10`；AR path enabled，FM disabled；
- 评测服务器加载 946/946 参数；
- 统计：每个任务 1 个 episode；报告成功数/总数；
- held-out 17 个任务不参与恢复数据生成，也不参与选择；
- 跨轴评测：在 7 个扰动类各抽 5 个任务（共 35 个；Background 11、Light 21 全取，其余随机 5 个，seed 7）。

---

## 4. 结果

### 4.1 主结果

![Main results](../results/figures/fig1_main_results.png)

| 模型 | 测试集 | 成功 |
|---|---|---:|
| base G0.5 AR 20k | 37 个机器人初态扰动任务 | 27 / 37（73.0%） |
| base G0.5 AR 20k | 17 个 held-out | 13 / 17（76.5%） |
| 单 demo 微调 500 步 | 17 个 held-out | 13 / 17（76.5%） |
| **单 demo + WM 恢复数据 500 步** | **17 个 held-out** | **17 / 17（100%）** |
| **同一模型** | **全部 37 个任务** | **37 / 37（100%）** |

- 全部 37 个任务包含 20 个训练任务，因此 **17/17 held-out 是更诚实的泛化指标**；37/37 说明模型也能覆盖训练任务的初态。
- base 在 37 个任务上失败的任务为：579、585、586、593、600、601、603、605、606、613。
- 单 demo 微调后 13/17 的失败集与 base 不同（base held-out 失败 586、600、601、603；单 demo 失败 578、581、584、596），说明单条 demo 的微调会造成行为漂移，净收益为 0。
- 主模型在 17 个 held-out 上全部成功。

### 4.2 为什么单 demo 基线没有提升

单条 demo 微调 500 步后，训练 CE 降到约 1e-4，明显过拟合到这一条轨迹。它在部分 base 失败的任务上变好，但在另外一些 base 成功的任务上变差，净成功数不变。这一现象正是引入 WM 恢复数据的动机：**用扰动恢复轨迹覆盖单条 demo 没有覆盖的初始状态。**

### 4.3 跨扰动轴

![Cross-axis](../results/figures/fig2_cross_axis.png)

| 扰动类 | base AR 20k | 主模型（单 demo + WM 恢复） |
|---|---:|---:|
| Background Textures | 5/5 | 5/5 |
| Robot Initial States | 5/5 | 5/5 |
| Camera Viewpoints | 5/5 | 5/5 |
| Language Instructions | 3/5 | 3/5 |
| Sensor Noise | 4/5 | 4/5 |
| Objects Layout | 5/5 | 4/5 |
| Light Conditions | 5/5 | 5/5 |
| **合计** | **32/35（91.4%）** | **31/35（88.6%）** |

结论：主模型的提升集中在机器人初态轴；没有带来普适的跨轴提升。语言指令两边都是 3/5；物体布局主模型少 1 个。说明“WM 恢复机器人状态”并不能自动解决相机、物体、语言扰动，这些需要各自的数据或模型能力。

### 4.4 第二任务余量检查

`put_the_cream_cheese_in_the_bowl` 的 47 个机器人初态扰动任务，base 已 42/47（89.4%），余量太小，不适合作为第二个任务对照；未继续做恢复训练。

### 4.5 视觉 latent WM：负结果

目标：用图像 latent 替代 7D 状态，验证“图像 WM”是否可行。

- 编码器：冻结 DINOv2 ViT-L/14（`vit_large_patch14_reg4_dinov2.lvd142m`）；
- 数据：LIBERO goal 全量 52,895 帧，双相机；
- 表征：
  1. 全局特征（2×1024），PCA 到 64/128/256 维；
  2. 4×4 空间池化 token（2×16×1024），每相机 PCA 128 维；
- 动力学：当前 latent + proprio + action → 下一帧 latent 增量；按 episode 划分 train/val，排除目标任务。

| 表征 | 最优验证 MSE | persistence MSE | ΔR² |
|---|---:|---:|---:|
| 全局 2048 维 MLP | 0.337 | 0.235 | 负（更差） |
| 全局 PCA 64 | 0.4256 | 0.4287 | 0.0072 |
| 全局 PCA 128 | 0.2845 | 0.2897 | 0.0182 |
| 全局 PCA 256 | 0.1820 | 0.1858 | 0.0202 |
| 4×4 空间 PCA 256 | 0.6744 | 0.6827 | 0.0121 |

- Action sensitivity（actual vs zero action 的预测差异）≈ 5.8e-4；
- 在目标 demo 上，全局 PCA256 的 1 / 8 步特征误差为 0.311 / 1.360，均大于 persistence 的 0.236 / 0.788；cosine 从 0.84 降到 0.42；
- **结论**：DINO 全局/浅空间特征被静态场景主导，动作与接触引起的可预测动态太弱；这种视觉 WM 不适合用于规划或作为恢复奖励。需要对象中心/交互中心的表征（object keypoints、patch-level motion、video WM），或使用 G0.5 自己的视觉 token 空间。

![Visual WM](../results/figures/fig3_visual_wm.png)

---

## 5. 分析

### 5.1 为什么状态 WM 恢复数据有效

- 任务的成功关键在于把机械臂从扰动初态带回 demo 的接触前轨迹；这是 7 维 EE/夹爪状态的局部控制问题，状态 WM 足以建模；
- 扰动初态来自训练任务的真实 LIBERO-Plus 变体加噪声，覆盖了评测所用的初态分布；
- 用 WM 而不是仿真做动作优化，可以对任意扰动初态快速生成恢复轨迹；仿真只负责渲染和验证；
- 恢复轨迹让 VLA 看到了“偏离 demo 后如何回来”的视觉-动作对，弥补了单条 demo 只覆盖标称轨迹的不足。

### 5.2 为什么视觉 WM 失败

- DINO 特征是高层语义/静态场景特征，对机械臂姿态、物体接触等任务相关变化的敏感度远低于对背景的敏感度；
- 全局平均进一步抹掉了空间位置，4×4 池化仍不足以保留接触区域；
- 动作对像素的影响相对场景外观太小，模型很容易退化为“预测当前帧”；
- 训练集是 48k 条不同任务、不同阶段的转移，动态异质性高，单一 MLP 难以拟合；
- 需要更强的归纳偏置：object-centric state、patch-level dynamics、视频生成模型，或直接在 G0.5 的视觉 token 空间做预测。

### 5.3 为什么跨轴没有提升

- WM 控制器只建模机器人本体状态，不知道相机视角、语言改写、物体布局变化；
- 恢复数据全部是机器人初态扰动，分布上没有覆盖其他轴；
- 语言轴本身是 base 的短板，少量机器人轨迹微调无法改善；
- 因此主模型在跨轴上与 base 持平或略降，是合理的。

### 5.4 局限

1. **单任务、单扰动轴、单 seed**；37/37 是局部强结果，不是通用结论；
2. 状态 WM + 仿真渲染，不是纯图像 WM；
3. 恢复数据的动作标签来自 WM 控制器，图像来自仿真器；真机部署仍需图像 WM 或真实渲染；
4. 全量微调 500 步可能改变 base 行为；本次没有 KL-to-base / LoRA 对照；
5. 视觉 WM 负结果说明“图像 WM”仍是未完成项；
6. 没有真机实验；LIBERO-Plus 的语言指令扰动仍然很难。

---

## 6. 产物与路径

### 6.1 权重（已迁移到 /mnt/data）

| 产物 | 路径 | 说明 |
|---|---|---|
| 主模型 | `/mnt/data/wm_robust_vla_weights/onedemo_random_all_500/step_500.pt` | 17/17 held-out，37/37 全部 |
| 主模型 sha256 | `4fd83b0253c43822f650fc068492d80fec211c37866ab940efc294481fc4dbbb` | |
| 单 demo 基线 | `/mnt/data/wm_robust_vla_weights/onedemo_stove_500/step_500.pt` | 13/17 held-out |
| base AR 20k | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/checkpoints/step_20000.pt` | 27/37 全部 |
| 视觉 WM（负结果） | `/mnt/data/wm_robust_vla_weights/visual_wm*.pt` | DINO 特征 |
| 追加：V-JEPA / FM | `/mnt/data/wm_robust_vla_weights/{vjepa2_1,fm_*}/` | 见第 9 节与附录 C |

### 6.2 代码与数据

- 实验根目录：`/root/workspace/wm_robust_vla/`
- 完整报告：`/root/workspace/wm_robust_vla/docs/FINAL_REPORT.md`（本文）
- 汇总 JSON：`/root/workspace/wm_robust_vla/results/results_summary.json`
- 图：`/root/workspace/wm_robust_vla/results/figures/`
- 状态 WM 训练：`run/train_wm_state7_fast.py`
- WM 控制器：`run/wm_recover_test.py`
- 随机恢复数据生成：`run/gen_random_recovery.py`
- 写 LeRobot 单集数据：`tools/write_random_single.py`
- 视觉特征提取：`tools/extract_visual_feats.py`、`tools/extract_visual_feats_spatial.py`
- 视觉 WM：`run/train_visual_wm.py`、`run/train_visual_wm_pca.py`、`run/train_visual_wm_spatial.py`
- 评测：`scripts/run_eval.sh`
- 训练数据配置：`/root/workspace/GalaxeaVLA/configs/data/one_demo_random.yaml`、`one_demo_random_full.yaml`
- 随机恢复数据：`data/random_recovery/`、`data/random_rots/`
- 视觉特征：`/mnt/data/wm_robust_vla_data/visual_feats_goal.npz`、`visual_feats_spatial_goal.npz`

### 6.3 评测结果目录

- 主模型 held-out：`results/eval_plus_goal37/random_all_eval17/`
- 主模型全部 37：`results/eval_plus_goal37/random_all_eval37/`
- 单 demo held-out：`results/eval_plus_goal37/onedemo_500_eval17/`
- base 全部 37：`results/eval_plus_goal37/base_ar20k/`
- 跨轴 base：`results/eval_plus_goal37/base_axis35/`
- 跨轴主模型：`results/eval_plus_goal37/random_all_axis35/`

---

## 7. 复现步骤

环境：`/root/workspace/GalaxeaVLA/.venv`（Python 3.10 / torch 2.7.1+cu128 / transformers 4.57.1），`/root/workspace/GalaxeaVLA/.env` 中提供 NPP 库路径；LIBERO-Plus 客户端使用 `/root/workspace/LIBERO-plus/.venv`。

### 7.1 训练状态 WM

```bash
cd /root/workspace/GalaxeaVLA
.venv/bin/python /root/workspace/wm_robust_vla/run/train_wm_state7_fast.py
# 输出 /mnt/data/wm_robust_vla_weights/wm_state.pt
```

### 7.2 生成随机扰动恢复轨迹

```bash
cd /root/workspace/LIBERO-plus
LIBERO_CONFIG_PATH=/root/workspace/wm_robust_vla/configs/libero_plus_config \
MUJOCO_GL=egl .venv/bin/python /root/workspace/wm_robust_vla/run/gen_random_recovery.py --n 30 --noise 0.06
```

### 7.3 写 LeRobot 数据集

```bash
cd /root/workspace/GalaxeaVLA
.venv/bin/python /root/workspace/wm_robust_vla/tools/write_random_single.py
# 输出 /root/workspace/wm_robust_vla/data/random_rots/ep_rand_*
```

### 7.4 微调 G0.5

```bash
cd /root/workspace/GalaxeaVLA
source .venv/bin/activate
CKPT=/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/checkpoints/step_20000.pt
G05_OUTPUT_DIR=/root/workspace/wm_robust_vla/logs/runs G05_OPEN_LOOP=0 EXP_NAME=onedemo_random_all_500 \
bash scripts/run/finetune.sh 1 libero_g05_ar_bs8_8bit_4090 \
  --dataset configs/data/one_demo_random.yaml \
  ++model.max_steps=500 ++model.batch_size=8 ++model.pretrained_ckpt=$CKPT
```

注意：**不要加 `--max_datasets 1`**，否则会把 19 个数据目录截断成 1 个（见附录 B）。

### 7.5 评测

```bash
cd /root/workspace/wm_robust_vla
bash scripts/run_eval.sh \
  /root/workspace/wm_robust_vla/logs/runs/libero_g05_ar_bs8_8bit_4090/onedemo_random_all_500/checkpoints/step_500.pt \
  /root/workspace/wm_robust_vla/results/eval_plus_goal37/random_all_eval17 12609 random_all \
  /root/workspace/wm_robust_vla/configs/eval_sets/selection_eval17.json
```

如果 checkpoint 的 `effective_config.json` / `.hydra/config.yaml` 中 `hf_processor_path`、`ckpt_dir` 仍是相对路径，先运行：

```bash
.venv/bin/python /root/workspace/wm_robust_vla/tools/patch_run_config.py <run_dir>
```

---

## 8. 结论与下一步

### 8.1 结论

**在“单任务、机器人初态扰动”的条件下，状态 WM 恢复数据增强是有效的**：一条 demo + 18 条 WM 恢复轨迹，使 G0.5 在 17 个 held-out 任务上从 13/17 提升到 17/17，在全部 37 个任务上从 27/37 提升到 37/37。单条 demo 微调本身只能造成行为漂移，净收益为 0；恢复数据补上了扰动状态下的监督。

但必须明确：**这不是通用鲁棒 VLA 的证明**。跨轴没有提升（31/35 vs base 32/35），DINO 视觉 WM 是负结果，V-JEPA 2.1 只在域内有效（第 9 节），真机未验证，且只有单任务/单 seed。第 9 节的 AR/FM 对照还表明，同样的恢复数据也能把 FM 推到 17/17；因此 AR 的 17/17 不能解释为 AR 相对 FM 的优势。

### 8.2 下一步优先级

1. **视觉 WM**：DINOv2 失败；V-JEPA 2.1 视频 clip 域内动作敏感，但目标任务零样本迁移仍弱。下一步做目标域适配（LoRA / predictor fine-tune）、V-JEPA 2-AC，或 object keypoints/patch-level motion；以“动作是否可预测、超过 persistence 多少”为硬指标。
2. **跨轴混合数据**：机器人初态之外，加入相机视角、物体布局、语言改写的恢复/增强数据；否则只能得到单轴 specialist。
3. **防漂移训练**：KL-to-base、LoRA、低 LR；用 held-out 多任务评估 base 能力是否遗忘。
4. **多任务、多 seed、真机**：至少 3 个任务、3 个 seed、真实 R1-Lite/R1-Pro 评测，才能支撑“鲁棒 VLA”的结论。
5. **纯 WM 仿真**：把恢复数据生成从“WM + 仿真渲染”推进到“WM 想象”，验证视觉 WM 的可用性。

---

## 9. 追加实验：V-JEPA 2.1 与 AR / FM 对照

> 本节是 2026-12-22 的追加实验；主结果仍以第 4 节为准。它回答两个问题：**(1) 冻结 V-JEPA 2.1 能否替代 DINOv2 作为视觉世界模型？(2) 这个方法能否体现 AR 相对 FM 的优势？**

### 9.1 V-JEPA 2.1 设置

- 模型：V-JEPA 2.1 ViT-B/384，encoder 86.8M，官方权重冻结。选 ViT-B 是为了在单张 4090 上完成诊断；ViT-L/1B 版本留作后续。
- 数据：LIBERO goal 的 52,895 帧、433 episodes、10 个任务，双相机。
- 两种冻结特征：
  1. **图像分支**：T=1，每帧 384，输出全局 768 维 + 4×4 空间 token，对应 20 fps 单帧；
  2. **视频分支**：每个 clip 8 帧、4 fps（1.75 s 窗口），取最后 temporal token，输出全局 768 维 + 4×4 空间；共 18,986 个 clip endpoint。
- 为什么必须看视频分支：20 fps 单帧在 0.05 s 内的视觉变化太小，动作条件几乎无法从单帧特征里学出；V-JEPA 的时序预训练只有用 clip 才能发挥作用。
- 状态探针：ridge 线性回归，输入冻结特征，预测 8 维 proprio；训练任务 0–8，目标 task 9 完全 held-out。
- 动作条件 predictor：当前 latent + proprio + 未来 10 步 action（10×7）→ 0.5 s 后 latent 增量；PCA256、训练集标准化、2 层 MLP、6000 步。帧级 H=1 用 48,058 transitions；图像分支 H=10 用 8,923；clip 分支 H=10 用 16,821。DINOv2 用完全相同的 episode split 和协议重跑。

### 9.2 状态探针

| 冻结特征 | 维度 | 非目标 val R² | target task R² |
|---|---:|---:|---:|
| DINOv2 图像（全局） | 2048 | 0.716 | −0.028 |
| V-JEPA 2.1 图像（全局） | 1536 | 0.863 | −0.346 |
| DINOv2 4×4 空间 | 256 | 0.745 | −1.051 |
| V-JEPA 2.1 4×4 空间 | 256 | 0.817 | −1.606 |
| V-JEPA 2.1 视频 clip（全局） | 1536 | 0.798 | −8.715 |

- 域内：V-JEPA 图像特征的状态解码明显优于 DINOv2（0.863 vs 0.716），clip 特征也有 0.798。
- 目标域：所有特征在 task 9 上都是负 R²。也就是说，特征能"看到"机器人状态，但**不能零样本迁移到未见任务**；这并不矛盾。
- 目标域负 R² 的部分原因是 task 9 的末端位置分布超出训练任务范围（task 9 的 x 均值 −0.34，训练任务约 −0.18 ~ 0.02）；同时也说明视觉特征没有学到跨任务的位姿不变性。

### 9.3 动作条件预测

| 特征 / 预测时域 | ΔR² | zero-action ΔR² | target demo 1-step ΔR² |
|---|---:|---:|---:|
| DINOv2 单帧 / 0.05 s | 0.039 | 0.047 | 0.010 |
| V-JEPA 单帧 / 0.05 s | 0.044 | 0.049 | 0.024 |
| DINOv2 单帧 / 0.5 s | 0.141 | 0.162 | 0.144 |
| V-JEPA 单帧 / 0.5 s | 0.115 | 0.125 | 0.090 |
| DINOv2 clip 均值 / 0.5 s | −0.103 | −0.130 | — |
| **V-JEPA clip 全局 / 0.5 s** | **0.217** | **0.180** | **0.066** |
| V-JEPA clip 空间 / 0.5 s | 0.208 | 0.172 | 0.052 |

- "zero-action" 是把未来 10 步动作替换成训练均值后的 ΔR²；actual 高于 zero 才说明动作有正贡献。
- 单帧（0.05 s 或 0.5 s）的实际动作都**降低**预测精度：动作信号在单帧视觉变化里太弱，模型更依赖视觉 persistence。
- 只有 0.5 s 的 clip 特征同时满足"ΔR² > 0"且"动作有正贡献"；V-JEPA clip 的 0.217 高于 DINOv2 单帧的 0.141，zero-action 0.180 说明动作确实带来约 0.037 的 ΔR²。
- DINOv2 clip 均值是负的：把 8 帧特征做时间平均会抹掉位姿/接触细节，而 V-JEPA 的最后 temporal token 保留了这些信息。
- 但目标 demo 上 V-JEPA clip 只有 0.066（2 步 0.048），远低于域内 0.217；target task 状态探针也是负数。**目标域泛化不过 gate。**

**Gate 结论**：V-JEPA 2.1 可以在**域内**做短时动作条件视觉动力学，但零样本目标域迁移太弱，因此没有继续做 latent MPC。这是"按 gate 停止"，不是声称闭环成功。下一步应是目标 demo 适配（LoRA / predictor fine-tune）或 V-JEPA 2-AC；当前不建议用 V-JEPA 替换状态 WM。

![V-JEPA 2.1 results](../results/figures/fig6_vjepa.png)

### 9.4 AR / FM 对照

同一批 19 个数据集（1,607 samples）、500 步、batch 8、单张 4090。AR 从 20k AR checkpoint 继续，FM 从 20k FM checkpoint 继续。

**训练成本**：AR 500 步 17m22s、峰值 37.42 GiB；FM 500 步 6–7.5min、峰值 36.56 GiB。FM 需要开启 `checkpoint_action_expert=true`，否则 46GB 4090 会 OOM；开启后可以完整全参数微调，且比 AR 更快。因此"AR 更容易在本地微调"也不成立。

| 初始化 | Base 20k | +1 demo | +1 demo + WM recovery |
|---|---:|---:|---:|
| AR（lr 1e-5） | 13/17 | 13/17 | **17/17** |
| FM（lr 1e-5） | 14/17 | 9/17 | 16/17 |
| FM（lr 1e-6） | 14/17 | 15/17 | **17/17** |

- 在默认 lr 1e-5 下，AR 看起来很占优：one-demo 13 vs FM 9，recovery 17 vs FM 16。
- 但把 FM 的学习率调到 1e-6 后，FM one-demo 从 9 回到 15（高于 AR 的 13），recovery 也从 16 到 17，与 AR 打平。**AR 的"one-demo 稳定性"优势是学习率敏感的表象，不是稳健的架构优势。**
- 基线和总体能力上 FM 更强：held-out 14/17 vs AR 13/17；LIBERO-400 base 388/400（97.0%）vs AR 382/400（95.5%）。训练速度 FM 也更快。
- 统计上：n=17；AR recovery 17 vs FM recovery 16 只差 1 个任务（596），McNemar exact p=1.0；AR one-demo 13 vs FM one-demo 9 的 discordant 为 6 vs 2，p=0.289。单 seed 下都不显著。
- **结论：当前方法不能稳健地体现 AR 相对 FM 的优势；同一套 WM 恢复数据对 FM 同样有效。** 如果论文要讲"AR 优势"，目前的成功率证据不支持；需要换到 AR 独占的能力上，例如动作 token 似然/不确定性用于失败检测、候选动作重排、或与 WM 的 test-time search 结合。

![AR vs FM](../results/figures/fig7_ar_fm.png)

### 9.5 追加结论

1. **V-JEPA 2.1 的答案是有条件的"可以"**：视频 clip + 动作条件 predictor 在域内是有效的短时视觉世界模型（ΔR² 0.217，动作有益）；但零样本目标域迁移弱（0.066），暂不能替代状态 WM，因此没有进入 latent MPC。目标域适配/LoRA/2-AC 是下一步。
2. **AR 优势的答案是否定的**：在这套数据与预算下，调好学习率的 FM 同样达到 17/17，base FM 更强、one-demo 更好、训练更快。AR 主结果 17/17 仍然成立，但它是"WM 恢复数据"的效果，不是 AR 架构的效果。
3. 因此主报告的结论应继续聚焦在 **policy-agnostic 的 WM 恢复数据**，而不是 AR 专属优势。如果必须树 AR 的故事，需要额外做 AR 特有的 likelihood / uncertainty / search 实验；仅靠当前成功率，证据不够。

---


## 10. FM 完整模型与扩展验证（v1.2）

> 第 9 节说明 AR/FM 没有稳健的架构优势；本版按"继续使用 FM"的方向，把 FM 做成完整模型并扩大验证。结论是：**完整 FM 明显强于 FM base，但 AR main 在更大范围验证上仍更强，FM 只在跨轴 35 上略胜。**

### 10.1 数据：从 21 条到 39 条，覆盖 18/20 个训练任务

- 第 9 节的 21 条恢复轨迹只覆盖 7/20 个训练任务；FM+21 在任务 613 上失败，而 613 没有恢复数据。
- 本版对 20 个训练任务逐个生成恢复轨迹（每任务最多 3 次尝试），新增 **18 条**成功轨迹；611、606 三次均失败，未覆盖。
- 合并后：1 条 demo + 21 条随机恢复 + 18 条覆盖恢复 = **40 个 dataset dirs、3,497 samples**；覆盖 18/20 个训练任务，包含 613。
- 训练配置：`configs/data/one_demo_random_full.yaml`。

### 10.2 训练：全参数 FM + 更长步数

- 模型：G0.5 FM 2B，**全参数**继续训练（不是 LoRA/冻结）；`checkpoint_action_expert=true`。
- 500 步、batch 8、lr 1e-6、单张 4090：FM+21 三个 seed（7/8/9），用于看 held-out 方差。
- 完整模型：39 条恢复、**1000 步**、batch 8、lr 1e-6、seed 7；峰值 36.56 GiB，训练约 25 分钟，3,497 samples 约 2.3 epochs。
- 21 条数据（1,869 samples）的 seed 结果：**17/17、17/17、16/17**（seed 9 失败任务 601）；pooled 50/51（98.0%）。

### 10.3 验证结果

| 模型 | held-out 17 | 全部 37 | 跨轴 35 | unseen 132 |
|---|---:|---:|---:|---:|
| FM base 20k | 14/17 | 31/37 | 30/35 | 96/132 |
| FM+21 seed 7 | 17/17 | 36/37 | 30/35 | — |
| FM+21 seed 8 | 17/17 | — | — | — |
| FM+21 seed 9 | 16/17 | — | — | — |
| **FM full 39（1000 步）** | **17/17** | **36/37** | **32/35** | **108/132** |
| AR main（第 4 节） | 17/17 | 37/37 | 31/35 | 118/132 |

- FM full 39 相比 FM base：17 从 14→17，全部 37 从 31→36，跨轴 35 从 30→32，unseen 132 从 96→108。
- 但 **AR main 仍然在 37（37 vs 36）和 unseen 132（118 vs 108）上更强**；FM full 39 只在跨轴 35 上以 32 vs 31 略胜。
- **任务 613 仍然失败**，即使加入 613 的恢复数据、训练到 1000 步也没有修好；说明不是数据缺失一个单点问题，可能是 FM 在该任务的视觉/动作模式上存在系统性偏差。
- 21 条 seed 方差存在（17/17、17/17、16/17），所以单 seed 的 17/17 不能当作稳定上界；3 seed 平均 16.67/17。

![FM full model validation](../results/figures/fig8_fm_full_validation.png)

### 10.4 unseen 132 的分类拆解

unseen 132 是从 `selection_stove_axis175`（157 个任务）里去掉全部 37 个已知训练/held-out 任务后的 **132 个非机器人初态扰动任务**（相机、语言、光照、物体布局、传感器噪声、背景）。

| 类别 | FM base | FM full 39 | AR main |
|---|---:|---:|---:|
| Background Textures | 11/11 | 11/11 | 11/11 |
| Camera Viewpoints | 25/25 | 25/25 | 25/25 |
| Language Instructions | 10/25 | 14/25 | 16/25 |
| Light Conditions | 21/21 | 21/21 | 21/21 |
| Objects Layout | 24/25 | 24/25 | 23/25 |
| Sensor Noise | 5/25 | 13/25 | 22/25 |

- FM 的短板集中在 **传感器噪声（13/25）** 和 **语言（14/25）**；AR main 分别是 22/25 和 16/25。
- 相机、光照、背景已经饱和；FM 提升最大的类别是传感器噪声（5→13），但仍明显低于 AR（22）。
- 这说明当前 FM 的 WM 恢复数据主要补"机器人初态"，对视觉噪声/语言轴的泛化仍弱；与第 9 节 AR/FM 对照一致。

### 10.5 结论与建议

1. **FM 完整模型已经训练完成**：39 条恢复、18/20 个训练任务覆盖、1000 步全参数；它在 held-out 17 / 37 / 35 / 132 上分别是 17/17、36/37、32/35、108/132。
2. **FM 相对 FM base 有大幅提升，但不能宣称 FM 优于 AR**：AR main 在 37（37 vs 36）和 132（118 vs 108）上仍更强；FM 只在跨轴 35 上略胜。
3. **如果项目选择继续用 FM**，理由应该是架构/后续 RL/连续动作等非当前成功率因素；若目标是最大化跨轴鲁棒性，当前证据更支持 AR main，或需要给 FM 补语言/传感器噪声轴的恢复数据。
4. 下一步优先级：给 FM 增加**传感器噪声 / 语言 / 物体布局**轴的恢复或增强数据；补 611/606 两个任务的恢复；再评估 FM full 39 的 3-seed 稳定性；同时保留 AR main 作为强 baseline。

---


## 附录 A：详细指标

### A.1 状态 WM

- 训练转移：48,058；train 38,019 / val 10,039；
- 验证 MSE：≈ 8.9e-4（归一化状态）；
- 目标 demo 多步误差（欧氏，7 维，未加权）：1 / 2 / 4 / 8 步 = 0.0141 / 0.0279 / 0.0541 / 0.0994；
- 动作空间：7 维；状态：7 维。

### A.2 G0.5 微调

- 初始化：AR 20k checkpoint；
- 500 步，batch 8，lr 1e-5，AdamW8bit，bf16；
- 数据：19 dirs（1 条 demo + 18 条恢复），1,607 samples；
- 峰值显存：37.42 GB；
- 训练时间：约 16 分钟；
- 最终 CE：0.7398；
- 主模型权重 sha256：`4fd83b0253c43822f650fc068492d80fec211c37866ab940efc294481fc4dbbb`。

### A.3 评测结果

- 主模型 held-out 17：17/17；全部 37：37/37；
- base held-out 17：13/17；全部 37：27/37；
- 单 demo held-out 17：13/17；
- 跨轴 base：32/35；跨轴主模型：31/35；
- 第二任务 cream-cheese base：42/47（89.4%）。

### A.4 视觉 WM

| 模型 | 验证 MSE | persistence | ΔR² | 备注 |
|---|---:|---:|---:|---|
| 全局 2048 MLP | 0.337 | 0.235 | 负 | 比 persistence 差 |
| 全局 PCA64 | 0.4256 | 0.4287 | 0.0072 | |
| 全局 PCA128 | 0.2845 | 0.2897 | 0.0182 | |
| 全局 PCA256 | 0.1820 | 0.1858 | 0.0202 | |
| 4×4 空间 PCA256 | 0.6744 | 0.6827 | 0.0121 | |
| Action sensitivity | — | — | — | ≈ 5.8e-4 |

---

## 附录 B：数据卫生与作废运行

在早期实验中，`scripts/run/finetune.sh` 的 `--max_datasets 1` 会把配置中的多个 dataset 目录截断为 1 个。两次“恢复数据”训练因此在日志中显示 `1 dirs / 80 samples`，实际只训练了标称 demo，不是恢复数据。它们的结果（包括曾经得到的 14/17 权重插值）已作废并从权重目录删除，不计入本报告。

最终主模型日志明确为 `19 dirs / 1,607 samples`；恢复数据中一个写了一半的目录 `ep_rand_024` 已删除；一个未使用但写入失败的 `recovery_lerobot` 合并数据集也已删除。当前保留的权重只有主模型和单 demo 基线。

---

## 附录 C：代码/文件清单

仓库已按 `repo-layout` 规范整理；根目录只保留 README 与角色目录。完整导航见根目录 `README.md`。

```text
/root/workspace/wm_robust_vla/
├── README.md
├── configs/
│   ├── eval_sets/selection*.json     评测任务集
│   └── libero_plus_config/config.yaml
├── docs/
│   ├── FINAL_REPORT.md              本报告
│   ├── REPORT_MAIN.md               FM 主报告
│   ├── JEPA_RSSM_VLA_REPORT.md      JEPA/RSSM 报告
│   ├── papers/                       PEAR / Datum-4B 参考材料
│   └── archive/
├── run/                             训练 / 评测 / 数据生成入口
│   ├── train_wm_state7_fast.py      状态 WM 训练
│   ├── wm_recover_test.py           WM MPC 控制器
│   ├── gen_random_recovery.py       随机扰动恢复数据生成
│   ├── train_visual_wm*.py          视觉 WM
│   └── train_*.py / eval_*.py       VLA / JEPA / Yuheng 实验入口
├── tools/                           分析、绘图、转换
│   ├── write_random_single.py       写单集 LeRobot 数据
│   ├── extract_*.py                 视觉 / V-JEPA / Yuheng 特征
│   ├── analyze_vjepa*.py            latent 探针与预测器
│   ├── build_*report.py             报告生成
│   └── make_*figure*.py             图表生成
├── scripts/
│   ├── run_eval.sh
│   └── run_eval_save_obs.sh
├── src/vjepa2_code/                 V-JEPA 2-AC 代码
├── logs/                            73 个 .log；runs -> /mnt/data/wm_robust_vla_runs
├── results/
│   ├── results_summary.json
│   ├── figures/
│   └── eval_plus_goal37/
├── data/                            demo_stove.npz + 五个数据集软链
└── .gitignore
```

大文件按存储约定放在 `/mnt/data`：

```text
/mnt/data/wm_robust_vla_weights/
├── onedemo_random_all_500/step_500.pt   主模型（11 GB）
├── onedemo_stove_500/step_500.pt        单 demo 基线（11 GB）
├── visual_wm*.pt                        视觉 WM（负结果，小文件）
├── vjepa2_1/vjepa2_1_vitb_384.pt        V-JEPA 2.1 ViT-B/384（1.6 GB）
├── fm_recovery_500/step_500.pt          FM + 恢复数据（lr 1e-5）
├── fm_recovery_500_lr1e6/step_500.pt    FM + 恢复数据（lr 1e-6）
├── fm_onedemo_500/step_500.pt           FM 单 demo（lr 1e-5）
├── fm_onedemo_500_lr1e6/step_500.pt     FM 单 demo（lr 1e-6）
├── fm21_seed7_500_lr1e6/step_500.pt     FM+21 seed7（lr 1e-6）
├── fm21_seed8_500_lr1e6/step_500.pt     FM+21 seed8
├── fm21_seed9_500_lr1e6/step_500.pt     FM+21 seed9
├── fm39_seed7_1000_lr1e6/step_1000.pt   FM 完整模型（39 条恢复，1000 步）
├── wm_state.pt                          状态 WM
├── vjepa2_ac/vjepa2-ac-vitg.pt          V-JEPA 2-AC ViT-g（11.76 GB）
├── jepa_ac_finetune/                    JEPA predictor 微调
├── yuheng/Yuheng-4B/model.safetensors   Yuheng-4B（17.76 GB）
├── fm21_fm39_sha256.txt
└── README.md

/mnt/data/wm_robust_vla_runs/            G0.5 AR / FM 训练 run（原 train/）
/mnt/data/wm_robust_vla_data/
├── jepa_ac/                             JEPA latent 数据与指标
└── datasets/                            random_recovery、random_rots 等
```

说明：训练 run 快照里的 `effective_config.yaml` / `.hydra/` 保留当时的原始路径，作为历史记录；当前入口脚本与文档已指向整理后的路径。视觉 / V-JEPA 特征和指标仍在 `/mnt/data/wm_robust_vla_data/`，JEPA 资产明细见 JEPA 报告的资产附录。

---

**报告完。**

# 从状态 WM 到潜空间 WM

## JEPA-RSSM-VLA 预实验、失败的奖励诊断，以及 AR 优先方案

**报告版本**：v0.2  
**日期**：2026-12-23  
**平台**：单张 NVIDIA RTX 4090（46 GB）；G0.5 AR 2B；V-JEPA 2-AC ViT-g  
**范围**：离线视频训练与离线评估；最终评测仍使用 LIBERO-Plus 仿真器；无真机  
**决策**：**后续主线使用 AR G0.5**；FM 保留为对照（依据见第 0 节）

---

## 摘要

本报告回答一个新问题：**能否把「VLA 在像素仿真器里试错」换成「VLA 在潜空间世界模型里推理、打分和自我优化」？**

我们完成了第一阶段可验证的环节：

1. 下载并适配 V-JEPA 2-AC ViT-g（11.76 GB，encoder 约 1.01B、action-conditioned predictor 约 305M）；把 LIBERO 数据转成 4 fps、256×256、7 维状态/动作；
2. 发现原始 2-AC **零样本迁移完全失败**：目标域 h=2 的 ΔR² 为 **−0.036**，动作排序 top-1 仅 **0.155**（8 选 1 随机为 0.125）；这说明 DROID 上的动作条件预测器不能直接用于 LIBERO；
3. 冻结 encoder、只微调 predictor，用**一条目标 demo（episode 383）** 做 1-step 动作条件预测后，目标域显著恢复：
   - h=1：ΔR² **0.294**，动作排序 top-1 **0.798**；
   - h=2：ΔR² **0.275**，动作排序 top-1 **0.500**；
   - 动作效应（true action 相对 zero action 的误差下降）约 **4%～5%**；
4. 用目标视频中炉灶红光的自动检测作为弱标签，训练潜空间 **success / progress 头**。在真实帧上，success AUC 可达 **1.000**，progress MAE 约 **0.05**；但在 WM 想象的潜变量上，动作排序 top-1 只有 **0.16～0.22**，goal latent 距离排序也只有 **0.19～0.36**；
5. 长时域想象会漂移：从 demo 起点预测到 h=15 正常应成功，但 success 概率只有约 **10⁻⁴**，progress 预测停在约 0.55。

**结论（gate 未通过）**：当前 2-AC 的**短时域动作条件动力学有效**，但**潜空间 reward / goal 对反事实动作的区分度不够**。因此本轮没有强行跑「VLA 在 WM 中闭环 MPC + self-distillation」；在奖励排序接近随机的情况下，闭环更可能注入噪声。我们把这个结论、原因和下一步方案完整记录下来。

同时，我们查阅了 **PEAR** 和 **Datum-4B**。两者最重要的共同结论是：**先有强监督（SFT / 结构化示范），再谈 RL；不要用纯 RL 从零冷启动**。这与我们的 gate 结果一致，也直接决定了下一步：**用潜空间 WM 做「数据引擎 / SFT 过滤器」，而不是先做 latent RL**。

本轮还接入了一个外部奖励模型 **Yuheng-4B**（[arXiv:2611.38542](https://arxiv.org/abs/2611.38542)）。它是目前我们测试过的**最好的图像空间进度奖励**：在原目标任务 50 条 episode 上，progress 均值从 **0.001 → 0.990**，success AUC **0.998**、与时间秩相关 **0.955**；但把它的标签蒸馏成 latent reward 后，动作排序仍没有改善；在 LIBERO-Plus 的 17 个评测任务最终帧上，外相机 AUC 只有 **0.667**，腕部相机 AUC 为 **0.900**，但成功帧 progress 均值仍只有 **0.64**。它证明了「奖励可以做得很好」，也再次暴露了**跨场景进度尺度和 latent 反事实动作**两个瓶颈。

---

## 0. AR 优先决策

上一阶段已经完成了 AR 与 FM 的对照。按最终结果，**AR main 更强，后续主线选择 AR**：

| 模型 | held-out 17 | 全部 37 | 跨轴 35 | 未见 132 |
|---|---:|---:|---:|---:|
| **AR main** | **17/17** | **37/37** | 31/35 | **118/132** |
| FM full 39 | 17/17 | 36/37 | **32/35** | 108/132 |

判断：

- AR main 在 **全部 37**（37 vs 36）和 **未见 132**（118 vs 108）上更好；后者是更难、更能区分泛化的集合；
- FM full 只在跨轴 35 上多 1 个任务（32 vs 31），不足以抵消未见集 10 个任务的差距；
- 因此：**后续 JEPA-RSSM 循环中的 actor 使用 AR main，FM 只作为架构对照**；
- 本报告中的 WM 是独立模块，AR / FM 都可以接；选择 AR 是策略决策，不是 WM 本身的结论。

AR main 的权重仍为：

`/mnt/data/wm_robust_vla_weights/onedemo_random_all_500/step_500.pt`

---

## 1. 背景与动机

### 1.1 为什么要把 VLA 的推理放到潜空间

VLA（如 G0.5）在推理时需要图像、语言和状态。如果在世界模型里做规划，最直接的方式是「生成未来图像」，但那会带来两个问题：

- 像素生成昂贵，且与最终控制目标不一定相关；
- 生成图像的动作条件精度很难保证，误差会进入 VLA 的视觉输入。

因此我们希望：**世界模型不重建像素，只预测未来 latent；VLA 的候选动作在 latent 上 rollout，再由一个 latent reward / goal 评分**。这就是 JEPA-RSSM-VLA 的核心设想：

- V-JEPA 2-AC 的 encoder / predictor 提供动作条件的视觉潜空间动力学；
- 用 RSSM 式循环状态或本报告中的 7 维状态 rollout 提供低频本体状态；
- G0.5 作为 actor 提出动作 chunk；
- 一个从离线视频学习的 success / progress 头充当 reward；
- 选择 -> 执行 / 蒸馏；仿真器只做最终验收。

### 1.2 本轮的可证伪问题

我们不先假设它会 work，而是把问题拆成可证伪的 gate：

1. **动作条件动力学是否迁移？** 给定当前帧和动作，WM 能否预测未来 latent，并且 true action 优于 zero / random action？
2. **reward 是否能筛选动作？** 在 WM 想象的未来上，success / progress 是否能把 true action 排到候选前面？
3. **长时域是否可信？** 从当前帧一直想到成功，success 头是否会亮？
4. 只有 1–3 过 gate，才做 VLA 候选 + latent MPC + self-distillation。

这个流程比直接跑一个端到端闭环更慢，但能避免把「WM 误差 + reward 误差 + 策略误差」混在一起，最后不知道是哪一环坏了。

---

## 2. 方法

### 2.1 数据与动作表示

数据：LIBERO-goal，433 个 episode、52,895 帧、10 个任务，原始 20 fps。目标任务是 task 9（`turn on the stove`），共 50 个 episode（episode 383–432），episode 383 作为一条目标 demo；原 80 帧（20 fps，4 s），在 4 fps 下是 16 帧。

我们按 5 帧抽样得到 4 fps 帧（10,748 帧），并构造 8 帧 clip（3,976 个）。

**一个关键修复：姿态表示。** LIBERO 数据集中的 orientation 实际是 **rotation vector / axis-angle**，而 V-JEPA 2-AC 的 DROID 预训练格式是 **Euler xyz 状态 + Euler delta 动作**。我们最初把数据当作 Euler 直接喂给 2-AC，导致：

- state 的 3:6 维与动作的 3:6 维不一致；
- 状态 rollout 用 Euler 公式更新 rotation vector 状态，数学上不正确。

本报告的结果均使用修正后的表示：

- state：`[x, y, z, roll, pitch, yaw, gripper-closedness]`，其中 `roll/pitch/yaw` 由 rotation vector 转成 Euler；
- action：由相邻 4 fps 状态的旋转矩阵差计算 `R_{t+1} R_t^T` 的 Euler 角，再加位置差和夹爪差，严格遵循 DROID / 2-AC 的 action 约定；
- gripper-closedness：`1 - (joint_6 - joint_7) / 0.08`，裁剪到 `[0,1]`；
- 训练时 encoder 冻结，只微调 action-conditioned predictor。

### 2.2 V-JEPA 2-AC 的适配

- 模型：官方 `vjepa2-ac-vitg.pt`；encoder ViT-g（约 1.01B），predictor 24 层（约 305M），predictor embed dim 1024；
- 输入：单帧重复 tubelet 为 2，得到 256 个 token；256×256，ImageNet 归一化；
- 输入到 predictor 的顺序：对每帧先插入 action token 和 state token，再拼接 256 个视觉 token；frame-causal attention；
- 微调目标：只做 1-step 的 `(z_t, a_t, s_t) -> z_{t+1}`，损失是对每 token LayerNorm 后的 L1；
- 训练配置：AdamW，lr 3e-5，cosine，batch 8，500 或 800 步；encoder 不更新；
- 训练集：
  - **one-demo**：episode 0–306 + 目标 demo 383（7,494 条转移）；
  - **all-target**：episode 0–422，含目标任务 383–422（10,147 条转移）；
  - 目标测试集：one-demo 用 384–432，all-target 用 423–432。验证集用于判断是否过拟合。

### 2.3 latent success / progress 头

- 输入：2-AC 特征在每个 token 上 LayerNorm 后，做 `mean` 和 `max` 池化，拼接成 2,816 维；
- 标签：外部相机视频里炉灶红光（满足 `R > 0.45, G < 0.25, B < 0.25, R-G > 0.3`）的像素数 > 10 即认为是 success；
- progress：对每条目标 episode，找到第一次红光出现的帧 `t*`，`t<t*` 时 `phase=t/t*`，之后为 1；
- 网络：2 层 MLP（512 → 256 → 2），同时预测 success logit 和 phase；
- 训练：383–422 训练、423–432 测试（以及 383 单条 demo 的对照）；
- **不使用仿真器状态、不使用人工 success 标注**；标签完全来自离线视频。

### 2.4 评估协议

- **动作条件动力学**：从一帧开始，用候选动作 chunk 做纯自回归 latent rollout（不使用未来帧，也不使用未来 state）；状态由动作递推。报告 ΔR²（相对 persistence）、L1、zero-action baseline 和 action effect；
- **action-chunk 排序**：每个状态构造 8 个候选：true、zero、negative、swap、4 个随机 chunk；用预测未来 latent 与真实未来 latent 的 MSE 排序，报告 true action 的 top-1 名次；
- **reward gate**：同一组候选，改用 success / progress / goal latent 距离排序，比较 top-1。真正有意义的不是「真实未来误差」，而是「目标达成度」是否也能排出 true action。

---

## 3. PEAR 与 Datum-4B 的借鉴

### 3.1 PEAR 是什么

PEAR（[arXiv:2611.18562](https://arxiv.org/abs/2611.18562)，[代码](https://github.com/mit-han-lab/pear)）用强化学习在仿真中训练一个 27B 推理模型，让它像 computer-use agent 一样直接操作机器人：

- 输入图像、机器人状态、指令；输出文本 CoT + 7 维末端执行器位姿增量（厘米/弧度）；
- 不提供 perception tools、规划器或技能库；IK 和底层控制器留给机器人；
- 采用 Robot-Use RL（RURL）：GRPO 式组内标准化优势，整条轨迹二元 success 奖励；
- 关键实现：组内只有全成功/全失败的组会被丢弃（DAPO 风格）；不使用 PPO clip、KL 惩罚、熵奖励；异步 rollout；score-centering 修正策略滞后；
- 结果：LIBERO 从 1.6% 升到 74.4%；真实双臂 18/30（60%）；LIBERO-Pro 57.4%，而 π0.5 只有 0.75%；通用能力基本保持。

**可借鉴：**

1. **7 维 EE 动作协议**：PEAR 的 action 与我们 2-AC 的 DROID state-delta 天然对齐。我们的动作转换层（VLA action chunk → 4 fps 状态增量）可以继承这种「末端位姿 + 夹爪」协议；
2. **组内相对筛选**：如果未来做 latent rollout，可以采样 G 条候选，用相对优势而不是绝对阈值；丢弃全成功/全失败的组；
3. **不要纯 RL 冷启动**：PEAR 的 27B 能冷启动，但 Datum 明确指出同样方法用于 Qwen3.5-4B 时只有 4/1952 次成功，连一次策略更新都凑不够。

**不能直接照搬：** 27B + 长 CoT 的推理成本很高（PEAR 平均每 episode 约 94k tokens、19.7 轮；最长可到 256k context）。我们的目标是短时域潜空间推理，不应先引入长文本 CoT。

### 3.2 Datum-4B 是什么

Datum（[arXiv:2612.35146](https://arxiv.org/abs/2612.35146)，[项目页](https://bennidict23.github.io/Datum-4B/)）直面 PEAR-4B 的冷启动：

- 用 simulator state 写脚本，为每个动作生成**推理文本 + 文本动作命令**；
- 不需要人类示教，也不需要更强的 teacher；
- 数据构成约 70% 机器人 + 30% 通用 QA replay；
- 两类关键数据增强：
  - **action representation augmentation**：旋转坐标轴、改变字段名、绝对/相对命令等，75% 样本做改变；在坐标原点偏移时，固定表示的 agent 11/100，Datum 86/100；
  - **recovery examples**：扰动脚本动作制造失败，脚本从结果状态生成纠正，只有任务能最终完成的才保留；
- SFT-only 的 Datum-4B 达到 74.3%，几乎等于 PEAR-27B 的 74.4%，训练算力约 1/880；追加 40 次 RL 更新只提升到 80.6%；
- 最关键的 ablation：删除全部 5,157 条 knob-turning 示例后，炉灶任务在 RL 前后都是 0/20；RL 也无法从零学出缺失的 knob-turning 技能。

**可借鉴：**

1. **SFT / 监督优先**：Datum 用 SFT 就能在 1/880 算力下追平 PEAR-27B。我们当前已有 2B AR 的强 base，因此更没有理由先做昂贵的 online RL；
2. **recovery 数据**：扰动 -> 纠正 -> 只保留最终成功。这与我们上一阶段的 39 条状态 WM recovery 完全一致，也解释了它为什么有效；
3. **replay**：在目标数据旁保留原始非目标数据/其他任务，防止灾难性遗忘；
4. **action representation augmentation**：如果要在 LIBERO-Plus 坐标/相机扰动上提升，值得加入不同动作坐标系的训练，而不是只增加更多同分布轨迹；
5. **目标 demo 不可省**：Datum 的炉灶实验说明，仅靠 reward 的 RL 无法稳定学出缺失技能；一条目标 demo 是必要的最小先验。

### 3.3 两份工作合起来对我们的指导

| 问题 | PEAR 的回答 | Datum 的回答 | 我们的选择 |
|---|---|---|---|
| 训练信号从哪来 | 仿真 RL，terminal reward | 仿真 state 脚本 + SFT | 先用离线 WM 做**动作重标注 / 打分**，再 SFT |
| 冷启动 | 27B 可以；4B 不行 | 用脚本 SFT 解决 | 保留 base AR；不纯 RL |
| 长时信用分配 | 整条轨迹共享优势，靠足够多次采样 | 每步有 reasoning/action 监督 | WM 的 progress 头提供密集信号（若可靠） |
| 数据稀缺 | 不需要 demo | 不需要人类 demo，但需要 sim state | 一条 demo + 离线视频；WM 生成恢复 |
| 泛化 | 指令泛化强，但成本高 | 动作表示增强 + replay | 下一步加入 replay 与动作表示增强 |
| 我们当前瓶颈 | 高算力、冷启动 | 依赖 simulator state / 渲染 | WM 的 reward 还不够 action-sensitive |

**由此得到的方案**：不要先做「纯 latent RL」。更合理的路线是：**AR VLA 提出候选 -> 潜空间 WM 打分 -> 选中的动作作为 SFT 标签 -> 加入 replay / recovery -> 微调 AR**。这相当于「把 Datum 的 simulator script 换成 WM 的 latent script」，但首先必须把 reward 做到能区分反事实动作。这正是本报告卡住的位置。

---

## 4. 实验

### 4.1 零样本 2-AC 失败

| 目标域（384–432） | h=1 | h=2 |
|---|---:|---:|
| ΔR²（相对 persistence） | **−0.054** | **−0.036** |
| true action top-1（8 选 1） | 0.161 | 0.155 |
| chance | 0.125 | 0.125 |

零样本模型几乎只做「persistence」，zero action 的误差甚至与 true action 接近（action effect 为负）。这说明 DROID 上训练的动作条件预测器不能直接当作 LIBERO 的 WM，必须适配。

### 4.2 微调后的短时域 WM

目标域（one-demo 测试 384–432；all-target 测试 423–432）：

| 模型 | h | ΔR² | zero-action ΔR² | true top-1 | mean rank |
|---|---:|---:|---:|---:|---:|
| one-demo | 1 | **0.294** | 0.259 | **0.798** | 1.49 |
| one-demo | 2 | 0.275 | 0.246 | 0.500 | 2.09 |
| one-demo | 3 | 0.289 | 0.254 | 0.392 | 1.99 |
| one-demo | 4 | 0.285 | 0.247 | 0.363 | 2.00 |
| all-target | 1 | **0.319** | 0.278 | **0.863** | 1.35 |
| all-target | 2 | 0.292 | 0.260 | 0.486 | 2.02 |
| all-target | 3 | 0.313 | 0.272 | 0.469 | 1.84 |
| all-target | 4 | 0.313 | 0.266 | 0.409 | 1.86 |

读法：

- **h=1 最强**：一条 demo 就能达到 top-1 0.798；all-target 为 0.863；h=1 的 ΔR² 约 0.29–0.32；
- h≥2 时 top-1 掉到 0.4–0.5，但仍显著高于随机 0.125；
- 动作效应相对值 h=1 约 4.6%（one-demo）/5.7%（all-target），h=2 约 3.8%/4.3%；说明模型确实用了动作，但动作引起的变化在总 latent 中还很小；
- all-target 训练（episode 383–422）比 one-demo 略好，但差距不大。**一条 demo 的 WM 通路是成立的**。
- 在 demo 自身（训练集）上，h=1 top-1 为 0.867（one-demo）/0.933（all-target），说明模型至少能拟合这条 demo。

![JEPA WM results](../results/figures/fig_jepa_wm.png)

**图 1.** 目标域 held-out 上的 latent rollout 与 action-chunk 排序。左：ΔR²；右：true action top-1（8 选 1）。零样本完全失败；one-demo 和 all-target 在 h=1 都显著有效，但随 horizon 下降。

### 4.3 潜空间 reward 头

在外相机帧上，success / progress 头非常准：

| 训练 / 测试 | success AUC | phase MAE | 备注 |
|---|---:|---:|---|
| 383–422 / 423–432 | **1.000** | **0.051** | 40 条目标 episode |
| 仅 demo 383 / 423–432 | 0.9997 | 0.127 | success 概率绝对值校准差（正样本均值约 0.017），但排序 AUC 高 |

这说明：**从 2-AC 特征里恢复「炉灶是否亮 / 进度」是可行的**，不需要仿真器状态。问题出在「想象的未来」上。

### 4.4 reward / goal 的动作区分度

在同一个 8 选 1 候选集上（true / zero / negative / swap / 4 random），用不同分数排序：

| h | latent future error | goal latent 距离（demo final） | goal 距离（oracle episode final） | learned progress head | chance |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.863** | 0.315 | 0.399 | 0.202 | 0.125 |
| 2 | **0.486** | 0.190 | 0.203 | 0.165 | 0.125 |
| 4 | 0.409 | 0.362 | 0.319 | 0.217 | 0.125 |

读法：

- **用真实未来 latent 排序**时，WM 的 short-horizon 动作效应明显（h=1 top-1 0.86）；
- **用目标达成度排序**时，top-1 只有 0.19–0.36，接近随机；
- 即使用 **oracle episode final** 目标（见每个 episode 最后帧），也没有明显改善（0.20–0.40）；说明不是 demo 目标背景不对的问题，而是「终端 goal 距离」本身不能分辨短时动作；
- 学习到的 progress 头在真实帧上 MAE 0.05，但在 WM 想象的未来上，动作排序约等于随机；它的预测增益与动作相关性只有 0.24–0.47，远低于真实值；
- 从 demo 起点做 15 步纯 AR 想象时，success 概率只有约 `1e-4`，progress 停在 0.55（真实为 1.0）。长时域直接想象到成功不可行。

![JEPA reward gate](../results/figures/fig_jepa_gate.png)

**图 2.** 左：不同评分对 true action 的 top-1。真正的 WM 未来误差可以排序；但 goal 与 progress 不具备足够的反事实动作区分度。右：success 头在真实帧上约 1.0，在短时域想象上仍高，h=4 掉到 0.60；但这不能替代动作排序。

### 4.5 为什么会出现这个结果

我们目前能确认的原因有三条：

1. **动作效应在潜空间里偏小**：h=1 时 true action 相对 zero action 的 latent MSE 下降约 5%；终端 goal 距离的变化比这个噪声还小；
2. **reward 头学的是「当前视觉相位」而不是「动作后果」**：phase 在真实帧上高度可预测，但它主要依赖当前画面（比如炉灶/机械臂位置），不是候选动作导致的 delta；
3. **long-horizon 误差累积**：h=1 的 ΔR² 0.3 已经不错，但纯 AR 滚到 15 步后，latent 漂移使 success 头无法识别成功状态。

这不是说「latent WM 没用」。相反，**h=1 的 action ranking 0.86 说明动作条件动力学是可学的**。需要补的是「奖励模型对反事实动作的敏感性」或「更强的多步训练」，否则 MPC 没有可靠的打分。

### 4.6 本轮没有做的闭环

按 gate 约定，本轮**没有**进行以下实验：

- 用 AR VLA 的 K 个候选 chunk 做 latent MPC 闭环评测；
- 用 WM 选择动作后对 AR VLA 做 self-distillation；
- 在 37 / 132 任务上比较「base AR vs WM-reranked AR」。

原因：reward 的动作排序 top-1 仅 0.16–0.36；在这个基础上闭环更可能得到噪声。我们选择保留计算，把问题定位到 reward / long-horizon，而不是把多个误差混成一个不可解释的结果。后续一旦某个 reward 能稳定达到例如 top-1 > 0.55（8 选 1），再进入闭环。

### 4.7 Yuheng-4B：能否给奖励

Yuheng 是一个通用的 **progress model**：给定指令、同一成功轨迹上的 2–11 个参考关键帧及其 progress 值，它为任意查询图像输出 progress 标量。它不需要仿真器状态，也不需要人工 success 标签。我们使用 **Yuheng-4B**（单权重 17.76 GB，FP16 约 9 GB），从 demo 383 取 6 个 4 fps 关键帧 `[0,3,6,9,12,15]`，progress 分别设为 `[0,0.2,0.4,0.6,0.8,1.0]`，对目标任务的 911 个 4 fps 帧进行查询。

**目标域（同一场景、同一参考 demo）结果：**

| 指标 | 数值 |
|---|---:|
| episode 起始 progress 均值 | 0.001 |
| episode 结束 progress 均值 | **0.990** |
| 结束 progress > 0.99 的 episode 比例 | 92% |
| 起始 progress < 0.01 的 episode 比例 | 98% |
| 帧 progress 与时间的 Spearman 相关（50 episode 平均） | **0.955** |
| 用 progress 作为 success 分数的 AUC（vs 红光） | **0.998** |
| 与 glow-phase 的相关 / MAE | 0.953 / 0.080 |

也就是说，**在同一场景里，Yuheng 是一个高质量的 0→1 密集奖励**；它的输出不像二值 success 那样稀疏，也不依赖仿真器状态。图 3 左显示 4 条 episode 的进度曲线。

![Yuheng reward](../results/figures/fig_yuheng.png)

**图 3.** 左：Yuheng 用 demo 383 的 6 个关键帧作为 in-context reference，对目标 episode 预测的 progress 曲线；右：在 WM 想象的未来 latent 上，不同奖励对 true action 的排序能力（详见下文）。

**LIBERO-Plus eval 17 的域外测试：** 我们用 base AR20k 跑了 eval-17（12 成功 / 5 失败），保存 final observation 后，用同一组 demo-383 reference 打分：

| 输入 | 成功帧均值 | 失败帧均值 | AUC | 最大阈值准确率 |
|---|---:|---:|---:|---:|
| 外相机 | 0.592 | 0.552 | 0.667 | 76.5% |
| 腕部相机 | 0.642 | 0.294 | **0.900** | **88.2%** |
| 双相机拼接 | 0.696 | 0.639 | 0.667 | 76.5% |
| 我们的 glow-success 头（2-AC） | 0.0026 | 0.00016 | 0.833 | — |

读法：

- **外相机不行**：成功与失败几乎重叠（0.592 vs 0.552）；腕部相机明显更好（AUC 0.900），可以作为**二元 success 检测器**，但阈值需要在场景里重新校准；
- **绝对 progress 不可迁移**：成功帧的 progress 均值只有 0.64，而不是 1.0；不同场景的 reference/背景偏移使 progress 尺度整体下移；
- 我们原来的 glow-success 头在 eval-17 上 AUC 0.833，但成功/失败概率都接近 0，**标定完全失效**；它不是可靠的跨场景奖励。

**把它蒸馏到 latent reward 是否可行？** 我们用 Yuheng 的 progress 作为标签，训练 2-AC 特征上的 progress 头（383–422 训练、423–432 测试），真实帧上拟合很好：**MAE 0.0455、corr 0.9835**。但在 WM 候选动作上的排序仍很弱：

| h | latent future error | glow-phase 头 | Yuheng progress 头 | Yuheng Q(z,a) | Yuheng kNN 检索 | chance |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.863** | 0.227 | 0.141 | 0.125 | 0.086 | 0.125 |
| 2 | **0.486** | 0.164 | 0.109 | 0.219 | 0.094 | 0.125 |
| 4 | 0.409 | 0.203 | 0.172 | 0.156 | 0.156 | 0.125 |

其中：

- Yuheng progress 头的真实帧 MAE 0.045，但在 imagined latent 上的 top-1 仅 **0.11–0.17**；
- 用 LayerNorm 特征重训后 top-1 为 0.133 / 0.102 / 0.180，没有改善；
- 动作条件 Q 头（直接输入当前 latent + action chunk，预测 Yuheng progress）top-1 为 0.125 / 0.219 / 0.156，仍接近随机；
- 用 Yuheng 标签做最近邻检索的进度奖励更差（0.086–0.156）。

这组结果的意义不是「Yuheng 不行」，而是：**给一个非常好的图像空间奖励，也不能让 latent 奖励头学会区分反事实动作**。瓶颈更可能在 2-AC 的**短时域动作条件效应**与**reward 的 action sensitivity**，而不是标签质量。

**数据检查记录**：39 条 recovery npz 保存的最后一帧是**执行最后一个成功动作之前**的观测，且是未翻转的 agentview（相对目标数据 180°）；把图像旋转 180° 后 Yuheng 给 0.543，属于合理的 pre-success 分数，不能当作 post-success/OOD 负样本。这一点对后续使用这些数据作为奖励训练集很重要。

---

## 5. 下一步：AR 优先的「latent Datum」路线

### 5.1 短期（最可能快速 work）

**让 latent reward 变得 action-sensitive。**

可尝试的具体做法：

- 训练 **2-step / 3-step AR 目标**，而不是只训 1-step；让 predictor 学到动作的累积效应；
- 增加 **action residual / action contrastive loss**：同一 (z_t, s_t) 的 true action 与 zero / random action，预测结果不应坍缩；
- 用 **H=1 作为 MPC 评分**（h=1 的 action ranking 0.86，最可靠）；即使执行 10 步，也只用下一步的预测来选；
- 训练 **Q / value 头** 时引入 hard negatives：把 zero / 随机动作的 WM 预测作为负样本，显式监督 true action 的 value 更高；不要只用 phase 回归；
- 把 **goal 目标从「demo 最后一帧」换成「同一任务的 learned phase-conditioned target」**，或训练一个对比学习的 goal embedding；当前 goal 距离的绝对值受背景/初态影响，排序弱；
- **OOD 诊断已补**：glow-success 头在 eval-17 上 AUC 0.833 但概率几乎全 0；Yuheng 外相机 AUC 0.667、腕相机 AUC 0.900 但 absolute progress 只有约 0.64；下一步若要使用奖励，必须做**每场景 reference / 跨场景 reward 适配**，而不是直接阈值。

### 5.2 中期：Datum 式 AR SFT 数据引擎

一旦 reward 达到 gate，执行：

1. **真实观测锚点**：从现有离线目标/恢复数据中取真实观测，不生成像素；
2. **AR 候选**：用 AR main 以温度 / 多 seed 产生 K 个动作 chunk；
3. **WM 筛选**：latent rollout + success/phase/goal 打分，只保留高分 chunk；
4. **SFT + replay**：用选中的 chunk 做 SFT，混入原始任务/其他任务 replay；可选 LoRA 或全参数；
5. **GRPO 式过滤**：若做 RL，丢弃全成功 / 全失败的组，用组内相对优势；不要做 PPO 式复杂 clip/KL；
6. **最终评测**：只做一次仿真验收，不在优化循环里查 success。

这对应 Datum 的「script -> SFT」，但把脚本换成 WM + 真实观测；也对应 PEAR 的「group-relative + DAPO 过滤」。关键区别是：**我们先做 SFT，不把 RL 当主训练信号**。

### 5.3 长期：真正 sim-free 的结构

VLA 仍然吃像素；只有 latent WM 不能生成新观测。要让「VLA 在 WM 里自我优化」完整闭环，有三条路：

- **latent-conditioned AR VLA**：在 G0.5 的视觉输入位置接一个 JEPA latent adapter / 额外 token，让策略能在想象 latent 上推理；
- **latent decoder**：从 JEPA latent 生成 G0.5 可用的观测（成本高、风险大）；
- **action relabeling only**：不生成新图像，只用真实观测 + WM 动作筛选；这是最小可行但无法扩展状态覆盖。

从我们现有的 2-AC 结果看，最值得投入的是第一条；第二条暂不建议，因为在 0.3 ΔR² 的短时域 WM 上训练 decoder 容易把误差放大。

### 5.4 与 PEAR / Datum 的下一步对照

| PEAR/Datum 做法 | 我们的下一步 | 为什么 |
|---|---|---|
| PEAR 组内 GRPO | AR 多候选 + latent 打分 + 组过滤 | 不依赖 simulator，但需要可靠 reward |
| Datum 脚本 SFT | WM 选动作 + SFT + replay | 最符合 2B 模型的算力条件 |
| Datum recovery | 保留现有 39 条 + 新的 latent recovery | 已被上一阶段验证 |
| Datum replay | 混入原始 10 任务数据 | 防止目标任务 SFT 过拟合 |
| Datum action repr. aug. | 在 AR SFT 中改变坐标/单位/字段 | 针对 LIBERO-Plus 跨轴；待验证 |
| PEAR 纯 RL 冷启动 | 不采用 | 4B 冷启动代价太大，Datum 已验证 |
| Yuheng 图像奖励 | 腕相机做二元 success 过滤；跨场景 fine-tune / per-scene reference | in-distribution 很准，但 OOD 进度尺度不可直接迁移 |

---

## 6. 结论

1. **V-JEPA 2-AC 的零样本动作条件预测不能直接用于 LIBERO**；必须做目标域适配。
2. **一条 demo 的 1-step 微调足以让 2-AC 学到短时域动作条件动力学**：目标 h=1 ΔR² 0.294、top-1 0.798；all-target 进一步提升到 0.319 / 0.863。
3. **latent success / progress 头在真实帧上极准**（AUC 1.0），但**在反事实动作上不具备足够区分度**；goal 距离与 phase 排序都接近随机。长时域想象也会漂移。
4. 因此，**现在还不能声称「VLA 可以在 latent WM 里可靠地自我优化」**；这是本轮最重要的负结论。可做的是短时域动力学 + 监督，而不是立刻做 latent RL。
5. **AR 明显更强**：AR main 37/37、118/132；FM full 36/37、108/132。后续主线使用 AR。
6. 结合 PEAR 和 Datum：**SFT-first、recovery、replay、action representation augmentation、组内过滤**是可落地的；纯 RL 冷启动不可取；WM 目前更适合作为 **数据引擎 / 短时域评分器**，而不是长期终止奖励的来源。
7. **Yuheng-4B 能提供很好的图像空间奖励**（原目标域 AUC 0.998，start 0.001→end 0.990），但其 OOD 尺度会漂移（eval-17 外相机 AUC 0.667、腕相机 0.900）；把它蒸馏到 latent 也不改善动作排序。奖励标定和 latent action sensitivity 仍是两个独立问题。

---

## 附录：资产与复现路径

- 数据：`/mnt/data/wm_robust_vla_data/jepa_ac/`（frames、features、meta、reward heads、metrics）
- 2-AC 权重：`/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt`（11.76 GB）
- 微调权重：
  - `/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_demo383_euler_best.pt`
  - `/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_alltarget_euler_best.pt`
- AR main：`/mnt/data/wm_robust_vla_weights/onedemo_random_all_500/step_500.pt`
- 主要脚本：`tools/prepare_vjepa_ac_data.py`、`tools/fix_state_euler.py`、`run/train_jepa_ac_predictor.py`、`run/evaluate_jepa_ac_predictor.py`、`run/train_latent_reward_heads.py`、`run/eval_latent_planner.py`、`run/eval_goal_ranking.py`
- Yuheng 权重：`/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B/model.safetensors`（17.76 GB）
- Yuheng 环境说明：为不破坏 Galaxea 的 torch/transformers 环境，4B 在 transformers 4.57 上使用兼容补丁加载（官方推荐 5.5.0）；27B（104.35 GB）在 46 GB 单卡上未运行；4B 的 1–2% 级数值差异未单独标定。
- Yuheng 脚本：`run/run_yuheng_probe.py`、`tools/extract_yuheng_progress.py`、`run/train_yuheng_progress_head.py`、`run/eval_yuheng_progress_planner.py`、`run/eval_yuheng_eval17.py`、`run/eval_glow_head_eval17.py`
- 详细指标：
  - `eval_zeroshot_rank.json`
  - `eval_onedemo_euler_rank.json`
  - `eval_alltarget_euler_rank.json`
  - `reward_head_metrics.json`
  - `latent_planner_metrics.json`
  - `goal_ranking_metrics.json`
  - `yuheng_analysis.json`、`yuheng_progress_target.npz`
  - `yuheng_progress_planner_metrics.json`、`yuheng_qhead_metrics.json`、`yuheng_knn_mean.json`
  - `yuheng_eval17_metrics.json`、`glow_success_eval17_metrics.json`

### 参考链接

- V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning, arXiv:2506.09985.
- V-JEPA 2-AC checkpoint: <https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt>
- PEAR: Training Reasoning Models in Simulation to Natively Use Real Robots, arXiv:2611.18562; <https://github.com/mit-han-lab/pear>
- Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents, arXiv:2612.35146; <https://bennidict23.github.io/Datum-4B/>
- Yuheng: Toward Universal Progress Modeling through In-Context Learning and Semantic Alignment, arXiv:2611.38542; <https://primotion-ai.github.io/yuheng.github.io/>

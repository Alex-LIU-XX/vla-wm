# 文档索引

本目录保存报告与参考材料；代码与复现入口见根目录 [`README.md`](../README.md)。

## 代码文档

| 文件 | 范围 |
|---|---|
| [`codebase-overview.md`](codebase-overview.md) | 代码库导览：主流程、模块边界、外部依赖（GalaxeaVLA / V-JEPA / LIBERO / Yuheng）、迁移清单与已知问题 |
| [`reproduction.md`](reproduction.md) | 快速复现指南：需要哪些代码库/版本、数据/权重、最短命令、预期指标和踩坑 |
| [`guides/dlc-training/SKILL.md`](guides/dlc-training/SKILL.md) | **DLC 8 卡训练 skill**：CPFS 路径映射、数据转换、StarVLA DLC launcher、DDP 提交、监控、续训与已知坑 |
| [`perf/task9_v33_8gpu_training_2026-12-26.md`](perf/task9_v33_8gpu_training_2026-12-26.md) | 8×L20X DLC 训练性能调优：batch 扫描、显存/利用率、阶段计时、GC、eval 开销与最佳配置 |
| [`../README.md`](../README.md) | 根导航：运行环境、主要入口、外部依赖与迁移检查清单 |

> `results/` 下的 viewer、dashboard 和 rollout 是生成产物，默认不入 git；本索引里指向这些 HTML 的链接在当前机器有效，迁移后需要按对应 `tools/build_*` 脚本重新生成。

## 当前报告

| 文件 | 范围 |
|---|---|
| [`JEPA_RSSM_VLA_REPORT.md`](JEPA_RSSM_VLA_REPORT.md) | 从状态 WM 到 V-JEPA 2-AC 潜空间 WM 的预实验、失败奖励诊断与 AR 优先决策（v0.2） |
| [`FINAL_REPORT.md`](FINAL_REPORT.md) | 一条 demo → 扰动下鲁棒 VLA 的完整实验报告（v1.2，AR 主线） |
| [`REPORT_MAIN.md`](REPORT_MAIN.md) | FM 主报告（v1.0，FM 对照） |
| [`创新点/Task9_VJEPA_AR_Value_实验报告.md`](创新点/Task9_VJEPA_AR_Value_实验报告.md) | task9 视觉+本体结构化 latent、VJEPA-AR 1/2/3 步转移与 progress value 的首版实验报告（v1.0；PDF 同目录） |
| [`创新点/Task9_VJEPA_AR_Value_v2_实验报告.md`](创新点/Task9_VJEPA_AR_Value_v2_实验报告.md) | task9 v2：确定性 state、20Hz state-delta action、官方 action encoder、K=0..6 随机转移（Markdown，无 PDF） |
| [`创新点/Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md`](创新点/Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md) | task9 v2 动作扰动测试：correct/opposite/random 的 p1 与 visual latent 对照；判断 value 是否坍塌、动作信号来自 state 还是 visual latent（Markdown，无 PDF） |
| [`创新点/Task9_VJEPA_AR_Value_v3_实验报告.md`](创新点/Task9_VJEPA_AR_Value_v3_实验报告.md) | task9 v3：state 经 FiLM 融进 256×1024 latent；process head 只读 latent；latent+action→latent；动作对照与 state probe（Markdown，无 PDF） |
| [`创新点/Task9_VJEPA_AR_Value_v3_latent动作区分度诊断.md`](创新点/Task9_VJEPA_AR_Value_v3_latent动作区分度诊断.md) | task9 v3 未来 latent 为什么对动作区分不开：mean/dev 分解、state readout、v3.1 改进方案（Markdown，无 PDF） |
| [`创新点/Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md`](创新点/Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md) | task9 v3.1 数据：随机机械臂轨迹 + 同 start 的 correct/opposite/random 反事实分支（含 180° 方向修正） |
| [`创新点/Task9_VJEPA_AR_Value_v31_算法修正实验.md`](创新点/Task9_VJEPA_AR_Value_v31_算法修正实验.md) | task9 v3.1-A：分解 latent、action ranking、state readout、token FiLM（原数据） |
| [`创新点/Task9_VJEPA_AR_Value_v31_随机数据实验.md`](创新点/Task9_VJEPA_AR_Value_v31_随机数据实验.md) | task9 v3.1-B：随机机械臂数据，随机轨迹与反事实 branch 泛化 |
| [`创新点/Task9_VJEPA_AR_Value_v31_反事实数据实验.md`](创新点/Task9_VJEPA_AR_Value_v31_反事实数据实验.md) | task9 v3.1-C：真实反事实分支训练，full/mean 匹配 0.941/0.962（方向修正后重训） |
| [`创新点/Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md`](创新点/Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md) | task9 v3.1 C2–C6：dev 加权、token adapter、centered adapter 对 token-deviation 的跟踪 |
| [`创新点/Task9_VJEPA_AR_Value_v31_总结.md`](创新点/Task9_VJEPA_AR_Value_v31_总结.md) | task9 v3.1 总结：动作区分度分解、剩余问题与资产索引 |
| [`创新点/Task9_G05_动作打分实验.md`](创新点/Task9_G05_动作打分实验.md) | G0.5 动作打分 pilot：世界模型给 G0.5 task9 的 10 步候选动作排序 |
| [`创新点/Task9_G05_动作打分_500点扩展验证.md`](创新点/Task9_G05_动作打分_500点扩展验证.md) | G0.5 500 点扩展验证：Top-1 67.4%、Pairwise 77.3%、Spearman 0.355；8 点 7/8 偏乐观 |
| [`创新点/Task9_G05_动作接口实验.md`](创新点/Task9_G05_动作接口实验.md) | G0.5 动作接口：raw action 直接输入 vs state-delta vs 学习到的 adapter |
| [`创新点/Task9_G05_闭环MPC实验.md`](创新点/Task9_G05_闭环MPC实验.md) | G0.5 闭环 MPC：C2 过程分数 vs baseline vs 固定候选 2/4 对照 |
| [`创新点/Task9_VJEPA_AR_Value_v32_raw_action实验.md`](创新点/Task9_VJEPA_AR_Value_v32_raw_action实验.md) | v3.2 raw-action：不用 oracle，直接用 raw OSC 动作训练世界模型 |
| [`创新点/Task9_VJEPA_AR_Value_v32_raw_scratch实验.md`](创新点/Task9_VJEPA_AR_Value_v32_raw_scratch实验.md) | raw-from-scratch：从官方 V-JEPA 开始，只用 raw action 训练与闭环 MPC |
| [`创新点/Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md`](创新点/Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md) | 跨任务 few-shot：task9 预训练 → 3 条 task0 轨迹微调 → 优化 G0.5 |
| [`创新点/Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md`](创新点/Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md) | task0 Yuheng progress 修正：LIBERO demo 参考帧 + raw-scratch 微调 |
| [`创新点/Task9_VJEPA_AR_Value_v33_scale实验报告.md`](创新点/Task9_VJEPA_AR_Value_v33_scale实验报告.md) | task9 v3.3 规模化：82,454 帧、Yuheng 分支过程分、8×L20X DDP 30k；val、G0.5 500点排序（8点pilot）/闭环 MPC 与限制 |
| [`../results/task9_value_v31_dashboard/index.html`](../results/task9_value_v31_dashboard/index.html) | task9 v3.1 结果仪表盘：总览、指标图解、Loss、评测曲线、反事实分支查图（HTML，Plotly） |

每份报告均保留 `.md` 源文件；PDF 可按需由 `tools/build_*report.py` 从 Markdown 生成。报告 HTML 仅作为 WeasyPrint 的中间文件，生成 PDF 后删除。图片位于 `../results/figures/`。

交互式可视化：[Yuheng 奖励打分查看器](../results/yuheng_reward_viewer/index.html)（50 episodes、4,454 个逐 step 标签；上视频、下奖励曲线，拖动 playhead 同步视频）。

Task 9 v2 验证集逐帧 viewer：[`../results/task9_value_v2_viewer/index.html`](../results/task9_value_v2_viewer/index.html)（ep 428–432 的 445 帧；每帧 p0 当前打分 + p1..p6 由过去 L 步转移；视频同步；可切 L=1/8/10/16/24/32；含 progress 与 state 两个坐标轴；最下方含 K=1 动作扰动测试（correct/opposite/random 的 p1 与 visual L1）和 latent 差距曲线/16×16 token 热图）。

Task 9 v3 纯 latent 验证集 viewer：[`../results/task9_value_v3_viewer/index.html`](../results/task9_value_v3_viewer/index.html)（ep 428–432 的 445 帧；process/transition 只读 latent；state 曲线是 latent 线性 probe 读出；含 correct/opposite/random 动作对照与 latent gap / 16×16 token 热图；`bash scripts/serve_task9_v3_viewer.sh 8766`）。

## 研究方案

| 文件 | 范围 |
|---|---|
| [`创新点/实验方案.md`](创新点/实验方案.md) | 下一阶段：潜空间世界模型中的 VLA 自我改进、ACLD/CCLV/Latent Bridge 与自蒸馏实验方案（评审稿 v0.4） |
| [`创新点/实验方案_v0.5.md`](创新点/实验方案_v0.5.md) | 联合潜空间世界模型 JWM-R、可变动作块 10–32、Goal→Object 跨分布与 G0.5 潜空间 GRPO/PPO 方案（评审稿 v0.5） |
| [`创新点/动作块长度实验.md`](创新点/动作块长度实验.md) | 动作块 H=1–12 的预实验：H=6（1.5 s）是当前平台区折中 |
| [`创新点/奖励可迁移性实验.md`](创新点/奖励可迁移性实验.md) | 奖励头 H=1/4/6 迁移诊断：true-action top-1 失效，H=6 进度迁移最差，下一步闭环选择 |
| [`创新点/Task9_VJEPA_AR_Value_训练方案.md`](创新点/Task9_VJEPA_AR_Value_训练方案.md) | task9 单任务首版：视觉+本体 latent、VJEPA-AR 1/2/3 次转移、共享价值头（已执行；结果见实验报告） |
| [`创新点/Task9_VJEPA_AR_Value_v2_训练方案.md`](创新点/Task9_VJEPA_AR_Value_v2_训练方案.md) | task9 v2：去 state head、确定性 state、官方 action token、K=0..6（已执行） |

## 参考论文

`papers/` 下为 [PEAR](https://arxiv.org/abs/2611.18562) 与 [Datum-4B](https://arxiv.org/abs/2612.35146) 的文本快照。

## 归档

`archive/REPORT_early.md` 是最早版本的 AR 实验报告；部分数字已被 `FINAL_REPORT.md` 取代，仅保留作历史记录。

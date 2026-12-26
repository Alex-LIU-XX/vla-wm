---
title: "task9 v3.3 8×L20X DLC 训练性能调优"
category: perf
doc_type: optimization
model: null
environment: null
date: 2026-12-26
status: review
author: "vla-wm agent"
tags: [task9, dlc, ddp, l20x, train-perf]
related:
  commits: ["9124965"]
  paths: ["run/train_task9_vjepa_value_v31.py", "scripts/dlc"]
supersedes: null
superseded_by: null
conventions_exempt: null
---

# task9 v3.3 8×L20X DLC 训练性能调优

> 一句话结论：单节点 8×L20X 上，把每卡 batch 从 4 加到 48（全局 32→384）后，最坏 demo K=6 吞吐从 24.3 升到 230.2 samples/s（×9.5），步时只从 1.32 s 升到 1.67 s；B64 虽到 269.9 samples/s，但显存只剩约 4 GB，因此选 B48。同步梯度不是瓶颈（约 0.01–0.04 s/步）；GC freeze 有小幅收益（≈2.6%，样本数很少，按低风险项启用）。

## 1. 摘要

- 8 卡 DDP、固定 `source=demo, K=6`、20 步（跳过前 5 步）：每卡 B4/B8/B16/B32/B48/B64 的全局 batch 为 32/64/128/256/384/512，稳态步时 1319/1337/1356/1443/1668/1897 ms，吞吐 24.3/47.9/94.4/177.4/230.2/269.9 samples/s。
- 显存与利用率的平衡：B48 训练峰值 `torch` 分配 96.9 GB、`nvidia-smi` 实测约 105.1 GB，总显存 143.8 GB，仍有约 39 GB 余量；B64 实测 139.5 GB（总 143.8 GB），贴边，放弃。活跃采样 GPU 利用率（非零采样均值）B4/B16/B32/B48/B64 为 33/48/59/74/75%。
- B48 K=6 阶段探针（10 步，median）：forward 0.764 s、backward 0.813 s、显式 all-reduce 0.037 s、optimizer 0.011 s，总 1.636 s；同配置不开 GC freeze 为 1.680 s。fixed-overhead 被大 batch 摊薄，但 forward/backward 的 CPU/launch 开销仍需 `torch.compile`/CUDA Graphs 才能进一步压低。
- 评测（`val_per_l=32`、2300 个 branch val triplet）在单 rank 上实测一次 255 s（`final_smoke`），若保持 eval 每 500 步，30k 步会额外花约 4.2 h 在只有 rank 0 使用的评测上；本次长跑改为每 1000 步评测。分布式评测留作后续。
- 正式长跑采用：8×L20X、DDP、每卡 batch 48（全局 384）、branch batch 12（全局 96）、30k 步、warmup 500、LR 5e-6/5e-5（未按全局 batch 放大——保守选择）、eval 每 1000 步、save 每 2500 步、GC freeze。作业 `dlc1qtohzfu528ea` 于 2026-12-26 00:18 CST 提交，已 **Succeeded**；总墙钟约 8.6 h，`step_sec` 均值 0.769 s/步，峰值分配 96.9 GB。step 0→30k：val `mean_core` 0.6794→0.3496，branch `match_full` 0.6896→0.9566。

## 2. 元信息

| 项目 | 值 |
| --- | --- |
| 代码版本 | `9124965`（`main`，DLC 代码快照记录 `dirty=1`，差异仅为仪表盘文档文件；训练脚本为该 commit） |
| 环境 | Python 3.10.19 / torch 2.6.0+cu124 / numpy 2.2.6 / timm 1.0.28；StarVLA 预建 venv |
| 硬件 | 1 节点 8×L20X 140 GiB（`nvidia-smi` 143,771 MiB），184 CPU / 1800 GiB 内存 |
| 数据 | task9 v33 scale：82,454 帧（demo 4,454 + branch 70,000 + random 8,000），Yuheng 4B 过程分 |
| 日期 | 2026-12-26 |
| 耗时 | 短程扫描每次启动约 0.5–1 min（含模型加载）；评测 255 s/次 |
| 复跑入口 | `bash scripts/dlc/launch_task9_v33_scale.sh --run-id <id> -- <trainer args>` |

## 3. 背景与目标

1. 问题：单卡 4090 上 30k 步预计 16–18 h，且 batch 增大后仍有明显固定开销。验收标准：在 DLC 1 节点 8 卡上，用共享 CPFS 数据和权重，稳定跑 8 卡 DDP，且单步吞吐随 batch 放大。
2. 问题：GPU 利用率能否接近上限，同时留出安全显存余量。验收标准：稳态 samples/s 随 batch 显著提高；峰值显存低于 140 GiB 且保留 ≥20 GiB 余量（B64 不满足）。
3. 问题：确认固定开销来自哪里，避免无效优化。验收标准：forward / backward / 梯度同步 / optimizer 分阶段计时，定位主要项。
4. 问题：保持 eval 语义（`val_per_l=32`、branch 验证集）且不在 30k 步里丢掉太多 GPU 时间。验收标准：实测 eval 耗时并给出间隔选择；不改变 eval 计算逻辑。

## 4. 方法与过程

工作目录：`/root/workspace/vla-wm`；前置：数据与权重在 CPFS，DLC 8 卡配额，StarVLA DLC launcher。所有短程都用固定源（`--perf-source`）与固定 K，绕开 60–80% 混合源的组成噪声；`steady_throughput.py` 取第 6–20 步。

```bash
# 8 卡 DDP + batch sweep（容器内脚本，DLC 上执行）
bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_perf_sweep -- \
  --steps 20 --batch {4|8|16|32|48|64} --branch-batch 2 \
  --perf-source demo --perf-k 6 --skip-init-eval --eval-every 0 --save-every 0
```

实际提交用 `SWEEP_KIND=demo BATCHES='4 8 16 32' ...` 和 `SWEEP_KIND=branch BATCHES='4 8 12 16' ...` 两种；DLC 提交命令与作业 ID 见附录。吞吐解析：

```bash
python3 /root/workspace/agent-skills/train-perf-tuning/steady_throughput.py \
  <run>/dlc_train.log --batch <global_batch> --skip 5
```

阶段探针：B48、demo K=6、10 步，跑 `--perf-stages`，用 `torch.cuda.synchronize()` 在 forward / backward / all-reduce / optimizer 边界切分；不开和开 `--gc-freeze` 各一次。GPU 利用率与显存由容器内每 5 s 一次的 `nvidia-smi --query-gpu` 采样（`gpu_metrics.csv`）。

关键参数：

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 每卡 batch | 4→64（扫描） | global batch = per-GPU × 8 |
| branch batch | 4→16（扫描） | branch 源单独扫；训练取 12 |
| 固定源 / K | demo K=6; branch K=1 | 最坏情况 demo K=6 控制内存峰值 |
| 步数/轮次 | 20 步，skip 5 | 符合 SKILL 的 12–20 步要求 |
| GC freeze | on | 在训练循环前 `gc.collect(); gc.freeze()` |
| GPU 采样 | 5 s | `nvidia-smi` 八卡利用率/显存/功耗 |

## 5. 结果

### 5.1 demo K=6 batch 扫描

| 每卡 batch | 全局 batch | 稳态步时 (ms) | 吞吐 (samples/s) | 噪声 | torch 峰值 (GB) | nvidia-smi 峰值 (GB) | 活跃采样 GPU util 均值 / p80 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 1318.7 | 24.3 | ±4.4% | 13.4 | 17.2 | 33.2 / 44% |
| 8 | 64 | 1336.9 | 47.9 | ±3.8% | 21.0 | 25.1 | 30.7 / 37% |
| 16 | 128 | 1355.8 | 94.4 | ±3.3% | 36.2 | 40.8 | 48.3 / 70% |
| 32 | 256 | 1443.2 | 177.4 | ±2.9% | 66.6 | 73.5 | 59.4 / 100% |
| **48** | **384** | **1668.4** | **230.2** | **±2.5%** | **96.9** | **105.1** | **74.2 / 100%** |
| 64 | 512 | 1896.8 | 269.9 | ±2.7% | 127.3 | 139.5 | 74.6 / 100% |

### 5.2 branch K=1 扫描（20 步，固定 branch 源）

| 每卡 branch batch | 全局 branch batch | 稳态步时 (ms) | 吞吐 (samples/s) | torch 峰值 (GB) | nvidia-smi 峰值 (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 695.6 | 46.0 | 8.6 | 12.1 |
| 8 | 64 | 702.7 | 91.1 | 11.5 | 15.1 |
| **12** | **96** | **650.1** | **147.7** | **14.4** | **18.2** |
| 16 | 128 | 642.3 | 199.3 | 17.3 | 22.2 |

branch 扫描的步时噪声 ±23–28%，且 batch 8/12/16 的差异在噪声内；可以确认 branch 的内存不构成约束，12 与 16 都安全。按与 demo 扫描相同的 1:4 比例选择 12。

### 5.3 阶段耗时（B48, demo K=6）

| 配置 | forward (s) | backward (s) | all-reduce (s) | optimizer (s) | 总 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无 GC freeze | 0.845 | 0.809 | 0.011 | 0.011 | 1.680 |
| **GC freeze** | **0.764** | **0.813** | **0.037** | **0.011** | **1.636** |

阶段数字是带 `torch.cuda.synchronize()` 的探针测量（median，第 3–10 步），与不插桩 sweep 的 B48 步时 1.668 s 基本一致。all-reduce 仅约 1–3%；主要时间是 forward+backward，说明没有通信瓶颈，batch 摊薄的是每步固定的 CPU/launch 税。GC freeze 的收益约 2.6%，接近 ±3% 噪声，只能算“低成本、略优”。

### 5.4 评测开销

`final_smoke`（B48、branch 12、`val_per_l=32`）实测：

- 训练 2 步 + 完整评估 255.5 s；其中评估覆盖 `[445, 736×6]` 个 demo 验证样本、2300 个 branch triplet 与随机验证。
- 只用 rank 0 评测，其余 rank 在 NCCL barrier 等待（GPU 看起来忙但不在做有效工作）。
- 按每 500 步评测，30k 步有 60 次，约 4.2 h；改为每 1000 步约 2.1 h。该决定会改变计划中的 eval 频率，但保留 `val_per_l=32` 与完整 branch 验证。

### 5.5 正式长跑（已完成）

- 作业 `dlc1qtohzfu528ea` 状态 **Succeeded**，30,000 步完成，无 NaN/OOM；总墙钟约 8.6 h，`step_sec` 均值 0.769 s/步，峰值 `torch` 分配 96.9 GB。
- step 0 评估 `mean_core=0.6794`、`mean_total=0.7625`、branch `match_full=0.6896`（与 `final_smoke` 的 0.6899 一致）。
- 最终 step 30k：`mean_core=0.3496`、`mean_total=0.3709`、branch `match_full=0.9566`；best core 为 23k（0.3221），best branch 为 26k（0.9569）。验证在 23k 后进入平台。
- 实际训练计时合计 6.41 h（demo 0.95 s/步、branch 0.50 s/步、random 0.81 s/步），其余约 2 h 为 31 次完整验证（step 0 加每 1k 步）。
- 正式混合源的 nvidia-smi 活跃采样均值约 42%（早期约 400 步、128 个 5 s 采样；无评测阶段），低于固定 demo K=6 的 74%。原因是每一步的 K 在 0..6 变化、random/branch 步更短（branch 全局 batch 96），以及每步 source/K 的 CPU/广播开销；按平均 global batch 288 与 0.79 s/步估算吞吐约 360 samples/s。可考虑提高 branch batch（会改变分支样本权重）、按 K 自适应 batch、分布式评测，或对 predictor 块做 `torch.compile`/CUDA Graphs（当前未做）。

## 6. 结论

| 目标 | 结论 | 依据 |
| --- | --- | --- |
| 8 卡 DDP 稳定且可启动 | ✅ 达成 | `dlc5x0mbvo6vehqw` 10 步 smoke；`dlc1rdkvm31143va` 真实 eval smoke；正式 30k 作业 `dlc1qtohzfu528ea` **Succeeded**、无 NaN/OOM |
| 吞吐随 batch 提升 | ✅ 达成 | B4→B48：24.3→230.2 samples/s（×9.5） |
| 显存留安全余量 | ✅ 达成（B48）/ ❌（B64） | B48 实测 105.1/143.8 GB；B64 139.5/143.8 GB |
| 定位固定开销 | ✅ 部分达成 | 分阶段 1.64 s；all-reduce 不是瓶颈，forward/backward 内的 CPU/launch 税仍需 compile 验证 |
| 控制 eval 在墙钟中的占比 | ⚠️ 部分达成 | 实测 255 s/次；改为 1000 步间隔；尚未做分布式 eval |
| 30k 长跑稳定收敛 | ✅ 达成 | 总墙钟约 8.6 h；`step_sec` 均值 0.769 s/步、峰值 96.9 GB；val `mean_core` 0.6794→0.3496、branch full 0.6896→0.9566，23k 后进入平台 |

## 7. 问题、风险与未覆盖项

- 已知问题：短程扫描使用固定 demo K=6 最坏情形；正式混合源 30k 全程平均 0.769 s/步（demo 0.95、branch 0.50、random 0.81 s/步），与早期 0.977 s/步的差别来自 branch/random 混合比例。
- 已知问题：B64 距离 OOM 只有约 4 GB，不能用于长跑；B48 在 30k 长跑（含 31 次 eval）中峰值分配 96.9 GB，未出现 OOM。
- 已知问题：每卡 B48 使全局 batch 变成原来的 24 倍（相对计划的全局 16），但 LR 5e-6/5e-5 未按 batch 放大；这是为避免无验证的优化语义变化而做的保守选择。本次未做 LR/batch 对照，后续 run 应系统比较 LR scaling，而非在长跑中途改 LR。
- 已知问题：eval 只在 rank 0 上跑；其余 7 卡等待；`eval_every=1000` 是性能/观测量折中，不是分布式评测。
- 风险：`torch.compile` / CUDA Graphs 未尝试；V-JEPA 的自定义方法（transition/read_state）和变长 K/L 使编译可能需要按源/K/batch 特化，收益/风险需单独实验。
- 未覆盖：B48 在更大模型/更高分辨率或更长序列下的显存边界；分布式评测与 `torch.compile`/CUDA Graphs 的收益；更广任务与多 seed 的下游复现。**已完成的下游复评见** `docs/创新点/Task9_G05_动作打分_500点扩展验证.md`：500 点 Top-1 67.4%、Pairwise 77.3%、Spearman 0.355，Top-1 低于 always-correct 73.4%；8 点 7/8 是 pilot。MPC 仅参考（平均 113.0 步，旧 raw-scratch 109.7）。

## 8. 后续工作

| 优先级 | 事项 | 验证方式 |
| --- | --- | --- |
| P0 | ✅ 盯完正式 30k（loss / val mean_core / branch match / 显存） | 已读取 `dlc_train.log`、`*_val.jsonl`、`gpu_metrics.csv`；无 NaN/OOM |
| P1 | 分布式评测（8 rank 分片 + all_reduce 指标） | 同一步上与 rank0-only 评测对齐到 1e-4 内，同时墙钟降到约 1/8 |
| P1 | 按 global batch 重调 LR（若 loss 下降过慢） | 短程 500–1000 步对比 val mean_core / branch match；不改变数据与模型 |
| P2 | forward/backward 的 `torch.compile` / CUDA Graphs 分模块实验 | 固定形状 K/来源，对比 samples/s 与 eval 数值等价性 |
| P2 | 混合源稳态吞吐与长期显存 | 正式训练首 100 步和 1k/2k 评测点的采样统计 |

## 9. 附录

### 9.1 证据文件

| 文件 / 路径 | 内容 |
| --- | --- |
| `/mnt/data/wm_robust_vla_weights/task9_v33_perf_sweep/` | demo/branch batch 扫描的 `dlc_train.log`、train JSONL、`gpu_metrics.csv` |
| `/mnt/data/wm_robust_vla_weights/task9_v33_perf_stages/` | B48 阶段计时（无 GC / 有 GC） |
| `/mnt/data/wm_robust_vla_weights/task9_v33_final_smoke/` | 最终配置的真实 eval smoke（含 val log、256 s 评测记录） |
| `/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/` | 正式 30k 作业的输出目录 |
| `/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale/` | 82,454 帧数据 + 70k branch progress 标签 |

### 9.2 原始日志片段

```text
# final_smoke (B48, branch12), val step 2:
elapsed 255.472 s
mean_core 0.8547; branch match_full 0.6899
# perf stage probe (B48, demo K6, no GC):
fwd 0.845 s; bwd 0.809 s; sync 0.011 s; opt 0.011 s; total 1.680 s
```

### 9.3 参考链接

- StarVLA DLC 训练指南：`/root/workspace/starvla/docs/guides/training_quickstart.md`（访问日期 2026-12-25）
- train-perf-tuning：`/root/workspace/agent-skills/train-perf-tuning/SKILL.md`（访问日期 2026-12-25）
- PAI-DLC 控制台：`https://pai.console.aliyun.com/?regionId=cn-beijing#/dlc-jobs`（访问日期 2026-12-25）

## 10. 最佳配置（Best Configuration）

| 配置键 | 值 | 位置 | 理由 | 回退值 |
| --- | --- | --- | --- | --- |
| `GPUS` | 8 | `scripts/dlc/run_task9_v33_scale.sh` | 单节点 8 卡 DDP；1 节点配额 | 1（本地单卡） |
| 每卡 batch | 48 | 同上（`BATCH`） | B48 吞吐 230 samples/s、实测显存 105 GB，留 39 GB | 32（显存更保守） |
| branch batch | 12 | 同上（`BRANCH_BATCH`） | 保持 demo:branch=4:1；显存仅 18 GB | 8 |
| 全局 batch | 384（branch 96） | 8 × 每卡 | 与 B48 配对；记录在 config JSON | 256（每卡32） |
| 步数 | 30,000 | `STEPS` | 用户要求长跑观察收敛 | 10,000 试跑 |
| LR | base 5e-6 / new 5e-5 | `LR_BASE/LR_NEW` | 沿用已有配置，避免无验证的 LR 放大 | 2.45e-5/2.45e-4（√24 缩放，需单独验证） |
| warmup | 500 | `WARMUP` | 维持原计划 | 200 |
| source 概率 | demo .50 / branch .35 / random .15 | `run_task9_v33_scale.sh` | 维持原计划 | — |
| eval 间隔 | 1,000 | `EVAL_EVERY` | 实测 eval 255 s/次；1000 步约 2.1 h | 500（原计划，约 +2.1 h） |
| `val_per_l` | 32 | `VAL_PER_L` | 保持 eval 口径 | 16 |
| save 间隔 | 2,500 | `SAVE_EVERY` | 原计划 | 5,000 |
| GC freeze | on | wrapper 默认 | 低风险，中位数约 2.6% 提速 | off |
| 梯度同步 | 手写 all-reduce（不用 DDP 包装） | trainer | 自定义方法调用；实测 0.01–0.04 s/步 | DDP 包装（需重构 forward） |
| 评测 | rank0-only | trainer | 当前实现简单；每 1000 步 | 分布式 eval（待实现） |

可复制启动命令：

```bash
cd /root/workspace/vla-wm
bash scripts/dlc/launch_task9_v33_scale.sh --run-id <unique-run-id> --name <job-name>
# 默认：8 GPU / per-GPU batch 48 / branch batch 12 / 30k / eval 1000 / save 2500 / GC freeze
# 首步基线评估（step 0）保留；如要跳过：
#   -- --skip-init-eval
```

稳态吞吐 / 每步耗时 / 峰值显存（短程实测）：demo K=6 230.2 samples/s、1.668 s/步、105.1 GB 实测；branch K=1 147.7 samples/s、0.650 s/步、18.2 GB。数值验收：final_smoke 的 val JSON 成功写出，`branch`、`random` 与 `0..6` 指标齐全；显存无 OOM；代码版本 `9124965`。回退触发条件：训练 OOM、出现 NaN、或前 1k 步 val mean_core 不下降；回退到 B32/B16 或修改 LR 后重跑。复现验证清单：按上面命令提交 smoke（20 步固定源 demo K=6）并用 `steady_throughput.py` 核对 230 samples/s ±5%，以及运行最终 eval smoke 核对 255 s 左右的评测语义。依赖：StarVLA DLC launcher、资源配额 `quota1p18mbugdq4`、镜像 `starvla_train_orion:0819-flat`、CPFS 数据/权重与 StarVLA 预建 venv。

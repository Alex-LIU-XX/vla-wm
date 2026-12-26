---
name: vla-wm-dlc-training
description: 在阿里云 PAI-DLC 单节点 8×L20X 上同步 vla-wm 代码、校验 CPFS 数据、提交/监控/续训 task9 v3.3 世界模型训练。覆盖 8 卡 DDP、CPFS 路径映射、数据转换（本项目是离线 NumPy，不是 LeRobot）、batch 扫描与性能回归。当用户说「用 DLC 训」「8 卡训练」「把 vla-wm 训练挂到阿里云」时使用。
---

# vla-wm · 阿里云 DLC 8 卡训练

本文件是 **vla-wm 项目专用**的 DLC 启动 skill。通用的 `agent-skills/aliyun-dlc-training` 走
YAML + 审核 + 确认门禁；本项目训练入口、数据和性能记录已经固定在下面几步，照做即可。

> 当前已验证配置：1 节点 8×L20X 140GB、DDP、每卡 batch 48、branch batch 12、30k 步、eval 每 1000 步、GC freeze。
> 最近一次正式训练作业：`dlc1qtohzfu528ea`（`wm-v33-scale-8gpu`，2026-12-26 00:18 CST 提交）。
> 性能细节与负结果：`docs/perf/task9_v33_8gpu_training_2026-12-26.md`。

## 0. 一分钟版

```bash
# 1) 代码提交后（推荐干净树），提交正式 8 卡训练（自动同步代码到 CPFS）
cd /root/workspace/vla-wm
bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_scale_8gpu --name wm-v33-scale-8gpu

# 2) 看作业状态 / 日志
bash scripts/dlc/status.sh <job-id> --logs 80

# 3) 直接看 CPFS 训练日志（8 卡 DLC 与开发机共享）
tail -f /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/dlc_train.log
```

默认配置就是当前最佳配置；如要冒烟或覆盖超参，在 `--` 后追加 trainer 参数（后出现的参数覆盖默认值）：

```bash
# 8 卡 20 步吞吐冒烟（固定 demo K=6）
bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_smoke -- \
  --steps 20 --batch 48 --perf-source demo --perf-k 6 --skip-init-eval --eval-every 0 --save-every 0

# 只跑 100 步正式混合数据（仍会做 100 步内评估的按 eval-every）
bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_try100 -- \
  --steps 100 --eval-every 100 --save-every 100
```

## 1. 组件与路径（最关键）

| 角色 | 开发机路径 | DLC 容器路径 | 说明 |
| --- | --- | --- | --- |
| 本仓库 | `/root/workspace/vla-wm` | — | 源仓库；提交时由 DLC 任务用 CPFS 快照 |
| 代码快照 | `/mnt/all/users/alex/vla-wm-code` | `/mnt/data/users/alex/vla-wm-code` | `sync_code.sh` 写入；同一物理目录 |
| task9 demo 数据 | `/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz` | `/mnt/data/users/alex/wm_robust_vla_data/jepa_ac/task9_20hz` | 20 Hz 成功演示（4,454 帧） |
| 82k 放量数据 | `/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale` | `/mnt/data/users/alex/wm_robust_vla_data/jepa_ac/task9_v33_scale` | branch 70k + random 8k + 标签 |
| 权重 | `/mnt/data/wm_robust_vla_weights` | `/mnt/data/users/alex/wm_robust_vla_weights` | 官方 V-JEPA / raw-scratch best / 输出 |
| 训练输出 | `/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale` | 同一物理目录 | checkpoints / JSONL / 日志 / `gpu_metrics.csv` |

> **开发机 `/mnt/data` 与容器 `/mnt/data` 不是同一层**：容器 `/mnt/data` 是 CPFS 根，
> 开发机个人的文件要从 `/mnt/data/users/alex/...` 或 `/mnt/all/users/alex/...` 对应进去。
> 本 skill 的 `run_task9_v33_scale.sh` 已把容器路径默认成 `/mnt/data/users/alex/...`；不要直接照抄
> 开发机的 `/mnt/data/wm_robust_vla_weights` 到容器里。

代码/数据/权重都在 CPFS 上；DLC 镜像里的 `/usr/bin/python` 是 3.12、没有 torch，训练用
StarVLA 在 CPFS 上预建的 venv：

```text
已知可用：/mnt/data/code/repo_0132362_d0896d5e/.venv/bin/python
Python 3.10.19 / torch 2.6.0+cu124 / numpy 2.2.6 / timm 1.0.28
```

`run_task9_v33_scale.sh` 里 `PY` 默认指这个路径；如换 env，在提交时注入：

```bash
bash scripts/dlc/launch_task9_v33_scale.sh --env DLC_PYTHON=/mnt/data/code/<repo>/.venv/bin/python ...
```

## 2. 前置检查（每次启动前）

1. **代码干净并已 commit**：`git status --short` 为空最好；`sync_code.sh` 会把当前树（含未提交改动）
   copy 到 CPFS，并写 `CODE_VERSION.txt`（含 `dirty=0/1`）。未提交改动会让复现标记 `dirty=1`。
2. **CPFS 与数据**：在容器视角检查（下面的 canary 命令）：

   ```bash
   ls /mnt/data/users/alex/wm_robust_vla_data/jepa_ac/task9_v33_scale
   # 应有 branch_features_ext_2ac.npy, branch_progress.npy, random_progress.npy,
   # branch_start_progress.npy, raw/branch_frames_256.npy ...
   ```

3. **过程分标签**：`branch_progress.npy` 必须已生成（`[1000,3,23]`），否则 branch 的
   value/reward/cum loss 会被跳过。当前 70k 标签已完成（2026-12-25）。
4. **权重**：`task9_vjepa_value_v32_raw_scratch/..._seed0_best.pt` 与官方
   `vjepa2_ac/vjepa2-ac-vitg.pt` 存在。
5. **DLC 凭证与配额**：开发机可访问 `http://localhost:7002/api/v1/credentials/0` 或设置了
   `ALIBABA_CLOUD_ACCESS_KEY_ID/SECRET`；`quota1p18mbugdq4` 是 1 节点 8 卡配额，同一时间通常只能
   跑一个 8 卡作业。
6. **代码/launcher 依赖**：本机的 StarVLA DLC launcher：
   `/root/workspace/starvla/scripts/dlc/launch_train.sh`（可用 `STARVLA` / `DLC_LAUNCHER` 环境变量覆盖）。
   提交时会用默认镜像 `starvla_train_orion:0819-flat`、8×L20X、CPFS 根挂载 `/mnt/data`。

## 3. 数据转换（本项目要做什么、不要做什么）

### 3.1 当前数据无需转 LeRobot

vla-wm 的输入是**已经准备好的离线 NumPy**：V-JEPA encoder 特征（fp16，256×1408）、7D state、raw OSC
action、Yuheng 4B progress。**不需要** StarVLA PI0.5 的 LeRobot 转换，也不要在 DLC 容器里重新跑
encoder / Yuheng。数据物理位置不变，只是容器路径多一层 `users/alex/`，见 §1。

如果需要重建 task9 v33 数据（开发机执行，约 1.5 h 采集 + 特征/打标）：

```bash
cd /root/workspace/vla-wm
bash scripts/build_task9_v33_scale_data.sh
# 产出: /mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale/
# 采集: 50 demo (4,454) + 1,000 branch points × 3 类 × 23 L (70,000)
#       + 100 random eps × 80 步 (8,000)
```

之后 DLC 只需把 `--data-dir`/`--data31-dir` 指向容器路径即可。`run_task9_v33_scale.sh` 默认已经指向
82k 目录；换任务时在 `--` 后追加 `--data-dir /mnt/data/users/alex/...`、`--data31-dir ...`。

数据格式速查（2026-12-25 实测）：

| 数组 | 形状 | 说明 |
| --- | --- | --- |
| `task9_v33_scale/branch_features_ext_2ac.npy` | `(70000,256,1408) fp16` | branch 帧特征，50.4 GB 级 |
| `task9_v33_scale/random_features_ext_2ac.npy` | `(8000,256,1408) fp16` | random 帧特征 |
| `task9_v33_scale/branch_progress.npy` | `(1000,3,23)` | correct/opposite/random × 23 个 L |
| `task9_v33_scale/branch_start_progress.npy` | `(1000,)` | 每个分支起点的 Yuheng progress |
| `task9_v33_scale/random_progress.npy` | `(8000,)` | 随机帧 progress |
| `task9_20hz/features_ext_2ac.npy` | `(4454,256,1408) fp16` | demo 特征（复用旧数据） |

Yuheng 过程分质量检查（2026-12-25）：correct 分支 `Δp>0` 94.4%、opposite 12.0%、random 75.0%；
三分支平均 progress 0.548 / 0.168 / 0.398；start progress 与 demo 步号的 episode 内 Spearman
均值 0.975。反事实方向与过程分一致，适合 branch value loss。

### 3.2 新任务怎么“转换”

重复 task9 的做法：新任务的 LIBERO 成功 demo → 用 `tools/collect_task9_v31_data.py` 采随机/反事实帧
→ `tools/prepare_task9_v31_data.py` 存 state7/action/feature → `tools/label_task9_v31_progress.py` 用
Yuheng 打 dense progress。最后把输出放在 CPFS 的 `users/alex/wm_robust_vla_data/jepa_ac/<dataset>`。
训练器仍用 task9 的 `TRAIN_EPS/VAL_EPS` 常量；换 episode 范围时改这些常量或增加配置。

> 若将来要训练 **StarVLA PI0.5 policy**（不是本世界模型），那才需要按
> `starvla/docs/guides/agent_skills/integrate-starvla-dataset` 把数据转成 LeRobot；那条路线与这个
> vla-wm DLC skill 不是同一套模型/数据。

## 4. 提交训练

### 4.1 冒烟（建议首次/改代码后）

```bash
# DLC canary：确认 8 GPU、镜像内 Python、CPFS 挂载（约 1 min，直接走 StarVLA launcher）
cd /root/workspace/starvla
bash scripts/dlc/launch_train.sh --run-id wm_canary --command \
  "hostname; nvidia-smi -L; ls /mnt/data/users/alex/wm_robust_vla_data; /mnt/data/code/repo_0132362_d0896d5e/.venv/bin/python -c 'import torch;print(torch.__version__,torch.cuda.device_count())'" \
  --replicas 1 --gpus 8 --mount-shared
```

更实用的链路检查是 20 步 `--perf-source` 冒烟：
>
> ```bash
> bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_smoke -- \
>   --steps 20 --batch 48 --branch-batch 12 --perf-source demo --perf-k 6 \
>   --skip-init-eval --eval-every 0 --save-every 0 --name smoke --out-dir /mnt/data/users/alex/wm_robust_vla_weights/task9_v33_smoke
> ```
>
> `--out-dir` 用容器路径；提交脚本会跟着把日志放那里。

### 4.2 正式提交（当前最佳配置）

```bash
cd /root/workspace/vla-wm
bash scripts/dlc/launch_task9_v33_scale.sh \
  --run-id wm_v33_scale_8gpu --name wm-v33-scale-8gpu
```

脚本会：`sync_code.sh` → 把当前 `python`/`scripts`/`src` 拷到 CPFS 快照 → 用 StarVLA DLC launcher 提交
`--command "bash /mnt/data/users/alex/vla-wm-code/scripts/dlc/run_task9_v33_scale.sh"`。

默认训练超参（`scripts/dlc/run_task9_v33_scale.sh`）：

| 项 | 值 | 备注 |
| --- | --- | --- |
| 节点 / GPU | 1 × 8×L20X 140GB | DDP via `torch.distributed.run --standalone` |
| 每卡 batch | 48（全局 384） | B64 显存贴边，弃用 |
| branch batch | 12（全局 96） | 保持 demo:branch = 4:1 |
| 步数 | 30,000 | 起点 raw-scratch best |
| 采样 | demo 0.50 / branch 0.35 / random 0.15 | 原计划 |
| LR | 5e-6 (base) / 5e-5 (new) | 未按 global batch 放大；保守 |
| warmup | 500 | cosine 总长 30k |
| eval | 每 1,000 步，`val_per_l=32` | 实测 255 s/次；原计划 500 改为 1000 |
| save | 每 2,500 步 | 另存 best / best_branch / last |
| 梯度同步 | 手写 all-reduce | 不用 DDP 包装（模型是自定义方法调用） |
| GC freeze | on | 低风险，约 2–3% |
| 初始评估 | step 0 一次 | 可在 `--` 后加 `--skip-init-eval` 跳过 |

**与最初 plan 的差异**：原 plan 的单 GPU BS16 在 8 卡上如果保持全局 BS16 需每卡 2，GPU 利用率
很低；依据 `train-perf-tuning` 扫描，改为每卡 48（全局 384）。同时 eval 500→1000 以避开
rank0-only eval 的 4.2 h 额外开销。LR 未放大，若前 1–2k 步 loss 下降过慢，另开 run 做 LR 对照，
不要在长跑中改 LR。

### 4.3 提交脚本可传参

- `--run-id NAME`（必需，DLC 作业显示名/日志名；建议唯一）
- `--name DISPLAY`
- `--gpus 8`、`--priority 1`、`--resource-id <id>`
- `--env KEY=VALUE`：前缀到远端命令，可多次（如 `DLC_PYTHON=...`、`GPU_METRICS=0`）
- `--no-sync` / `--dry-run`
- `--` 后全部是 trainer 参数（后出现覆盖默认）：`--steps`、`--batch`、`--branch-batch`、`--eval-every`、
  `--save-every`、`--resume`、`--out-dir`、`--name`、`--perf-source`、`--perf-k`、`--gc-freeze` 等。

## 5. 监控

```bash
# 作业状态 + 最近 pod 日志（通过 PAI-DLC SDK；需要 uv 或已装 SDK）
bash scripts/dlc/status.sh dlc1qtohzfu528ea --logs 80

# 直接读 CPFS（开发机与容器同一物理目录；日志会写这里）
tail -f /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/dlc_train.log

# 每步 JSONL（rank0 写）
tail -f /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_train.jsonl
# 每次 eval（rank0 写）
tail -f /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_val.jsonl
# GPU 利用率/显存/功耗（容器内每 5 s 采样 8 卡）
head -5 /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/gpu_metrics.csv
```

- 进度行每 50 步打印一次；`VAL step ...` 行在评估时出现。
- 吞吐解析可用 `agent-skills/train-perf-tuning/steady_throughput.py`。正式混合源的日志不打印
  `Step ... timing/...` 行（那是 perf probe 模式）；直接从 JSONL 的 `step_sec` 求均值。
- `--perf-source demo/branch/random` 才会输出机器可读的 `Step ... timing/model=...`；用于对比，不是正式训练。

## 6. 续训 / 产物

- 输出：`task9_vjepa_value_v33_scale_seed0_best.pt`、`..._best_branch.pt`、`..._step{2500..30000}.pt`、
  `..._last.pt`；`*_config.json` 记录实际参数、world_size、LR、数据 split。
- 作业预占或失败时，从最近的 `*_stepXXXX.pt` 续训（只加载模型权重；优化器/步数/调度重新开始；
  同一个 `--name` 会清空 train log，建议换 `--name` 或留档旧日志）：

  ```bash
  bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_scale_resume -- \
    --resume /mnt/data/users/alex/wm_robust_vla_weights/task9_vjepa_value_v33_scale/task9_vjepa_value_v33_scale_seed0_step10000.pt \
    --name task9_vjepa_value_v33_scale_resume --steps 20000 \
    --out-dir /mnt/data/users/alex/wm_robust_vla_weights/task9_vjepa_value_v33_scale_resume
  ```

- 8 卡配额同一时间通常只能跑一个作业；第二个会 Queuing。多卡配额换 `--resource-id`。
- 训练完的 G0.5 排序/闭环 MPC 不在本 skill 范围；旧脚本见 `scripts/score_task9_v33_checkpoints.sh` 等。

## 7. 性能记录（摘要）

完整报告：`docs/perf/task9_v33_8gpu_training_2026-12-26.md`。

- demo K=6 固定源、B4→B48：吞吐 24.3→230.2 samples/s（×9.5），步时 1.32→1.67 s，实测显存
  17→105 GB；B64 达 270 samples/s 但显存 139.5/143.8 GB，弃用。
- branch K=1：batch 12 峰值仅 18 GB、0.65 s/步；不是显存瓶颈。
- B48 阶段探针：forward 0.76 s、backward 0.81 s、all-reduce 0.04 s、opt 0.01 s；同步不是瓶颈，
  固定开销主要在前向/反向里的 CPU/launch 税。
- 评测 rank0-only，实测 255 s/次（`val_per_l=32`）；因此 eval 间隔改成 1000 步。分布式 eval 是后续 P1。
- 未做：torch.compile / CUDA Graphs；优化器/前向路径的进一步内核融合。

## 8. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `ModuleNotFoundError: torch` | 容器系统 python 是 3.12，无 torch；用 `DLC_PYTHON` 指 StarVLA venv |
| `/mnt/data/wm_robust_vla_weights` 找不到 | 容器路径是 `/mnt/data/users/alex/...`；见 §1 映射 |
| `--command` 提交后代码没更新 | `--command` 不自动同步代码；用本 skill 的 `launch_task9_v33_scale.sh`（内含 `sync_code.sh`）或手动同步 |
| 任务立刻失败/无日志 | 先看 `status.sh <job> --logs 80` 或控制台；检查代码快照路径和权限 |
| OOM | 训练 B64/过大 branch 会贴边；退回默认 B48/branch12；不要在此前 eval 同时加大 |
| branch 有 NaN / loss 不降 | 检查 `branch_progress.npy` 形状与是否被读取（日志打印 `branch train/val triplets ... progress True`） |
| 作业一直 EnvPreparing/Pending | DLC 配额排队或驱动准备；等或看控制台；同一配额通常只跑一个 8 卡任务 |
| 代码版本 `dirty=1` | 提交前 commit；`CODE_VERSION.txt` 会标记。仅文档改动一般不影响，但最好干净 |
| 中文路径/空格 | 训练路径全英文；不要在命令行参数里写带空格路径（`sync_code.sh` 使用 tar/rsync） |

## 9. 本次已验证记录（2026-12-25/26）

- 数据采集 82,454 帧（1.5 h 采集），特征/动作/state 与 Yuheng 70k branch progress 完成；校验
  branch valid triplet 20,687/2,300。
- DLC canary：`dlckm82rv6gnc3wq`（8×L20X、Python 3.10/torch 2.6 可用、CPFS 路径可见）。
- DDP smoke：`dlc5x0mbvo6vehqw`（8 卡 10 步成功，loss 正常）。
- 最终配置 eval smoke：`dlc1rdkvm31143va`（B48/branch12，真实 val JSON 写入，4 个 checkpoint 保存）。
- 正式 30k 作业：`dlc1qtohzfu528ea`（`wm-v33-scale-8gpu`，2026-12-26 00:18 CST 提交）**状态
  Succeeded**；30,000 步完成，无 NaN/OOM，总墙钟约 8.6 h，训练计时均值 0.769 s/步、峰值分配 96.9 GB。
  step 0 → 30k：val `mean_core` 0.6794 → 0.3496（best 0.3221@23k），branch `match_full` 0.6896 →
  0.9566（best 0.9569@26k），random K=1/2 L1 0.1806/0.1766 → 0.0219/0.0212。验证在 23k 后进入平台。
  混合源 GPU 利用率约 42%，低于固定 demo K=6 的 74%；提升方向与代价见性能报告。
  500 点扩展验证中 23k 为 Top-1 67.4%、Pairwise 77.3%、Spearman 0.355（低于 always-correct 73.4%）；8 点 7/8 是 pilot；
  闭环 MPC 仅作参考（平均 113.0 步，旧 raw-scratch 109.7）；branch `match_dev` 仍为 chance（0.3335）。下游默认用 `best.pt`（23k），
  不要默认用 last；完整结果见 `docs/创新点/Task9_G05_动作打分_500点扩展验证.md` 与 `docs/创新点/Task9_VJEPA_AR_Value_v33_scale实验报告.md`。

## 10. 最小复现清单（Checklist）

- [ ] `git status` 干净，代码已 commit；`src/vjepa2_code/`、`run/`、`scripts/dlc/` 都在快照里
- [ ] DLC 凭证/配额可用；镜像/资源 ID 未变（`quota1p18mbugdq4`、`starvla_train_orion:0819-flat`）
- [ ] `task9_20hz` 与 `task9_v33_scale` 在 CPFS；`branch_progress.npy` `(1000,3,23)` 存在
- [ ] `vjepa2-ac-vitg.pt`、`task9_vjepa_value_v32_raw_scratch_*_best.pt` 存在
- [ ] StarVLA venv 可 import torch（`DLC_PYTHON`）
- [ ] 先 canary / 20 步 smoke，再提交 30k；记录 job id 与 `CODE_VERSION.txt`
- [ ] 首次 eval 后确认 loss/val/显存；若异常按 §7/性能报告回退

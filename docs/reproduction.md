# vla-wm 复现指南

> 目标：拿到 `vla-wm` 后，按最短路径复现 task9 世界模型、G0.5 动作打分/闭环 MPC，以及 task9→task0 few-shot。  
> 说明：本指南整理自已完成的实验；2026-12-25 改名后跑过 10 步训练 smoke 和 G0.5 MPC `--help`。**没有在干净机器上重新跑完整 3000 步训练/完整评测**；下面列出的指标来自已有实验，作为验收参考，不是本次新跑的结论。

| 项目 | 内容 |
|---|---|
| 复现目标 | task9 v3.2 raw-action / raw-scratch 世界模型；G0.5 动作打分/闭环 MPC；可选 task9→task0 few-shot |
| 不包含 | GalaxeaVLA 的完整 AR/FM 20k VLA 训练（需要 GalaxeaVLA 配方和 8×H200 资源）；旧 WM/早期实验 |
| 代码版本 | `vla-wm` main；外部代码库版本见 §1 |
| 当前环境 | Python 3.10.16，PyTorch 2.7.1+cu128，单卡 RTX 4090 46 GB |
| 参考数据规模 | `jepa_ac` 约 14.8 GB；V-JEPA 2-AC 11.76 GB；Yuheng-4B 17.76 GB；G0.5 AR 20k 约 11 GB |
| 预计耗时 | task9 3000 步训练约 37 分钟（BS4）；BS16 约 16–18 小时；数据/权重准备另计 |

## 1. 必须准备的代码库

下面这些**不在 `vla-wm` 内**，需要单独准备；`src/vjepa2_code` 已随仓库 vendored，不需要单独 clone V-JEPA。

| 代码库 | 当前路径 | 版本 / 来源 | 用来做什么 |
|---|---|---|---|
| **vla-wm** | `/root/workspace/vla-wm` | `https://github.com/Alex-LIU-XX/vla-wm` | 本仓库：世界模型、G0.5 打分/MPC、数据转换、报告 |
| **GalaxeaVLA** | `/root/workspace/GalaxeaVLA` | `1b80d53`，`https://github.com/Alex-LIU-XX/GalaxeaVLA-alex.git` | G0.5 VLA policy/training/eval、`.venv`、`.env`、LIBERO eval utils、LeRobot 数据 |
| **GalaxeaVLA_dlc** | `/root/workspace/GalaxeaVLA_dlc` | `e5171de`，同一 remote 的 DLC 工作副本 | 部分 G0.5 rollout/MPC 脚本的 `G05` 根；`scripts/run_eval.sh` 的 policy server |
| **LIBERO-plus** | `/root/workspace/LIBERO-plus` | `4976dc3`，`https://github.com/sylvestf/LIBERO-plus.git` | LIBERO-Plus 仿真/评测、task9 数据采集 |
| **base LIBERO** | `/mnt/shared/asset/libero/LIBERO` | `8f1084e`，`https://github.com/Lifelong-Robot-Learning/LIBERO.git` | base LIBERO 任务定义、初始状态、仿真环境 |
| **Yuheng** | `/root/workspace/Yuheng` | `9c761aa`，`https://github.com/primotion-ai/Yuheng.git` | Yuheng-4B dense progress 标注 |
| **V-JEPA 2** | `src/vjepa2_code/`（已 vendored） | `204698b`，`https://github.com/facebookresearch/vjepa2.git` | V-JEPA 2-AC encoder/predictor 及本地 value predictor |

> `GalaxeaVLA-alex` 若无法访问，请向作者确认权限，或改成自己的 GalaxeaVLA 镜像并把代码中的路径/`G05` 指过去。  
> 当前 `GalaxeaVLA` 和 `GalaxeaVLA_dlc` 是两个不同路径；代码里 `G05` 大部分指 `GalaxeaVLA_dlc`，而 `scripts/run_eval.sh` 也 `cd` 到 `GalaxeaVLA_dlc`。迁移时建议统一成一份。

## 2. 必须准备的环境

| 环境 | 位置 | 说明 |
|---|---|---|
| 主 Python 环境 | `/root/workspace/GalaxeaVLA/.venv` | Python 3.10.16；PyTorch 2.7.1+cu128；含 V-JEPA/世界模型依赖 |
| LIBERO 环境 | `/root/workspace/LIBERO-plus/.venv` | LIBERO/robosuite 仿真与 LIBERO-Plus 评测 |
| Yuheng 额外依赖 | `/mnt/data/yuheng_deps` | 放在 GalaxeaVLA venv 的 `sys.path` 前 |
| 环境变量文件 | `/root/workspace/GalaxeaVLA/.env` | `source` 后提供 torchcodec/NPP 等库路径 |
| MuJoCo 渲染 | `MUJOCO_GL=egl` | headless 仿真渲染 |

准备顺序：

```bash
# 1) GalaxeaVLA 主环境（官方 uv lock）
cd /root/workspace/GalaxeaVLA
uv sync --index-strategy unsafe-best-match

# 2) LIBERO-plus 环境
# 按 /root/workspace/LIBERO-plus/README.md 创建 .venv 并安装依赖

# 3) Yuheng 环境
# 按 /root/workspace/Yuheng/README.md 安装；当前机器把依赖放在 /mnt/data/yuheng_deps
# Yuheng-4B 权重见 §3。transformers 4.57 的 tokenizer 兼容补丁见 §7。

# 4) 主会话
source /root/workspace/GalaxeaVLA/.env
export MUJOCO_GL=egl
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
```

## 3. 必须准备的数据、权重与生成资产

### 3.1 代码仓库里自带的小参考数据

`data/` 下已入库：

| 文件 | 用途 |
|---|---|
| `data/demo_stove.npz` | task9 单条 demo 的 states/actions/states7 |
| `data/task9_demo_actions.npz` | task9 50 条 demo 的逐 episode actions/states |
| `data/task9_demo_init_map.json` | demo episode → LIBERO 初始状态映射 |
| `data/task9_demo_lengths.json` | demo 长度 |

大参考数据集（one_demo_stove、random_recovery 等）是 `/mnt/data` 的软链，不随仓库分发。

### 3.2 20Hz / 反事实 / 随机数据（约 14.8 GB）

| 路径 | 大小 | 内容 |
|---|---:|---|
| `/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/` | 3.9 GB | 50 条 task9 成功 demo / 4,454 帧；`features_ext_2ac.npy` 3.21 GB、raw frames 0.88 GB、`state7.npy`、`action7.npy`、`progress.npy` |
| `/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/` | 9.5 GB | 100 个反事实分支点 × 3 类 × 23 个 L；7000 帧 branch feature 5.05 GB；50 条随机轨迹 4000 帧 feature 2.88 GB；raw 2.1 GB |
| `/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot/` | 0.55 GB | task0 few-shot 632 帧及特征 |
| `/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot_yuheng/` | 软链 | 同上，换 Yuheng progress 标签 |

当前 `task9_20hz` 和 `task9_v31` 已经准备好，最小复现（训练/评测/MPC）直接使用它们即可。  
**如果要完全从 LIBERO 现场重建这两份数据**：`tools/extract_yuheng_progress_task9_20hz.py` 和 `tools/prepare_task9_20hz_data.py` 仍会读取旧 4fps 缓存（`meta_arrays.npz` / `frames_ext_256.npy`）做参考帧/一致性校验，而该旧缓存已在 2026-12-25 删除。最快的方法是先从作者处获取准备好的数据资产；若必须从头重建，需要恢复旧 4fps 缓存，或改脚本的参考帧逻辑。

### 3.3 必需权重

| 权重 | 路径 | 大小 |
|---|---|---:|
| 官方 V-JEPA 2-AC ViT-g | `/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt` | 11.76 GB |
| Yuheng-4B | `/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B/` | 17.76 GB |
| G0.5 AR 20k base | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt` | 约 11 GB |
| task9 raw-scratch value（训练产物） | `/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/` | 3 × 1.3 GB |
| task0 Yuheng few-shot（训练产物） | `/mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_yuheng/` | 2 × 1.3 GB |

官方 V-JEPA 2-AC 可从 Meta 发布页获取，再放到上述路径。G0.5 权重是当前实验用的 AR 20k base；换成你自己的 G0.5 checkpoint 时，更新 `G05_CKPT` 即可。  
离线 G0.5 动作打分还需要 `results/g05_task9_action_scoring/branches/`（由 `tools/collect_g05_task9_branches.py` 在 G0.5 server 上采集）；该目录约几百 MB，当前不入 git。

## 4. 最短复现路径

以下命令假设仓库在 `/root/workspace/vla-wm`（代码中有多处绝对路径；换目录请先按根 README 的 `grep` 迁移步骤替换）。从 `/root/workspace/vla-wm` 执行。

### 4.1 准备仓库

```bash
cd /root/workspace
git clone https://github.com/Alex-LIU-XX/vla-wm.git
# 另外把 §1 的 GalaxeaVLA / GalaxeaVLA_dlc / LIBERO-plus / Yuheng / base LIBERO 放到对应路径
```

### 4.2 快速 smoke（10 步训练）

先确认数据、模型和路径都能通，不用等完整训练：

```bash
cd /root/workspace/vla-wm
source /root/workspace/GalaxeaVLA/.env
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

$PY run/train_task9_vjepa_value_v31.py \
  --raw-action --init-v3 "" \
  --steps 10 --batch 2 --eval-every 0 --val-per-l 2 --skip-init-eval \
  --use-random --random-prob 0.1 --use-branch --branch-prob 0.5 --branch-batch 1 \
  --name smoke_vla_wm --out-dir /tmp/vla_wm_smoke
```

成功标志：打印 `model params 326.236555`、`branch train/val triplets {'train': 2065, 'val': 230}`，最后 `done smoke_vla_wm ...`。  
2026-12-25 实测约 9.2 秒。

### 4.3 训练 task9 raw-scratch 世界模型

```bash
cd /root/workspace/vla-wm
source /root/workspace/GalaxeaVLA/.env
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

$PY run/train_task9_vjepa_value_v31.py \
  --raw-action --init-v3 "" \
  --steps 3000 --batch 4 --eval-every 250 --val-per-l 8 --skip-init-eval \
  --use-random --random-prob 0.1 --use-branch --branch-prob 0.5 --branch-batch 2 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --lr-base 1e-5 --lr-new 1e-4 \
  --name task9_vjepa_value_v32_raw_scratch_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch
```

验收参考：`val mean core` 约 1.854 → 0.681，`branch match full` 约 0.703；训练 3000 步约 37 分钟（BS4，46 GB 4090）。  
要做更长/更大 batch（计划是 BS16、30k 步），见 `tools/scale_plan_section.html` 或仪表盘“规模化计划”页；当前指南只覆盖已跑过的 3000 步版本。

### 4.4 离线评测

```bash
cd /root/workspace/vla-wm
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
CKPT=/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/task9_vjepa_value_v32_raw_scratch_seed0_best.pt

$PY tools/evaluate_task9_vjepa_value_v31.py --checkpoint "$CKPT" \
  --out results/task9_value_v32/eval_raw_scratch.json --per-l 8
$PY tools/evaluate_task9_v31_branch.py --checkpoint "$CKPT" \
  --out results/task9_v31_branch_v32_raw_scratch.json
$PY tools/evaluate_task9_v31_random.py --checkpoint "$CKPT" \
  --out results/task9_v31_random_v32_raw_scratch.json
```

成功后 `results/` 下应出现三个 JSON；训练日志里也有逐步/验证 loss。

### 4.5 G0.5 动作打分与闭环 MPC

先启动 G0.5 policy server（另开一个终端；下面用当前实验的 AR 20k base 和 8899 端口）：

```bash
cd /root/workspace/GalaxeaVLA_dlc
source /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222/config/eval_plus_env.sh
/root/workspace/GalaxeaVLA/.venv/bin/python scripts/serve_policy_batched.py \
  --ckpt_path /mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt \
  --host 127.0.0.1 --port 8899 --max_batch_size 1 --max_wait_ms 1000 \
  --action_steps 10 eval_embodiment=libero
```

`eval_plus_env.sh` 是当前机器从 ART 评测资产里取的；没有这份文件时，至少 `source /root/workspace/GalaxeaVLA/.env`、`export MUJOCO_GL=egl`，并按 GalaxeaVLA 的 `docs/deployment/serve_policy.md` 启动。  
然后在另一个终端：

```bash
cd /root/workspace/vla-wm
source /root/workspace/GalaxeaVLA/.env
export MUJOCO_GL=egl
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

# baseline
$PY run/run_g05_task9_mpc.py --mode baseline --task_ids 45,46,47 \
  --init_mode base --out_dir results/g05_task9_action_scoring/mpc_vs_baseline

# raw-scratch 世界模型 MPC
$PY run/run_g05_task9_mpc.py --mode mpc \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/task9_vjepa_value_v32_raw_scratch_seed0_best_branch.pt \
  --task_ids 45,46,47 --init_mode base \
  --out_dir results/g05_task9_action_scoring/mpc_raw_scratch
```

验收参考：baseline 平均 122.0 步；raw-scratch MPC 平均 109.7 步，3/3 成功。  
离线动作排序（不是 MPC）用 `tools/score_g05_raw_actions_ckpt.py`；需要 §3.3 里的 `results/g05_task9_action_scoring/branches/`，当前仓库没有入库，需用 `tools/collect_g05_task9_branches.py` 在 G0.5 server 上重新采集。

### 4.6 可选：task9→task0 few-shot

先按上一节启动 G0.5 server，然后：

```bash
cd /root/workspace/vla-wm
source /root/workspace/GalaxeaVLA/.env
PY=/root/workspace/GalaxeaVLA/.venv/bin/python

# 采集 task0 轨迹
$PY tools/collect_g05_libero_task.py --task_index 0 --init_ids 0,1,2,3,4 \
  --qpos_joint wooden_cabinet_1_middle_level \
  --output_dir results/g05_task0_fewshot/rollouts

# 构建 task0 数据 + Yuheng 过程分
$PY tools/prepare_task0_fewshot.py
$PY tools/yuheng_task0_progress.py
$PY tools/build_task0_yuheng_dataset.py

# 从 raw-scratch 底座继续 400 步
$PY run/train_task9_vjepa_value_v31.py --raw-action --init-v3 "" \
  --data-dir /mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot_yuheng \
  --data31-dir /mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot_yuheng \
  --steps 400 --batch 2 --eval-every 100 --val-per-l 4 --skip-init-eval \
  --lr-base 5e-6 --lr-new 5e-5 \
  --resume /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/task9_vjepa_value_v32_raw_scratch_seed0_best_branch.pt \
  --name task0_open_drawer_fewshot_yuheng \
  --out-dir /mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_yuheng
```

验收参考：7 个 held-out 状态上，baseline 平均 136.7 步；raw-scratch + Yuheng few-shot 平均 127.9 步，7/7 成功。  
task0 的 MPC 仍用 `run/run_g05_task9_mpc.py`，把 `--task_index 0 --qpos_joint wooden_cabinet_1_middle_level --task_ids 3,4,5,6,7,8,9 --checkpoint <few-shot ckpt>` 传入即可；完整 5 方法对照见 `tools/analyze_task0_fewshot.py`、`tools/analyze_task0_yuheng.py`。

### 4.7 仪表盘

```bash
cd /root/workspace/vla-wm
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
$PY tools/build_scale_plan_section.py
$PY tools/build_task9_value_v31_dashboard.py
bash scripts/serve_task9_v31_dashboard.sh 8767
# http://127.0.0.1:8767/
```

dashboard/viewer 是生成物，不入 git；重建依赖本地 `results/` 数据和 `docs/创新点/` 图。

## 5. 验收参考

| 项目 | 已有实验结果 | 说明 |
|---|---:|---|
| task9 raw-scratch 3000 步 | val mean core 0.681；branch match 0.703 | BS4；46 GB 4090 约 37 分钟 |
| G0.5 raw-action 排序 | Top-1 5/8；Pairwise 19/23；Spearman 0.598 | 8 个信息点 / 24 分支 |
| task9 闭环 MPC | baseline 122.0；raw-scratch 109.7（3/3） | 3 个初始状态 45/46/47 |
| task0 few-shot | baseline 136.7；Yuheng 127.9（7/7） | 7 个 held-out 状态 |

这些是小样本结果，数值会随 GPU/随机种子/数据准备细节略有波动；**不要把“链路跑通”当作指标完全对齐**。

## 6. 必须注意的坑

1. **LIBERO 任务表**：task9 stove 必须用 `configs/libero_base_config`；LIBERO-plus 任务表里 task 7 不是 stove。`run_g05_task9_mpc.py` 和 `collect_g05_libero_task.py` 已经在脚本里强制 base config。
2. **`G05` 指向**：`run/run_g05_task9_mpc.py`、`tools/collect_g05_*.py` 把 `G05` 写成 `/root/workspace/GalaxeaVLA_dlc`；`scripts/run_eval.sh` 也 `cd` 到 `GalaxeaVLA_dlc`。如果只保留一份 GalaxeaVLA，需要统一。
3. **旧 4fps 缓存已删除**：`extract_yuheng_progress_task9_20hz.py` 和 `prepare_task9_20hz_data.py` 仍会读取旧根目录的 4fps 文件做参考帧/校验；当前最小复现使用准备好的 `task9_20hz`/`task9_v31` 数据。若要从零采集，需恢复旧缓存或改参考帧逻辑。
4. **Yuheng tokenizer**：当前环境用 `/tmp/yuheng_assets_4b` 的兼容 assets（`extra_special_tokens` 改为 `{}`）；换环境时注意 transformers 版本和 tokenizer 配置。
5. **G0.5 server 是独立进程**：MPC 前必须先启动 `serve_policy_batched.py` 并监听 8899；脚本不会自动拉起 server。
6. **显存**：BS16 实测峰值 32.7 GB；标准 24 GB 4080/4090 只能用较小 batch（如 BS4）。不要直接照抄 BS16。
7. **dashboard/results 不入 git**：clone 后 `results/` 下 rollout/viewer/dashboard 不存在；需要重建或从原机器拷贝。
8. **固定绝对路径**：代码里仍有 `/root/workspace` 和 `/mnt/data` 常量；迁移到别处先按根 README 的 grep 步骤替换。

## 7. 本次复现状态

- 2026-12-25 改名后已跑：10 步训练 smoke（成功，约 9.2 s）、`run_g05_task9_mpc.py --help`（成功）、dashboard 重建（成功）。
- 完整 3000 步训练、完整 G0.5 MPC、task0 few-shot 本轮没有重新跑；表格中的指标来自已有实验记录。
- 如果只做最小验证，先按 §4.2 跑 10 步 smoke，再按 §4.3/§4.4 做完整训练与评测。

## 8. 规模化数据与训练（最新配置）

最新配置把 task9 数据扩到 82,454 帧：成功 4,454 + 反事实 70,000（1,000 点 × 3 类 × 23 L）+ 随机 8,000（100 eps × 80 步），并用 Yuheng 给 branch/random 生成 dense progress。对应脚本：

```bash
cd /root/workspace/vla-wm
bash scripts/build_task9_v33_scale_data.sh
# 输出：/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale/
# 约 75.6 GB（feature 59.4 GB + raw 16.2 GB）；采集约 1.5 h，特征/过程分另计
```

训练配置：

```bash
bash scripts/train_task9_v33_scale.sh
# BS16 / 30k 步 / warmup 500 / lr 5e-6,5e-5
# source demo 0.50 / branch 0.35 / random 0.15
# 从 task9 raw-scratch best 继续；每 2,500 步保存 step checkpoint
# 30k 步在 46 GB 4090 上约 16–18 h
```

数据细节：

- `task9_v33_scale/` 包含 `branch_progress.npy` `[1000,3,23]`、`branch_start_progress.npy` `[1000]`、`random_progress.npy` `[8000]`；trainer 会自动读取并把 value/reward/cum 加到 branch/random 损失。
- branch train/val 按 episode 切：900 / 100 个点，有效 triplet 20,687 / 2,300；random 1000–1079 train / 1080–1099 val。
- 旧的 `task9_v31/` 仍保留（100 点 / 50 random eps），用于旧结果对照；不要用它跑 82k 新配置。
- 训练产生的 `*_step{2500,5000,...}.pt` 可用于事后离线 G0.5 排序；G0.5 分支数据在当前 `results/g05_task9_action_scoring/branches/`，不入 git。
- 本指南的 §4 仍是从零复现最小链路（3000 步 / 旧 14.8 GB 数据）；§8 是当前规模化主线。

### 8.1 DLC 8 卡实际执行（2026-12-26）

上面的 `scripts/train_task9_v33_scale.sh` 是单卡参考配置。当前实际主线用阿里云 PAI-DLC
单节点 8×L20X，执行 skill 见 [`guides/dlc-training/SKILL.md`](guides/dlc-training/SKILL.md)，性能报告见
[`perf/task9_v33_8gpu_training_2026-12-26.md`](perf/task9_v33_8gpu_training_2026-12-26.md)。

```bash
cd /root/workspace/vla-wm
# 同步代码到 CPFS 并提交 8 卡 DLC（默认每卡 batch48 / branch12 / 30k / eval1000）
bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_scale_8gpu --name wm-v33-scale-8gpu
```

- 路径映射：开发机 `/mnt/data/...` 对应容器 `/mnt/data/users/alex/...`；代码快照 CPFS
  `/mnt/all/users/alex/vla-wm-code`（容器 `/mnt/data/users/alex/vla-wm-code`）。数据、权重和输出都在
  CPFS，不需要复制到容器或转 LeRobot。
- 数据构建已实测：`task9_20hz` 4,454 帧 + `task9_v33_scale` 新 78,000 帧（branch 70,000 + random
  8,000），新目录 71.6 GB（feature 56.2 GB + raw 15.3 GB）；branch progress `(1000,3,23)` 与
  random progress `(8000,)` 已用 Yuheng 4B 生成。branch 有效 triplet 20,687/2,300。
- 实际训练：8 卡 DDP，每卡 batch 48（全局 384）、branch batch 12（全局 96）、30k 步、warmup 500、
  LR 5e-6/5e-5、source .50/.35/.15、eval 每 1,000 步、save 每 2,500 步、GC freeze。起点仍是
  `task9_vjepa_value_v32_raw_scratch` best，官方权重路径通过 `--official-ckpt` 指向 CPFS 容器路径。
- 性能：固定 demo K=6 扫描 B4→B48 吞吐 24.3→230.2 samples/s、步时 1.32→1.67 s、显存 17→105 GB
  （总 143.8 GB）；B64 达 270 samples/s 但显存 139.5 GB，贴边弃用。完整评测 `val_per_l=32` 在
  rank0 实测 255 s/次；因此 eval 间隔由计划的 500 改为 1000，若要保持 500 步需额外约 2.1 h。
- 本次提交：作业 `dlc1qtohzfu528ea`（`wm-v33-scale-8gpu`，2026-12-26 00:18 CST）；首次 step 0 eval 后进入 30k 训练。
- 输出：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/`（开发机路径）。日志
  `dlc_train.log`、每步 `*_train.jsonl`、每 eval `*_val.jsonl`、`gpu_metrics.csv`；checkpoint 为
  `*_step2500.pt` 等。

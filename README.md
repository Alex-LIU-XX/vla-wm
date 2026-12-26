# vla-wm

一条 demo → 扰动下鲁棒 VLA：用世界模型生成恢复数据，再微调 G0.5 VLA。当前主线是 **AR G0.5**；FM 作为对照。仓库同时保留了从状态 WM 到 V-JEPA 2-AC 潜空间 WM、以及 Yuheng 进度奖励的诊断实验。

## 结果速览

| 模型 | 17 held-out | 37 全部 | 35 跨轴 | 132 unseen |
|---|---:|---:|---:|---:|
| G0.5 AR 20k base | 13/17 | 27/37 | 32/35 | — |
| AR + 一条 demo + WM 恢复 | **17/17** | **37/37** | 31/35 | **118/132** |
| FM base 20k | 14/17 | 31/37 | 30/35 | 96/132 |
| FM + 39 条恢复（完整模型） | **17/17** | 36/37 | 32/35 | 108/132 |

表中是机器人初态扰动轴（17/37）、7 类跨轴（35）与 132 个非机器人初态扰动任务（unseen）上的成功数。完整定义、消融与失败诊断见报告；汇总数据在 `results/results_summary.json` 与 `results/fm_full_results.json`。

- 主报告（AR，最终）：[`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md)
- 潜空间 WM / JEPA 路线：[`docs/JEPA_RSSM_VLA_REPORT.md`](docs/JEPA_RSSM_VLA_REPORT.md)
- FM 主报告：[`docs/REPORT_MAIN.md`](docs/REPORT_MAIN.md)
- 下一阶段方案（评审稿 v0.4）：[`docs/创新点/实验方案.md`](docs/创新点/实验方案.md)
- 联合世界模型与潜空间 RL 方案（评审稿 v0.5）：[`docs/创新点/实验方案_v0.5.md`](docs/创新点/实验方案_v0.5.md)
- task9 结构化 latent 的 VJEPA-AR 价值模型（实验报告，PDF 同目录）：[`docs/创新点/Task9_VJEPA_AR_Value_实验报告.md`](docs/创新点/Task9_VJEPA_AR_Value_实验报告.md)
- task9 单任务训练方案：[`docs/创新点/Task9_VJEPA_AR_Value_训练方案.md`](docs/创新点/Task9_VJEPA_AR_Value_训练方案.md)
- task9 v2（确定性 state、官方动作 token、K=0..6；Markdown 报告，不生成 PDF）：[`docs/创新点/Task9_VJEPA_AR_Value_v2_实验报告.md`](docs/创新点/Task9_VJEPA_AR_Value_v2_实验报告.md)
- task9 v2 动作扰动测试（correct / opposite / random；判断 value 与 visual latent 是否真正使用动作；Markdown 报告）：[`docs/创新点/Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md`](docs/创新点/Task9_VJEPA_AR_Value_v2_动作扰动测试报告.md)
- task9 v2 训练方案：[`docs/创新点/Task9_VJEPA_AR_Value_v2_训练方案.md`](docs/创新点/Task9_VJEPA_AR_Value_v2_训练方案.md)
- task9 v3 纯 latent（图像+state FiLM 融合、process 只读 latent、latent→latent 转移；Markdown 报告，不生成 PDF）：[`docs/创新点/Task9_VJEPA_AR_Value_v3_实验报告.md`](docs/创新点/Task9_VJEPA_AR_Value_v3_实验报告.md)
- task9 v3 未来 latent 动作区分度诊断（mean/dev 分解、state probe、v3.1 方案）：[`docs/创新点/Task9_VJEPA_AR_Value_v3_latent动作区分度诊断.md`](docs/创新点/Task9_VJEPA_AR_Value_v3_latent动作区分度诊断.md)
- task9 v3.1 数据采集（随机机械臂 4,000 帧 + 真实反事实分支 7,000 帧；方向修正后重跑；Markdown 报告）：[`docs/创新点/Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md)
- task9 v3.1-A 算法修正（分解 latent、动作排序、state readout、token FiLM；原数据）：[`docs/创新点/Task9_VJEPA_AR_Value_v31_算法修正实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v31_算法修正实验.md)
- task9 v3.1-B 随机数据实验（随机轨迹 + 反事实 branch 验证）：[`docs/创新点/Task9_VJEPA_AR_Value_v31_随机数据实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v31_随机数据实验.md)
- task9 v3.1-C 反事实数据实验（真实 branch full/mean 匹配 0.941/0.962）：[`docs/创新点/Task9_VJEPA_AR_Value_v31_反事实数据实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v31_反事实数据实验.md)
- task9 v3.1 token-deviation 跟踪（C2–C6：dev 加权、adapter、centered adapter）：[`docs/创新点/Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md)
- task9 v3.1 总结（动作区分度分解、剩余问题、资产索引）：[`docs/创新点/Task9_VJEPA_AR_Value_v31_总结.md`](docs/创新点/Task9_VJEPA_AR_Value_v31_总结.md)
- task9 G0.5 动作打分实验（C2 给 G0.5 task9 的 10 步候选动作排序；pilot）：[`docs/创新点/Task9_G05_动作打分实验.md`](docs/创新点/Task9_G05_动作打分实验.md)
- **task9 G0.5 500 点扩展验证（24 条 rollout；Top-1 67.4%、Pairwise 77.3%、Spearman 0.355，Top-1 低于 always-correct 73.4%）**：[`docs/创新点/Task9_G05_动作打分_500点扩展验证.md`](docs/创新点/Task9_G05_动作打分_500点扩展验证.md)
- task9 G0.5 动作接口实验（raw action / state-delta / 学习到的 adapter 对比）：[`docs/创新点/Task9_G05_动作接口实验.md`](docs/创新点/Task9_G05_动作接口实验.md)
- task9 G0.5 闭环 MPC 实验（C2 过程分数 vs baseline vs 固定候选对照）：[`docs/创新点/Task9_G05_闭环MPC实验.md`](docs/创新点/Task9_G05_闭环MPC实验.md)
- task9 v3.2 raw-action 世界模型（不用 oracle，直接用 raw OSC 动作训练）：[`docs/创新点/Task9_VJEPA_AR_Value_v32_raw_action实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v32_raw_action实验.md)
- task9 v3.2 raw-from-scratch（从官方 V-JEPA predictor 开始，不用 C2/v3 state-delta 权重，raw 训练 + 闭环 MPC）：[`docs/创新点/Task9_VJEPA_AR_Value_v32_raw_scratch实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v32_raw_scratch实验.md)
- **task9 v3.3 规模化训练（82,454 帧、70k Yuheng branch progress、8×L20X DDP 30k 步；val best 0.3221@23k，G0.5 500点排序和闭环 MPC 结果）**：[`docs/创新点/Task9_VJEPA_AR_Value_v33_scale实验报告.md`](docs/创新点/Task9_VJEPA_AR_Value_v33_scale实验报告.md)
- task9 → task0 跨任务 few-shot（3 条 task0 轨迹微调，再用于 G0.5 闭环）：[`docs/创新点/Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md)
- task0 Yuheng progress 修正（LIBERO demo 参考帧 + Yuheng dense progress，只重训 raw-scratch，再评估 G0.5 闭环）：[`docs/创新点/Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md`](docs/创新点/Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md)
- 世界模型训练现状单页（训练路线、损失函数、task9/task0 结果；自包含 HTML）：[`results/task9_value_v31_dashboard/training_status.html`](results/task9_value_v31_dashboard/training_status.html)
- task9 v3.1 结果仪表盘（HTML：总览 / 指标图解 / Loss / 评测曲线 / 反事实分支查图；Plotly + 130 张分支图）：[`results/task9_value_v31_dashboard/index.html`](results/task9_value_v31_dashboard/index.html)（`bash scripts/serve_task9_v31_dashboard.sh 8767` 后访问 `http://127.0.0.1:8767/`）
  - v3.1 速览：A 把 dense p0 降到 0.0511、K1 latent 降到 0.077；B 让随机轨迹 K1 低于 persistence；C 用真实反事实分支把 full/mean 匹配做到 0.941/0.962；token-deviation 仍然很难，C6 的 centered dev adapter 最好 0.365（方向修正后重训）。
- 动作块长度预实验：[`docs/创新点/动作块长度实验.md`](docs/创新点/动作块长度实验.md)
- 奖励可迁移性预实验：[`docs/创新点/奖励可迁移性实验.md`](docs/创新点/奖励可迁移性实验.md)
- Yuheng 奖励交互查看器（HTML + 视频，4,454 个 task-9 raw steps 逐 step 打分，拖动曲线 playhead 同步视频）：[`results/yuheng_reward_viewer/index.html`](results/yuheng_reward_viewer/index.html)（直接打开，或运行 `bash scripts/serve_yuheng_viewer.sh 8765` 后访问 `http://127.0.0.1:8765/`）
- Task 9 v2 验证集 viewer（HTML + 视频，445 帧逐帧 p0..p6，可切换 L=1/8/10/16/24/32；含 progress + state 两个坐标轴、动作扰动测试与 latent 差距曲线/16×16 token 热图）：[`results/task9_value_v2_viewer/index.html`](results/task9_value_v2_viewer/index.html)（`bash scripts/serve_task9_v2_viewer.sh 8766` 后访问 `http://127.0.0.1:8766/`；L=1 是逐帧诊断、L=8 是短块诊断，均在训练外；训练用 L=10..32）
- Task 9 v3 纯 latent 验证集 viewer（HTML + 视频，445 帧逐帧 p0..p6；process 只读 latent；含 latent probe state 读出、动作扰动、latent gap 曲线与 16×16 token 热图）：[`results/task9_value_v3_viewer/index.html`](results/task9_value_v3_viewer/index.html)（`bash scripts/serve_task9_v3_viewer.sh 8766` 后访问 `http://127.0.0.1:8766/`）

## 复现

完整步骤、外部代码库版本、必需数据/权重、最短命令和验收标准见 [`docs/reproduction.md`](docs/reproduction.md)。

最短路径概览：

1. 准备代码库：本仓库 + **GalaxeaVLA**（G0.5 policy/training/eval）+ **GalaxeaVLA_dlc**（部分 G0.5 rollout/MPC 入口）+ **LIBERO-plus / base LIBERO** + **Yuheng**；**V-JEPA 2-AC 已 vendored 在 `src/vjepa2_code/`**，不需要单独 clone。
2. 准备环境：`GalaxeaVLA/.venv`、`LIBERO-plus/.venv`、`/mnt/data/yuheng_deps`；具体版本见复现指南。
3. 准备资产：V-JEPA 2-AC checkpoint、Yuheng-4B、G0.5 AR 20k、task9 20Hz / task9_v31 数据；资产路径与大小见指南中的表格。
4. 训练/评测：`run/train_task9_vjepa_value_v31.py` → `tools/evaluate_task9_vjepa_value_v31.py` → 启动 G0.5 policy server → `run/run_g05_task9_mpc.py`。
5. 可选：task9→task0 few-shot、dashboard 重建；命令见指南。
6. 规模化主线（82,454 帧 / 30k 步）：`bash scripts/build_task9_v33_scale_data.sh` → `bash scripts/train_task9_v33_scale.sh`（单卡计划 BS16）；**8 卡阿里云 DLC 实际配置**为每卡 batch 48、branch 12、eval 1000，入口见 [`docs/guides/dlc-training/SKILL.md`](docs/guides/dlc-training/SKILL.md)，细节见复现指南 §8。

> 项目名已改为 `vla-wm`，但外部数据/权重目录仍保留历史名 `/mnt/data/wm_robust_vla_data`、`/mnt/data/wm_robust_vla_weights`、`/mnt/data/wm_robust_vla_runs`；代码继续使用这些路径，迁移时可以保留或软链。

## 代码文档与迁移

- 代码库导览（建议先读）：[`docs/codebase-overview.md`](docs/codebase-overview.md)
- 文档索引：[`docs/README.md`](docs/README.md)
- 规模化训练计划与存储分析：见仪表盘"规模化计划"tab；生成入口是 [`tools/build_scale_plan_section.py`](tools/build_scale_plan_section.py)、[`tools/build_task9_value_v31_dashboard.py`](tools/build_task9_value_v31_dashboard.py)。
- **DLC 8 卡训练 skill**：[`docs/guides/dlc-training/SKILL.md`](docs/guides/dlc-training/SKILL.md)（CPFS 路径映射、数据准备、StarVLA DLC launcher、提交/监控/续训）；性能报告：[`docs/perf/task9_v33_8gpu_training_2026-12-26.md`](docs/perf/task9_v33_8gpu_training_2026-12-26.md)。
- 旧的 10 任务 4 fps 缓存已在 2026-12-25 删除（约 20.2 GB）；当前 task9 训练数据（20 Hz 成功 + 反事实分支 + 随机轨迹）约 14.8 GB。v2/v3 旧脚本和旧 viewer 如果仍读取根目录 `features_ext_2ac.npy` / `frames_ext_256.npy` / `meta_arrays.npz`，需要先重新生成这份旧缓存；当前主线 v3.1/v3.2 只读 `task9_20hz/` 与 `task9_v31/`。

### 外部依赖（重要）

本仓库不是完全自包含的。`src/vjepa2_code` 是随仓库分发的 vendored 代码；其余代码库、数据、权重均需要单独准备。迁移时请逐项核对。

| 依赖 | 当前位置 | 是否入库 | 用途 / 引用方式 | 迁移注意 |
|---|---|---|---|---|
| **V-JEPA 2-AC 代码** | `src/vjepa2_code/` | **已 vendored** | 官方 `facebookresearch/vjepa2`（上游当前 checkout `204698b`）；本地修改 `src/vjepa2_code/src/models/ac_predictor.py`，并新增 `ac_value_predictor*.py`。运行时不依赖 `/root/workspace/vjepa2`。 | 整目录迁移；升级上游时用 diff 保留本地文件。 |
| **GalaxeaVLA** | `/root/workspace/GalaxeaVLA` | 否 | G0.5 policy/training/eval、`.venv`、`.env`、`experiments/libero`、`scripts/utils/policy_ws_client.py`、LeRobot 数据 `data/libero/libero_goal_no_noops_lerobot`。 | 单独 clone/安装；大量脚本有硬编码路径。 |
| **GalaxeaVLA_dlc** | `/root/workspace/GalaxeaVLA_dlc` | 否 | 部分 G0.5 rollout/MPC 脚本的 `G05` 根：`run/run_g05_task9_mpc.py`、`tools/collect_g05_*.py`；`scripts/run_eval.sh` 会 `cd` 到这里启动 policy server。 | 若只保留一份 GalaxeaVLA，可把 `G05` 指过去，但要重新验证 policy server 入口。 |
| **LIBERO-plus + base LIBERO** | `/root/workspace/LIBERO-plus`，`/mnt/shared/asset/libero/LIBERO` | 否 | task9 数据采集、LIBERO 仿真/评测；`configs/libero_base_config` 用于固定 base LIBERO 任务顺序。 | 单独安装；不要混用 LIBERO-plus 的任务表，否则 task 7 不是 stove。 |
| **Yuheng** | `/root/workspace/Yuheng`，`/mnt/data/yuheng_deps` | 否 | Yuheng-4B dense progress 标签（task9 20 Hz、task0 few-shot）。 | 需要额外 Python 依赖与 Yuheng-4B 权重；当前环境用 `/tmp/yuheng_assets_4b` 兼容 tokenizer。 |
| **数据 / 权重 / 训练 run** | `/mnt/data/wm_robust_vla_data`、`/mnt/data/wm_robust_vla_weights`、`/mnt/data/wm_robust_vla_runs` | 否 | V-JEPA 特征/数据、世界模型与 G0.5 权重、AR/FM 训练 run。 | 单独挂载或拷贝；代码中的 `/mnt/data` 路径需要批量替换。 |
| **评测挂载资产** | `/mnt/data/GraspVLA-playground/smoke/...` | 否 | `scripts/run_eval.sh` 里的 `ART`、`eval_env.sh`、`eval_libero_plus_parallel.py`。 | 这是当前机器的特定路径；迁移时换成新的 eval 资产目录。 |
| **官方 V-JEPA 2-AC checkpoint** | `/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt` | 否 | 官方 2-AC ViT-g（约 11.76 GB），用于 encoder 特征提取与 predictor 初始化。 | 从 Meta 官方链接下载并更新路径。 |
| **G0.5 AR 20k base checkpoint** | `/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_ar_8xh200/libero_g05_ar_20k_dlc_8xh200_bs32/libero_g05_ar_20k_bs32_20261221/last.pt` | 否 | 约 11 GB；启动 `serve_policy_batched.py` 做 G0.5 rollout/MPC。 | 可换任意 G0.5 checkpoint；改 `G05_CKPT`/server 参数。 |

**硬编码路径**：迁移前先在仓库根执行：

```bash
grep -rn '/root/workspace' --include='*.py' --include='*.sh' .
grep -rn '/mnt/data' --include='*.py' --include='*.sh' .
```

### 迁移检查清单

1. 复制仓库，保留 `src/vjepa2_code/`（vendored V-JEPA 2-AC）和 `configs/libero_base_config/`。
2. 准备外部仓库与环境：GalaxeaVLA（及/或 GalaxeaVLA_dlc）、LIBERO-plus + base LIBERO、Yuheng、`/mnt/data` 数据与权重。
3. 运行上面的 `grep`，更新 `ROOT`、`G05`、`BASE_LIBERO`、LeRobot 数据、`/mnt/data` 权重/数据、评测资产路径。
4. 小参考数据 `data/demo_stove.npz`、`data/task9_demo_actions.npz`、`data/task9_demo_init_map.json`、`data/task9_demo_lengths.json` 随仓库保留；大数据集软链不在 git 里。
5. 校验：`python -m py_compile` 关键脚本；运行 `tools/build_scale_plan_section.py` 与 `tools/build_task9_value_v31_dashboard.py`；再按入口跑一次最小 smoke。
6. 旧 4 fps 缓存已删除；需要重跑 v2/v3 旧实验时，先用旧数据脚本重建该缓存，或改接 `task9_20hz/`。

## 目录

```text
vla-wm/
├── README.md             本文件：导航与运行说明
├── run/                  训练 / 评测 / 数据生成入口
├── tools/                分析、绘图、数据转换、报告生成
├── scripts/              bash 启动脚本（run_eval.sh 等）
├── configs/              评测任务集与 LIBERO 配置
├── src/vjepa2_code/      vendored V-JEPA 2-AC 源码 + 本地 value predictor
├── docs/                 报告、方案、参考论文、代码库导览
├── logs/                 运行日志；runs -> /mnt/data/wm_robust_vla_runs
├── results/              生成产物；入库仅 results/figures 与顶层汇总 JSON
├── data/                 小参考数据（入库）+ 大数据集软链（不入库）
└── .gitignore
```

### 主要入口

| 用途 | 入口 |
|---|---|
| 训练状态 WM | `run/train_wm_state7_fast.py` |
| WM MPC 控制器 | `run/wm_recover_test.py` |
| 生成随机扰动恢复轨迹 | `run/gen_random_recovery.py` |
| 写单集 LeRobot 数据 | `tools/write_random_single.py` |
| 随机扰动评测 | `scripts/run_eval.sh` |
| 带最终观测保存的评测 | `scripts/run_eval_save_obs.sh` |
| V-JEPA 2-AC 预测器微调 | `run/train_jepa_ac_predictor.py` |
| 潜空间奖励/规划诊断 | `run/eval_latent_planner.py`、`run/eval_goal_ranking.py` |
| Yuheng 进度奖励 | `run/run_yuheng_probe.py`、`run/eval_yuheng_progress_planner.py` |
| 生成 Yuheng 奖励交互查看器 | `tools/build_yuheng_viewer.py` |
| 对 task 9 逐 step 生成 Yuheng 奖励 | `tools/extract_yuheng_progress_task9_20hz.py` |
| 训练 task9 结构化 latent 的 VJEPA-AR 价值模型 | `run/train_task9_vjepa_ar_value.py` |
| 训练 task9 v2（确定性 state / K=0..6） | `run/train_task9_vjepa_value_v2.py` |
| 评估 task9 价值模型 / 生成 loss 曲线 | `tools/evaluate_task9_vjepa_value.py`、`tools/make_task9_value_figures.py` |
| 生成 task9 价值模型报告 PDF | `tools/build_task9_value_report.py` |
| 启动 Yuheng 奖励交互查看器 | `scripts/serve_yuheng_viewer.sh 8765` |
| 生成 task9 v2 验证集逐帧 viewer | `tools/build_task9_value_v2_viewer.py` |
| task9 v2 动作扰动评测 / 路径探针 / 图 | `tools/eval_task9_action_perturbation_v2.py`、`tools/probe_task9_action_pathway_v2.py`、`tools/make_task9_action_perturb_figures.py` |
| task9 v3 纯 latent 训练 / 评测 / 探针 | `run/train_task9_vjepa_value_v3.py`、`tools/evaluate_task9_vjepa_value_v3.py`、`tools/eval_task9_action_control_v3.py`、`tools/probe_task9_v3_state.py` |
| task9 v3 latent 动作区分度诊断 / 图 | `tools/diagnose_task9_v3_latent_action.py`、`tools/make_task9_v3_latent_diagnostic_figure.py` |
| 生成 / 启动 task9 v3 纯 latent viewer | `tools/build_task9_value_v3_viewer.py`、`scripts/serve_task9_v3_viewer.sh` |
| task9 v3.1 数据采集 / 预处理 | `tools/map_task9_demo_init.py`、`tools/collect_task9_v31_data.py`、`tools/prepare_task9_v31_data.py` |
| task9 v3.1 训练 / 评测 | `run/train_task9_vjepa_value_v31.py`、`tools/evaluate_task9_vjepa_value_v31.py`、`tools/eval_task9_action_control_v31.py`、`tools/evaluate_task9_v31_branch.py`、`tools/evaluate_task9_v31_random.py`、`scripts/eval_task9_v31_run.sh` |
| task9 v3.1 图 / 诊断 | `tools/make_task9_v31_data_figures.py`、`tools/make_task9_v31_training_figures.py`、`tools/make_task9_v31_eval_figures.py`、`tools/analyze_task9_v31_branch_latent.py`、`tools/make_task9_v31_dev_tracking_figure.py` |
| task9 v3.1 结果仪表盘 | `tools/build_task9_value_v31_dashboard.py`、`scripts/serve_task9_v31_dashboard.sh` |
| task9 v3.2 raw-action / raw-scratch 训练 | `run/train_task9_vjepa_value_v31.py --raw-action`；`tools/evaluate_task9_vjepa_value_v31.py`、`tools/evaluate_task9_v31_branch.py`、`tools/evaluate_task9_v31_random.py`；图：`tools/analyze_v32_raw.py`、`tools/analyze_v32_raw_scratch.py` |
| G0.5 动作打分 / 闭环 MPC | `tools/score_g05_raw_actions_ckpt.py`、`run/run_g05_task9_mpc.py`；对照：`tools/score_g05_task9_actions.py`、`tools/score_g05_raw_actions.py` |
| task0 跨任务 few-shot / Yuheng progress | `tools/collect_g05_libero_task.py`、`tools/prepare_task0_fewshot.py`、`tools/yuheng_task0_progress.py`、`tools/build_task0_yuheng_dataset.py`、`tools/analyze_task0_fewshot.py`、`tools/analyze_task0_yuheng.py` |
| 规模化计划 / 存储分析 | `tools/build_scale_plan_section.py`（写入仪表盘“规模化计划”tab）、`tools/build_task9_value_v31_dashboard.py` |
| task9 v2 latent 差距示例图 | `tools/make_task9_latent_gap_figure.py` |
| 启动 task9 v2 验证集 viewer | `scripts/serve_task9_v2_viewer.sh 8766` |

## 运行环境

- 当前主环境：Python `3.10.16`，PyTorch `2.7.1+cu128`（RTX 4090，CUDA 12.8）。
- VLA 训练 / G0.5 服务：`/root/workspace/GalaxeaVLA/.venv`，先 `source /root/workspace/GalaxeaVLA/.env`（torchcodec / NPP 库）。
- LIBERO / robosuite 侧（`run/wm_recover_test.py`、`run/gen_*recovery.py`、LIBERO-Plus 评测客户端）：`/root/workspace/LIBERO-plus/.venv`；运行时设置 `LIBERO_CONFIG_PATH=/root/workspace/vla-wm/configs/libero_plus_config`。
- V-JEPA 2-AC / Yuheng：现有 Galaxea 虚拟环境加 `/mnt/data/yuheng_deps`；Yuheng-4B 使用兼容补丁。
- 报告生成：`/root/workspace/GalaxeaVLA/.venv`（`markdown` + `weasyprint`）。

## 评测

```bash
bash scripts/run_eval.sh \
  <checkpoint.pt> \
  /root/workspace/vla-wm/results/eval_plus_goal37/<out_dir> \
  <port> <label> \
  /root/workspace/vla-wm/configs/eval_sets/selection_eval17.json
```

默认任务集是 `configs/eval_sets/selection.json`（37 个机器人初态扰动任务）。训练 run、权重与大数据集存放在 `/mnt/data`：

```text
/mnt/data/wm_robust_vla_weights/     VLA / WM / V-JEPA / Yuheng 权重
/mnt/data/wm_robust_vla_data/        jepa_ac/ 与 datasets/ 大数据集
/mnt/data/wm_robust_vla_runs/        G0.5 AR / FM 训练 run（原 train/）
```

`logs/runs` 与 `data/` 下的数据集是到上述目录的软链。训练 run 快照里的 `effective_config.yaml` / `.hydra/` 保留当时的原始路径作为历史记录；当前入口脚本使用整理后的路径。

## 报告生成

```bash
cd /root/workspace/vla-wm
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
WP=/root/workspace/GalaxeaVLA/.venv/bin/weasyprint
$PY tools/build_report.py            # docs/FINAL_REPORT.md -> 临时 HTML
$WP docs/FINAL_REPORT.html docs/FINAL_REPORT.pdf
rm -f docs/FINAL_REPORT.html
$PY tools/build_jepa_report.py       # docs/JEPA_RSSM_VLA_REPORT.md -> 临时 HTML
$WP docs/JEPA_RSSM_VLA_REPORT.html docs/JEPA_RSSM_VLA_REPORT.pdf
rm -f docs/JEPA_RSSM_VLA_REPORT.html
$PY tools/build_inno_plan.py        # docs/创新点/实验方案.md -> 实验方案.pdf（不落地 HTML）
$PY tools/build_task9_value_report.py  # task9 结构化 latent 价值模型实验报告（cover + TOC + body）
```

报告的 HTML 只作为 WeasyPrint 的中间文件，生成 PDF 后删除；仓库只保留 Markdown 源文件，PDF 可按需由上述命令生成。交互式查看器 `results/yuheng_reward_viewer/index.html` 是独立产物（视频与 labels.json 同目录），由 `tools/build_yuheng_viewer.py` 生成。

## 备注

- `results/eval_plus_goal37/` 保存每个 checkpoint 的逐任务 JSONL、日志与部分最终观测；总表在 `results/eval_plus_goal37/` 的汇总与 `results/*.json`。
- `docs/archive/` 是早期报告；以 `FINAL_REPORT` / `JEPA_RSSM_VLA_REPORT` 为准。
- 历史目录名 `train/`、`report_assets/`、根目录 `eval_plus_goal37/` 已分别迁移/改名为 `logs/runs/`、`results/figures/`、`results/eval_plus_goal37/`，旧报告中的路径已同步更新。
- `results/` 下的 viewer / rollout / dashboard 等大目录是生成产物，默认不入 git；入库的是 `results/figures/` 与顶层汇总 JSON。PDF 也不入库，Markdown 为源文件。

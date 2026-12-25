# vla-wm 代码库导览

> 一份给维护者和迁移者的代码地图：这个仓库怎样把 LIBERO 的成功演示、反事实分支和 Yuheng 过程分，变成 task9 的 V-JEPA 2-AC 价值模型，再用它给 G0.5 的动作打分或做闭环 MPC。

| 项目 | 内容 |
| --- | --- |
| 项目 | vla-wm |
| 代码版本 | main（2026-12-25；首次导入 + 改名 `vla-wm`；以 `git log` 为准） |
| 覆盖范围 | 全仓代码、docs、小型参考数据；外部 GalaxeaVLA / GalaxeaVLA_dlc / LIBERO-plus / Yuheng 与 `/mnt/data` 产物不在本仓库内 |
| 读者 | 刚接手仓库的工程师、准备迁移环境或复现实验的维护者 |
| 最近核对 | 2026-12-25 |
| 文档状态 | complete |
| 阅读提示 | 先读 §1，再按“按你的目标找章节”跳转；外部依赖与迁移清单见 §8 和根 [`README.md`](../README.md) |

## 1. 先读这里

**30 秒版本**：这是一个“用世界模型帮助 VLA 在扰动下恢复”的研究仓库。主线先用 LIBERO-Goal task9 的成功演示 + 随机轨迹 + 真实反事实分支，训练一个 V-JEPA 2-AC 潜空间价值模型；再用模型给 G0.5 的候选动作打过程分，做动作排序和闭环 MPC。当前代码还保留了状态 WM、JEPA RSSM、Yuheng 过程分和 task9→task0 few-shot 的诊断/实验链。

**如果只记住三件事**：

1. **主接口是 raw 7D OSC action**：v3.1/v3.2 世界模型训练时直接吃 raw action；oracle state-delta 只是早期诊断，不是当前主线。
2. **仓库里缓存的是 frozen V-JEPA encoder feature，不是 predictor latent**：训练时 predictor latent z 每步在线算；旧的全任务 4fps feature 缓存已于 2026-12-25 删除。
3. **仓库不是完全自包含**：`src/vjepa2_code` 是 vendored 的 V-JEPA 2-AC，其余依赖 GalaxeaVLA、GalaxeaVLA_dlc、LIBERO-plus、Yuheng 和 `/mnt/data`。迁移前先看根 README 的“外部依赖（重要）”。

**一张图看懂**：

```mermaid
flowchart LR
    A[LIBERO 成功演示 / G0.5 rollouts] --> B[帧 + state7 + raw action + progress]
    B --> C[V-JEPA encoder 特征缓存]
    C --> D[V-JEPA 2-AC 价值模型]
    D --> E[G0.5 动作打分]
    E --> F[闭环 MPC / 扰动评测]
    B --> G[Yuheng 4B 过程分]
    G --> D
```

**按你的目标找章节**：

| 你现在的目标 | 建议先看 |
| --- | --- |
| 30 秒知道这个项目是什么 | §1、§2 |
| 把模型/数据/评测跑起来 | §3、§8 |
| 找到训练、数据、评估入口 | §4、§9 |
| 理解整体架构和 V-JEPA 本地改动 | §5、§6 |
| 理解一次 task9 训练与 G0.5 MPC 发生了什么 | §7 |
| 准备迁移、换路径、维护上游 | §8、§11 |
| 查证据和本次验证命令 | §12 |

## 2. 这个项目是什么

**它解决什么问题**：VLA（例如 G0.5）往往只在“一条成功 demo”附近的初始状态上可靠；初始位姿、物体位置或跨轴扰动一变，成功率就下降。这个仓库探索的是：用世界模型理解“动作 → 未来状态/进度”的关系，从而在扰动下生成恢复数据、给候选动作排序，或直接在闭环里做 MPC。

**谁在用它**：当前主要是仓库维护者和做 LIBERO-Goal / G0.5 研究实验的研究者；它不是一个可直接部署的机器人产品。

**它负责什么**：

- 把 LIBERO 成功演示/随机轨迹/反事实分支转成 task9 的 20 Hz 数据、Yuheng 过程分和 V-JEPA feature。
- 训练 task9 的 V-JEPA 2-AC 潜空间价值模型（v3.1/v3.2 raw-action、raw-from-scratch）。
- 用价值模型给 G0.5 候选动作打分，做闭环 MPC、动作接口对照和 task0 few-shot。
- 生成实验报告、Plotly 仪表盘和诊断图。

**它不负责什么**：G0.5 VLA 本身的训练/服务（在 GalaxeaVLA / GalaxeaVLA_dlc 里）、LIBERO 仿真器（在 LIBERO-plus / base LIBERO 里）、Yuheng 模型本体。

**技术栈**：

| 技术 | 用来做什么 | 依据 |
| --- | --- | --- |
| Python 3.10.16 | 主运行环境 | 当前 GalaxeaVLA venv |
| PyTorch 2.7.1+cu128 | V-JEPA/世界模型训练、G0.5 服务客户端 | 当前 GalaxeaVLA venv |
| V-JEPA 2-AC | 冻结 encoder + 潜空间 predictor；task9 价值模型底座 | [`src/vjepa2_code/`](../src/vjepa2_code/) |
| LIBERO / robosuite | task9 仿真、数据采集与评测 | 外部 `/root/workspace/LIBERO-plus`、`/mnt/shared/asset/libero/LIBERO` |
| Yuheng-4B | dense progress 标注 | 外部 `/root/workspace/Yuheng`、`/mnt/data/yuheng_deps` |
| Plotly / Matplotlib / Pillow | 仪表盘、图表和 viewer | [`tools/build_task9_value_v31_dashboard.py`](../tools/build_task9_value_v31_dashboard.py) |

## 3. 五分钟跑起来

**前置条件**：当前仓库本身只包含代码、文档和小参考数据；完整训练/评测需要外部环境、数据、权重和 GPU。下面先给不启动长任务的最小验证。

**工作目录**：`/root/workspace/vla-wm`。

**第 1 步：纯代码检查**

```bash
cd /root/workspace/vla-wm
/root/workspace/GalaxeaVLA/.venv/bin/python -m py_compile \
  run/train_task9_vjepa_value_v31.py \
  tools/evaluate_task9_vjepa_value_v31.py \
  tools/build_task9_value_v31_dashboard.py
bash -n scripts/run_eval.sh
```

**第 2 步：重建本地的“规模化计划 / 存储分析”与仪表盘**

前置：`/mnt/data/wm_robust_vla_data/jepa_ac` 和 `results/` 里的本地产物还在；它们不在 git 里。

```bash
cd /root/workspace/vla-wm
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
$PY tools/build_scale_plan_section.py      # 写 tools/scale_plan_section.html
$PY tools/build_task9_value_v31_dashboard.py  # 写 results/task9_value_v31_dashboard/index.html
```

**怎么确认成功**：第一条命令写出 `tools/scale_plan_section.html`；第二条命令最后打印 `wrote .../index.html` 和 `gallery points ... figures ...`。

**如果跑不起来**：

- `ModuleNotFoundError: torch` / `plotly`：没有用 `/root/workspace/GalaxeaVLA/.venv/bin/python`，或环境没有装好。
- 报表 builder 找不到 `results/` 下的 JSON：这些是生成产物，不在 git 里；需要先在原环境重新跑实验或从原机器拷贝。
- 找不到 `/mnt/data/...`：外部数据/权重没有挂载，见 §8。
- 找不到 `libero` / `robosuite`：LIBERO-plus 或 base LIBERO 没有准备，见 §8。

**已实际验证**：本次提交前执行了上面的 Python 语法检查、`bash -n scripts/run_eval.sh`，以及两个 builder；`build_scale_plan_section.py` 在删除旧 4fps 缓存后成功重建，`build_task9_value_v31_dashboard.py` 输出 `index.html`（约 340 KB，58 张图、10 个 branch gallery 点）。改名到 `vla-wm` 后还跑过 10 步训练 smoke（约 9.2 s）和 `run_g05_task9_mpc.py --help`，均通过。

**尚未验证**：本次提交前没有重新跑完整 task9 训练、G0.5 闭环 MPC 或 Yuheng 标注；它们需要 GPU、外部数据和权重。完整复现清单和最短命令见 [`reproduction.md`](reproduction.md)。

## 4. 仓库里有什么

**一句话**：`run/` 是训练/采集/控制入口，`tools/` 是数据处理、分析、图和报告，`src/vjepa2_code/` 是 vendored V-JEPA 2-AC，`docs/` 是报告和代码文档，`results/` 大多是生成产物。

```text
vla-wm/
├── README.md                根导航、运行环境、外部依赖与迁移清单
├── run/                     训练 / 评测 / 恢复数据生成入口
├── tools/                   数据转换、Yuheng 标注、分析、作图、报告/仪表盘
├── scripts/                 bash 启动脚本（G0.5 server、LIBERO eval、dashboard）
├── configs/                 LIBERO base/plus 配置、eval 任务集
├── src/vjepa2_code/         vendored V-JEPA 2-AC + 本地 ac_value_predictor*
├── docs/                    报告、方案、代码库导览、论文快照
├── data/                    小参考数据（入库）+ 大数据集软链（不入库）
├── results/                 生成产物；入库仅 figures/ 与顶层汇总 JSON
├── logs/                    运行日志；logs/runs 是外部 run 软链
└── .gitignore
```

**想找什么，去哪里**：

| 我想找…… | 看这里 |
| --- | --- |
| 根导航/迁移说明 | [`README.md`](../README.md) |
| 报告索引 | [`docs/README.md`](README.md) |
| task9 世界模型训练入口 | [`run/train_task9_vjepa_value_v31.py`](../run/train_task9_vjepa_value_v31.py) |
| task9 评估入口 | [`tools/evaluate_task9_vjepa_value_v31.py`](../tools/evaluate_task9_vjepa_value_v31.py)、[`tools/evaluate_task9_v31_branch.py`](../tools/evaluate_task9_v31_branch.py)、[`tools/evaluate_task9_v31_random.py`](../tools/evaluate_task9_v31_random.py) |
| task9 数据采集/预处理 | [`tools/collect_task9_v31_data.py`](../tools/collect_task9_v31_data.py)、[`tools/prepare_task9_20hz_data.py`](../tools/prepare_task9_20hz_data.py)、[`tools/prepare_task9_v31_data.py`](../tools/prepare_task9_v31_data.py) |
| Yuheng 过程分 | [`tools/extract_yuheng_progress_task9_20hz.py`](../tools/extract_yuheng_progress_task9_20hz.py) |
| G0.5 打分/闭环 MPC | [`run/run_g05_task9_mpc.py`](../run/run_g05_task9_mpc.py)、[`tools/score_g05_raw_actions_ckpt.py`](../tools/score_g05_raw_actions_ckpt.py) |
| task0 few-shot | [`tools/prepare_task0_fewshot.py`](../tools/prepare_task0_fewshot.py)、[`tools/yuheng_task0_progress.py`](../tools/yuheng_task0_progress.py)、[`tools/analyze_task0_fewshot.py`](../tools/analyze_task0_fewshot.py) |
| 规模化计划/存储分析 | [`tools/build_scale_plan_section.py`](../tools/build_scale_plan_section.py)、[`tools/build_task9_value_v31_dashboard.py`](../tools/build_task9_value_v31_dashboard.py) |
| 本地 V-JEPA 价值模型 | [`src/vjepa2_code/src/models/ac_value_predictor_v31.py`](../src/vjepa2_code/src/models/ac_value_predictor_v31.py) |
| LIBERO base 配置 | [`configs/libero_base_config/config.yaml`](../configs/libero_base_config/config.yaml) |

**入口清单**：

- **训练**：`run/train_task9_vjepa_value_v31.py`（v3.1/v3.2；用 `--raw-action` 切换 raw 输入，用 `--resume`/`--init-v3` 控制初始化）。
- **评估/诊断**：`tools/evaluate_task9_vjepa_value_v31.py`、`tools/evaluate_task9_v31_branch.py`、`tools/evaluate_task9_v31_random.py`、`tools/eval_task9_action_control_v31.py`。
- **G0.5 接入**：`run/run_g05_task9_mpc.py`（baseline / MPC），`tools/score_g05_raw_actions_ckpt.py`（离线动作排序）。
- **数据**：`tools/collect_task9_v31_data.py`（采集）、`tools/prepare_task9_v31_data.py`（特征/数组转换）、`tools/extract_yuheng_progress_task9_20hz.py`（过程分）。
- **报告/仪表盘**：`tools/build_task9_value_v31_dashboard.py`、`tools/build_scale_plan_section.py`、`tools/build_world_model_training_report.py`。

**生成物与第三方目录**：

- `src/vjepa2_code/` 是 vendored 上游代码，不要当成普通业务目录手改；本地新增的 value predictor 是要保留的补丁。
- `results/` 下 viewer、rollout、dashboard 子目录是生成产物，默认不入 git；可重建。
- `logs/` 是运行日志，不入 git；`data/` 下的大数据集是软链，不入 git。

**本次未深入的部分**：`src/vjepa2_code` 上游 pretraining/eval 的全部入口没有逐个文档化；外部 GalaxeaVLA、LIBERO-plus、Yuheng 的内部结构不在本仓库范围。

## 5. 它是怎么工作的

这个仓库可以理解成一条“**数据 → 世界模型 → 动作选择**”的流水线。数据侧把成功演示和反事实结果转成 20 Hz 的 state/raw action/progress；模型侧用冻结 V-JEPA encoder 的 feature 训练一个 action-conditioned 潜空间 predictor 和 progress head；控制侧用 progress/value 给 G0.5 候选动作排序，或者在闭环里选动作。

```mermaid
flowchart LR
    subgraph Data
      D1[LIBERO demos]
      D2[Random-arm rollouts]
      D3[Counterfactual branches]
      D4[Yuheng progress]
    end
    subgraph Features
      E1[Frozen V-JEPA encoder]
      E2[task9_20hz / task9_v31 feature cache]
    end
    subgraph Model
      M1[ACValuePredictorV31]
      M2[latent + progress + ranking + state]
    end
    subgraph Control
      C1[G0.5 candidate actions]
      C2[Value/progress scorer]
      C3[MPC / action ranking]
    end
    D1 --> E1 --> E2
    D2 --> E1
    D3 --> E1
    D4 --> M1
    E2 --> M1
    M1 --> M2
    C1 --> C2
    C2 --> C3
    M1 --> C2
```

**几个主要角色**：

| 角色 | 它负责什么（人话） | 对应代码 |
| --- | --- | --- |
| 数据采集/转换 | 从 LIBERO 仿真/演示文件生成 20 Hz 帧、state7、raw action、branch/random 数组 | `tools/collect_task9_v31_data.py`、`tools/prepare_task9_20hz_data.py`、`tools/prepare_task9_v31_data.py` |
| 过程分生成 | 用 Yuheng-4B 给成功/反事实帧打 dense progress | `tools/extract_yuheng_progress_task9_20hz.py`、`tools/yuheng_task0_progress.py` |
| 世界模型 | 把图像 feature + state 融合成 latent z；z + action → z_next；从 z 读 progress | `src/vjepa2_code/src/models/ac_value_predictor_v31.py`、`run/train_task9_vjepa_value_v31.py` |
| G0.5 接入 | 给候选动作打分，做 action ranking 或闭环 MPC | `run/run_g05_task9_mpc.py`、`tools/score_g05_raw_actions_ckpt.py` |
| 报告/可视化 | 生成 loss/评测图、训练现状、dashboard 和规模化计划 | `tools/build_task9_value_v31_dashboard.py`、`tools/build_scale_plan_section.py` |

**为什么这样分层**：数据采集依赖 LIBERO/robosuite，模型训练只依赖缓存好的 feature/数组，控制评测再依赖 GalaxeaVLA 的 policy server 和 LIBERO 环境。把三层拆开后，V-JEPA 特征提取可以独立运行，世界模型训练可以在没有仿真器的情况下跑；代价是数据和环境路径需要单独维护。

**扩展点**：

- 新任务：复制 `collect_*/prepare_*` 的 task-specific 常量，生成同格式的 `task9_20hz`-style 数据目录。
- 新 predictor：继承 `ACValuePredictorV31` 或在 `src/vjepa2_code/src/models/` 新增变体，并在 trainer 里加载。
- 新候选动作/打分：改 `run/run_g05_task9_mpc.py` 的候选生成与 `WorldModelScorer`。
- 新报告：在 `tools/` 添加 builder，把产物写入 `results/` 或 dashboard。

## 6. 几个必须懂的概念

| 概念 | 用大白话理解 | 对应代码 |
| --- | --- | --- |
| **raw 7D OSC action** | 机器人末端 3 维平移 + 3 维旋转 + 夹爪；训练时直接作为动作块输入，不经过 state-delta oracle。 | `run/train_task9_vjepa_value_v31.py`（`--raw-action`） |
| **state7** | `[x,y,z,roll,pitch,yaw,gripper]`；由 8 维仿真状态去旋转向量、算夹爪开合得到。 | `tools/prepare_task9_20hz_data.py` |
| **progress / 过程分** | 0→1 的“任务做到哪了”；task9 由 Yuheng-4B 对每帧打分，而不是用开度/qpos 规则。 | `tools/extract_yuheng_progress_task9_20hz.py` |
| **feature cache** | 冻结 V-JEPA encoder 的 256×1408 fp16 输出，落盘在 `task9_20hz/features_ext_2ac.npy` 等；训练时直接 mmap。 | `tools/prepare_task9_20hz_data.py` |
| **predictor latent z** | 世界模型内部 256×1024 的表征；由 `encode(feature, state)` 和 `transition` 在线算，不落盘。 | `src/vjepa2_code/src/models/ac_value_predictor_v31.py` |
| **branch triplet** | 同一个 start 下 correct/opposite/random 三个动作和它们的真实未来；用 L=10..32 的目标做动作排序。 | `tools/collect_task9_v31_data.py`、`tools/prepare_task9_v31_data.py` |
| **K / L** | 一个动作块的长度 L 是 10..32 帧；连续 K 块就是一次 K 步 rollout。 | `run/train_task9_vjepa_value_v31.py` |
| **MPC / action scoring** | 用世界模型给 G0.5 的候选 chunk 打 `value_next` 分数，选最高分执行。 | `run/run_g05_task9_mpc.py` |

**最容易混淆的一点**：仓库里 11.6 GB 级别的 feature 缓存不是“predictor latent z”。前者是 frozen encoder 的输出，训练前可离线算；后者是带可训练权重的中间表征，每一步都要在线算。前者能缓存，后者不能（换权重就过时）。当前代码已经把 predictor latent 放在训练 step 里在线计算。

## 7. 跟着一条数据走一遍

以 task9 的 v3.2 raw-scratch 为例：

1. **取成功演示**：从 LIBERO-Goal 的 50 条 `turn on the stove` 演示里，按 20 Hz 解出帧、`state7`、raw action，得到 50 个 episode / 4,454 帧。`tools/prepare_task9_20hz_data.py` 负责这一步。
2. **生成过程分**：用 Yuheng-4B 和 LIBERO demo 参考帧，给每帧打 0→1 的 progress，存成 `task9_20hz/progress.npy`。参考帧来自 LIBERO 官方 demo，不是 qpos 开度。
3. **生成反事实/随机数据**：从 50 条 demo 选 100 个分支点，每个点执行 correct/opposite/random 三类动作，记录 L=10..32 的未来；另外采 50 条随机机械臂轨迹。`tools/collect_task9_v31_data.py` 采集，`tools/prepare_task9_v31_data.py` 转成数组 + V-JEPA feature。
4. **训练世界模型**：`run/train_task9_vjepa_value_v31.py --raw-action` 从 V-JEPA predictor 初始化，训练 `encode(feature,state) → z`、`transition(z,action) → z_next`、`process(z) → progress`；同时做 action ranking、state readout，loss 里分解 latent mean/dev。
5. **给 G0.5 打分/闭环**：G0.5 每个 chunk 给出候选动作，`run/run_g05_task9_mpc.py` 用世界模型算 `value_next`，选 top-1 执行；在 3 个初始状态上与 baseline 比较步数/成功率。
6. **跨任务 few-shot**：task9 模型作为底座，用 3 条 task0 开抽屉轨迹继续微调 400 步，再在 7 个 held-out 状态上评估 G0.5 MPC。

**一句话总结**：`LIBERO 成功演示 → 20 Hz 数据 + Yuheng 过程分 + 反事实分支 → V-JEPA 特征 → 动作条件价值模型 → G0.5 候选打分/闭环 MPC`。

## 8. 配置、依赖与边界

**外部依赖**（详见根 [`README.md`](../README.md) 的“外部依赖（重要）”）：

| 依赖 | 为什么需要 | 从哪里来 |
| --- | --- | --- |
| GalaxeaVLA | G0.5 policy/training/eval、`.venv`、`.env`、LIBERO eval utils、LeRobot 数据 | 外部仓库 `/root/workspace/GalaxeaVLA` |
| GalaxeaVLA_dlc | 部分 G0.5 rollout/MPC 脚本的 `G05` 根；`scripts/run_eval.sh` 的 policy server | 外部仓库 `/root/workspace/GalaxeaVLA_dlc` |
| LIBERO-plus + base LIBERO | 仿真环境、task9 数据采集、LIBERO 评测 | `/root/workspace/LIBERO-plus`、`/mnt/shared/asset/libero/LIBERO` |
| Yuheng | dense progress 标注 | `/root/workspace/Yuheng`、`/mnt/data/yuheng_deps` |
| V-JEPA 2-AC checkpoint | encoder 特征提取、predictor 初始化 | `/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt` |
| 数据/权重/run | 特征、世界模型、G0.5 权重与训练 run | `/mnt/data/wm_robust_vla_*` |
| 复现指南 | 需要哪些代码库/数据/权重、最短命令、验收参考 | [`docs/reproduction.md`](reproduction.md) |

**配置从哪里读**：

- `configs/libero_base_config/config.yaml`：固定 base LIBERO 的任务顺序。`run/run_g05_task9_mpc.py` 和 `tools/collect_g05_libero_task.py` 会强制用它；如果误用 LIBERO-plus 任务表，task 7 不是 stove。
- `configs/libero_plus_config/config.yaml`：LIBERO-plus 评测配置；`scripts/run_eval.sh` 使用。
- `configs/eval_sets/*.json`：评测任务选择（eval17、axis35、unseen132 等）。
- 训练配置在训练脚本的 `argparse` 和每个 run 目录的 `*_config.json`；G0.5 的模型配置在外部 GalaxeaVLA。

**环境变量**（只列名称和用途）：

- `LIBERO_CONFIG_PATH`：指定 LIBERO base/plus 配置目录；`run_g05_task9_mpc.py` 设为 `configs/libero_base_config`，`scripts/run_eval.sh` 设为 `configs/libero_plus_config`。
- `CUDA_VISIBLE_DEVICES`：GPU 选择；部分上游 V-JEPA 脚本也用 `SLURM_LOCALID`。
- Yuheng 的 tokenizer 兼容补丁在任务记录里通过临时 assets 目录处理（当前环境使用 `/tmp/yuheng_assets_4b`）；代码中没有把它写成固定环境变量。

**边界**：仓库不包含 GALAXEA VLA 的 policy server、不包含 LIBERO 安装、不包含 Yuheng 模型、不包含 20 GB 级旧 4fps 缓存、不包含 `/mnt/data` 数据和权重。Git 里只保留小型参考数据和代码。

**当前数据状态**：2026-12-25 删除了旧的全任务 4fps 缓存（约 20.2 GB）；当前 `jepa_ac/` 约 14.8 GB，主要是 task9 20Hz / 反事实 / 随机数据与 task0 few-shot。`int8` feature 和在线编码已决定不做/暂不考虑，主训练用离线 fp16 feature。

**项目名与外部目录**：仓库名已改为 `vla-wm`，但 `/mnt/data/wm_robust_vla_data`、`/mnt/data/wm_robust_vla_weights`、`/mnt/data/wm_robust_vla_runs` 保留历史名；代码继续使用这些路径，迁移时可保留或软链。

## 9. 想改东西时看哪里

| 我想做…… | 先读哪里 | 通常改哪里 | 怎么验证 |
| --- | --- | --- | --- |
| 换任务/加新任务数据 | `tools/collect_task9_v31_data.py`、`tools/prepare_task9_20hz_data.py` | task 常量、数据目录、Yuheng 参考帧、split | 先跑小规模采集/特征提取，确认 episode/frame 数 |
| 改世界模型结构 | `src/vjepa2_code/src/models/ac_value_predictor_v31.py` | 新增 predictor 变体；在 trainer 里加载 | `py_compile`；小 batch 过拟合测试 |
| 改训练损失/采样 | `run/train_task9_vjepa_value_v31.py` | loss 权重、source 概率、K/L 采样、checkpoint 保存 | 看 loss 分解和 val branch/random |
| 改 G0.5 候选/MPC | `run/run_g05_task9_mpc.py` | 候选动作生成、`WorldModelScorer`、阈值 | 先离线打分，再跑少量初始状态闭环 |
| 改 Yuheng 过程分 | `tools/extract_yuheng_progress_task9_20hz.py` | 参考帧、task prompt、batch size | 检查 progress 范围和与 qpos/成功时刻的对照 |
| 改仪表盘/报告 | `tools/build_task9_value_v31_dashboard.py`、`tools/build_scale_plan_section.py` | 模板、数据表、图 | 重建 HTML 并检查控制台/图片路径 |
| 迁移路径 | 根 `README.md`、本页 §8 | `ROOT`、`G05`、`BASE_LIBERO`、`/mnt/data` | 全库 grep + 最小 smoke |

**改之前先确认**：`G05` 到底指 `GalaxeaVLA` 还是 `GalaxeaVLA_dlc`；`configs/libero_base_config` 是否仍与要跑的任务匹配；数据是 20 Hz 还是旧 4fps；世界模型是 raw action 还是 state-delta；当前 checkpoint 的 `*_config.json` 里 K/L、数据目录和初始化方式。

## 10. 推荐阅读路线

**路线 A：15 分钟建立全貌**

1. 根 [`README.md`](../README.md) 的结果速览和“外部依赖（重要）”。
2. 本页 §1–§5。
3. 打开 [`run/run_g05_task9_mpc.py`](../run/run_g05_task9_mpc.py) 看 `WorldModelScorer` 如何给候选动作打分；再打开 [`run/train_task9_vjepa_value_v31.py`](../run/train_task9_vjepa_value_v31.py) 看训练 loop。

**路线 B：1 小时准备第一次修改**

1. 读 [`src/vjepa2_code/src/models/ac_value_predictor_v31.py`](../src/vjepa2_code/src/models/ac_value_predictor_v31.py)：`encode` / `transition` / `process` 三个接口。
2. 读 `run/train_task9_vjepa_value_v31.py` 的 `demo_loss` / `branch_loss` / `random_loss`，理解每个 loss 在哪个数据源上生效。
3. 读 `tools/collect_task9_v31_data.py`、`tools/prepare_task9_v31_data.py`，看 branch triplet 的 start/actions/targets/valid 怎么对齐。
4. 读 `tools/extract_yuheng_progress_task9_20hz.py`，确认 progress 的定义和参考帧来源。
5. 选一个入口跑 `--help` 或小规模 smoke；没有 GPU 时至少做 `py_compile`。

**路线 C：带着任务查**

- 要跑训练 → §3、§8，`run/train_task9_vjepa_value_v31.py`。
- 要跑 G0.5 MPC → §7，`run/run_g05_task9_mpc.py`、`scripts/run_eval.sh`。
- 要换任务数据 → §9，`tools/collect_*`、`tools/prepare_*`。
- 要迁移 → 根 README“迁移检查清单”、本页 §8。
- 要查证据 → §12、`docs/创新点/` 下的报告。

## 11. 已知问题与待验证事项

**容易踩的坑**：

- **绝对路径很多**：`/root/workspace/...`、`/mnt/data/...`、`/mnt/shared/...` 在代码和脚本里大量存在；迁移必须全库 grep，不能只改 `ROOT`。
- **两份 GalaxeaVLA**：`scripts/run_eval.sh` 和部分 G0.5 脚本用 `/root/workspace/GalaxeaVLA_dlc`，其他脚本用 `/root/workspace/GalaxeaVLA`。迁移时如果只保留一份，需要统一 `G05` 并重新验证 policy server。
- **LIBERO 任务表**：base LIBERO 和 LIBERO-plus 的同学任务编号不同；task9 stove 必须用 `configs/libero_base_config`。历史上曾经因为用错任务表把 task 7 当成 stove。
- **旧 4fps 缓存已删除**：`features_ext_2ac.npy`、`frames_ext_256.npy`、`meta_arrays.npz` 等根目录旧文件不在了；`tools/build_task9_value_v2_viewer.py`、`tools/build_task9_value_v3_viewer.py`、`tools/build_yuheng_viewer.py` 和 v2/v3 旧训练脚本如果仍读它们，会失败；当前 v3.1/v3.2 主线只读 `task9_20hz` 与 `task9_v31`。
- **当前数据生成脚本仍有旧缓存依赖**：`tools/extract_yuheng_progress_task9_20hz.py` 和 `tools/prepare_task9_20hz_data.py` 仍读取旧 4fps 文件做参考帧/一致性校验。最小复现请使用准备好的 `task9_20hz` / `task9_v31` 数据；若要从零生成，需要恢复旧缓存或改参考帧逻辑（见 [`reproduction.md`](reproduction.md) §3.2）。
- **结果/仪表盘不入 git**：`results/` 下大目录和 viewer/dashboard 是生成物；重建需要原机器的 data/results。README 里对 dashboard/viewer 的链接在本机有效，clone 后需要生成。
- **没有独立 pytest 套件**：仓库没有针对本项目的单元测试；当前验证方式是 `py_compile` + builder 重建 + 外部 GPU smoke。`src/vjepa2_code` 自带上游测试，但不是本项目回归测试。
- **V-JEPA 代码是 vendored**：本地修改 `ac_predictor.py` 并新增了 value predictor 文件；升级上游时不要整目录覆盖，先 diff 保留本地改动。
- **当前实验尚未完全收敛**：raw-scratch task9 是 3000 步 / batch 4；下一步 82k 数据、batch 16、30k 步的计划记录在仪表盘“规模化计划”tab，尚未执行。

**文档与代码不一致的地方**：

| 文档里怎么说 | 代码实际怎么做 | 影响 |
| --- | --- | --- |
| README/报告里有些“PDF 同目录” | PDF 不是版本控制的一部分；源文件是 Markdown | 迁移后需要重新生成 PDF，或只看 Markdown |
| 早期报告里的“4fps 特征” | 当前 task9 主线是 20Hz 数据；旧 4fps 已删除 | 旧报告只作历史，不要直接复跑旧命令 |
| `docs/README.md` 里有指向 `results/` viewer 的链接 | viewer 目录是生成物，不在 git | 迁移后需要重新生成或从原机器拷贝 |

**本次没有验证**：完整 task9 训练/评测、G0.5 闭环 MPC、Yuheng 标注、LIBERO/Galaxea 环境启动。它们需要外部仓库、GPU 和数据；本次验证了代码语法、10 步训练 smoke、G0.5 MPC `--help` 与报告/仪表盘生成。

**需要维护者确认**：

1. 未来迁移是否统一使用 `GalaxeaVLA`，把 `GalaxeaVLA_dlc` 的 `G05` 指过去？
2. `data/` 的小参考数据是否继续随仓库分发，还是改为从 LIBERO/Galaxea 数据重新生成？
3. `results/` 里的 dashboard/viewer 是否需要在发布时随仓库分发，还是保持“生成物不入库”？

## 12. 证据与更新记录

**关键文件**：

- 训练入口：[`run/train_task9_vjepa_value_v31.py`](../run/train_task9_vjepa_value_v31.py)
- 本地价值模型：[`src/vjepa2_code/src/models/ac_value_predictor_v31.py`](../src/vjepa2_code/src/models/ac_value_predictor_v31.py)
- 数据采集/转换：[`tools/collect_task9_v31_data.py`](../tools/collect_task9_v31_data.py)、[`tools/prepare_task9_v31_data.py`](../tools/prepare_task9_v31_data.py)、[`tools/prepare_task9_20hz_data.py`](../tools/prepare_task9_20hz_data.py)
- Yuheng 过程分：[`tools/extract_yuheng_progress_task9_20hz.py`](../tools/extract_yuheng_progress_task9_20hz.py)
- G0.5 MPC：[`run/run_g05_task9_mpc.py`](../run/run_g05_task9_mpc.py)、[`tools/score_g05_raw_actions_ckpt.py`](../tools/score_g05_raw_actions_ckpt.py)
- 仪表盘/计划：[`tools/build_task9_value_v31_dashboard.py`](../tools/build_task9_value_v31_dashboard.py)、[`tools/build_scale_plan_section.py`](../tools/build_scale_plan_section.py)
- LIBERO base 配置：[`configs/libero_base_config/config.yaml`](../configs/libero_base_config/config.yaml)
- 文档索引：[`docs/README.md`](README.md)

**本次实际执行的验证**（2026-12-25，工作目录 `/root/workspace/vla-wm`）：

```bash
/root/workspace/GalaxeaVLA/.venv/bin/python -m py_compile \
  run/train_task9_vjepa_value_v31.py \
  tools/evaluate_task9_vjepa_value_v31.py \
  tools/build_task9_value_v31_dashboard.py
bash -n scripts/run_eval.sh
/root/workspace/GalaxeaVLA/.venv/bin/python tools/build_scale_plan_section.py
/root/workspace/GalaxeaVLA/.venv/bin/python tools/build_task9_value_v31_dashboard.py

# 2026-12-25 rename 后 smoke（10 步；输出到 /tmp）
/root/workspace/GalaxeaVLA/.venv/bin/python run/train_task9_vjepa_value_v31.py \
  --raw-action --init-v3 "" --steps 10 --batch 2 --eval-every 0 --val-per-l 2 \
  --skip-init-eval --use-random --use-branch --branch-batch 1 \
  --name smoke_vla_wm --out-dir /tmp/vla_wm_smoke
/root/workspace/GalaxeaVLA/.venv/bin/python run/run_g05_task9_mpc.py --help
```

结果：语法检查通过；`build_scale_plan_section.py` 写出 `tools/scale_plan_section.html`；`build_task9_value_v31_dashboard.py` 写出 `results/task9_value_v31_dashboard/index.html`（约 340 KB，58 张图，10 个 branch gallery 点）；10 步 smoke 约 9.2 s，打印 `model params 326.236555` 和 `branch train/val triplets {'train': 2065, 'val': 230}`；MPC `--help` 正常。删除旧 4fps 缓存后，`jepa_ac/` 从约 34.9 GB 降到约 14.8 GB。

**更新记录**：

- 2026-12-25：初版；记录外部依赖、迁移清单、旧 4fps 缓存删除，以及 int8/在线编码决策。
- 2026-12-25：仓库改名 `vla-wm`；新增 [`reproduction.md`](reproduction.md)，记录外部代码库/数据/权重和最短复现路径；补 10 步 smoke 与 MPC `--help` 验证。

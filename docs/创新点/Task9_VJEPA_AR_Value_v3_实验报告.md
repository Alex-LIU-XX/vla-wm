# Task 9 v3：纯 latent（图像+state FiLM 融合）实验报告

**目标**：把 state 融合进 latent 标签，让过程模型只读 latent、不再显式输入 state；latent + action 直接预测 next latent，不再用确定性 state 积分。验证这条路能否训练，并检查 latent 是否真的包含 state、是否真的使用 action。

**逐帧查看**：`results/task9_value_v3_viewer/index.html`（445 帧；含 p0..p6、latent probe state、correct/opposite/random 动作对照、latent gap 与 16×16 token 热图；`bash scripts/serve_task9_v3_viewer.sh 8766` 后打开 `http://127.0.0.1:8766/`）。

## 1. 模型

### 1.1 单一 latent 标签

```
v_t      : frozen VJEPA visual tokens (256 × 1408)
e_t      = LayerNorm(predictor_embed(LayerNorm(v_t)))      (256 × 1024)
u_t      = LayerNorm(state_encoder(s_t))                   (1024)
z_t      = e_t * (1 + gamma(u_t)) + beta(u_t) + gate_s * u_t
```

- `z_t` 是 **256 × 1024 的 fused latent**，每个视觉 token 都带 state 信息；没有独立的 state token 作为模型输入。
- `gamma/beta` 是 `StateFiLM`，输出层 zero-init；`gate_s` 从 1.0 开始。
- 目标 latent 同样由未来真实图像和 state 编码：`z_{t+L} = encode(v_{t+L}, s_{t+L})`（detach）。

### 1.2 过程打分

```
progress = process_head(pool(z_t))
pool(z_t) = concat(mean_tokens(LayerNorm(z_t)), max_tokens(LayerNorm(z_t)))   (2048-d)
```

`process_head` 只接收 `z_t`，没有 state 参数。`p0/k` 都是 `process(z)`。

### 1.3 latent → latent 转移

```
action_token = ActionBlockEncoder(a_norm) + gate_a * official_action_encoder(net_action)
x = [action_token, mean(z_t), z_t]                     # official AC predictor 的两个 condition tokens
delta = latent_head(ACBlocks(x).drop_conditions())
z_{t+L} = z_t + delta
```

- `latent_head` zero-init，所以初始就是 persistence `z_{t+L}=z_t`。
- 没有 state 输入，没有 state head，没有确定性 state 积分。action 通过 action token 进入 24 层 VJEPA predictor blocks。
- 训练损失：`L_latent = L1(z_pred, z_target)`；`L_total = L_latent + 5*(L_value + L_reward + L_cum)`。

**初始化**：从 v2 best 加载共享的 VJEPA predictor/action 权重；新模块 FiLM、`state_gate`、`latent_head`、process head 随机初始化。训练策略同 v2：5,000 steps、batch 4、`L∈{10..32}`、`K∈{0..6}`、seed 0。

**一个设计迭代**：最初 `latent_head` 直接输出 latent（identity-ish scale），val latent L1 约 0.79，反而比 persistence 0.28 更差；改成 zero-init residual delta 后，初始 val latent L1 降到 0.36 并持续下降。最终保留 residual 版本。

## 2. 训练

- 可训练参数 **312.46M**；训练时间 **2,551 s**（约 42.5 分钟）。
- 最优 val 平均 total **0.4738**（step **4,500**）；final step 5,000 为 0.4762。
- `state_gate` 最终 **0.9725**；`action_gate` 最终 **0.0163**。
- 初始 val mean total 9.00，final 0.476。

![v3 total loss](fig_task9_value_v3_loss_total.png)

![v3 loss components](fig_task9_value_v3_loss_components.png)

latent L1 从初始约 0.36 降到 K=1 的 0.11 左右；value 也从随机头的 0.78 降到 0.026（p0）。

## 3. 最终评测（全部合法窗口）

### 3.1 当前帧直接打分（K=0）

| n | MAE | Pearson | Spearman |
|---:|---:|---:|---:|
| 445 | 0.0559 | 0.9698 | 0.9290 |

### 3.2 K=1..6

| K | n | final progress MAE | reward MAE | latent L1 | persistence L1 | latent cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7,820 | 0.0527 | 0.0641 | 0.1132 | 0.2157 | 0.9563 |
| 2 | 5,405 | 0.0581 | 0.0727 | 0.1278 | 0.3510 | 0.9489 |
| 3 | 3,089 | 0.0612 | 0.0767 | 0.1299 | 0.4282 | 0.9516 |
| 4 | 1,654 | 0.0665 | 0.0827 | 0.1306 | 0.4732 | 0.9531 |
| 5 | 884 | 0.0786 | 0.0954 | 0.1346 | 0.5179 | 0.9542 |
| 6 | 445 | 0.0986 | 0.1230 | 0.1399 | 0.5610 | 0.9594 |

`latent L1` 显著低于 persistence（K=1: 0.113 vs 0.216；K=6: 0.140 vs 0.561），说明纯 latent transition 确实学到了随 K 累积的变化，而不是复制当前 latent。

![v3 K metrics](fig_task9_value_v3_k_metrics.png)

## 4. latent 是否包含 state？

线性 probe：用训练集 4,009 帧的 `pool(z_t)`（2048-d）拟合 Ridge 回归到 7D 原始 state，在 445 个验证帧上评估。

| 指标 | 数值 |
|---|---:|
| mean state MAE | 0.0042 |
| mean R² | 0.9997 |
| R² 最低维 | 0.9992（pitch） |
| R² 最高维 | 0.9999 |

state 信息不仅能从 latent 打到过程分，而且线性可解码。`process_head` 没有 state 输入，仍保持 dense p0 MAE 0.0559。

## 5. latent 是否真的使用 action？

K=1 action control（训练分布 `L=10..32`，每 L 32 个窗口，共 736 个窗口）：

| variant | p1 MAE | latent L1 | latent cosine |
|---|---:|---:|---:|
| correct | **0.0545** | **0.1150** | **0.9549** |
| opposite | 0.1587 | 0.1636 | 0.9451 |
| random | 0.1315 | 0.1469 | 0.9488 |

- correct 的 p1 优于 opposite 的窗口占 **80.6%**，优于 random 占 **76.2%**。
- `|Δp1|` 对 opposite / random 分别为 **0.149 / 0.121**。
- 更重要的是：**opposite/random 不仅让 p1 变差，也让 latent L1 变差**（0.164 / 0.147 vs 0.115）。这和 v2 的 visual L1 几乎不随动作变化不同；v3 的 action 信号进入了 latent 本身。

![v3 action control](fig_task9_value_v3_action_control.png)

## 6. 与 v2 的对照

| 指标 | v2 | v3 |
|---|---:|---:|
| dense p0 MAE | 0.0520 | 0.0559 |
| K=1 current p0 MAE | 0.0377 | 0.0405 |
| K=1 final progress MAE | 0.0578 | **0.0527** |
| K=6 final progress MAE | **0.0940** | 0.0986 |
| K=1 latent/visual action sensitivity | visual L1 true 0.313 vs shuffled 0.314（几乎不变） | latent L1 correct 0.115 vs opposite 0.164 / random 0.147 |
| process input | visual + state token | **latent only** |

结论：v3 的密集 p0 略低于 v2，K=1–5 的 future progress 更好，K=6 略差；但 latent action control 明显更强，且 state 信息直接进入 latent。**用 latent 替代显式 state 是可行的，v3 已经学到一个动作条件、可解码 state 的纯 latent transition。**

## 7. 结论与局限

**结论**

1. **纯 latent 路线可训练**：`z_t` 同时包含 image+state；process head 只看 latent，p0 MAE 0.0559；K=1 final progress 0.0527，略优于 v2。
2. **latent transition 真的学到 dynamics**：latent L1 从 persistence 0.216 降到 0.113（K=1），K=6 从 0.561 降到 0.140。
3. **state 融合成功**：线性 state probe R² 0.9997；process head 无 state 输入仍能打分。
4. **action 进入 latent**：opposite/random 让 latent L1 和 p1 同时变差；v2 的 visual 分支在同样对照下几乎不动。
5. **代价**：dense p0 比 v2 略差，K=6 的 progress 略差；后续可以调 latent 损失权重、process head、目标编码器 EMA 等。

**局限**

- 单 seed、5 个验证 episode、没有独立 test；progress 是 Yuheng 伪标签。
- latent target 由当前可训练 encoder 产生（detach，但没有 EMA target）；存在 self-distillation drift 风险。dense p0、state probe、action control 表明目前没有坍塌，但后续应加 EMA target 做稳定性对照。
- 动作对照是 K=1；K=2..6 的 opposite/random 消融还没有跑。
- 这次没有生成 v3 的 HTML viewer；本报告是 Markdown + 图。未生成 PDF。

## 7.1 后续诊断

v3 的未来 latent 对动作区分度问题、mean/dev 分解、state probe 和 v3.1 修复方案见 [`Task9_VJEPA_AR_Value_v3_latent动作区分度诊断.md`](Task9_VJEPA_AR_Value_v3_latent动作区分度诊断.md)。

## 8. 复现与资产

```bash
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env

# training
/root/workspace/GalaxeaVLA/.venv/bin/python run/train_task9_vjepa_value_v3.py \
  --steps 5000 --batch 4 --eval-every 250 --val-per-l 8 \
  --name task9_vjepa_value_v3_seed0 \
  --out-dir /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3

# all-window evaluation
/root/workspace/GalaxeaVLA/.venv/bin/python tools/evaluate_task9_vjepa_value_v3.py \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt \
  --out results/task9_value_v3/eval_seed0_best_all.json --all

# action control
/root/workspace/GalaxeaVLA/.venv/bin/python tools/eval_task9_action_control_v3.py \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt \
  --out results/task9_value_v3/action_control_seed0_best.json --per-l 32

# state probe
/root/workspace/GalaxeaVLA/.venv/bin/python tools/probe_task9_v3_state.py \
  --checkpoint /mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt \
  --out results/task9_value_v3/state_probe_seed0_best.json
```

- 模型：`src/vjepa2_code/src/models/ac_value_predictor_v3.py`
- 训练：`run/train_task9_vjepa_value_v3.py`
- 评测：`tools/evaluate_task9_vjepa_value_v3.py`、`tools/eval_task9_action_control_v3.py`、`tools/probe_task9_v3_state.py`
- 权重：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt`（step 4500）
- 结果：`results/task9_value_v3/`
- 训练曲线：`logs/train_task9_value_v3_seed0.log`

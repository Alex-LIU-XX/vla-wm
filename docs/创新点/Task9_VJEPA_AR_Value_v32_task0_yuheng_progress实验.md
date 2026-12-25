# Task 9 v3.2 task0 修正：用 LIBERO demo 做 Yuheng dense progress，只微调 raw-scratch 底座

**日期**：2026-12-25  
**修正原因**：之前的 task0 few-shot 使用 `clip(-qpos/0.145, 0, 1)` 作为 progress 标签。qpos 只反映抽屉最后被拉开多少，机械臂靠近、对准、接触的过程都没有过程分；这不符合“过程分”的目标。  
**修正**：改用 LIBERO 提供的 task0 示范数据作为参考帧，用 Yuheng 4B 生成 task0 的 dense progress；只重新微调 raw-from-scratch 底座。

## 1. 结论

1. **task0 progress 已经改成 Yuheng dense progress**，参考帧来自 LIBERO 的 task0 示范数据，不再用 qpos 选参考帧；
2. **只在 raw-scratch 底座上重新做了 few-shot**，没有重新训练 C2-chain 模型；
3. **进度头的校准明显改善**：
   - 相对 Yuheng 真值，MAE 0.286 → **0.155**；
   - Spearman 0.582 → **0.846**；
   - p 范围从 0.006–0.078 提升到 **0.0001–0.535**；
4. **但闭环平均步数没有改善**：
   - qpos-progress raw scratch：**127.4**
   - Yuheng-progress raw scratch：**127.9**
   - 两者只差 0.4 步；Yuheng-progress 反而略慢；
5. 因此：**progress 校准改善是真实的，但它还没有自动转化成更好的候选动作选择。** 当前 MPC 每 10 步比较 5 个动作块的 p，可能仍需要直接的动作排序/qpos 目标，而不是只把 progress 标签换得更稠密。

![task0 progress comparison](fig_task9_task0_progress_yuheng.png)

## 2. 参考帧与 Yuheng 标注

### 2.1 参考帧来源

使用 LIBERO 的 task0 示范数据：

- 数据：`/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot`
- 示范：episode 0，`open the middle drawer of the cabinet`，138 帧；
- 参考帧：0、28、55、83、110、137；
- 参考 progress：0.0、0.2、0.4、0.6、0.8、1.0；
- 参考帧包含机械臂靠近、对准、接触、拉开的过程，因此“接近”也会被计入过程分，不再只看最终开度。

![LIBERO task0 reference frames](fig_task9_task0_libero_demo_refs.png)

Yuheng 4B 对 task0 G0.5 的 632 帧生成 dense progress：

- p 范围：0.0003–0.9699；
- 均值：0.305；
- 初始帧接近 0，轨迹末段接近 1；
- 中间过程有接近/对准的起伏，不再是前 80% 全 0。

### 2.2 为什么不用 qpos 选参考帧

qpos 只在最后 20–30 步明显变化。用它选参考帧会让大部分轨迹都对应 progress=0，模型容易学成“常数 0”，之前的 p 范围只有 0.05。

LIBERO demo 的参考帧则覆盖整个操作过程，Yuheng 可以给“靠近”“对准”“接触”等阶段分配过程分。

## 3. 训练设置

- 底座：task9 v3.2 raw-from-scratch `best_branch`；
- 数据：task0 的 init 0/1/2 三条 G0.5 轨迹；
- 标签：Yuheng dense progress；
- 输入：图像特征 + 7D state + raw 7D OSC action；
- 训练：400 steps，batch 2，lr_base 5e-6，lr_new 5e-5；
- 验证：init 3/4 两条轨迹；
- 只重新训练了 raw-scratch 底座，C2-chain 未重训。

训练 loss：

- val mean core：1.518 → 1.366；
- val mean total：1.637 → 1.461；
- 400 步后仍未完全收敛；
- 由于 Yuheng progress 的量级更大，val loss 的数值比 qpos-progress 版本高，不能直接横向比较绝对值。

## 4. 进度头对比

| 模型 | 相对 Yuheng 真值 MAE | RMSE | Spearman | p 范围 |
|---|---:|---:|---:|---|
| qpos-progress raw scratch | 0.286 | 0.409 | 0.582 | 0.006–0.078 |
| **Yuheng-progress raw scratch** | **0.155** | **0.206** | **0.846** | 0.0001–0.535 |
| 真实 Yuheng progress | — | — | — | 0.0003–0.970 |

Yuheng-progress 模型的进度头明显更接近真实过程分：

- p 不再集中在 0 附近；
- 能跟随机械臂靠近/抽屉打开的过程；
- Spearman 从 0.58 提升到 0.85。

但 p 的最大值仍只有约 0.535，离真实 0.97 还有差距，绝对尺度仍未完全校准。

## 5. 闭环结果

7 个 held-out 初始状态，5 候选 MPC，所有方法 7/7 成功：

| 初始状态 | G0.5 baseline | task9 raw zero-shot | raw scratch qpos progress | raw scratch Yuheng progress |
|---|---:|---:|---:|---:|
| 3 | 140 | 132 | 130 | 130 |
| 4 | 123 | 150 | 121 | 125 |
| 5 | 122 | 124 | 134 | 121 |
| 6 | 197 | 139 | 124 | 143 |
| 7 | 121 | 120 | 128 | 124 |
| 8 | 128 | 133 | 123 | 130 |
| 9 | 126 | 121 | 132 | 122 |
| 平均 | 136.7 | 131.3 | **127.4** | 127.9 |

- Yuheng progress 版的均值 127.9，比 qpos 版 127.4 慢 0.4 步；
- Yuheng 版在 4、7、9 上略慢，在 5 上更快；
- 两者差异很小，不能说明 Yuheng progress 对闭环控制有显著改善；
- 但 Yuheng 版的进度头校准明显更好，这是更可用的过程信号基础。

## 6. 如何理解“校准变好，闭环没变好”

1. **候选选择不只依赖 progress 的绝对校准**：MPC 只在当前 5 个候选里比较 p，排序可能已经足够；
2. **Yuheng progress 有噪声和非单调性**：图中可见 progress 在接近/对准阶段有起伏，p 也会跟着起伏；
3. **训练目标是 10 步后再比较 p，而不是动作带来的真实 qpos 提升**：progress 的短期变化不一定等于更好的长期动作；
4. **7 个状态样本很小**：0.4 步的平均差异没有统计意义；
5. **当前损失没有直接优化候选动作排序**：rank loss 排的是 latent，不是真实 qpos。

所以校准改善是必要的，但不充分。下一步仍需：

- 直接优化候选动作排序：同状态、多候选、真实 qpos 增量；
- 加 qpos/Δqpos head（或 success-to-go）；
- 扩大验证状态和训练轨迹，才能判断 Yuheng progress 是否真的帮助闭环。

## 7. 限制

- 只有 3 条 task0 训练轨迹、7 个 held-out 状态、1 个 seed；
- Yuheng 参考帧来自一条 LIBERO task0 demo；换成其他 demo 可能改变 progress 形状；
- Yuheng progress 本身有噪声/非单调，不保证与真实控制价值单调；
- p 的绝对值仍未校准到 1；
- 只重训了 raw-scratch 底座，未重新训练 C2-chain；
- 仍然没有 RL 更新 G0.5。

## 8. 资产

- 报告：`docs/创新点/Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md`
- 图：
  - `fig_task9_task0_progress_yuheng.png`
  - `fig_task9_task0_fewshot_expanded.png`（已加入 Yuheng 结果）
  - `fig_task9_task0_fewshot_yuheng_loss_total.png`
  - `fig_task9_task0_fewshot_yuheng_loss_components.png`
  - `fig_task9_task0_libero_demo_refs.png`（LIBERO 参考帧）
- 数据：
  - `/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot/yuheng_progress.npy`
  - `/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot_yuheng/`
- 模型：
  - `/mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_yuheng/`
- 结果：
  - `results/g05_task0_fewshot/mpc_fewshot_yuheng_model/`
  - `results/g05_task0_fewshot/fewshot_summary_expanded.json`
  - `results/g05_task0_fewshot/rollouts/0_0/rollout.npz`
- 代码：
  - `tools/yuheng_task0_progress.py`
  - `tools/build_task0_yuheng_dataset.py`
  - `tools/analyze_task0_yuheng.py`
  - `tools/analyze_task0_fewshot.py`

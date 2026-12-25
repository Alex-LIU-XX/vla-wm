# Task 9 v3.1 总结：从“动作只改 mean”到真实反事实分支

**结果仪表盘**：`results/task9_value_v31_dashboard/index.html`（`bash scripts/serve_task9_v31_dashboard.sh 8767` 后访问 `http://127.0.0.1:8767/`）。

> **方向修正说明（重要）**：发现采集的 `agentview_image` 与原始 demo 相差 180° 后，已修正采集脚本并对全部已采的 4,000 帧随机轨迹 + 7,000 帧分支帧做 180° 旋转，重新提取 VJEPA 特征，重训 B/C/C2/C3/C4/C6。本报告数字全部为修正方向后的最终版本；旧方向数据训练的 B/C/C2–C6 权重与旧指标作废。A 只使用原始 demo 特征，不受影响。

## 1. 一句话结论

v3 的未来 latent 动作区分度问题，**主要矛盾是 state/mean 没学好，剩下的是 token-deviation 没学好**。A 的算法修正解决了前者；C 的真实反事实数据把 branch full/mean 匹配推到 **0.941/0.962**；但 token-deviation 的动作匹配仍然很难，只有 C6 的 centered dev adapter 把它从 0.344 提到 **0.365**。这是一个“部分解决 + 明确剩余问题”的结果。

## 2. 实验总表

| 模型 | 数据/改动 | dense p0 | K1 latent | branch full | branch mean | branch dev | random K1 L32 |
|---|---|---:|---:|---:|---:|---:|---:|
| v3 | 原数据 | 0.0559 | 0.1132 | 0.436 | 0.474 | 0.333 | 0.2242 |
| A | + 分解 loss / ranking / state head / token FiLM | **0.0511** | 0.0770 | 0.565 | 0.600 | 0.335 | 0.1830 |
| B | A + 随机机械臂数据 | 0.0535 | 0.0884 | 0.712 | 0.741 | 0.333 | **0.0842** |
| C | A + 随机 + 真实反事实 branch | 0.0533 | 0.0765 | 0.941 | 0.962 | 0.333 | **0.0677** |
| C2 | C + dev weight 2.5 | 0.0533 | **0.0704** | 0.958 | 0.973 | 0.336 | 0.0624 |
| C3 | C2 + scalar adapter | 0.0543 | 0.0705 | 0.974 | **0.983** | 0.344 | 0.0631 |
| C4 | C3 + channel adapter（冻结其余） | 0.0543 | 0.0716 | 0.970 | 0.978 | 0.344 | 0.0636 |
| C6 | C4 + centered adapter（dev L1） | 0.0543 | 0.0717 | 0.970 | 0.978 | **0.365** | 0.0638 |

`random K1 L32` 的 persistence 是 0.1546；v3 在随机轨迹上差于 persistence，B/C 之后都显著优于 persistence。

## 3. 关键发现

1. **A 证明算法修正有效**：分解 mean/dev + action ranking + state readout + token FiLM，在 2,500 step 上把 K1 latent 从 0.113 降到 0.077，dense p0 从 0.056 降到 0.051，state readout 误差从 0.25 降到 0.03。
2. **B 证明随机数据有效但不够**：随机轨迹 K1 L1 全部低于 persistence；branch full/mean 匹配从 0.565/0.600 升到 0.712/0.741。但 dev 匹配仍是 1/3。
3. **C 证明真实反事实数据非常有效**：branch full/mean 匹配 **0.941/0.962**，state readout 0.020–0.038，correct latent L1 0.062。**但 dev 仍是 1/3**，说明“有反事实数据”还不够，优化器仍优先学 global shift。
4. **C6 证明 dev 信号存在但很弱**：把 adapter 门控去均值、冻结其余参数、关闭 mean/rank 只看 dev L1 后，dev 匹配 0.344→0.365，opposite 的 dev 误差 0.039→0.054，correct 保持 0.030；full/mean/state 均未退化。token-deviation 通道确实被触碰到，但还没到“三支清晰分开”的程度。
5. **方向修正没有推翻结论**：C6 在修正数据上重训得到 0.365，与旧方向的 0.367 接近；C/C3/C4 的 full/mean 甚至更高。这说明“full/mean 学得会、token-dev 仍难”的判断对图像方向稳健。

## 4. 剩余问题

- token-deviation 的 correct/opposite/random 预测 dev 仍然几乎同一 pattern；C2–C4 的三行距离矩阵差异很小。
- 当前最有效的 token-dev 手段是 C6 的 centered adapter，但 match 只到 0.365；需要更强的 per-token contrastive loss、mean/dev 解耦 head、或更密的 branch 数据。
- 评估上建议按 L、按分支类别报告 confusion matrix；当前 `match_dev` 只给平均，隐去了“correct 保住了、random 仍混淆”的细节。

## 5. 报告索引

- 数据采集：[`Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md`](Task9_VJEPA_AR_Value_v31_数据采集与反事实分支实验.md)
- A 算法修正：[`Task9_VJEPA_AR_Value_v31_算法修正实验.md`](Task9_VJEPA_AR_Value_v31_算法修正实验.md)
- B 随机数据：[`Task9_VJEPA_AR_Value_v31_随机数据实验.md`](Task9_VJEPA_AR_Value_v31_随机数据实验.md)
- C 反事实数据：[`Task9_VJEPA_AR_Value_v31_反事实数据实验.md`](Task9_VJEPA_AR_Value_v31_反事实数据实验.md)
- C2–C6 跟踪：[`Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md`](Task9_VJEPA_AR_Value_v31_token_deviation追踪实验.md)

## 6. 复现与资产

- 数据：`/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/`（raw 2.1 GB，prepared 9.5 GB）
- 权重：`/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/`
- 结果：`results/task9_value_v31/`
- 代码：`src/vjepa2_code/src/models/ac_value_predictor_v31.py`、`run/train_task9_vjepa_value_v31.py`
- 数据脚本：`tools/map_task9_demo_init.py`、`tools/collect_task9_v31_data.py`、`tools/prepare_task9_v31_data.py`
- 评测脚本：`tools/evaluate_task9_vjepa_value_v31.py`、`tools/eval_task9_action_control_v31.py`、`tools/evaluate_task9_v31_branch.py`、`tools/evaluate_task9_v31_random.py`、`tools/probe_task9_v31_state.py`、`tools/diagnose_task9_v31_latent_action.py`
- 一键评测：`scripts/eval_task9_v31_run.sh`

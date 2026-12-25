# data/：小型参考数据

本目录只保留代码需要的小型参考数据；大型数据集（one_demo_stove、random_recovery、coverage_recovery 等）是到 `/mnt/data/wm_robust_vla_data/datasets/` 的软链，**不入 git**。

## 入库文件

| 文件 | 内容 | 用途 |
|---|---|---|
| `demo_stove.npz` | task9 单条 demo 的 `states`、`actions`、`states7` | 早期 state-WM、`run/wm_recover_test.py` 等 |
| `task9_demo_actions.npz` | task9 50 条 demo 的逐 episode actions/states（键为 `ep383_a` / `ep383_s` 等） | task9 数据采集、G0.5 打分、动作统计 |
| `task9_demo_init_map.json` | task9 demo episode → LIBERO 初始状态序号/回放误差 | task9 反事实采集、`tools/collect_task9_v31_data.py` |
| `task9_demo_lengths.json` | task9 每条 demo 的长度 | 数据对齐/检查 |

## 大数据集

`one_demo_stove`、`coverage_recovery`、`random_recovery`、`random_rots`、`coverage_rots` 是指向外部 `/mnt/data` 的大数据集软链，不随仓库分发。迁移时请从原机器拷贝或按入口脚本重新生成。

## 备注

- `task9_demo_actions.npz` 很小（约 292 KB），但多个采集/评测脚本直接读取；迁移时请一并复制。
- 2026-12-25 已删除 `/mnt/data/wm_robust_vla_data/jepa_ac` 下旧的全任务 4fps 缓存；当前主线只读 `task9_20hz/` 与 `task9_v31/`。

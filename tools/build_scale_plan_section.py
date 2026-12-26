#!/usr/bin/env python3
"""Build the scale-up plan + storage analysis HTML fragment for the dashboard."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path("/root/workspace/vla-wm")
DATA_ROOT = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT = ROOT / "tools/scale_plan_section.html"


def _load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _f(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "—"


def build_v33_results_card():
    ts = _load_json(ROOT / "results/task9_v33_scale/training_summary.json")
    g05 = _load_json(ROOT / "results/g05_task9_action_scoring/v33_scale_scoring_summary.json")
    mpc = _load_json(ROOT / "results/g05_task9_action_scoring/v33_scale_mpc_summary.json")
    s500 = _load_json(ROOT / "results/g05_task9_action_scoring/scale500_summary.json")
    if ts is None:
        return ""
    by_step = {int(r["step"]): r for r in ts["val_rows"]}
    best_core, best_branch, last = ts["best_core"], ts["best_branch"], ts["last"]
    show = []
    for st, label in [(0, "step 0（v3.2 best）"), (best_core["step"], "best_core"),
                      (best_branch["step"], "best_branch"), (int(last["step"]), "last")]:
        r = by_step.get(int(st))
        if r:
            show.append((label, st, r))
    rows = "".join(
        f"<tr><td>{label}</td><td>{st:,}</td><td><strong>{_f(r['mean_core'])}</strong></td>"
        f"<td>{_f(r['mean_total'])}</td><td>{_f(r['branch_full'])}</td><td>{_f(r['branch_dev'])}</td>"
        f"<td>{_f(r['corr_l1'])}</td><td>{_f(r['random_k1'])}</td><td>{_f(r['random_k2'])}</td></tr>"
        for label, st, r in show
    )
    score500_html = ""
    if s500:
        m = s500["models"]
        order = [("v33_best", "v3.3 best (23k)"), ("c2_raw", "C2 raw direct"),
                 ("v32_scratch", "v3.2 raw-scratch"), ("v33_last", "v3.3 last (30k)")]
        rows500 = []
        for key, label in order:
            r = m[key]
            rows500.append(
                f"<tr><td>{label}</td><td><strong>{r['top1_n']} ({100*r['top1']:.1f}%)</strong></td>"
                f"<td>{r['pairwise_n']} ({100*r['pairwise']:.1f}%)</td><td>{_f(r['spearman_delta'],3)}</td>"
                f"<td>{r['select_correct_n']} ({100*r['select_correct']:.1f}%)</td></tr>"
            )
        rows500.append(
            f"<tr><td>永远选 correct</td><td><strong>{s500['true_best_counts']['correct']}/500 ({100*s500['always_correct_top1']:.1f}%)</strong></td>"
            "<td>—</td><td>—</td><td>500/500</td></tr>"
        )
        ci = s500["cluster_ci"]; sub = s500["subsets"]; mc = s500["mcNemar_top1_vs_c2"]
        old3 = sub["old3_rollouts"]; rest = sub["other21_rollouts"]
        score500_html = f'''
      <h3>G0.5 500 点扩展验证（主结果；24 条 rollout）</h3>
      <p class="note" style="background:#fff7ed;border-left:4px solid #f59e0b;padding:10px 14px">
        <strong>以 500 点为准：</strong>v3.3 best @ 23k 的 Top-1 为 <strong>67.4%</strong>，低于 always-correct 的 <strong>73.4%</strong>；Pairwise 77.3%、Spearman 0.355。8 点 pilot 的 7/8 明显偏乐观；旧 10 点可精确复现，下降不是实现问题。详见 <a href="reports/Task9_G05_动作打分_500点扩展验证.md">500 点报告</a>。
      </p>
      <div class="table-wrap"><table><thead><tr><th>模型 / 规则</th><th>Top-1 true-best</th><th>Pairwise</th><th>Spearman Δp</th><th>选中 correct</th></tr></thead><tbody>
      {''.join(rows500)}</tbody></table></div>
      <p class="note">500 点聚类 bootstrap 95% CI：Top-1 {100*ci['top1_ci'][0]:.1f}–{100*ci['top1_ci'][1]:.1f}%；Pairwise {100*ci['pairwise_ci'][0]:.1f}–{100*ci['pairwise_ci'][1]:.1f}%；Spearman {ci['spearman_ci'][0]:.3f}–{ci['spearman_ci'][1]:.3f}。相对 C2 raw：Top-1 高 13.2 点（McNemar p={mc['p_value']:.1e}），但 Spearman 未超过 C2 raw（0.355 vs 0.384）。旧 3 条 rollout 的 128 点为 {100*old3['top1']:.1f}%，其余 21 条的 372 点为 {100*rest['top1']:.1f}%。</p>
      <details style="margin:12px 0;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:10px 14px">
        <summary><strong>这 500 个分支点是什么？指标怎么读？</strong>（点击展开）</summary>
        <p>500 是 <strong>500 个有效状态点</strong>，来自 24 条成功的 G0.5 rollout；不是 500 条独立轨迹。每个点在同一状态下分叉出 3 条 10 步动作：<code>correct</code>（G0.5 原动作）、<code>opposite</code>（逐元素取反）、<code>random</code>（另一条轨迹的 10 步动作）。三条约 20 Hz 执行 10 步后记炉灶按钮关节角 qpos，qpos 越高越接近打开；在该点三条分支中 qpos 最高者为 true-best。500 点 × 3 = 1500 条候选动作；再筛 qpos 极差 >0.05 的有效点（683 候选中 542 个有效，随机取 500 个）。</p>
        <ul class="report-list">
          <li><strong>Top-1 true-best</strong>：每点预测 p1 最高的动作是否等于真实 qpos 最高动作；500 点 337 次命中 = 67.4%。随机是 1/3。</li>
          <li><strong>Pairwise</strong>：同一点内三动作两两比较，真实 qpos 更高时预测 p 是否也更高；1492 个有效对中 1154 对正确 = 77.3%。随机是 50%。</li>
          <li><strong>Spearman Δp</strong>：1500 条动作的 Δp=p1-p0 与 Δq=q1-q0 的全局秩相关；0.355。</li>
          <li><strong>选中 correct</strong>：模型 argmax 恰好选 G0.5 原动作的比例（76.2%）。这是行为指标，不是准确率；真实最优为 random 时，选 correct 仍是错的。</li>
          <li><strong>always-correct</strong>：永远选 correct 的简单基线，Top-1 = 367/500 = 73.4%。模型 Top-1 比它低 6.0 点，说明 argmax 没有价值。</li>
          <li><strong>Pairwise 分类型</strong>：correct vs opposite 93.2%，correct vs random 69.2%，opposite vs random 69.6%；总体 77.3% 被容易的 opposite 对抬高。</li>
          <li><strong>绝对校准</strong>：p1 均值 0.656 vs qpos 0.209，MAE 0.447；p 只能用于相对排序，不是真实进度。</li>
          <li><strong>cluster bootstrap</strong>：以 24 条 rollout 为单位重采样，Top-1 95% CI 59.8–73.7%，Pairwise 72.7–81.4%，Spearman 0.301–0.431；不能把 500 点当 500 条独立轨迹。</li>
        </ul>
      </details>
      <img class="figimg" src="assets/figs/fig_task9_g05_500_summary.png" alt="G0.5 500 point ranking"><div class="figure-cap">500 点扩展：Top-1/Pairwise、成对类型、Top-1 混淆</div>
'''
    score_html = ""
    if g05:
        by = g05.get("by_step", {})
        selected = []
        for st in [2500, 5000, 10000, 15000, 20000, 22500, 30000]:
            v = by.get(str(st)) or by.get(st)
            if v:
                selected.append((st, v))
        for name, label, st in [("scale_best_core", "best_core", 23000), ("scale_best_branch", "best_branch", 26000)]:
            v = g05.get("best", {}).get(name)
            if v:
                selected.append((st, v, label))
        base_rows = ""
        c2 = g05.get("baselines", {}).get("v32_C2", {}).get("C2_state_delta_ckpt_zeroshot")
        sc = g05.get("baselines", {}).get("v32_scratch", {}).get("scratch_best_core")
        if c2:
            base_rows += f"<tr><td>C2 raw direct（state-δ ckpt）</td><td>{c2['top1_n']}</td><td>{c2['pairwise_n']}</td><td>{_f(c2['spearman_delta'],3)}</td></tr>"
        if sc:
            base_rows += f"<tr><td>v3.2 raw-scratch best_core</td><td>{sc['top1_n']}</td><td>{sc['pairwise_n']}</td><td>{_f(sc['spearman_delta'],3)}</td></tr>"
        score_rows = []
        for item in selected:
            if len(item) == 3:
                st, v, label = item
            else:
                st, v = item
                label = {23000: "best_core", 26000: "best_branch"}.get(st, f"step {st/1000:g}k")
            score_rows.append(
                f"<tr><td>{st:,} / {label}</td><td>{v['top1_n']}</td><td>{v['pairwise_n']}</td>"
                f"<td>{_f(v['spearman_delta'], 3)}</td></tr>"
            )
        detail = g05.get("best_detail", {}).get("scale_best_core") or {}
        detail_html = ""
        if detail:
            pt = detail.get("pairwise_by_type", {})
            cb = detail.get("true_best_counts", {}).get("correct", 0)
            cb_hit = detail.get("best_selected", {}).get("correct", 0)
            rb = detail.get("true_best_counts", {}).get("random", 0)
            rb_hit = detail.get("best_selected", {}).get("random", 0)
            detail_html = f'''
      <h3 style="margin-top:16px">8 点 pilot：best.pt 的打分准确率拆解</h3>
      <div class="table-wrap"><table><thead><tr><th>口径</th><th>结果</th><th>含义</th></tr></thead><tbody>
      <tr><td>Top-1 true-best</td><td><strong>{detail['top1_n']}/{detail['n_informative']}（{100*detail['top1']:.1f}%）</strong></td><td>选出 qpos 真实最高动作</td></tr>
      <tr><td>选中 G0.5 correct</td><td>{detail['select_correct_n']}/{detail['n_informative']}（{100*detail['select_correct']:.1f}%）</td><td>只选 G0.5 原动作，不一定最优</td></tr>
      <tr><td>Pairwise</td><td><strong>{detail['pairwise_n']}/{detail['pairwise_total']}（{100*detail['pairwise']:.1f}%）</strong></td><td>同状态两两比较</td></tr>
      <tr><td>Pairwise 分类型</td><td>correct vs opposite {pt.get('correct_vs_opposite', {}).get('ok', '—')}/{pt.get('correct_vs_opposite', {}).get('n', '—')}；correct vs random {pt.get('correct_vs_random', {}).get('ok', '—')}/{pt.get('correct_vs_random', {}).get('n', '—')}；opposite vs random {pt.get('opposite_vs_random', {}).get('ok', '—')}/{pt.get('opposite_vs_random', {}).get('n', '—')}</td><td>错误集中在少数分支点</td></tr>
      <tr><td>绝对校准</td><td>p 均值 {_f(detail['p1_mean'],3)} vs qpos {_f(detail['q1_mean'],3)}；MAE {_f(detail['p1_q1_mae'],3)}</td><td>只能排序，不能把 p 当真实进度</td></tr>
      </tbody></table></div>
      <p class="note">8 点 pilot 中真实最优为 <code>correct</code> 的 {cb} 个点选中 {cb_hit} 个，真实最优为 <code>random</code> 的 {rb} 个点选中 {rb_hit} 个；但 500 点扩展显示模型存在明显 correct 偏置，Top-1 低于 always-correct 6 个点。本节不能作为主结论。</p>
'''
        score_html = f'''
      <h3>G0.5 离线动作排序（8 点 pilot，仅作对照）</h3>
      <div class="table-wrap"><table><thead><tr><th>checkpoint</th><th>Top-1</th><th>Pairwise</th><th>Spearman Δp</th></tr></thead><tbody>
      {''.join(score_rows)}{base_rows}</tbody></table></div>
      <p class="note">最佳为 step 23k 的 <code>best.pt</code>：Top-1 7/8、Pairwise 21/23、Spearman 0.650；step 25k 后回落。样本很小（8 点），不能当强统计结论。</p>
      {detail_html}
'''
    mpc_html = ""
    if mpc:
        mrows = []
        for m in mpc["methods"].values():
            mrows.append(
                f"<tr><td>{m['label']}</td><td>{m['steps'][0]}</td><td>{m['steps'][1]}</td>"
                f"<td>{m['steps'][2]}</td><td><strong>{_f(m['mean_steps'],1)}</strong></td><td>{m['success']}/3</td></tr>"
            )
        mpc_html = f'''
      <h3>task9 闭环 MPC（参考，不用于判断打分准确率）</h3>
      <div class="table-wrap"><table><thead><tr><th>方法 / checkpoint</th><th>45</th><th>46</th><th>47</th><th>平均步数</th><th>成功</th></tr></thead><tbody>
      {''.join(mrows)}</tbody></table></div>
      <p class="note">MPC 仅作下游参考：所有方法 3/3 成功；v3.3 的平均步数约 112.7–113.7，与旧方法差异有限。打分能力的判断以上面的离线排序准确率为准。</p>
'''
    return f'''
    <div class="card section-gap" id="panel-v33-results">
      <h2>8. v3.3 规模化 30k 训练结果（DLC 8×L20X）</h2>
      <p class="card-sub">作业 <code>dlc1qtohzfu528ea</code> 已完成 30k 步；每卡 batch 48、branch 12、LR 5e-6/5e-5；31 次验证（step 0 + 每 1k）。验证口径：val_per_l=32、2300 个 branch val triplet、demo/random/branch 与 Yuheng 4B 过程分。</p>
      <div class="kpi">
        <div class="item"><span class="label">best val mean_core</span><span class="value" style="color:#2563eb">{_f(best_core['mean_core'])}</span><span class="hint">step {best_core['step']:,} · step0 {_f(by_step[0]['mean_core'])}</span></div>
        <div class="item"><span class="label">best branch full</span><span class="value" style="color:#dc2626">{_f(best_branch['branch_full'])}</span><span class="hint">step {best_branch['step']:,} · step0 {_f(by_step[0]['branch_full'])}</span></div>
        <div class="item"><span class="label">branch dev</span><span class="value" style="color:#b45309">{_f(last['branch_dev'])}</span><span class="hint">chance 1/3 · 仍未解决</span></div>
        <div class="item"><span class="label">random K1 L1</span><span class="value" style="color:#0e9384">{_f(last['random_k1'])}</span><span class="hint">step0 {_f(by_step[0]['random_k1'])}</span></div>
      </div>
      <div class="info-line">
        <span class="pill">30k 步 <strong>Succeeded</strong></span>
        <span class="pill">训练墙钟 <strong>~8.6 h</strong></span>
        <span class="pill">纯训练 step_sec 合计 <strong>{ts['train_step_sec_sum_h']:.2f} h</strong></span>
        <span class="pill">峰值显存 <strong>{ts['peak_mem_gb']:.1f} GB</strong></span>
        <span class="pill">评测 <strong>31 次</strong></span>
      </div>
      <h3>验证指标（同口径）</h3>
      <div class="table-wrap"><table><thead><tr><th>checkpoint</th><th>step</th><th>mean_core</th><th>mean_total</th><th>branch full</th><th>branch dev</th><th>corr_l1</th><th>random K1</th><th>random K2</th></tr></thead><tbody>
      {rows}</tbody></table></div>
      {score500_html}
      {score_html}
      {mpc_html}
      <div class="grid2" style="margin-top:14px">
        <div><img class="figimg" src="assets/figs/fig_task9_v33_scale_loss_total.png" alt="v33 loss"><div class="figure-cap">train demo/random/branch loss（rolling mean）与验证</div></div>
        <div><img class="figimg" src="assets/figs/fig_task9_v33_scale_val_branch.png" alt="v33 branch"><div class="figure-cap">branch full/dev 匹配与 latent / token-deviation L1</div></div>
        <div><img class="figimg" src="assets/figs/fig_task9_v33_scale_g05_ranking.png" alt="v33 G0.5 ranking"><div class="figure-cap">G0.5 离线排序随训练步数；best_core 23k 最优</div></div>
        <div><img class="figimg" src="assets/figs/fig_task9_v33_scale_mpc.png" alt="v33 MPC"><div class="figure-cap">task9 闭环 MPC：炉灶 qpos 与平均控制步</div></div>
      </div>
      <p class="note"><strong>结论（以 500 点为准）：</strong>v3.3 best @ 23k 的 <strong>Top-1 67.4%（337/500）、Pairwise 77.3%、Spearman 0.355</strong>；Top-1 比 always-correct 73.4% 低 6.0 个百分点，Spearman 未超过 C2 raw。8 点 7/8 只是 pilot，不能当 RL/部署正证据；当前 world model 只有粗排序信号，还不能可靠地选出优于 G0.5 原动作的动作。MPC 仅作参考。详见 <a href="reports/Task9_G05_动作打分_500点扩展验证.md">500 点扩展报告</a>、<a href="reports/Task9_VJEPA_AR_Value_v33_scale实验报告.md">v3.3 实验报告</a> 与 <a href="reports/task9_v33_8gpu_training_2026-12-26.md">性能报告</a>。</p>
    </div>
'''


def build_perf_card():
    rows = [
        (4, 32, 1318.7, 24.3, "4.4%", "13.4", "17.2", "33 / 44"),
        (8, 64, 1336.9, 47.9, "3.8%", "21.0", "25.1", "31 / 37"),
        (16, 128, 1355.8, 94.4, "3.3%", "36.2", "40.8", "48 / 70"),
        (32, 256, 1443.2, 177.4, "2.9%", "66.6", "73.5", "59 / 100"),
        (48, 384, 1668.4, 230.2, "2.5%", "96.9", "105.1", "74 / 100"),
        (64, 512, 1896.8, 269.9, "2.7%", "127.3", "139.5", "75 / 100"),
    ]
    batch_rows_list = []
    for b, gb, ms, sps, noise, torchgb, nvgpu, util in rows:
        cls = ' class="highlight"' if b == 48 else ""
        batch_rows_list.append(
            f"<tr{cls}><td>{b}</td><td>{gb}</td><td>{ms:.1f}</td><td><strong>{sps:.1f}</strong></td>"
            f"<td>±{noise}</td><td>{torchgb}</td><td>{nvgpu}</td><td>{util}</td></tr>"
        )
    batch_rows = "".join(batch_rows_list)
    stage_rows = "".join(
        f"<tr><td>{name}</td><td>{fwd}</td><td>{bwd}</td><td>{sync}</td><td>{opt}</td><td><strong>{total}</strong></td></tr>"
        for name, fwd, bwd, sync, opt, total in [
            ("无 GC freeze", "0.845", "0.809", "0.011", "0.011", "1.680"),
            ("GC freeze", "0.764", "0.813", "0.037", "0.011", "1.636"),
        ]
    )
    return f'''
    <div class="card section-gap" id="panel-perf">
      <h2>9. GPU 性能优化结论（8×L20X · DDP）</h2>
      <p class="card-sub">train-perf-tuning 方法：固定 demo K=6 最坏情形、20 步（跳前 5 步）、8 卡 DDP、显存/利用率为 5 s nvidia-smi 采样。详细报告：<a href="reports/task9_v33_8gpu_training_2026-12-26.md">task9 v3.3 8×L20X 训练性能调优</a>。</p>
      <div class="kpi">
        <div class="item"><span class="label">采用每卡 batch</span><span class="value">48</span><span class="hint">全局 384 · branch 12/96</span></div>
        <div class="item"><span class="label">吞吐（demo K6）</span><span class="value">230.2</span><span class="hint">samples/s · B4 24.3</span></div>
        <div class="item"><span class="label">显存</span><span class="value">105.1</span><span class="hint">GB / 143.8 GB（L20X）</span></div>
        <div class="item"><span class="label">同步</span><span class="value">0.01–0.04</span><span class="hint">s/步 · all-reduce 非瓶颈</span></div>
      </div>
      <h3>batch 扫描（固定 demo K=6）</h3>
      <div class="table-wrap"><table><thead><tr><th>每卡 batch</th><th>全局</th><th>步时 ms</th><th>samples/s</th><th>噪声</th><th>torch 峰值 GB</th><th>nvidia 峰值 GB</th><th>利用率均值 / p80</th></tr></thead><tbody>
      {batch_rows}</tbody></table></div>
      <h3 style="margin-top:16px">阶段耗时（B48, demo K=6, median）</h3>
      <div class="table-wrap"><table><thead><tr><th>配置</th><th>forward s</th><th>backward s</th><th>all-reduce s</th><th>optimizer s</th><th>总 s</th></tr></thead><tbody>
      {stage_rows}</tbody></table></div>
      <ul class="report-list" style="margin-top:14px">
        <li><strong>batch 是主要收益</strong>：B4→B48 吞吐 24.3→230.2 samples/s（×9.5），步时只从 1.32 s 升到 1.67 s；B48 峰值 105.1/143.8 GB，留约 39 GB。</li>
        <li><strong>B64 不采用</strong>：269.9 samples/s（+17%），但 nvidia 峰值 139.5 GB，距上限约 4 GB；长跑风险大于收益。</li>
        <li><strong>不是通信瓶颈</strong>：B48 forward 0.76 s、backward 0.81 s，显式 all-reduce 仅 0.01–0.04 s/步；GC freeze 中位步时 1.680→1.636 s（小样本，低风险启用）。</li>
        <li><strong>实际混合源利用率约 42%</strong>，低于固定 demo K=6 的 74%：K=0..6 造成短步、branch 步更短、每步 source/K 广播开销；按平均 global batch 288 与 0.79 s/步约 360 samples/s。</li>
        <li><strong>评测开销</strong>：完整 val 实测约 255 s/次（rank0-only），故 eval 间隔 500→1000；分布式评测尚未实现。</li>
        <li><strong>未做</strong>：torch.compile / CUDA Graphs、分布式 eval；它们是进一步提升的方向，不应与本次真实训练结果混淆。</li>
      </ul>
    </div>
'''


def build():
    root = DATA_ROOT

    def gb(path):
        return Path(path).stat().st_size / 1e9

    def dir_gb(path):
        total = 0
        for dp, dns, fns in os.walk(path):
            dns[:] = [d for d in dns if not os.path.islink(os.path.join(dp, d))]
            for fn in fns:
                fp = os.path.join(dp, fn)
                if os.path.islink(fp):
                    continue
                total += os.path.getsize(fp)
        return total / 1e9

    scale_dir = root / "task9_v33_scale"
    scale_total = dir_gb(scale_dir) if scale_dir.exists() else 0.0
    total_all = dir_gb(root)
    # Storage breakdown below is the pre-build baseline (excludes new 82k data).
    total = total_all - scale_total
    freed = 20.182037585
    task9 = dir_gb(root / "task9_20hz") + dir_gb(root / "task9_v31")
    task0 = dir_gb(root / "task0_fewshot")
    feature_paths = [
        root / "task9_20hz/features_ext_2ac.npy",
        root / "task9_v31/random_features_ext_2ac.npy",
        root / "task9_v31/branch_features_ext_2ac.npy",
        root / "task0_fewshot/features_ext_2ac.npy",
    ]
    frame_paths = [
        root / "task9_20hz/frames_ext_256.npy",
        root / "task9_v31/raw/random_frames_256.npy",
        root / "task9_v31/raw/branch_frames_256.npy",
        root / "task0_fewshot/frames_ext_256.npy",
    ]
    features = sum(gb(p) for p in feature_paths)
    frames = sum(gb(p) for p in frame_paths)
    other = total - features - frames
    task9_feat = sum(gb(p) for p in feature_paths[0:3])
    task9_fram = sum(gb(p) for p in frame_paths[0:3])
    plan_frames = 4454 + 70000 + 8000
    plan_feat = plan_frames * 256 * 1408 * 2 / 1e9
    plan_frame = plan_frames * 256 * 256 * 3 / 1e9
    plan_int8 = plan_frames * (256 * 1408 + 256 * 2) / 1e9
    free = shutil.disk_usage("/mnt/data").free / 1e9
    pct = lambda x, d: 100.0 * x / d

    scale_feat = sum(
        gb(scale_dir / name) for name in
        ("branch_features_ext_2ac.npy", "random_features_ext_2ac.npy")
        if (scale_dir / name).exists()
    )
    scale_frames = sum(
        gb(scale_dir / "raw" / name) for name in
        ("branch_frames_256.npy", "random_frames_256.npy")
        if (scale_dir / "raw" / name).exists()
    )
    data_ready = (
        (scale_dir / "branch_features_ext_2ac.npy").exists()
        and (scale_dir / "random_features_ext_2ac.npy").exists()
    )
    progress_ready = (
        (scale_dir / "branch_progress.npy").exists()
        and (scale_dir / "random_progress.npy").exists()
    )
    progress_status = "Yuheng 完成" if progress_ready else (
        "Yuheng 打标中" if data_ready else "待打标"
    )

    train_log = Path(
        "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale/"
        "task9_vjepa_value_v33_scale_seed0_train.jsonl"
    )
    train_step = 0
    train_age_min = None
    train_target = None
    train_status = "待启动"
    cfg_path = train_log.with_name(train_log.name.replace("_train.jsonl", "_config.json"))
    if cfg_path.exists():
        train_target = (json.loads(cfg_path.read_text()).get("args") or {}).get("steps")
    if train_log.exists():
        last = ""
        with train_log.open() as f:
            for line in f:
                if line.strip():
                    last = line
        if last:
            rec = json.loads(last)
            train_step = int(rec.get("step", 0))
            train_age_min = int((time.time() - train_log.stat().st_mtime) // 60)
            if train_age_min < 10:
                train_status = f"运行中 · step {train_step:,}"
            elif train_target and train_step >= int(train_target):
                train_status = f"已完成 · step {train_step:,}"
            else:
                train_status = f"已停止或完成 · step {train_step:,}"
    data_status = "已生成" if data_ready else "构建中"

    val_log = train_log.with_name(train_log.name.replace("_train.jsonl", "_val.jsonl"))
    val_step, val_core, val_branch = 0, None, None
    if val_log.exists():
        last_val = ""
        with val_log.open() as f:
            for line in f:
                if line.strip():
                    last_val = line
        if last_val:
            rec = json.loads(last_val)
            val_step = int(rec.get("step", 0))
            v = rec.get("val", {})
            val_core = v.get("mean_core")
            val_branch = (v.get("branch") or {}).get("match_full")
    val_text = ""
    if val_core is not None:
        val_text = f"；最近验证 step {val_step}: mean_core {val_core:.4f}"
        if val_branch is not None:
            val_text += f"，branch match_full {val_branch:.4f}"
    now = time.strftime("%Y-%m-%d %H:%M")

    def bar(label, val, d, color):
        p = pct(val, d)
        return (f'<div class="bar-row"><span>{label}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{p:.1f}%;background:{color}"></div></div>'
                f'<span>{val:.2f} GB · {p:.1f}%</span></div>')

    largest = [
        ("task9_v31/branch_features_ext_2ac.npy", "task9 反事实", gb(root / "task9_v31/branch_features_ext_2ac.npy")),
        ("task9_20hz/features_ext_2ac.npy", "task9 成功", gb(root / "task9_20hz/features_ext_2ac.npy")),
        ("task9_v31/random_features_ext_2ac.npy", "task9 随机", gb(root / "task9_v31/random_features_ext_2ac.npy")),
        ("task9_v31/raw/branch_frames_256.npy", "task9 反事实", gb(root / "task9_v31/raw/branch_frames_256.npy")),
        ("task9_20hz/frames_ext_256.npy", "task9 成功", gb(root / "task9_20hz/frames_ext_256.npy")),
        ("task9_v31/raw/random_frames_256.npy", "task9 随机", gb(root / "task9_v31/raw/random_frames_256.npy")),
        ("task0_fewshot/features_ext_2ac.npy", "task0", gb(root / "task0_fewshot/features_ext_2ac.npy")),
        ("task0_fewshot/frames_ext_256.npy", "task0", gb(root / "task0_fewshot/frames_ext_256.npy")),
    ]
    largest_rows = "".join(
        f"<tr><td><code>{name}</code></td><td>{cat}</td><td>{size:.2f} GB</td><td>{pct(size,total):.1f}%</td></tr>"
        for name, cat, size in largest
    )

    html = f'''
    <div class="card">
      <h2>规模化配置与执行状态</h2>
      <p class="card-sub">目标：在 task 9 成功数据 + 反事实分支 + 随机轨迹上扩大数据、加大 batch、延长训练，观察完全收敛；所有过程分统一用 Yuheng 4B 生成。截至 {now}：82,454 帧数据{data_status}，过程分：{progress_status}，训练：{train_status}{val_text}。训练平台：阿里云 PAI-DLC 单节点 8×L20X（DDP）。</p>
      <div class="kpi">
        <div class="item"><span class="label">总帧数</span><span class="value">82,454</span><span class="hint">新采集 78,000 + demo 4,454</span></div>
        <div class="item"><span class="label">反事实分支</span><span class="value">70,000</span><span class="hint">1,000 点 × 3 类 × 23 个 L</span></div>
        <div class="item"><span class="label">batch</span><span class="value">48</span><span class="hint">每卡；8 卡全局 384 · branch 12/96</span></div>
        <div class="item"><span class="label">训练步数</span><span class="value">30,000</span><span class="hint">{f"DLC 8×L20X；当前 {train_step:,} 步" if train_step else "DLC 8×L20X；30k 目标"}</span></div>
      </div>
      <div class="info-line">
        <span class="pill">数据 <strong>{data_status}</strong></span>
        <span class="pill">起点 <strong>raw-scratch best</strong></span>
        <span class="pill">LR <strong>5e-6 / 5e-5</strong></span>
        <span class="pill">采样 <strong>demo 0.50 / branch 0.35 / random 0.15</strong></span>
        <span class="pill">过程分 <strong>{progress_status}</strong></span>
        <span class="pill">训练 <strong>{train_status}</strong></span>
      </div>
    </div>

    <div class="card section-gap">
      <h2>1. 数据规划</h2>
      <div class="table-wrap"><table><thead><tr><th>数据</th><th>当前</th><th>计划</th><th>说明</th></tr></thead><tbody>
        <tr><td>成功演示</td><td>50 eps / 4,454 steps</td><td>50 eps / 4,454 steps</td><td>task 9 官方 50 条全部保留</td></tr>
        <tr><td>反事实分支</td><td>100 点 / 7,000 帧</td><td><strong>1,000 点 / 70,000 帧</strong></td><td>每条成功 demo 取 20 点；3 类 × 23 个 L</td></tr>
        <tr><td>随机轨迹</td><td>50 eps × 80 / 4,000 帧</td><td><strong>100 eps × 80 / 8,000 帧</strong></td><td>覆盖任务外状态/动作</td></tr>
        <tr><td><strong>合计</strong></td><td><strong>15,454 帧</strong></td><td><strong>82,454 帧</strong></td><td>约 5.3 倍；有效分支 triplet 22,987</td></tr>
      </tbody></table></div>
      <p class="note">分支 train / val 按 episode 切分：900 / 100 个分支点，对应 20,687 / 2,300 个有效 triplet（共 22,987，13 个点因轨迹末尾不足 L 无效）。分支点覆盖整条轨迹，不再只取 20%–60% 段。</p>
      <p class="note"><strong>实际构建：</strong>输出目录 <code>/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale</code>；新数据 78,000 帧落盘 {scale_total:.1f} GB（feature {scale_feat:.1f} GB + raw {scale_frames:.1f} GB），demo 4,454 帧复用 task9_20hz。当前 <code>jepa_ac</code> 共 {total_all:.1f} GB，<code>/mnt/data</code> 剩余约 {free:.0f} GB。Yuheng 状态：{progress_status}；训练：{train_status}。</p>
    </div>

    <div class="card section-gap">
      <h2>2. 构建前存储基线：feature 缓存是大头</h2>
      <p class="card-sub">以下为 82,454 帧新数据构建前的快照（不含 task9_v33_scale）：目录 <code>/mnt/data/wm_robust_vla_data/jepa_ac</code> 约 <strong>{total:.1f} GB</strong>。构建后含新数据共 {total_all:.1f} GB，<code>/mnt/data</code> 剩余约 {free:.0f} GB。</p>
      <div class="kpi">
        <div class="item"><span class="label">总占用</span><span class="value">{total:.1f} GB</span><span class="hint">约 {total/1.073741824:.1f} GiB</span></div>
        <div class="item"><span class="label">feature 缓存</span><span class="value" style="color:#dc2626">{features:.1f} GB</span><span class="hint">{pct(features,total):.1f}% · 大头</span></div>
        <div class="item"><span class="label">原始帧</span><span class="value" style="color:#2563eb">{frames:.1f} GB</span><span class="hint">{pct(frames,total):.1f}%</span></div>
        <div class="item"><span class="label">本次已删除旧缓存</span><span class="value" style="color:#d97706">{freed:.1f} GB</span><span class="hint">已释放 · 2026-12-25</span></div>
      </div>
      <h3>所有数据：按类型</h3>
      {bar("feature 缓存", features, total, "#dc2626")}
      {bar("原始帧", frames, total, "#2563eb")}
      {bar("其他 / pooled", other, total, "#98a2b3")}
      <h3 style="margin-top:18px">所有数据：按来源</h3>
      {bar("构建前 task9 训练数据", task9, total, "#0e9384")}
      {bar("task0 few-shot", task0, total, "#7c3aed")}
      {bar("chunk_study / 其他", other, total, "#98a2b3")}
      <h3 style="margin-top:18px">构建前 task9 训练数据内部</h3>
      {bar("task9 feature 缓存", task9_feat, task9_feat + task9_fram, "#dc2626")}
      {bar("task9 原始帧", task9_fram, task9_feat + task9_fram, "#2563eb")}
      <p class="note"><strong>结论：</strong>是 latent/feature 缓存占用最大，不是视频帧。构建前 task9 训练数据里 feature 缓存 {task9_feat:.1f} GB，原始帧 {task9_fram:.1f} GB，feature 占 {pct(task9_feat,task9_feat+task9_fram):.1f}%。旧的全 10 任务 4fps 缓存（约 {freed:.1f} GB，其中 task9 911 帧与 20Hz 每 5 帧完全重复）已于 2026-12-25 删除，目录从约 {total+freed:.1f} GB 降到 {total:.1f} GB。</p>
      <h3 style="margin-top:18px">最大文件</h3>
      <div class="table-wrap"><table><thead><tr><th>文件</th><th>来源</th><th>大小</th><th>占总占用</th></tr></thead><tbody>{largest_rows}</tbody></table></div>
    </div>

    <div class="card section-gap">
      <h2>3. 当前缓存的是 encoder feature，预测器 latent 已经在线</h2>
      <p class="card-sub">需要区分两个“latent”：</p>
      <div class="info-line">
        <span class="pill">raw frame 256×256×3 · 196,608 B</span><span>→</span>
        <span class="pill">V-JEPA encoder 1.012B · frozen</span><span>→</span>
        <span class="pill"><strong>feature cache 256×1408 fp16 · 720,896 B</strong></span><span>→</span>
        <span class="pill">predictor · trainable</span><span>→</span>
        <span class="pill">latent z 256×1024 · 在线</span>
      </div>
      <p class="note"><strong>当前仓库里存的是 256×1408 的 frozen encoder 输出，不是世界模型的 predictor latent z。</strong> predictor latent z 每步由 <code>model.encode(feature, state)</code> 在线计算，不落盘；它依赖可训练权重，存下来也会过时。所谓“在线编码”如果指 feature 缓存，目前是<strong>离线预计算</strong>；如果指 predictor latent，则一直是<strong>在线</strong>的。</p>
      <p class="note">当前任务同时保留了 raw frame 和 feature cache；task9 成功数据的 raw 帧来自 LIBERO 视频，分支/随机帧来自 robosuite 采集。两者特征都不能被简单去重：实测 branch correct 帧与 demo 帧并不相同（最大像素差约 160+），因为来源/渲染不同。</p>
    </div>

    <div class="card section-gap">
      <h2>4. 存储优化决策</h2>
      <div class="info-line">
        <span class="pill">旧 4fps <strong>已删除 · 释放 {freed:.1f} GB</strong></span>
        <span class="pill">int8 <strong>不做</strong></span>
        <span class="pill">在线编码 <strong>暂不考虑</strong></span>
        <span class="pill">主训练 <strong>离线 fp16 feature</strong></span>
      </div>
      <div class="table-wrap"><table><thead><tr><th>方案</th><th>能省多少</th><th>代价 / 风险</th><th>建议</th></tr></thead><tbody>
        <tr><td>删除旧全任务 4fps 缓存</td><td><strong>已释放 {freed:.1f} GB</strong></td><td>当前 task9 20Hz 主线不用；旧 v2/v3 脚本会引用</td><td><strong>已执行（2026-12-25）</strong></td></tr>
        <tr class="highlight"><td>保持离线 fp16 feature</td><td>—</td><td>磁盘余量充足，训练吞吐优先</td><td><strong>采用</strong></td></tr>
        <tr><td>feature 存 int8（per-token scale）</td><td>feature 2×</td><td>仅做了 K0/K1 初步验证，未验证 branch ranking / G0.5</td><td><strong>已决定不做</strong></td></tr>
        <tr><td>只存 raw frame，在线跑 encoder</td><td>feature 78% 省掉；计划数据 59.4 vs {plan_frame:.1f} GB</td><td>慢、显存紧、每步重复编码</td><td><strong>暂不考虑</strong></td></tr>
        <tr><td>gzip / 压缩 feature</td><td>gzip 实测只有 1.07×</td><td>几乎无效，解压还要 CPU</td><td>不做</td></tr>
        <tr><td>压缩 raw frame</td><td>gzip 约 2.97×</td><td>raw 只占小头；解码增加 I/O</td><td>可选，优先级低</td></tr>
        <tr><td>删除/归档 raw frame</td><td>当前 task9 约 {task9_fram:.1f} GB；计划约 {plan_frame:.1f} GB</td><td>失去在线重编码/重新打 Yuheng 的原始输入</td><td>特征与标签定稿后再考虑</td></tr>
      </tbody></table></div>
      <h3 style="margin-top:18px">int8 feature 评估（已决定不做）</h3>
      <div class="table-wrap"><table><thead><tr><th>指标</th><th>fp16</th><th>int8</th><th>变化</th></tr></thead><tbody>
        <tr><td>K=0 progress MAE</td><td>0.05792</td><td>0.05791</td><td>−0.02%</td></tr>
        <tr><td>K=1 latent L1</td><td>0.13349</td><td>0.13364</td><td>+0.11%</td></tr>
        <tr><td>K=1 progress MAE</td><td>0.06374</td><td>0.06375</td><td>+0.01%</td></tr>
      </tbody></table></div>
      <p class="note">int8 采用 per-frame/per-token max 量化，特征 std 2.86、量化 MAE 0.079；上面是 445 个 val 帧与 184 个 K=1 窗口的初步结果。已经决定<strong>不做 int8</strong>，这里仅保留评估记录；主训练使用离线 fp16 feature。</p>
      <h3 style="margin-top:18px">在线编码评估（暂不考虑）</h3>
      <p class="note">encoder 1.012B frozen，约 2 GB bf16 权重；同一张 4090 上特征提取实测约 113 fps（7,000 帧 / 62 s）。当前 B16 训练步约 1.7 s，峰值 32.7 GB。若在线编码，demo 平均每步要再多编码约 64 帧（≈0.6 s），30k 步约多 3–5 h；显存还要加上 encoder 与激活，B16 可能不稳。已经决定<strong>暂时不考虑在线编码</strong>，这里仅保留评估记录。</p>
    </div>

    <div class="card section-gap">
      <h2>5. 训练配置（上一轮 vs 原计划 vs DLC 实跑）</h2>
      <div class="table-wrap"><table><thead><tr><th>项目</th><th>上一轮（3k，单卡）</th><th>原计划（单卡 BS16）</th><th>DLC 实跑（8×L20X）</th></tr></thead><tbody>
        <tr><td>起点</td><td>官方 V-JEPA，from scratch</td><td>raw-scratch best</td><td><strong>raw-scratch best</strong></td></tr>
        <tr><td>训练步数</td><td>3,000</td><td>30,000</td><td><strong>30,000</strong></td></tr>
        <tr><td>batch</td><td>demo/random 4；branch 2</td><td>demo/random 16；branch 4</td><td><strong>每卡 demo/random 48；branch 12；全局 384 / 96</strong></td></tr>
        <tr><td>采样概率</td><td>demo 0.4 / branch 0.5 / random 0.1</td><td>demo 0.5 / branch 0.35 / random 0.15</td><td>相同</td></tr>
        <tr><td>学习率</td><td>1e-5 / 1e-4</td><td>5e-6 / 5e-5，warmup 500 + cosine</td><td>相同；<strong>未按全局 batch 放大</strong>（保守）</td></tr>
        <tr><td>验证</td><td>每 250 步；每个 L 8 个</td><td>每 500 步；每个 L 32 个</td><td><strong>每 1,000 步；每个 L 32 个</strong>（实测 255 s/次）</td></tr>
        <tr><td>损失</td><td>latent mean 1 + dev 2.5；value/reward/cum 各 5；rank 1；rank_dev 2；state 0.5</td><td>保持；branch/random 加入 Yuheng progress</td><td>保持；branch/random 已用上 Yuheng progress</td></tr>
        <tr><td>梯度同步</td><td>—</td><td>—</td><td><strong>8 卡 DDP，显式 all-reduce</strong>（实测 0.01–0.04 s/步）</td></tr>
        <tr><td>优化</td><td>—</td><td>—</td><td>batch 扫描 B48、GC freeze；eval 间隔 1,000</td></tr>
        <tr><td>耗时</td><td>36.7 min</td><td>约 16–18 h（4090）</td><td>预计约 9–11 h（含评测；待首个 1k 评测确认）</td></tr>
        <tr><td>显存</td><td>—</td><td>B16 峰值 32.7 GB（4090 46 GB）</td><td>B48 demo K=6 约 <strong>105 GB</strong> / 143.8 GB（L20X）；branch12 约 18 GB</td></tr>
      </tbody></table></div>
      <p class="note">实际新数据 78,000 帧落盘 {scale_total:.1f} GB（feature {scale_feat:.1f} GB + raw {scale_frames:.1f} GB）；当前 <code>/mnt/data</code> 剩余约 {free:.0f} GB。DLC 作业使用 CPFS 代码快照、StarVLA 预建 venv 与容器路径 <code>/mnt/data/users/alex/...</code>；详见 <code>docs/guides/dlc-training/SKILL.md</code> 与 <code>docs/perf/task9_v33_8gpu_training_2026-12-26.md</code>。</p>
    </div>

    <div class="card section-gap">
      <h2>6. 过程分规范：统一用 Yuheng</h2>
      <ul class="report-list">
        <li>task 9 成功演示已经使用 Yuheng 20Hz 过程分；参考帧来自 LIBERO 官方 demo ep383 的第 0/15/30/45/60/75 帧，参考过程分 0 到 1。</li>
        <li>新分支和新随机轨迹的 start + target 帧全部用 Yuheng 4B 打分；不再用 qpos、机械臂开度或红炉丝 glow 生成过程分。</li>
        <li>branch/random 的 value/reward/cum 直接用 Yuheng 过程分；当前 70k branch + 8k random 标签已生成并接入训练（correct / opposite / random 平均 0.548 / 0.168 / 0.398）。</li>
        <li>后续其他 LIBERO 任务使用同一套流程：LIBERO 成功 demo 参考帧 + Yuheng 4B dense progress。</li>
        <li>先检查 Yuheng 在失败/反事实轨迹上的单调性和校准；如果噪声偏大，仍以 Yuheng 为准，但降低它在 branch value 中的权重。</li>
      </ul>
    </div>

    <div class="card section-gap">
      <h2>7. 收敛判据与执行顺序</h2>
      <div class="grid2">
        <div>
          <h3>收敛判据</h3>
          <ul class="report-list">
            <li>val mean core 连续 4 次评测（约 2,000 步）相对变化 &lt; 1%；</li>
            <li>branch match full 稳定，变化 &lt; 0.005；</li>
            <li>G0.5 Top-1 / Pairwise 排序不再提升；</li>
            <li>train latent / value / rank / state 进入平台；</li>
            <li>30k 仍在下降就续到 50k，最后用 best checkpoint 跑闭环 MPC。</li>
          </ul>
        </div>
        <div>
          <h3>执行顺序</h3>
          <ul class="report-list">
            <li>旧 4fps 缓存已删除，保持离线 fp16 feature；int8 / 在线编码不做；</li>
            <li>已完成：1,000 点 × 3 类 × 23 L 的 70k 帧分支 + 100 eps × 80 random 数据；</li>
            <li>已完成：Yuheng 给新数据打过程分 + 提取 fp16 feature；</li>
            <li>已提交：DLC 8×L20X，从 raw-scratch best 继续，30k 步；</li>
            <li>每 1,000 步看收敛曲线；必要时续到 50k；最后跑 G0.5 排序 + MPC。</li>
          </ul>
        </div>
      </div>
      <p class="note">说明：旧 4fps 缓存已于 2026-12-25 删除；int8 与在线编码已决定不做/暂不考虑；其他文件未删除。</p>
    </div>
    {build_v33_results_card()}
    {build_perf_card()}
    '''
    return html.strip()


if __name__ == "__main__":
    OUT.write_text(build())
    print("wrote", OUT, OUT.stat().st_size)

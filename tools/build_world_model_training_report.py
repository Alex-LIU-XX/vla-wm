#!/usr/bin/env python3
"""Build a self-contained single-page HTML summary of the current world model."""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path("/root/workspace/wm_robust_vla")
DOCS = ROOT / "docs/创新点"
OUT = ROOT / "results/task9_value_v31_dashboard/training_status.html"


def b64(name: str) -> str:
    data = (DOCS / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def img(name: str, alt: str, cap: str = "") -> str:
    s = f'<figure><img src="{b64(name)}" alt="{alt}">'
    if cap:
        s += f"<figcaption>{cap}</figcaption>"
    return s + "</figure>"


def main():
    scratch = json.loads((ROOT / "results/g05_task9_action_scoring/raw_scratch_mpc_summary.json").read_text())
    fewshot = json.loads((ROOT / "results/g05_task0_fewshot/fewshot_summary_expanded.json").read_text())

    # A compact, self-contained report page.  All figures are embedded as data URLs.
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Task 9 世界模型训练现状</title>
<style>
:root {{
  --bg:#f4f7fb; --card:#ffffff; --ink:#172033; --muted:#667085; --line:#e4e9f2;
  --blue:#2563eb; --green:#0e9384; --orange:#d97706; --purple:#7c3aed; --red:#dc2626;
}}
* {{ box-sizing:border-box; }}
html {{ scroll-behavior:smooth; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font-family:ui-sans-serif,system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
  line-height:1.65; }}
a {{ color:var(--blue); text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
.hero {{ background:linear-gradient(120deg,#0b1220 0%,#172554 52%,#1e3a8a 100%); color:#fff; padding:38px 28px 30px; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:0 20px; }}
.hero h1 {{ margin:0 0 8px; font-size:32px; letter-spacing:.2px; }}
.hero .sub {{ color:#cbd5e1; max-width:900px; }}
.hero .meta {{ margin-top:16px; display:flex; flex-wrap:wrap; gap:8px; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; padding:5px 10px; border-radius:999px;
  background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18); color:#dbeafe; font-size:12px; }}
.nav {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }}
.nav a {{ color:#e0e7ff; font-size:13px; padding:5px 9px; border-radius:8px; background:rgba(255,255,255,.08); }}
.nav a:hover {{ background:rgba(255,255,255,.16); text-decoration:none; }}
main {{ padding:24px 0 46px; }}
section {{ margin-top:22px; }}
h2 {{ font-size:22px; margin:0 0 12px; }}
h3 {{ font-size:16px; margin:20px 0 8px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:20px;
  box-shadow:0 8px 24px rgba(16,24,40,.04); }}
.kpis {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-top:18px; }}
.kpi {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 16px; }}
.kpi .label {{ color:var(--muted); font-size:12px; }}
.kpi .value {{ font-size:25px; font-weight:750; line-height:1.25; margin-top:2px; }}
.kpi .hint {{ color:var(--muted); font-size:11px; margin-top:2px; }}
.grid2 {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }}
.grid3 {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }}
.table-wrap {{ overflow-x:auto; border:1px solid var(--line); border-radius:12px; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; background:#fff; }}
th {{ background:#f8fafc; text-align:left; color:#475467; font-weight:650; }}
th,td {{ padding:10px 11px; border-bottom:1px solid #edf1f7; vertical-align:top; }}
tr:last-child td {{ border-bottom:none; }}
.highlight {{ background:#f0fdfa; }}
.num {{ text-align:right; white-space:nowrap; }}
.note {{ color:var(--muted); font-size:13px; }}
.small {{ font-size:12px; color:var(--muted); }}
.formula {{ background:#0b1220; color:#e2e8f0; padding:14px 16px; border-radius:12px; overflow:auto;
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:13px; line-height:1.65; }}
.tag {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; background:#eef4ff; color:#1d4ed8; }}
.tag.green {{ background:#ecfdf5; color:#047857; }} .tag.orange {{ background:#fff7ed; color:#c2410c; }}
.tag.red {{ background:#fef2f2; color:#b91c1c; }}
.flow {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:10px 0; }}
.step {{ background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:8px 10px; font-size:12px; }}
.arrow {{ color:#94a3b8; }}
figure {{ margin:0; }}
figure img {{ width:100%; display:block; border-radius:10px; border:1px solid var(--line); background:#fff; }}
figcaption {{ font-size:12px; color:var(--muted); padding-top:6px; }}
ul.clean {{ margin:8px 0 0; padding-left:20px; }}
ul.clean li {{ margin:5px 0; }}
footer {{ color:var(--muted); font-size:12px; padding:28px 0 40px; }}
@media (max-width:900px) {{
  .kpis {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
  .grid2, .grid3 {{ grid-template-columns:1fr; }}
  .hero h1 {{ font-size:26px; }}
}}
</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <div class="eyebrow" style="color:#93c5fd;font-size:12px;letter-spacing:.08em;text-transform:uppercase">World Model · Training Status</div>
    <h1>Task 9 世界模型训练现状：raw action、损失函数与跨任务 few-shot</h1>
    <p class="sub">说明当前模型是怎么训练的、损失函数长什么样，以及它在 task9 和 task0 上具体得到什么结果。当前主线是 raw action 接口；oracle state-delta 只作为历史诊断，不进入新训练。</p>
    <div class="meta">
      <span class="pill">更新 2026-12-25</span>
      <span class="pill">最新干净底座：v3.2 raw-from-scratch</span>
      <span class="pill">task9 3 个闭环初始状态</span>
      <span class="pill">task0 7 个 held-out 初始状态</span>
    </div>
    <nav class="nav">
      <a href="#route">训练路线</a><a href="#loss">损失函数</a><a href="#task9">task9 结果</a>
      <a href="#task0">task0 few-shot</a><a href="#next">结论与下一步</a>
      <a href="index.html">← 返回仪表盘</a>
    </nav>
  </div>
</header>

<main class="wrap">
  <div class="kpis">
    <div class="kpi"><div class="label">raw scratch · val core</div><div class="value" style="color:#2563eb">0.681</div><div class="hint">3000 步，从官方 V-JEPA 开始</div></div>
    <div class="kpi"><div class="label">task9 raw scratch MPC</div><div class="value" style="color:#0e9384">109.7</div><div class="hint">baseline 122.0；3/3 成功</div></div>
    <div class="kpi"><div class="label">G0.5 raw 排序</div><div class="value" style="color:#d97706">5/8 · 19/23</div><div class="hint">Top-1 · Pairwise；Spearman 0.598</div></div>
    <div class="kpi"><div class="label">task0 few-shot（raw scratch, Yuheng）</div><div class="value" style="color:#7c3aed">127.9</div><div class="hint">baseline 136.7；qpos 消融 127.4</div></div>
  </div>

  <section id="route">
    <h2>1. 训练路线：现在有哪些模型</h2>
    <div class="card">
      <div class="grid2">
        <div>
          <h3>C2 链（历史路线，不是干净 raw 模型）</h3>
          <div class="flow">
            <div class="step">官方 V-JEPA</div><div class="arrow">→</div>
            <div class="step">v3 task9<br>state-delta</div><div class="arrow">→</div>
            <div class="step">C2<br>反事实 + dev</div><div class="arrow">→</div>
            <div class="step">v3.2 raw<br>微调 1000 步</div>
          </div>
          <p class="small">最终输入 raw action，但权重继承了 C2 的 state-delta 训练先验。它适合作为对照，不是“从零 raw”模型。</p>
        </div>
        <div>
          <h3>raw-from-scratch（当前干净底座）</h3>
          <div class="flow">
            <div class="step">官方 V-JEPA</div><div class="arrow">→</div>
            <div class="step">随机 task9 heads</div><div class="arrow">→</div>
            <div class="step">v3.2 raw<br>3000 步</div>
          </div>
          <p class="small">不加载 v3 / C2 的 task9 state-delta 权重；训练和推理动作输入均为 raw 7D OSC。仍使用官方 V-JEPA 预训练底座。</p>
        </div>
      </div>
      <div class="table-wrap" style="margin-top:18px">
        <table>
          <thead><tr><th>模型</th><th>初始化</th><th>动作接口</th><th>训练数据</th><th>用途</th></tr></thead>
          <tbody>
            <tr><td><strong>C2</strong></td><td>v3.1 state-delta</td><td>state-delta 训练；可做 raw 推理诊断</td><td>task9 demo + random + branch</td><td>对照 / 历史最佳</td></tr>
            <tr><td><strong>v3.2 raw fine-tune</strong></td><td>C2</td><td>raw action</td><td>同上，raw 版本</td><td>raw 接口微调对照</td></tr>
            <tr class="highlight"><td><strong>v3.2 raw scratch</strong></td><td>官方 V-JEPA + 随机 heads</td><td>raw action</td><td>同上，raw 版本</td><td><strong>当前干净底座</strong></td></tr>
            <tr><td><strong>task0 few-shot</strong></td><td>C2-chain 或 raw scratch</td><td>raw action</td><td>3 条 task0 G0.5 轨迹</td><td>新任务小样本适配</td></tr>
          </tbody>
        </table>
      </div>
      <p class="note">oracle state-delta 只表示“用真实未来状态反算动作效果”的诊断输入；现在训练 raw 模型时不再使用。</p>
    </div>
  </section>

  <section id="loss">
    <h2>2. 损失函数：世界模型到底在优化什么</h2>
    <div class="card">
      <div class="formula">L_total = L_latent + 5(L_value + L_reward + L_cum)
          + L_rank + 2 L_rank_dev + 0.5 L_state

L_latent = L_mean + 2.5 L_dev</div>
      <div class="grid2" style="margin-top:16px">
        <div>
          <h3>前向结构</h3>
          <div class="flow">
            <div class="step">起点图像 + state7</div><div class="arrow">→</div>
            <div class="step">V-JEPA + FiLM<br>z_t (256×1024)</div><div class="arrow">→</div>
            <div class="step">transition<br>z_t + raw action block</div><div class="arrow">→</div>
            <div class="step">z<sub>t+L</sub></div><div class="arrow">→</div>
            <div class="step">process<br>p</div>
          </div>
          <p class="small">动作块由 ActionBlockEncoder 压成一个 1024 维 token；transition 一次跳 L 步，不是逐步 1 步转移。</p>
        </div>
        <div>
          <h3>训练目标</h3>
          <ul class="clean">
            <li><strong>L_latent</strong>：预测未来 latent 去拟合真实未来图像 + state 的编码 latent（stop-gradient target）；</li>
            <li><strong>L_value</strong>：当前/未来 progress 的绝对预测；</li>
            <li><strong>L_reward / L_cum</strong>：动作块造成的 progress 增量与累计 progress；</li>
            <li><strong>L_rank / L_rank_dev</strong>：correct 相对 opposite/random 的 latent 排序；</li>
            <li><strong>L_state</strong>：从预测 latent 读回 7D 机器人 state。</li>
          </ul>
        </div>
      </div>
      <div class="table-wrap" style="margin-top:16px">
        <table>
          <thead><tr><th>损失项</th><th>权重</th><th>监督信号</th><th>说明</th></tr></thead>
          <tbody>
            <tr><td>latent mean / dev</td><td>1.0 / 2.5</td><td>真实未来 latent</td><td>L_mean 是 token 平均；L_dev 是 token 相对平均的偏差</td></tr>
            <tr><td>value</td><td>5.0</td><td>progress</td><td>p0 与 p_next 的 smooth-L1</td></tr>
            <tr><td>reward</td><td>5.0</td><td>Δprogress</td><td>p_next − p_prev 的增量预测</td></tr>
            <tr><td>cum</td><td>5.0</td><td>累计 progress</td><td>从起点到 p_next 的累计变化</td></tr>
            <tr><td>rank</td><td>1.0</td><td>correct / opposite / random</td><td>hinge margin 0.02；排序对象是 latent，不是 qpos</td></tr>
            <tr><td>rank_dev</td><td>2.0</td><td>token deviation</td><td>在局部 token 残差空间做同样的排序</td></tr>
            <tr><td>state</td><td>0.5</td><td>7D 机器人 state</td><td>从 latent 读回机器人末端 + gripper 状态</td></tr>
          </tbody>
        </table>
      </div>
      <h3>各项损失的精确定义</h3>
      <div class="formula">p_hat(t) = process(z_t)
p_hat(t+kL) = process(z_hat(t+kL))
L_value  = smoothL1(p_hat(t), progress(t))
         + mean_k smoothL1(p_hat(t+kL), progress(t+kL))
L_reward = mean_k smoothL1(p_hat(t+kL) - p_hat(t+(k-1)L),
                           progress(t+kL) - progress(t+(k-1)L))
L_cum    = mean_k smoothL1(p_hat(t+kL) - p_hat(t),
                           progress(t+kL) - progress(t))
L_rank   = mean_neg ReLU(0.02 + d_corr - d_neg)
L_rank_dev = mean_neg ReLU(0.02 + d_corr_dev - d_neg_dev)
L_state  = smoothL1(state_hat / state_scale, state_repr / state_scale)
L_latent = mean_k [ L_mean + 2.5 L_dev ]</div>
      <div class="grid2" style="margin-top:14px">
        <div>
          <h3>K、L 与 rollout</h3>
          <ul class="clean">
            <li>L 是动作块长度，训练取 L=10..32；K 是连续 rollout 的动作块数，取 K=0..6；</li>
            <li>K=0 时不预测未来，只监督当前 progress 和当前 state；</li>
            <li>K≥1 时依次 transition 到 t+L、t+2L...；</li>
            <li>rank 只在第一个 block（t+L）上计算；</li>
            <li>输入是 raw action 块，经过 ActionBlockEncoder 压成 action token。</li>
          </ul>
        </div>
        <div>
          <h3>监督目标来自哪里</h3>
          <ul class="clean">
            <li>未来 latent：真实未来图像 + state7 经 V-JEPA/FiLM 编码，stop-gradient；</li>
            <li>progress：task9 用 Yuheng dense progress；task0 现在也用 Yuheng dense progress（LIBERO demo 参考帧生成）；旧的 <code>clip(-qpos/0.145, 0, 1)</code> 只保留为消融；</li>
            <li>rank 的负样本：同一个起点执行 opposite（-raw action）或 random（other window），目标仍是 correct 的未来 latent；</li>
            <li>state：机器人末端 xyz + roll 的 sin/cos + pitch/yaw + gripper；</li>
            <li>qpos 只在 task0 用于构造 progress 标签；它不是模型输入，也不是直接回归目标。</li>
          </ul>
        </div>
      </div>
      <h3>不同数据源启用哪些损失</h3>
      <div class="table-wrap" style="margin-top:8px">
        <table>
          <thead><tr><th>数据源</th><th>latent</th><th>value/reward/cum</th><th>rank/rank_dev</th><th>state</th></tr></thead>
          <tbody>
            <tr><td>demo</td><td>✓</td><td>✓</td><td>✓（K≥1 时第 1 块）</td><td>✓</td></tr>
            <tr><td>random-arm</td><td>✓</td><td>—</td><td>✓（op/random 合成负样本）</td><td>✓</td></tr>
            <tr><td>真实反事实 branch</td><td>✓</td><td>—</td><td>✓（correct vs op/random）</td><td>✓</td></tr>
            <tr><td>task0 few-shot</td><td>✓</td><td>✓</td><td>✓（轨迹内合成负样本）</td><td>✓</td></tr>
          </tbody>
        </table>
      </div>
      <p class="note" style="margin-top:12px">重要：当前损失<strong>没有</strong>直接优化真实 qpos 排序、终局成功回报、或动作幅度排序。progress 标签现在 task9 和 task0 都来自 Yuheng dense progress；task0 的 LIBERO demo 参考帧包含机械臂靠近/对准过程。旧的 qpos-derived progress 只保留为消融。rank/rank_dev 排的是 latent，不是 G0.5 候选的真实 qpos。</p>
    </div>
  </section>

  <section id="task9">
    <h2>3. task9 训练结果</h2>
    <div class="card">
      <div class="table-wrap">
        <table>
          <thead><tr><th>模型</th><th class="num">val core</th><th class="num">branch full</th><th class="num">G0.5 raw Top-1</th><th class="num">Pairwise</th><th class="num">Spearman</th><th class="num">task9 MPC 步数</th></tr></thead>
          <tbody>
            <tr><td>C2（state-delta 预训练）</td><td class="num">0.529</td><td class="num"><strong>0.957</strong></td><td class="num">5/8</td><td class="num">19/23</td><td class="num"><strong>0.646</strong></td><td class="num">113.3</td></tr>
            <tr><td>v3.2 raw fine-tune</td><td class="num">0.554</td><td class="num">0.822</td><td class="num">5/8</td><td class="num">19/23</td><td class="num">0.584</td><td class="num"><strong>108.7</strong></td></tr>
            <tr class="highlight"><td>v3.2 raw scratch</td><td class="num">0.681</td><td class="num">0.703</td><td class="num">5/8</td><td class="num">19/23</td><td class="num">0.598</td><td class="num">109.7</td></tr>
          </tbody>
        </table>
      </div>
      <p class="note">task9 MPC：G0.5 baseline 平均 122.0 步；三个世界模型方法都是 3/3 成功。</p>
      <div class="grid2" style="margin-top:16px">
        {img("fig_task9_v32_raw_scratch_loss_total.png", "raw scratch loss", "raw-from-scratch：train / validation loss。val core 1.854→0.681，3000 步；branch full 0.703。")}
        {img("fig_task9_v32_raw_scratch_ranking.png", "raw scratch ranking", "G0.5 raw-action 排序：raw scratch 的 Spearman 0.598，高于 raw fine-tune 的 0.584，低于 C2 的 0.646。")}
      </div>
      <div style="margin-top:16px">
        {img("fig_task9_v32_raw_scratch_mpc.png", "raw scratch MPC", "task9 闭环 MPC：raw scratch 109.7，raw fine-tune 108.7，C2 113.3，G0.5 baseline 122.0。")}
      </div>
      <p class="note">latent / branch full 更差的 raw scratch，在闭环 MPC 上却与 raw fine-tune 接近，并明显优于 C2。这说明 latent 预测指标不是控制效果的唯一指标。</p>
    </div>
  </section>

  <section id="task0">
    <h2>4. task0 跨任务 few-shot</h2>
    <div class="card">
      <p class="card-sub">任务 A：task9 <code>turn on the stove</code>；任务 B：task0 <code>open the middle drawer</code>。每个 few-shot 模型只用 3 条 task0 G0.5 轨迹、400 步微调；在 7 个 held-out 初始状态上用 5 候选 MPC。</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th>方法</th><th class="num">3</th><th class="num">4</th><th class="num">5</th><th class="num">6</th><th class="num">7</th><th class="num">8</th><th class="num">9</th><th class="num">平均</th></tr></thead>
          <tbody>
            <tr><td>G0.5 baseline</td><td class="num">140</td><td class="num">123</td><td class="num">122</td><td class="num">197</td><td class="num">121</td><td class="num">128</td><td class="num">126</td><td class="num">136.7</td></tr>
            <tr><td>task9 v3.2 raw zero-shot</td><td class="num">132</td><td class="num">150</td><td class="num">124</td><td class="num">139</td><td class="num">120</td><td class="num">133</td><td class="num">121</td><td class="num">131.3</td></tr>
            <tr><td>C2-chain → task0 few-shot</td><td class="num">126</td><td class="num">116</td><td class="num">133</td><td class="num">139</td><td class="num">122</td><td class="num">127</td><td class="num">133</td><td class="num">128.0</td></tr>
            <tr><td>raw scratch → task0（qpos label, 消融）</td><td class="num">130</td><td class="num">121</td><td class="num">134</td><td class="num">124</td><td class="num">128</td><td class="num">123</td><td class="num">132</td><td class="num">127.4</td></tr>
            <tr class="highlight"><td>raw scratch → task0（Yuheng progress）</td><td class="num">130</td><td class="num">125</td><td class="num">121</td><td class="num">143</td><td class="num">124</td><td class="num">130</td><td class="num">122</td><td class="num"><strong>127.9</strong></td></tr>
          </tbody>
        </table>
      </div>
      <p class="note">全部 7/7 成功。Yuheng-progress few-shot 平均 127.9，与旧 qpos-label 的 127.4 基本持平；但进度头相对 Yuheng 真值的 Spearman 从 0.582 提升到 0.846，MAE 0.286→0.155。校准变好没有自动转化成更少步数。</p>
      <div style="margin-top:16px">
        {img("fig_task9_task0_fewshot_expanded.png", "task0 few-shot", "7 个 held-out 状态的控制步、平均步数和代表状态的开度曲线；所有方法 7/7 成功。")}
      </div>
      <div style="margin-top:16px">
        {img("fig_task9_task0_progress_yuheng.png", "task0 Yuheng progress", "LIBERO demo 参考帧生成 Yuheng dense progress；qpos-label 模型 p 约 0.05，Yuheng-label 模型 p 到 0.535，Spearman 0.846。")}
      </div>
      <div class="grid2" style="margin-top:16px">
        {img("fig_task9_task0_fewshot_loss_total.png", "C2 few-shot loss", "C2-chain 底座 few-shot：val mean core 0.452→0.334。")}
        {img("fig_task9_task0_fewshot_scratch_loss_total.png", "raw scratch few-shot loss", "raw-scratch 底座 few-shot：val mean core 1.502→0.562。")}
      </div>
      <p class="note">两种底座的进度头都出现绝对尺度塌缩：few-shot p 大约只有 0.05–0.08，真实 progress 是 0–1。因此 few-shot 目前只能算“闭环步数有改善”，不能直接当 RL 奖励。</p>
    </div>
  </section>

  <section id="next">
    <h2>5. 当前结论与下一步</h2>
    <div class="card">
      <div class="grid2">
        <div>
          <h3>已经成立</h3>
          <ul class="clean">
            <li>raw 7D OSC action 接口可用，不需要 raw→state-delta adapter；</li>
            <li>不加载 C2/v3 state-delta 权重的 raw-from-scratch 能训练出可用模型；</li>
            <li>task9 闭环 MPC：raw scratch 109.7 步，优于 baseline 122.0 和 C2 113.3；</li>
            <li>task0 few-shot：3 条轨迹能把 7 状态平均步数从 baseline 136.7 降到 127.9（Yuheng progress）；进度头相对 Yuheng 真值 Spearman 0.846；</li>
            <li>state-delta 只保留为历史诊断，不再进入当前 raw 训练/推理。</li>
          </ul>
        </div>
        <div>
          <h3>还没解决</h3>
          <ul class="clean">
            <li>当前损失仍主要优化 next-latent + progress，没有直接优化 qpos 排序或终局回报；</li>
            <li>进度头绝对尺度塌缩，不能直接当 RL reward；</li>
            <li>task0 few-shot 只有 3 条训练轨迹、7 个 held-out 状态、1 个 seed；</li>
            <li>raw scratch few-shot 相对 C2-chain few-shot 只快 0.6 步，尚不能说明稳定超越；</li>
            <li>G0.5 权重还没有真正 RL 训练；当前只是推理时 MPC。</li>
          </ul>
        </div>
      </div>
      <p class="note" style="margin-top:14px">下一步：加直接动作排序 / qpos / success-to-go 目标，修 progress head 校准，扩大状态与任务数量，再做 G0.5 的 RL。</p>
    </div>
  </section>

  <section>
    <div class="card">
      <h2>详细报告</h2>
      <ul class="clean">
        <li><a href="reports/Task9_VJEPA_AR_Value_v32_raw_scratch实验.md">raw-from-scratch 实验</a></li>
        <li><a href="reports/Task9_VJEPA_AR_Value_v32_raw_action实验.md">v3.2 raw fine-tune 实验</a></li>
        <li><a href="reports/Task9_VJEPA_AR_Value_v32_task0_fewshot实验.md">task9 → task0 few-shot 实验（qpos 标签消融）</a></li>
        <li><a href="reports/Task9_VJEPA_AR_Value_v32_task0_yuheng_progress实验.md">task0 Yuheng progress 修正实验</a></li>
        <li><a href="reports/Task9_G05_闭环MPC实验.md">G0.5 闭环 MPC 实验</a></li>
        <li><a href="reports/Task9_G05_动作接口实验.md">动作接口实验（oracle / raw / adapter）</a></li>
      </ul>
    </div>
  </section>
</main>
<footer class="wrap">生成脚本：tools/build_world_model_training_report.py · 数据：/mnt/data/wm_robust_vla_data · 全部图为自包含嵌入</footer>
</body>
</html>"""
    OUT.write_text(html)
    print("wrote", OUT, "size", len(html))


if __name__ == "__main__":
    main()

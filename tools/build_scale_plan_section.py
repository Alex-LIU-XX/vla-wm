#!/usr/bin/env python3
"""Build the scale-up plan + storage analysis HTML fragment for the dashboard."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path("/root/workspace/wm_robust_vla")
DATA_ROOT = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT = ROOT / "tools/scale_plan_section.html"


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

    total = dir_gb(root)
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
      <h2>下一步规模化配置（已记录，待执行）</h2>
      <p class="card-sub">目标：在 task 9 成功数据 + 反事实分支 + 随机轨迹上扩大数据、加大 batch、延长训练，观察完全收敛；所有过程分统一用 Yuheng 4B 生成。当前只是记录计划，尚未启动采集或训练。</p>
      <div class="kpi">
        <div class="item"><span class="label">计划总帧数</span><span class="value">82,454</span><span class="hint">当前 15,454 · ×5.3</span></div>
        <div class="item"><span class="label">反事实分支</span><span class="value">70,000</span><span class="hint">1,000 点 × 3 类 × 23 个 L</span></div>
        <div class="item"><span class="label">batch</span><span class="value">16</span><span class="hint">branch 4；实测峰值 32.7 GB</span></div>
        <div class="item"><span class="label">训练步数</span><span class="value">30,000</span><span class="hint">BS16；约 16–18 h</span></div>
      </div>
      <div class="info-line">
        <span class="pill">起点 <strong>raw-scratch best</strong>（推荐，待确认）</span>
        <span class="pill">LR <strong>5e-6 / 5e-5</strong></span>
        <span class="pill">采样 <strong>demo 0.50 / branch 0.35 / random 0.15</strong></span>
        <span class="pill">过程分 <strong>Yuheng 4B</strong></span>
      </div>
    </div>

    <div class="card section-gap">
      <h2>1. 数据规划</h2>
      <div class="table-wrap"><table><thead><tr><th>数据</th><th>当前</th><th>计划</th><th>说明</th></tr></thead><tbody>
        <tr><td>成功演示</td><td>50 eps / 4,454 steps</td><td>50 eps / 4,454 steps</td><td>task 9 官方 50 条全部保留</td></tr>
        <tr><td>反事实分支</td><td>100 点 / 7,000 帧</td><td><strong>1,000 点 / 70,000 帧</strong></td><td>每条成功 demo 取 20 点；3 类 × 23 个 L</td></tr>
        <tr><td>随机轨迹</td><td>50 eps × 80 / 4,000 帧</td><td><strong>100 eps × 80 / 8,000 帧</strong></td><td>覆盖任务外状态/动作</td></tr>
        <tr><td><strong>合计</strong></td><td><strong>15,454 帧</strong></td><td><strong>82,454 帧</strong></td><td>约 5.3 倍；有效分支 triplet 23,000</td></tr>
      </tbody></table></div>
      <p class="note">分支 train / val 按 episode 切分：900 / 100 个分支点，对应 20,700 / 2,300 个有效 triplet。分支点将覆盖整条轨迹，不再只取 20%–60% 段。</p>
    </div>

    <div class="card section-gap">
      <h2>2. 当前存储占用：feature 缓存是大头</h2>
      <p class="card-sub">目录 <code>/mnt/data/wm_robust_vla_data/jepa_ac</code>，按不重复文件统计（跳过符号链接）约 <strong>{total:.1f} GB</strong>，<code>/mnt/data</code> 当前剩余约 {free:.0f} GB。</p>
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
      {bar("当前 task9 训练数据", task9, total, "#0e9384")}
      {bar("task0 few-shot", task0, total, "#7c3aed")}
      {bar("chunk_study / 其他", other, total, "#98a2b3")}
      <h3 style="margin-top:18px">当前 task9 训练数据内部</h3>
      {bar("task9 feature 缓存", task9_feat, task9_feat + task9_fram, "#dc2626")}
      {bar("task9 原始帧", task9_fram, task9_feat + task9_fram, "#2563eb")}
      <p class="note"><strong>结论：</strong>是 latent/feature 缓存占用最大，不是视频帧。当前 task9 训练数据里 feature 缓存 {task9_feat:.1f} GB，原始帧 {task9_fram:.1f} GB，feature 占 {pct(task9_feat,task9_feat+task9_fram):.1f}%。旧的全 10 任务 4fps 缓存（约 {freed:.1f} GB，其中 task9 911 帧与 20Hz 每 5 帧完全重复）已于 2026-12-25 删除，目录从约 {total+freed:.1f} GB 降到 {total:.1f} GB。</p>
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
      <h2>5. 训练配置（记录）</h2>
      <div class="table-wrap"><table><thead><tr><th>项目</th><th>当前</th><th>计划</th></tr></thead><tbody>
        <tr><td>起点</td><td>官方 V-JEPA，from scratch</td><td><strong>raw-scratch best 继续</strong>（推荐，待确认）</td></tr>
        <tr><td>训练步数</td><td>3,000</td><td><strong>30,000</strong>；仍在改善则续到 50,000</td></tr>
        <tr><td>batch</td><td>demo/random 4；branch 2</td><td><strong>16 / branch 4</strong>（实测峰值 32.7 GB）</td></tr>
        <tr><td>采样概率</td><td>demo 0.4 / branch 0.5 / random 0.1</td><td><strong>demo 0.5 / branch 0.35 / random 0.15</strong></td></tr>
        <tr><td>学习率</td><td>1e-5 / 1e-4</td><td><strong>5e-6 / 5e-5</strong>，warmup 500 + cosine</td></tr>
        <tr><td>验证</td><td>每 250 步；每个 L 8 个</td><td><strong>每 500 步；每个 L 32 个</strong>；G0.5 排序每 2,500 步</td></tr>
        <tr><td>损失</td><td>latent mean 1 + dev 2.5；value/reward/cum 各 5；rank 1；rank_dev 2；state 0.5</td><td>保持；branch/random 加入 Yuheng progress 的 value/reward/cum</td></tr>
        <tr><td>耗时</td><td>36.7 min</td><td><strong>约 16–18 h</strong></td></tr>
        <tr><td>显存</td><td>—</td><td>B16 峰值 <strong>32.7 GB</strong>（4090 46 GB）</td></tr>
      </tbody></table></div>
      <p class="note">计划数据离线 fp16 feature {plan_feat:.1f} GB + raw frame {plan_frame:.1f} GB ≈ {plan_feat+plan_frame:.1f} GB。当前磁盘剩余 {free:.0f} GB，放得下；旧 4fps 缓存已经删除。</p>
    </div>

    <div class="card section-gap">
      <h2>6. 过程分规范：统一用 Yuheng</h2>
      <ul class="report-list">
        <li>task 9 成功演示已经使用 Yuheng 20Hz 过程分；参考帧来自 LIBERO 官方 demo ep383 的第 0/15/30/45/60/75 帧，参考过程分 0 到 1。</li>
        <li>新分支和新随机轨迹的 start + target 帧全部用 Yuheng 4B 打分；不再用 qpos、机械臂开度或红炉丝 glow 生成过程分。</li>
        <li>branch/random 的 value/reward/cum 直接用 Yuheng 过程分；当前 branch/random 只有 latent/rank/state，不训练 value。</li>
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
            <li>生成 1,000 点 × 3 类 × 23 L 的 70k 帧分支数据；</li>
            <li>随机轨迹扩到 100 eps × 80 步；</li>
            <li>Yuheng 给新数据打过程分；提取 fp16 feature；</li>
            <li>从 raw-scratch best 继续，BS16，30k 步；</li>
            <li>看收敛曲线，必要时续到 50k；最后跑 G0.5 排序 + MPC。</li>
          </ul>
        </div>
      </div>
      <p class="note">说明：旧 4fps 缓存已于 2026-12-25 删除；int8 与在线编码已决定不做/暂不考虑；其他文件未删除。</p>
    </div>
    '''
    return html.strip()


if __name__ == "__main__":
    OUT.write_text(build())
    print("wrote", OUT, OUT.stat().st_size)

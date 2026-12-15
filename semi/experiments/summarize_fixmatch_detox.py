#!/usr/bin/env python
"""summarize_fixmatch_detox.py — Live progress & comparison table generator
for Pure FixMatch + Patch-Adaptive Voxel Detoxification."""
import argparse
import glob
import json
import os
import time

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_CKPT_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'FixMatch_patch_v2')
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'fixmatch_patch_v2')


def collect_runs(ckpt_root):
    pattern = os.path.join(ckpt_root, 'FixMatch_detox', '*', 'thresh*')
    rows = []
    for rdir in sorted(glob.glob(pattern)):
        if not os.path.isdir(rdir):
            continue
        name = os.path.basename(rdir)
        exp = name.split('thresh0.95_', 1)[-1] if 'thresh0.95_' in name else name
        summ_p = os.path.join(rdir, 'experiment_summary.json')
        val_p = os.path.join(rdir, 'validation_metrics.csv')
        det_p = os.path.join(rdir, 'detox_patch_stats_epoch.csv')

        summ = json.load(open(summ_p)) if os.path.isfile(summ_p) else {}
        status = summ.get('status', 'running' if os.path.isfile(os.path.join(rdir, 'latest.pth')) else 'initializing')
        seed = summ.get('seed', '')
        lu = summ.get('loss_u_weight', '')
        wall_h = summ.get('wall_time_sec', 0.0) / 3600.0 if summ.get('wall_time_sec') else float('nan')
        last_ep = int(summ.get('final_epoch', -1))
        is_fork = bool(summ.get('fork_continue', False)) or exp.startswith('F_')

        last_ema = best_ema = last_stu = best_stu = float('nan')
        if os.path.isfile(val_p):
            try:
                vdf = pd.read_csv(val_p).sort_values('epoch')
                if not vdf.empty:
                    last_ep = int(vdf['epoch'].iloc[-1])
                    last_ema = float(vdf['ema_mdice'].iloc[-1])
                    best_ema = float(vdf['ema_mdice'].max())
                    last_stu = float(vdf['model_mdice'].iloc[-1])
                    best_stu = float(vdf['model_mdice'].max())
            except Exception:
                pass

        eff_mass = alpha_bg = alpha_std = beta_js = gamma_clip = clip_bnd = float('nan')
        if os.path.isfile(det_p):
            try:
                ddf = pd.read_csv(det_p)
                if not ddf.empty:
                    eff_mass = float(ddf['detox_eff_mass'].mean())
                    alpha_bg = float(ddf['alpha_bg_mean'].mean())
                    alpha_std = float(ddf['alpha_bg_std'].mean())
                    beta_js = float(ddf['detox_beta_mean'].mean())
                    gamma_clip = float(ddf['detox_gamma_mean'].mean())
                    clip_bnd = float(ddf['detox_clipped_bnd_frac'].mean())
            except Exception:
                pass

        rows.append(dict(
            exp=exp,
            seed=seed,
            lambda_u=lu,
            stage='Fork(34->44)' if is_fork else 'Full(0->74)',
            status=status,
            last_epoch=last_ep,
            final_ema=last_ema,
            best_ema=best_ema,
            final_student=last_stu,
            best_student=best_stu,
            eff_mass=eff_mass,
            alpha_bg_mean=alpha_bg,
            alpha_bg_std=alpha_std,
            beta_js_mean=beta_js,
            gamma_clip_mean=gamma_clip,
            clip_bnd_frac=clip_bnd,
            wall_hours=wall_h,
            run_dir=rdir,
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt-root', default=DEFAULT_CKPT_ROOT)
    ap.add_argument('--out', default=DEFAULT_OUT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = collect_runs(a.ckpt_root)
    if not df.empty:
        df.to_csv(os.path.join(a.out, 'summary_runs.csv'), index=False)

    md_path = os.path.join(a.out, 'SUMMARY.md')
    lines = [
        '# 纯 FixMatch 基线 + Patch 分布拟合自适应体素解毒实验总表',
        '',
        f'- 刷新时间：`{time.strftime("%Y-%m-%d %H:%M:%S")}`',
        '- 代码底座：**100% 纯 `semi/FixMatch_detox.py`**（零 TriggerMatch 依赖，默认单卡 `cuda:6`）',
        f'- Checkpoint 根目录：`{a.ckpt_root}`',
        '',
    ]

    s0_csv = os.path.join(a.out, 'stage0_pure_fm_summary.csv')
    if os.path.isfile(s0_csv):
        s0 = pd.read_csv(s0_csv)
        last_ckpt = s0['ckpt'].iloc[-1]
        sub = s0[s0['ckpt'] == last_ckpt]
        lines.append(f'## 1. 离线梯度对齐与跨 Patch 分布自适应参数拟合（`{last_ckpt}`）')
        lines.append('')
        lines.append('| 方案 | cos_oracle_sel | cos_oracle_full | 错误梯度能量 (mean/med) | α_bg [min..max] | β_js [min..max] | γ_clip [min..max] |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for _, r in sub.iterrows():
            inc = f"{r['inc_mean']*100:.1f}% / {r['inc_med']*100:.1f}%"
            a_s = f"{r['alpha_mean']:.3f} [{r['alpha_min']:.2f}..{r['alpha_max']:.2f}]"
            b_s = f"{r['beta_mean']:.1f} [{r['beta_min']:.1f}..{r['beta_max']:.1f}]" if r['beta_mean'] > 0 else '—'
            g_s = f"{r['gamma_mean']:.3f} [{r['gamma_min']:.2f}..{r['gamma_max']:.2f}]" if r['gamma_mean'] > 0 else '—'
            lines.append(f"| `{r['candidate']}` | {r['cos_sel_mean']:+.4f} | {r['cos_full_mean']:+.4f} | {inc} | {a_s} | {b_s} | {g_s} |")
        lines.append('')

    lines.append('## 2. 纯 FixMatch 训练进度与结果（基线 / 固定衰减 vs Patch 分布自适应衰减）')
    lines.append('')
    if df.empty:
        lines.append('_正在初始化或尚无验证点输出..._')
    else:
        lines.append('| 实验臂 | Seed | 阶段 | 状态 | 最近验证 ep | 最新 EMA | 最佳 EMA | α_bg (±批内标准差均值) | 拟合 β_js | 拟合 γ_clip | 耗时(h) |')
        lines.append('|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for _, r in df.iterrows():
            fe = f"{r['final_ema']:.4f}" if pd.notna(r['final_ema']) else '—'
            be = f"{r['best_ema']:.4f}" if pd.notna(r['best_ema']) else '—'
            ab = f"{r['alpha_bg_mean']:.3f}±{r['alpha_bg_std']:.3f}" if pd.notna(r['alpha_bg_mean']) else '—'
            bj = f"{r['beta_js_mean']:.1f}" if pd.notna(r['beta_js_mean']) and r['beta_js_mean'] > 0 else '—'
            gc_s = f"{r['gamma_clip_mean']:.3f}" if pd.notna(r['gamma_clip_mean']) and r['gamma_clip_mean'] > 0 else '—'
            wh = f"{r['wall_hours']:.2f}" if pd.notna(r['wall_hours']) else '—'
            lines.append(
                f"| `{r['exp']}` | {r['seed']} | {r['stage']} | {r['status']} | {int(r['last_epoch'])} | "
                f"{fe} | {be} | {ab} | {bj} | {gc_s} | {wh} |"
            )
    lines.append('')
    with open(md_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('updated', md_path, flush=True)


if __name__ == '__main__':
    main()

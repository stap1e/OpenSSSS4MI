#!/usr/bin/env python
"""eval_fixmatch_detox_offline.py — Pure-FixMatch offline oracle-alignment &
per-patch adaptive distribution-fitting diagnostic (zero TriggerMatch deps, default cuda:6).

Compares Fixed vs Patch-Distribution-Fitted Adaptive parameters across M1, M2,
M3, and M1+M2+M3 on real pure-FixMatch checkpoints over 12 deterministic 3D
validation patches, reporting:
  - cos_oracle_sel / cos_oracle_full
  - incorrect_energy_share (split by teacher argmax correctness)
  - across-patch variation [min .. max] and std of fitted alpha_bg, beta_js, gamma_clip.
"""
import argparse
import glob
import math
import os
import sys
import time

def _preparse_device(default_dev='cuda:6'):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--device', type=str, default=default_dev)
    known, _ = p.parse_known_args()
    return known.device

os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('FM_ASSIGNED_UUID') or _preparse_device('cuda:6').split(':')[-1]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.model import unet_3D_wtcls  # noqa: E402
from semi.experiments.common import voxel_detox as VD  # noqa: E402
from utils.datasets import DATASET_CONFIGS  # noqa: E402
from utils.efficient import SemiOrgan  # noqa: E402

DEFAULT_OUT = os.path.join(PROJECT_ROOT, 'results', 'fixmatch_patch_v2')
DEFAULT_CKPT_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'FixMatch_patch_v2')
PURE_FM_FALLBACK_GLOB = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'FLARE_NEW/FixMatch/Ep75bs4_flare22_seed2026_label10/*/latest.pth')


def _grad_norm(grads):
    sq = 0.0
    for g in grads:
        if g is not None:
            sq += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def _grad_dot(ga, gb):
    s = 0.0
    for a, b in zip(ga, gb):
        if a is not None and b is not None:
            s += float((a.detach().float() * b.detach().float()).sum().item())
    return s


def _cos(dot_val, na, nb):
    return dot_val / (na * nb) if na > 0 and nb > 0 else float('nan')


def candidate_specs():
    return [
        ('FixMatch_natural', '0_baseline', VD.VoxelDetoxSpec()),
        ('ctrl_wide_only', '0_baseline',
         VD.VoxelDetoxSpec(wide_gate=True, tau_lo=0.75, tau_hi=0.95)),
        # M1: Fixed vs Patch-Adaptive Q90 JS fit
        ('M1_ts_fixed_b4', '1_M1_disagree_wide',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='ts', adaptive_js=False, js_beta=4.0)),
        ('M1_ts_ADAPT_q90', '1_M1_disagree_wide',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='ts', adaptive_js=True, js_kappa=0.85)),
        ('M1_ttshift_fixed_b4', '1_M1_disagree_wide',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='tt_shift', adaptive_js=False, js_beta=4.0)),
        ('M1_ttshift_ADAPT_q90', '1_M1_disagree_wide',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='tt_shift', adaptive_js=True, js_kappa=0.85)),
        ('M2_soft_only', '2_M2_boundary_soft_clip', VD.VoxelDetoxSpec(bnd_mode='soft')),
        ('M2_clip_only', '2_M2_boundary_soft_clip', VD.VoxelDetoxSpec(bnd_mode='grad_clip')),
        # M2: Fixed vs Patch-Adaptive Log-Normal Boundary Residual Clip + Soft CE
        ('M2_r1_fixed_g035', '2_M2_boundary_soft_clip',
         VD.VoxelDetoxSpec(bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5,
                           adaptive_clip=False, grad_clip_gamma=0.35)),
        ('M2_r1_ADAPT_lognorm', '2_M2_boundary_soft_clip',
         VD.VoxelDetoxSpec(bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5,
                           adaptive_clip=True, clip_z=1.0)),
        ('M2_r2_ADAPT_lognorm', '2_M2_boundary_soft_clip',
         VD.VoxelDetoxSpec(bnd_mode='soft_clip', bnd_radius=2, bnd_temp=1.5,
                           adaptive_clip=True, clip_z=1.0)),
        # M3: Fixed [0.25, 0.35, 0.50] vs Patch-Adaptive mass odds
        ('M3_farbg_fixed_025', '3_M3_far_bg',
         VD.VoxelDetoxSpec(far_bg_mode='fixed', far_bg_weight=0.25, far_bg_radius=4)),
        ('M3_farbg_fixed_035', '3_M3_far_bg',
         VD.VoxelDetoxSpec(far_bg_mode='fixed', far_bg_weight=0.35, far_bg_radius=4)),
        ('M3_farbg_fixed_050', '3_M3_far_bg',
         VD.VoxelDetoxSpec(far_bg_mode='fixed', far_bg_weight=0.50, far_bg_radius=4)),
        ('M3_farbg_ADAPT_mass', '3_M3_far_bg',
         VD.VoxelDetoxSpec(far_bg_mode='adaptive', far_bg_radius=4, far_bg_target_flux=0.20)),
        # Combined M1 + M2 + M3: All-Fixed vs All-Adaptive
        ('COMBO_all_fixed_ttshift', '4_combined',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='tt_shift', adaptive_js=False, js_beta=4.0,
                           bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5,
                           adaptive_clip=False, grad_clip_gamma=0.35,
                           far_bg_mode='fixed', far_bg_weight=0.35, far_bg_radius=4)),
        ('COMBO_ADAPT_ts', '4_combined',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='ts', adaptive_js=True, js_kappa=0.85,
                           bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5,
                           adaptive_clip=True, clip_z=1.0,
                           far_bg_mode='adaptive', far_bg_radius=4, far_bg_target_flux=0.20)),
        ('COMBO_ADAPT_ttshift', '4_combined',
         VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='tt_shift', adaptive_js=True, js_kappa=0.85,
                           bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5,
                           adaptive_clip=True, clip_z=1.0,
                           far_bg_mode='adaptive', far_bg_radius=4, far_bg_target_flux=0.20)),
    ]


def build_deterministic_val_patches(dataset_alias='FLARE10', n_crops=12):
    dinfo = DATASET_CONFIGS[dataset_alias]
    cfg = yaml.load(open(os.path.join(PROJECT_ROOT, dinfo['config']), 'r'), Loader=yaml.Loader)
    ns = argparse.Namespace(
        dataset=dataset_alias, base_dir=dinfo['base_dir'],
        labelnum=dinfo['labelnum'], num=dinfo['num'], config=dinfo['config'],
    )
    valset = SemiOrgan('val', ns, cfg['crop_size'])
    cz, cy, cx = [int(x) for x in cfg['crop_size']]
    rng = np.random.RandomState(2026)
    patches = []
    for k in range(n_crops):
        idx = k % len(valset)
        item = valset[idx]
        img_vol, mask_vol = item[0], item[1]
        case_id = getattr(valset, 'name_list', [f'val_{idx}'])[idx] if hasattr(valset, 'name_list') else (item[2] if len(item) > 2 else f'val_{idx}')
        # img_vol, mask_vol are 3D tensors [D, H, W]
        if not torch.is_tensor(img_vol):
            img_vol = torch.as_tensor(img_vol)
            mask_vol = torch.as_tensor(mask_vol)
        if img_vol.dim() == 4:
            img_vol = img_vol.squeeze(0)
        if mask_vol.dim() == 4:
            mask_vol = mask_vol.squeeze(0)
        d, h, w = img_vol.shape
        # Pad if smaller than crop_size
        pd_z, pd_y, pd_x = max(cz - d, 0), max(cy - h, 0), max(cx - w, 0)
        if pd_z or pd_y or pd_x:
            img_vol = F.pad(img_vol.float().unsqueeze(0).unsqueeze(0),
                            (0, pd_x, 0, pd_y, 0, pd_z), mode='constant', value=0.0).squeeze(0).squeeze(0)
            mask_vol = F.pad(mask_vol.long().unsqueeze(0).unsqueeze(0).float(),
                             (0, pd_x, 0, pd_y, 0, pd_z), mode='constant', value=255.0).squeeze(0).squeeze(0).long()
            d, h, w = img_vol.shape
        # Pick foreground-centered crop when possible so boundaries & background both exist
        fg_pts = (mask_vol > 0) & (mask_vol != 255)
        if bool(fg_pts.any()):
            coords = fg_pts.nonzero(as_tuple=False)
            pick = coords[rng.randint(0, coords.shape[0])]
            z0 = int(np.clip(int(pick[0]) - cz // 2, 0, max(d - cz, 0)))
            y0 = int(np.clip(int(pick[1]) - cy // 2, 0, max(h - cy, 0)))
            x0 = int(np.clip(int(pick[2]) - cx // 2, 0, max(w - cx, 0)))
        else:
            z0 = rng.randint(0, max(d - cz, 0) + 1)
            y0 = rng.randint(0, max(h - cy, 0) + 1)
            x0 = rng.randint(0, max(w - cx, 0) + 1)
        ic = img_vol[z0:z0 + cz, y0:y0 + cy, x0:x0 + cx].float().unsqueeze(0).unsqueeze(0)
        mc = mask_vol[z0:z0 + cz, y0:y0 + cy, x0:x0 + cx].long().unsqueeze(0)
        patches.append({'img': ic, 'mask': mc, 'case': str(case_id)})
    return cfg, patches


def discover_pure_fixmatch_ckpts(ckpt_root, allow_historical=False):
    b0_dirs = sorted(glob.glob(os.path.join(
        ckpt_root, 'FixMatch_detox', 'Ep75bs4_flare22_seed2026_label10', '*B0_fixmatch*')))
    out = []
    if b0_dirs:
        bdir = b0_dirs[0]
        for lbl, fn in [('ep10', 'fork_ep10.pth'), ('ep34', 'fork_ep34.pth'),
                        ('ep52', 'fork_ep52.pth'), ('ep74', 'latest.pth')]:
            p = os.path.join(bdir, fn)
            if os.path.isfile(p):
                out.append((f'PureFM_{lbl}', p))
    if not out and allow_historical:
        fb = sorted(glob.glob(PURE_FM_FALLBACK_GLOB))
        if fb:
            out.append(('PureFM_FLARE_NEW_ep74', fb[0]))
    return out


def eval_patch(student, teacher, img, gt, nclass, seed):
    teacher.eval()
    with torch.no_grad():
        t_logits = teacher(img)
        t_probs = t_logits.float().softmax(dim=1)
        conf, pseudo = t_probs.max(dim=1)
        shift_zyx = VD.pick_shift_dir(2026, seed, 1)
        alt_probs, alt_interior = VD.teacher_shifted_probs(teacher, img, shift_zyx)

    valid = gt != 255
    valid_f = valid.float()
    den = valid_f.sum().clamp_min(1.0)
    sel95 = valid & (conf >= 0.95)
    g = torch.where(valid, gt, torch.zeros_like(gt)).long()
    correct = valid & (pseudo == gt)
    wrong = valid & (~correct)

    student.train()
    torch.manual_seed(seed)
    s_logits = student(img)
    params = list(student.parameters())

    def grad_from_loss(loss_val):
        return torch.autograd.grad(loss_val, params, retain_graph=True, allow_unused=True)

    ce_gt = F.cross_entropy(s_logits, g, reduction='none')
    g_or_sel = grad_from_loss((ce_gt * sel95.float()).sum() / den)
    g_or_full = grad_from_loss((ce_gt * valid_f).sum() / den)
    n_or_sel = _grad_norm(g_or_sel)
    n_or_full = _grad_norm(g_or_full)

    ce_nat = F.cross_entropy(s_logits, pseudo.long(), reduction='none')
    g_nat = grad_from_loss((ce_nat * sel95.float()).sum() / den)
    n_nat = _grad_norm(g_nat)

    rows = []
    for cname, cgroup, spec in candidate_specs():
        loss_u, diag, term = VD.compute_detox_u_loss(
            s_logits, t_logits, valid, spec,
            teacher_probs_alt=alt_probs, alt_interior_mask=alt_interior, return_map=True,
        )
        g_cand = grad_from_loss(loss_u)
        n_cand = _grad_norm(g_cand)

        # Split the exact graph used for training, with the same fit for both regions.
        g_c = grad_from_loss((term * correct.float()).sum() / den)
        g_i = grad_from_loss((term * wrong.float()).sum() / den)
        nc, ni = _grad_norm(g_c), _grad_norm(g_i)
        inc_share = (ni ** 2) / max(nc ** 2 + ni ** 2, 1e-30)

        rows.append(dict(
            candidate=cname, group=cgroup,
            cos_oracle_sel=_cos(_grad_dot(g_cand, g_or_sel), n_cand, n_or_sel),
            cos_oracle_full=_cos(_grad_dot(g_cand, g_or_full), n_cand, n_or_full),
            norm_ratio_nat=n_cand / n_nat if n_nat > 0 else float('nan'),
            incorrect_energy_share=inc_share,
            eff_mass=diag['detox_eff_mass'],
            alpha_bg=diag['alpha_bg_mean'],
            beta_js=diag['detox_beta_mean'],
            gamma_clip=diag['detox_gamma_mean'],
            fg_frac=float(((pseudo > 0) & valid).float().sum().item() / den.item()),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', default='cuda:6')
    ap.add_argument('--ckpt-root', default=DEFAULT_CKPT_ROOT)
    ap.add_argument('--allow-historical', action='store_true', help='Explicit legacy-only diagnostic if B0 is unavailable')
    ap.add_argument('--crops', type=int, default=12)
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ckpts = discover_pure_fixmatch_ckpts(a.ckpt_root, a.allow_historical)
    if not ckpts:
        raise RuntimeError('No pure FixMatch checkpoint found for offline diagnostic.')

    cfg, patches = build_deterministic_val_patches('FLARE10', a.crops)
    nclass = int(cfg['nclass'])

    all_rows = []
    t0 = time.time()
    for label, path in ckpts:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        epoch = int(ck.get('epoch', -1))
        if label.startswith('PureFM_ep'):
            if ck.get('baseline') != 'pure_fm_v2' or ck.get('loss_u_weight') != 1.0:
                raise ValueError(f'Unexpected baseline {path}')
            label = f'PureFM_ep{epoch}'
        if any(r['ckpt'] == label for r in all_rows):
            continue
        ema = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda().eval()
        student = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()
        ema.load_state_dict(ck['model_ema'])
        student.load_state_dict(ck['model'])
        for p in ema.parameters():
            p.requires_grad = False
        print(f'== Pure-FixMatch Offline Eval: {label} (epoch {epoch}, {len(patches)} patches) ==', flush=True)
        for k, vb in enumerate(patches):
            prows = eval_patch(student, ema, vb['img'].cuda(), vb['mask'].cuda(),
                               nclass, 6000 + k)
            for r in prows:
                all_rows.append(dict(ckpt=label, epoch=epoch, crop=k, case=vb['case'], **r))
        del student, ema, ck
        torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(a.out, 'stage0_pure_fm_detail.csv'), index=False)

    order_map = {name: i for i, (name, _, _) in enumerate(candidate_specs())}
    df['ord'] = df['candidate'].map(order_map).fillna(999)

    df_sum = (df.groupby(['ckpt', 'epoch', 'ord', 'candidate', 'group'], as_index=False)
              .agg(cos_sel_mean=('cos_oracle_sel', 'mean'),
                   cos_full_mean=('cos_oracle_full', 'mean'),
                   inc_mean=('incorrect_energy_share', 'mean'),
                   inc_med=('incorrect_energy_share', 'median'),
                   eff_mass_mean=('eff_mass', 'mean'),
                   alpha_mean=('alpha_bg', 'mean'),
                   alpha_min=('alpha_bg', 'min'),
                   alpha_max=('alpha_bg', 'max'),
                   beta_mean=('beta_js', 'mean'),
                   beta_min=('beta_js', 'min'),
                   beta_max=('beta_js', 'max'),
                   gamma_mean=('gamma_clip', 'mean'),
                   gamma_min=('gamma_clip', 'min'),
                   gamma_max=('gamma_clip', 'max'))
              .sort_values(['epoch', 'ord']))
    sum_csv = os.path.join(a.out, 'stage0_pure_fm_summary.csv')
    df_sum.to_csv(sum_csv, index=False)

    md_path = os.path.join(a.out, 'STAGE0_PURE_FIXMATCH_REPORT.md')
    lines = [
        '# 纯 FixMatch 离线梯度对齐与单 Patch 分布自适应参数拟合报告',
        '',
        f'- 生成时间：`{time.strftime("%Y-%m-%d %H:%M:%S")}`（耗时 `{time.time() - t0:.1f}s`）',
        '纯 FixMatch 离线诊断。师生使用相同固定验证裁块。历史权重仅用于检查，不能代替 λ=1 基线。',
        '',
    ]
    for ckpt in df_sum['ckpt'].unique():
        sub = df_sum[df_sum['ckpt'] == ckpt]
        ep = int(sub['epoch'].iloc[0])
        lines.append(f'## Checkpoint `{ckpt}` (epoch {ep})')
        lines.append('')
        lines.append('| 候选方案 | cos_oracle_sel | cos_oracle_full | 错误能量占比 (mean/med) | 拟合 α_bg [min..max] | 拟合 β_js [min..max] | 拟合 γ_clip [min..max] |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for _, r in sub.iterrows():
            inc_s = f"{r['inc_mean']*100:.1f}% / {r['inc_med']*100:.1f}%"
            a_s = f"{r['alpha_mean']:.3f} [{r['alpha_min']:.2f}..{r['alpha_max']:.2f}]"
            b_s = (f"{r['beta_mean']:.1f} [{r['beta_min']:.1f}..{r['beta_max']:.1f}]"
                   if r['beta_mean'] > 0 else '—')
            g_s = (f"{r['gamma_mean']:.3f} [{r['gamma_min']:.2f}..{r['gamma_max']:.2f}]"
                   if r['gamma_mean'] > 0 else '—')
            lines.append(
                f"| `{r['candidate']}` | {r['cos_sel_mean']:+.4f} | {r['cos_full_mean']:+.4f} | "
                f"{inc_s} | {a_s} | {b_s} | {g_s} |"
            )
        lines.append('')
    with open(md_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('wrote', md_path, flush=True)


if __name__ == '__main__':
    main()

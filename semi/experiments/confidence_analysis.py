#!/usr/bin/env python
# confidence_analysis.py — offline analysis of the EMA teacher's confidence
# (task §7.8): is the τ = 0.95 mask selecting CORRECT voxels, where do the
# errors sit (organ boundary / interior, big / small organs), and how well is
# the confidence calibrated — at the epochs the T arms fork from.
#
#   weights   the saved EMA snapshots (ep{E}_*.pth: model + model_ema) of the
#             completed U-gain reference arms lu1.0 / lu0.1, 3 seeds each
#   inputs    the SAME pipeline as training (TrainUDataset with the weak view
#             = random crop + normalisation, no geometric augmentation), on the
#             10-volume hidden-label pool: the only in-domain volumes whose
#             "unlabeled" images have ground truth
#   crops     fixed once (seed 0), reused for every snapshot, seed and arm
#
# This is a diagnostic on a labelled proxy pool, not a statement about the real
# 2000-volume unlabeled pool (label-free).
#
#   python semi/experiments/confidence_analysis.py --device cuda:3 [--crops 200]
#     -> results/u_gain_mechanisms/confidence_analysis.json / .md
#        results/u_gain_mechanisms/figures/13_confidence_calibration.png|pdf
#        semi/experiments/ref/selection_rate_within_class.json (explicit labels)
import argparse
import glob
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import u_mech_arms as A  # noqa: E402

TARGET_EPOCHS = (0, 4, 10, 20, 34, 52, 74)
ARMS = (('U4-R2', 'lu1.0'), ('U4-R1', 'lu0.1'))
TAU = 0.95
BINS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001)
# distance to the nearest voxel of another class, in mm (z 2.5 mm, y/x 1.25 mm)
BANDS = ((0.0, 2.0, '<2'), (2.0, 4.0, '2-4'), (4.0, 8.0, '4-8'), (8.0, 1e9, '>=8'))


def snapshots(run_dir):
    """[(epoch, path)] of the saved EMA snapshots of a completed run."""
    out = []
    for f in glob.glob(os.path.join(run_dir, 'ep*_m*_ema*.pth')):
        m = re.search(r'ep(\d+)_', os.path.basename(f))
        if m:
            out.append((int(m.group(1)), f))
    latest = os.path.join(run_dir, 'latest.pth')
    summ = os.path.join(run_dir, 'experiment_summary.json')
    if os.path.exists(latest) and os.path.exists(summ):
        import torch
        if json.load(open(summ)).get('status') == 'completed':      # only a finished run's final state
            ck = torch.load(latest, map_location='cpu', weights_only=False)
            out.append((int(ck['epoch']), latest))
    return sorted(out)


def pick(run_dir, targets=TARGET_EPOCHS, tol=4):
    """The nearest saved snapshot for each target epoch (None if too far)."""
    snaps = snapshots(run_dir)
    out = []
    for t in targets:
        if not snaps:
            out.append(None)
            continue
        e, f = min(snaps, key=lambda s: (abs(s[0] - t), s[0]))
        out.append((e, f) if abs(e - t) <= tol else None)
    return out


# ---------------------------------------------------------------------------
# fixed crops with everything that depends on the ground truth only
# ---------------------------------------------------------------------------

def make_crops(n, seed=0):
    import torch
    from semi.experiments.common import u_data
    run_dir = A.prod_run_dir(A.PROD_ROOT, 1026, 'lu1.0')
    cfg = json.load(open(os.path.join(run_dir, 'config_effective.json')))
    args = SimpleNamespace(**cfg['args_effective'])
    names, sub = u_data.resolve_u_pool(args, 'train_l_hidden')
    size = cfg['cfg']['crop_size']
    ds = u_data.TrainUDataset(args, size, names=names, image_subdir=sub, with_gt=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    idx = torch.randperm(len(ds))[:n].tolist()
    crops = []
    for i in idx:
        img_w, _img_s, ignore, _box, gt = ds[i]
        img = img_w.numpy().astype(np.float32)
        crops.append(dict(name=ds.name_list[i], img=img[0] if img.ndim == 4 else img,
                          valid=(ignore.numpy() == 0), gt=gt.numpy().astype(np.uint8)))
    return crops, [float(x) for x in cfg['cfg']['spacing']], size


def band_masks(gt, spacing, size):
    """For every class present: how far each of its voxels is from another
    class, in mm (successive erosions by a 2.5 mm ellipsoid: 1 slice in z, 2
    pixels in y/x — the resolution of the resampled data)."""
    from scipy import ndimage
    rz, rxy = max(1, int(round(2.5 / spacing[0]))), max(1, int(round(2.5 / spacing[1])))
    zz, yy, xx = np.ogrid[-rz:rz + 1, -rxy:rxy + 1, -rxy:rxy + 1]
    ball = (zz * spacing[0]) ** 2 + (yy * spacing[1]) ** 2 + (xx * spacing[2]) ** 2 <= 2.5 ** 2 + 1e-6
    # level k: survived k erosions  ->  distance >= k * 2.5 mm
    level = np.zeros(gt.shape, np.uint8)
    for c in np.unique(gt):
        if c >= 255:
            continue
        m = gt == c
        lv = np.zeros(gt.shape, np.uint8)
        cur = m.copy()
        for k in (1, 2, 3):                      # >= 2.5, 5, 7.5 mm
            cur = ndimage.binary_erosion(cur, structure=ball, border_value=0)
            lv[cur] = k
        level[m] = lv[m]
    return level


def organ_volume(crops):
    """Ground-truth voxels of every organ in the sampled crops."""
    return {int(c): int(sum(np.count_nonzero(x['gt'] == c) for x in crops)) for c in range(14)}


# ---------------------------------------------------------------------------
# statistics of one snapshot
# ---------------------------------------------------------------------------

class Acc:
    def __init__(self):
        self.d = {}

    def add(self, key, **kw):
        row = self.d.setdefault(key, {})
        for k, v in kw.items():
            row[k] = row.get(k, 0.0) + float(v)


def group_stats(a, tag, gt, pred, conf, level):
    ok = (pred == gt).astype(np.float64)
    sel = (conf >= TAU).astype(np.float64)
    fg = gt > 0
    a.add(tag, n=len(gt), ok=ok.sum(), sel=sel.sum(), sel_ok=(ok * sel).sum(),
          conf=conf.sum(), sel_conf=(conf * sel).sum())
    for name, m in (('gt_bg', ~fg), ('gt_fg', fg)):
        if m.any():
            a.add(tag + '|' + name, n=m.sum(), ok=ok[m].sum(), sel=sel[m].sum(), sel_ok=(ok * sel)[m].sum(),
                  conf=conf[m].sum(), sel_conf=(conf * sel)[m].sum())
    # reliability bins
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            a.add(f'{tag}|bin{lo:.2f}', n=m.sum(), ok=ok[m].sum(), conf=conf[m].sum())
            mf = m & fg
            if mf.any():
                a.add(f'{tag}|fgbin{lo:.2f}', n=mf.sum(), ok=ok[mf].sum(), conf=conf[mf].sum())
    # errors: where are they, how confident are they
    err = ok == 0
    a.add(tag + '|err', n=err.sum(), conf=conf[err].sum(), sel=sel[err].sum())
    a.add(tag + '|err_gtfg_missed', n=(err & fg & (pred == 0)).sum())
    a.add(tag + '|err_gtfg_other', n=(err & fg & (pred > 0)).sum())
    a.add(tag + '|err_gtbg_organ', n=(err & ~fg & (pred > 0)).sum())
    # by distance to the organ boundary
    for k, (lo, hi, name) in enumerate(BANDS):
        mf = fg & (level == k)
        if mf.any():
            a.add(f'{tag}|band_{name}', n=mf.sum(), ok=ok[mf].sum(), sel=sel[mf].sum(),
                  sel_ok=(ok * sel)[mf].sum(), conf=conf[mf].sum())
            a.add(f'{tag}|band_{name}_fgerr', n=(err & mf).sum(), conf=(conf * (err & mf)).sum(),
                  sel=(sel & mf).sum())
        # background within the same distance of an organ
        if k == 0:
            mb = (~fg) & (level == 0)
            a.add(f'{tag}|bg_near', n=mb.sum(), ok=ok[mb].sum(), sel=sel[mb].sum())
        else:
            mb = (~fg) & (level >= 1)
            a.add(f'{tag}|bg_far', n=mb.sum(), ok=ok[mb].sum(), sel=sel[mb].sum())
    # per ground-truth class and per predicted class
    for c in range(14):
        mg, mp = gt == c, pred == c
        tp = (mg & mp).sum()
        a.add(f'{tag}|gtc{c}', n=mg.sum(), ok=(mg & mp).sum(), sel=sel[mg].sum(), conf=conf[mg].sum(),
              tp=tp, err=(mg & ~mp).sum(), sel_err=(sel & mg & ~mp).sum(), npred=mp.sum())
    for c in range(14):
        mp = pred == c
        if mp.any():
            a.add(f'{tag}|predc{c}', n=mp.sum(), ok=(mp & (gt == c)).sum(), sel=sel[mp].sum())


def finish(a):
    d = a.d
    g = lambda k, f: (d[k][f] / d[k]['n']) if k in d and d[k].get('n') else np.nan  # noqa: E731
    out = {}
    for tag in sorted({k.split('|')[0] for k in d}):
        r = dict(n=int(d[tag]['n']), acc=g(tag, 'ok'), sel_rate=g(tag, 'sel'),
                 acc_selected=(d[tag]['sel_ok'] / d[tag]['sel']) if d[tag].get('sel') else np.nan,
                 mean_conf=g(tag, 'conf'))
        for name in ('gt_bg', 'gt_fg'):
            k = f'{tag}|{name}'
            if k in d:
                r[name] = dict(n=int(d[k]['n']), acc=g(k, 'ok'), sel_rate=g(k, 'sel'),
                               acc_selected=(d[k]['sel_ok'] / d[k]['sel']) if d[k].get('sel') else np.nan,
                               mean_conf=g(k, 'conf'))
        bins = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            k = f'{tag}|bin{lo:.2f}'
            if k in d:
                kf = f'{tag}|fgbin{lo:.2f}'
                bins.append(dict(lo=lo, hi=min(hi, 1.0), n=int(d[k]['n']), acc=g(k, 'ok'),
                                 mean_conf=g(k, 'conf'),
                                 fg_n=int(d[kf]['n']) if kf in d else 0, fg_acc=g(kf, 'ok') if kf in d else np.nan))
        n = sum(b['n'] for b in bins)
        nf = sum(b['fg_n'] for b in bins)
        r['bins'] = bins
        r['ece'] = sum(b['n'] / n * abs(b['acc'] - b['mean_conf']) for b in bins) if n else np.nan
        r['ece_fg'] = (sum(b['fg_n'] / nf * abs(b['fg_acc'] - b['mean_conf']) for b in bins) if nf else np.nan)
        r['max_calibration_err'] = max((abs(b['acc'] - b['mean_conf']) for b in bins if b['n'] >= 200), default=np.nan)
        if f'{tag}|err' in d:
            e = d[f'{tag}|err']
            tot = d[tag]['n'] - d[tag]['ok']
            r['errors'] = dict(n=int(e['n']), frac=e['n'] / d[tag]['n'], mean_conf=(e['conf'] / e['n']) if e['n'] else np.nan,
                               confident_frac=(e['sel'] / e['n']) if e['n'] else np.nan,
                               share_of_errors_that_are_selected=(e['sel'] / tot) if tot else np.nan)
            for name in ('err_gtfg_missed', 'err_gtfg_other', 'err_gtbg_organ'):
                r['errors'][name] = (d[f'{tag}|{name}']['n'] / e['n']) if e['n'] and f'{tag}|{name}' in d else np.nan
        bands = []
        for lo, hi, name in BANDS:
            k = f'{tag}|band_{name}'
            if k in d:
                ke = f'{tag}|band_{name}_fgerr'
                bands.append(dict(name=name, lo=lo, hi=hi, n=int(d[k]['n']), acc=g(k, 'ok'), sel_rate=g(k, 'sel'),
                                  acc_selected=(d[k]['sel_ok'] / d[k]['sel']) if d[k].get('sel') else np.nan,
                                  n_err=int(d[ke]['n']) if ke in d else 0,
                                  err_confident_frac=(d[ke]['sel'] / d[ke]['n']) if ke in d and d[ke]['n'] else np.nan))
        if bands:
            n_err = sum(b['n_err'] for b in bands)
            n_vox = sum(b['n'] for b in bands)
            for b in bands:
                b['share_of_fg_errors'] = b['n_err'] / n_err if n_err else np.nan
                b['share_of_fg_voxels'] = b['n'] / n_vox if n_vox else np.nan
            r['bands'] = bands
            for name in ('bg_near', 'bg_far'):
                k = f'{tag}|{name}'
                if k in d:
                    r[name] = dict(n=int(d[k]['n']), acc=g(k, 'ok'), sel_rate=g(k, 'sel'))
        r['by_gt_class'], r['by_pred_class'] = {}, {}
        for c in range(14):
            k = f'{tag}|gtc{c}'
            if k in d:
                r['by_gt_class'][str(c)] = dict(
                    n=int(d[k]['n']), acc=g(k, 'ok'), sel_rate=g(k, 'sel'), mean_conf=g(k, 'conf'),
                    dice=2 * d[k]['tp'] / (d[k]['n'] + d[k]['npred']) if d[k]['n'] + d[k]['npred'] else np.nan,
                    err_rate=g(k, 'err'), confident_err_share=(d[k]['sel_err'] / d[k]['err']) if d[k]['err'] else np.nan)
            k = f'{tag}|predc{c}'
            if k in d:
                r['by_pred_class'][str(c)] = dict(n=int(d[k]['n']), acc=g(k, 'ok'), sel_rate=g(k, 'sel'))
        out[tag] = r
    return out


def snapshot_stats(model, crops, levels, device, batch=4):
    import torch
    acc = Acc()
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            chunk = crops[i:i + batch]
            x = torch.from_numpy(np.stack([c['img'] for c in chunk])).unsqueeze(1).to(device)
            prob = torch.softmax(model(x), dim=1)
            conf, pred = prob.max(dim=1)
            conf, pred = conf.cpu().numpy(), pred.cpu().numpy().astype(np.uint8)
            for j, c in enumerate(chunk):
                m = c['valid'] & (c['gt'] != 255)
                group_stats(acc, 'all', c['gt'][m], pred[j][m], conf[j][m], levels[i + j][m])
    return finish(acc)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def f4(x):
    return '—' if x is None or not np.isfinite(x) else '%.4f' % x


def pct(x):
    return '—' if x is None or not np.isfinite(x) else '%.1f%%' % (100 * x)


def write_md(out, rows, organs, gt_vol):
    L = ['# 离线置信度分析（EMA teacher，隐藏标注池）', '',
         '> 由 `semi/experiments/confidence_analysis.py` 生成。权重：已完成的 U-gain 参考臂 lu1.0 / lu0.1 的 EMA 快照（3 个 seed）；'
         '输入：与训练相同的弱视图管线（随机裁剪 + 归一化，无几何增广），作用在 10 卷隐藏标注池上；'
         '同一组裁剪用于所有快照。**这是有标注的同域代理池上的诊断，不是对真实 2000 卷无标注池的陈述。**', '',
         '## 1. 选择掩码（τ = 0.95）选中了什么', '',
         '| 臂 | epoch | 体素数 | 总体选择率 | 掩码内准确率 | GT 前景：选择率 / 掩码内准确率 | GT 背景：选择率 / 掩码内准确率 | 伪标签前景：选择率 | 伪标签背景：选择率 |',
         '|---|---:|---:|---:|---:|---|---|---:|---:|']
    for r in rows:
        a, pc, gc = r['st']['all'], r['st']['all']['by_pred_class'], r['st']['all']
        L.append(f"| {r['arm']} | {r['epoch']} | {a['n']} | {pct(a['sel_rate'])} | {pct(a['acc_selected'])} | "
                 f"{pct(gc['gt_fg']['sel_rate'])} / {pct(gc['gt_fg']['acc_selected'])} | "
                 f"{pct(gc['gt_bg']['sel_rate'])} / {pct(gc['gt_bg']['acc_selected'])} | "
                 f"{pct(_fg_pred(pc))} | "
                 f"{pct(pc.get('0', {}).get('sel_rate', np.nan))} |")
    L += ['', '说明："GT 前景 / 背景"按真实类别分组；"伪标签前景 / 背景"按 teacher 的预测类别分组（即选择掩码实际作用于哪些伪标签）。', '',
          '## 2. 校准（置信度 vs 正确率）', '',
          '| 臂 | epoch | ECE（全体） | ECE（GT 前景） | 最大校准误差 | 错误体素的平均置信度 | 错误中置信度 ≥ τ 的比例 | 全部错误中落在掩码内的比例 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        a, e = r['st']['all'], r['st']['all'].get('errors', {})
        L.append(f"| {r['arm']} | {r['epoch']} | {f4(a['ece'])} | {f4(a['ece_fg'])} | {f4(a['max_calibration_err'])} | "
                 f"{f4(e.get('mean_conf'))} | {pct(e.get('confident_frac'))} | {pct(e.get('share_of_errors_that_are_selected'))} |")
    L += ['', '## 3. 错误的位置（GT 前景体素，按到器官边界的距离）', '',
          '| 臂 | epoch | 带 | 前景体素占比 | 准确率 | 选择率 | 掩码内准确率 | 占全部前景错误的比例 |',
          '|---|---:|---|---:|---:|---:|---:|']
    for r in rows:
        for b in r['st']['all'].get('bands', []):
            L.append(f"| {r['arm']} | {r['epoch']} | {b['name']} mm | {pct(b['share_of_fg_voxels'])} | {pct(b['acc'])} | "
                     f"{pct(b['sel_rate'])} | {pct(b['acc_selected'])} | {pct(b['share_of_fg_errors'])} |")
    L += ['', '## 4. 错误的类型', '',
          '| 臂 | epoch | 器官被漏成背景 | 器官被认成另一器官 | 背景被认成器官 | 背景贴边（<2.5 mm）错误率 | 背景远处错误率 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        a, e = r['st']['all'], r['st']['all'].get('errors', {})
        L.append(f"| {r['arm']} | {r['epoch']} | {pct(e.get('err_gtfg_missed'))} | {pct(e.get('err_gtfg_other'))} | "
                 f"{pct(e.get('err_gtbg_organ'))} | {pct(1 - a.get('bg_near', {}).get('acc', np.nan))} | "
                 f"{pct(1 - a.get('bg_far', {}).get('acc', 1))} |")
    L += ['', '## 5. 逐器官：伪标签 Dice、选择率与器官大小（样本裁剪中的 GT 体素数）', '',
          '| 器官 | GT 体素数 | ' + ' | '.join(f"{r['arm']} e{r['epoch']} Dice / 选择率" for r in rows) + ' |',
          '|---|---:|' + '---|' * len(rows)]
    for c in range(1, 14):
        cells = []
        for r in rows:
            g = r['st']['all']['by_gt_class'].get(str(c))
            cells.append(f"{f4(g['dice'])} / {pct(g['sel_rate'])}" if g else '—')
        L.append(f"| {organs[c - 1]} | {gt_vol.get(c, 0)} | " + ' | '.join(cells) + ' |')
    with open(os.path.join(out, 'confidence_analysis.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def _fg_pred(pc):
    """Selection rate of pseudo-label foreground = weighted by predicted class."""
    n = sum(v['n'] for k, v in pc.items() if k != '0')
    return sum(v['n'] * v['sel_rate'] for k, v in pc.items() if k != '0') / n if n else np.nan


def make_figure(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    late = [r for r in rows if r['arm'] == 'U4-R2' and r['epoch'] in (10, 34, 52, 74)]
    ax = axes[0][0]
    for r, c in zip(late, ('#1b9e77', '#d95f02', '#7570b3', 'k')):
        b = [x for x in r['st']['all']['bins'] if x['n'] >= 200]
        ax.plot([x['mean_conf'] for x in b], [x['acc'] for x in b], 'o-', ms=4, lw=1.3, color=c,
                label=f"epoch {r['epoch']} (seed {r['seed']})")
    ax.plot([0.5, 1], [0.5, 1], ls=':', color='gray')
    ax.set_xlabel('confidence'); ax.set_ylabel('voxel accuracy'); ax.set_title('Reliability, λu=1.0 teacher (seed 1026)', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    # ECE vs epoch, mean over seeds
    ax = axes[0][1]
    for arm, c in (('U4-R2', '#d95f02'), ('U4-R1', '#1b9e77')):
        es = sorted({r['epoch'] for r in rows if r['arm'] == arm})
        for key, ls, lab in (('ece', '-', 'all voxels'), ('ece_fg', '--', 'GT foreground')):
            m = [np.mean([r['st']['all'][key] for r in rows if r['arm'] == arm and r['epoch'] == e]) for e in es]
            ax.plot(es, m, ls, color=c, marker='o', ms=3, label=f"{arm} {lab}")
    ax.set_xlabel('epoch'); ax.set_ylabel('ECE'); ax.set_title('Expected calibration error (mean over seeds)', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    # selection rate and accuracy of selected, bg vs fg
    ax = axes[0][2]
    for arm, c in (('U4-R2', '#d95f02'),):
        es = sorted({r['epoch'] for r in rows if r['arm'] == arm})
        for key, ls, lab in (('gt_bg', ':', 'background: selected'), ('gt_fg', '--', 'foreground: selected')):
            ax.plot(es, [np.mean([r['st']['all'][key]['sel_rate'] for r in rows if r['arm'] == arm and r['epoch'] == e])
                         for e in es], ls, color=c, marker='o', ms=3, label=lab)
        for key, m, lab in (('gt_bg', 's', 'background: accuracy inside the mask'),
                            ('gt_fg', '^', 'foreground: accuracy inside the mask')):
            ax.plot(es, [np.mean([r['st']['all'][key]['acc_selected'] for r in rows if r['arm'] == arm and r['epoch'] == e])
                         for e in es], '-', color=c, marker=m, ms=4, lw=1, label=lab)
    ax.axhline(TAU, color='gray', ls=':', lw=1)
    ax.set_xlabel('epoch'); ax.set_ylim(0.5, 1.005); ax.set_title('λu=1.0: τ=0.95 mask (mean over seeds)', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    # error rate vs boundary distance
    ax = axes[1][0]
    for r, c in zip(late, ('#1b9e77', '#d95f02', '#7570b3', 'k')):
        b = r['st']['all']['bands']
        ax.plot([x['name'] for x in b], [1 - x['acc'] for x in b], 'o-', color=c, ms=4, label=f"epoch {r['epoch']}")
    ax.set_yscale('log'); ax.set_xlabel('distance to the organ boundary (mm)')
    ax.set_ylabel('voxel error rate (GT foreground)')
    ax.set_title('Where the pseudo-label errors are (seed 1026)', fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    # per-organ dice vs size at the last epoch, per seed
    ax = axes[1][1]
    last = sorted({r['epoch'] for r in rows if r['arm'] == 'U4-R2'})[-1]
    for r in [x for x in rows if x['arm'] == 'U4-R2' and x['epoch'] == last]:
        organs = AN_organs()
        xs, ys, lab = [], [], []
        for c, g in r['st']['all']['by_gt_class'].items():
            if int(c) > 0:
                xs.append(g['n']); ys.append(g['dice']); lab.append(organs[int(c) - 1])
        ax.scatter(xs, ys, s=22, label=f"seed {r['seed']}")
        for x, y, l in zip(xs, ys, lab):
            if y < 0.93 or x == min(xs):
                ax.annotate(l, (x, y), fontsize=6, xytext=(3, 2), textcoords='offset points')
    ax.set_xscale('log'); ax.set_xlabel('organ size in the sampled crops (GT voxels)')
    ax.set_ylabel('pseudo-label Dice'); ax.set_title(f'λu=1.0 teacher, epoch {last}: organ size vs pseudo-label Dice', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    # confident errors share per organ
    ax = axes[1][2]
    r = [x for x in rows if x['arm'] == 'U4-R2' and x['epoch'] == last and x['seed'] == 1026][0]
    organs = AN_organs()
    cs = [c for c in range(1, 14) if str(c) in r['st']['all']['by_gt_class']]
    ax.bar(range(len(cs)), [r['st']['all']['by_gt_class'][str(c)]['err_rate'] for c in cs], color='#fc9272')
    ax.bar(range(len(cs)), [r['st']['all']['by_gt_class'][str(c)]['err_rate'] *
                            (r['st']['all']['by_gt_class'][str(c)]['confident_err_share'] or 0) for c in cs], color='#a50f15')
    ax.set_xticks(range(len(cs))); ax.set_xticklabels([organs[c - 1][:9] for c in cs], rotation=30, ha='right', fontsize=7)
    ax.set_ylabel('voxel error rate'); ax.set_yscale('log')
    ax.set_title(f'λu=1.0 teacher, epoch {last} (seed 1026): errors per organ;\ndark = with confidence ≥ τ (inside the mask)', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    d = os.path.join(out, 'figures')
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, '13_confidence_calibration.png'), dpi=140, bbox_inches='tight')
    fig.savefig(os.path.join(d, '13_confidence_calibration.pdf'), bbox_inches='tight')


def AN_organs():
    from semi.experiments import analyze_u_mech as AN
    return AN.organs()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--crops', type=int, default=200)
    ap.add_argument('--out', default=A.OUT_DIR)
    ap.add_argument('--mem-gb', type=float, default=3.0, help='hard cap on this process\'s GPU memory')
    ap.add_argument('--seeds', default=','.join(map(str, A.SEEDS)))
    args = ap.parse_args()

    import torch
    from models.model import unet_3D_wtcls
    device = torch.device(args.device)
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(args.mem_gb * (1 << 30) / total, device)
        print(f'[confidence] {device}: {free >> 20} MiB free of {total >> 20}; this process capped at {args.mem_gb} GB')
    crops, spacing, size = make_crops(args.crops)
    print(f'[confidence] {len(crops)} crops of {size}, spacing {spacing}')
    levels = [band_masks(c['gt'], spacing, size) for c in crops]
    gt_vol = organ_volume(crops)
    model = unet_3D_wtcls(in_chns=1, class_num=14).to(device).eval()
    rows = []
    for aid, variant in ARMS:
        for seed in [int(s) for s in args.seeds.split(',')]:
            run_dir = A.prod_run_dir(A.PROD_ROOT, seed, variant)
            for target, snap in zip(TARGET_EPOCHS, pick(run_dir)):
                if snap is None:
                    print(f'[confidence] {variant} seed {seed}: no snapshot near epoch {target}')
                    continue
                epoch, path = snap
                ck = torch.load(path, map_location='cpu', weights_only=False)
                model.load_state_dict(ck['model_ema'])
                st = snapshot_stats(model, crops, levels, device)
                rows.append(dict(arm=aid, variant=variant, seed=seed, target_epoch=target, epoch=epoch,
                                 snapshot=os.path.basename(path), st=st))
                a = st['all']
                print(f"[confidence] {variant} s{seed} ep{epoch}: acc {a['acc']:.4f} sel {a['sel_rate']:.3f} "
                      f"acc|sel {a['acc_selected']:.4f} ECE {a['ece']:.4f} (fg {a['ece_fg']:.4f})")
    os.makedirs(args.out, exist_ok=True)
    doc = dict(what='EMA teacher confidence on the 10-volume hidden-label pool, training weak-view pipeline',
               crops=len(crops), spacing=spacing, tau=TAU, bands=[b[2] for b in BANDS], bins=list(BINS),
               gt_voxels_per_class={str(k): v for k, v in gt_vol.items()}, rows=rows)
    with open(os.path.join(args.out, 'confidence_analysis.json'), 'w') as fh:
        json.dump(doc, fh, indent=1, default=lambda o: float(o))
    organs = AN_organs()
    write_md(args.out, [dict(r, epoch=r['epoch']) for r in rows if r['seed'] == 1026], organs, gt_vol)
    make_figure(args.out, rows)
    # the corrected within-class selection rates, with explicit 1-based labels
    ref = {}
    for variant in ('lu1.0', 'lu0.1'):
        ref[variant] = {}
        for r in rows:
            if r['variant'] != variant:
                continue
            a = r['st']['all']
            ref[variant].setdefault(str(r['seed']), {})[str(r['epoch'])] = {
                **{organs[c - 1]: a['by_gt_class'].get(str(c), {}).get('sel_rate', None) for c in range(1, 14)},
                'background': a['gt_bg']['sel_rate'], 'foreground_all': a['gt_fg']['sel_rate'],
                'foreground_accuracy_inside_mask': a['gt_fg']['acc_selected'],
                'background_accuracy_inside_mask': a['gt_bg']['acc_selected']}
    path = os.path.join(A.REF_DIR, 'selection_rate_within_class.json')
    with open(path, 'w') as fh:
        json.dump(dict(note=('within-GT-class selection rate at tau=0.95 of the EMA teacher on the hidden-label pool, '
                             'training weak-view crops; class ids are 1-based (1 = Liver); produced by '
                             'confidence_analysis.py'), **ref), fh, indent=1)
    print(f'[confidence] wrote {args.out}/confidence_analysis.{{json,md}}, figures/13_confidence_calibration.*, {path}')


if __name__ == '__main__':
    main()

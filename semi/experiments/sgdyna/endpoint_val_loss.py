# Research Task SGDyna, Figure 6 ("validation loss"): cross-entropy of the
# epoch-44 endpoint states of REF and D0-D3 on the validation set.
#
# The training loop validates Dice only (utils/val.py: evaluate_3d frees the
# averaged probability map), so no validation loss was logged for the
# branches. This pass re-runs the SAME sliding-window protocol on the saved
# states (same dataset, val_patch_size, padding and stride rule, softmax
# averaging and the chunked inference helper of evaluate_3d) and keeps the
# probability map to add, per validation volume:
#   dice     the per-class Dice formula of the loop, class by class (its own
#             rule for large volumes). Its mean over the cases is compared
#             with the value the loop logged at epoch 44: that difference is
#             the check that the protocol here is the protocol of the runs.
#   ce_all   mean over all voxels of -log p(true class)
#   ce_fg    the same over the annotated foreground voxels
#   err_all  fraction of voxels whose arg-max is not the true class
# Nothing is trained, selected or tuned here. The validation ground truth is
# read by this evaluator only: a diagnostic made after the branches ended,
# never an update, a selection or a hyper-parameter.
#
# An arm whose endpoint state is not on disk yet is skipped and reported
# (exit code 4 = waiting for checkpoints); what exists is measured and
# written, so a later call only adds what is missing. The module imports no
# torch and touches no GPU while it only has to wait.
import glob
import math
import os

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna.registry import D_TAG

ARMS = ('REF', 'D0', 'D1', 'D2', 'D3')
EPOCH = 44
MODELS = (('student', 'model'), ('ema', 'model_ema'))
CASES_CSV = 'V_val_loss_cases.csv'
SUMMARY_CSV = 'V_val_loss_summary.csv'       # written only when every arm is measured: marks V as finished


def arm_dir(arm):
    return C.REF_DIR if arm == 'REF' else C.ref_dir(f'sg_{C.DATASET}_s{C.SEED}_{arm}_{D_TAG[arm]}')


def endpoint_file(arm):
    """The saved epoch-44 state of one arm (student and EMA weights), or None."""
    if arm == 'REF':
        found = sorted(glob.glob(os.path.join(C.REF_DIR, f'ep{EPOCH}_*.pth')))
        return found[0] if found else None
    path = os.path.join(arm_dir(arm), f'fork_ep{EPOCH}.pth')
    return path if os.path.exists(path) else None


def waiting_for():
    """Arms whose epoch-44 state is not on disk."""
    return [a for a in ARMS if endpoint_file(a) is None]


def logged_dice(arm):
    """Dice the training loop logged at epoch 44, by model (the protocol check)."""
    try:
        v = pd.read_csv(os.path.join(arm_dir(arm), 'validation_curve.csv'))
    except (OSError, ValueError):
        return {}
    v = v[v['epoch'] == EPOCH] if 'epoch' in v else v.iloc[0:0]
    return {str(r['model']): float(r['mdice']) for r in v.to_dict('records') if r['mdice'] == r['mdice']}


def done_pairs(cases_path):
    """((arm, model) pairs measured on every stored case, the stored rows)."""
    if not os.path.exists(cases_path):
        return set(), pd.DataFrame()
    old = pd.read_csv(cases_path)
    if not len(old) or 'arm' not in old:
        return set(), pd.DataFrame()
    n = old.groupby(['arm', 'model'])['case'].nunique()
    top = int(n.max())
    return {k for k, v in n.items() if v == top}, old


def todo_pairs():
    """[(arm, model)] whose state exists and that are not stored yet."""
    have, _ = done_pairs(os.path.join(C.OUT_DIR, 'offline', CASES_CSV))
    return [(a, m) for a in ARMS if endpoint_file(a) is not None for m, _ in MODELS if (a, m) not in have]


def volume_metrics(model, img, mask, nclass, patch):
    """Geometry of utils/val.py evaluate_3d (padding rule, stride rule,
    inference helper, per-class Dice formula), plus the losses of the averaged
    probability map. img [1,1,D,H,W], mask [D,H,W], both on the device."""
    import torch
    import torch.nn.functional as F
    from utils.val import _compute_dice_chunked, _sliding_window_infer

    b, c, d, h, w = img.shape
    pd, ph, pw = patch
    d_pad, h_pad, w_pad = max(0, pd - d), max(0, ph - h), max(0, pw - w)
    add_pad = d_pad > 0 or h_pad > 0 or w_pad > 0
    wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
    hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
    dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
    padding_tuple = (wl_pad, wr_pad, hl_pad, hr_pad, dl_pad, dr_pad)
    if any(padding_tuple):
        img = F.pad(img, padding_tuple, mode='constant', value=0)
        mask = F.pad(mask, padding_tuple, mode='constant', value=0)
    d, h, w = img.shape[2:]

    def starts(n, p):
        num = math.ceil(n / p)
        overlap = (p * num - n) // (num - 1) if num > 1 else 0
        return [min(i * (p - overlap), n - p) for i in range(num)]

    d_starts, h_starts, w_starts = starts(d, pd), starts(h, ph), starts(w, pw)
    with torch.inference_mode():
        score_map, count_map, _ = _sliding_window_infer(
            lambda batch: model(batch), img, d_starts, h_starts, w_starts, (pd, ph, pw), nclass,
            img.device, softmax=True, chunk_hint=2)
        if add_pad:                                  # the same slices as evaluate_3d
            score_map = score_map[:, wl_pad:wl_pad + w, hl_pad:hl_pad + h, dl_pad:dl_pad + d]
            count_map = count_map[wl_pad:wl_pad + w, hl_pad:hl_pad + h, dl_pad:dl_pad + d]
        score_map /= count_map
        del count_map                                   # the loop has no memory cap; this pass has one
        pred = score_map.argmax(dim=0)
        if int(mask.max()) >= nclass:
            raise ValueError(f'label {int(mask.max())} >= nclass {nclass} in a validation volume')
        true = mask.long()
        if pred.shape != true.shape:
            raise ValueError(f'prediction {tuple(pred.shape)} and mask {tuple(true.shape)} differ')
        # the loop's large-volume rule (_compute_dice takes it above 256 Mi elements): the same
        # per-class formula 2 |M & P| / (|M| + |P| + 1e-7) on integer counts, class by class
        dice = _compute_dice_chunked(mask, pred, nclass)
        score_map.clamp_min_(1e-12).log_().neg_()        # in place: -log p of every class and voxel
        ce = score_map.gather(0, true[None])[0]          # the true-class value of every voxel
        fg = true > 0
        wrong = pred != true
        out = dict(dice=float(dice.mean()),
                   ce_all=float(ce.mean()),
                   ce_fg=float(ce[fg].mean()) if bool(fg.any()) else np.nan,
                   err_all=float(wrong.float().mean()),
                   err_fg=float(wrong[fg].float().mean()) if bool(fg.any()) else np.nan,
                   n_vox=int(true.numel()), n_fg=int(fg.sum()),
                   dice_c1_c13=[float(x) for x in dice])
    return out


def validation_volumes(cfg, args):
    """The validation volumes of the training loop (SemiOrgan('val'), every
    case: the loop sets no val_max_cases), kept on the CPU so that every arm
    and model sees the same tensors."""
    from torch.utils.data import DataLoader
    from utils.efficient import SemiOrgan

    cfgc = cfg['cfg']
    ds = SemiOrgan('val', args, cfgc['crop_size'])
    max_cases = int(getattr(args, 'val_max_cases', 0) or 0)
    names = list(ds.name_list)[:max_cases] if max_cases else list(ds.name_list)
    loader = DataLoader(ds, batch_size=1, pin_memory=False, num_workers=0, drop_last=False)
    out = []
    for i, (img, mask) in enumerate(loader):
        if i >= len(names):
            break
        out.append((img, mask.squeeze(0).long(), names[i]))
    return out


def sign_test_p(k, n):
    """Two-sided exact sign test against 50 %: k of n cases on one side, no ties."""
    if not n:
        return np.nan
    k = min(int(k), n - int(k))
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n))


def _join(x, r):
    """Rows of one (arm, model) joined with the reference rows r on the case, for the cases on which the
    reference value exists."""
    p = x.set_index('case').join(r[['dice', 'ce_all', 'ce_fg']], rsuffix='_ref', how='inner')
    return p[p['ce_all_ref'] == p['ce_all_ref']]


def _pair_block(paired, s=''):
    """Statistics of the paired differences (arm minus reference) on the common cases: positive d_ce = a
    higher loss, positive d_dice = a higher Dice; s is put in front of the column names."""
    dd, dc = paired['dice'] - paired['dice_ref'], paired['ce_all'] - paired['ce_all_ref']
    df = (paired['ce_fg'] - paired['ce_fg_ref']).dropna()
    return {s + k: v for k, v in dict(
        n_paired=int(len(paired)), d_dice_mean=float(dd.mean()), d_dice_sd=float(dd.std(ddof=1)),
        n_cases_dice_higher=int((dd > 0).sum()), n_cases_dice_lower=int((dd < 0).sum()),
        d_ce_all_mean=float(dc.mean()), d_ce_all_sd=float(dc.std(ddof=1)),
        d_ce_all_median=float(dc.median()), d_dice_median=float(dd.median()),
        n_cases_ce_lower=int((dc < 0).sum()), n_cases_ce_higher=int((dc > 0).sum()),
        sign_test_p_ce=sign_test_p(int((dc > 0).sum()), int((dc != 0).sum())),
        sign_test_p_dice=sign_test_p(int((dd > 0).sum()), int((dd != 0).sum())),
        d_ce_fg_mean=float(df.mean()) if len(df) else np.nan,
        n_cases_ce_fg_lower=int((df < 0).sum())).items()}


# the interpretation table of the task sheet (10.13) compares the branches with the natural anchor D0
# and with each other, not only with REF
PAIRS = (('D1', 'D0'), ('D2', 'D0'), ('D3', 'D0'), ('D2', 'D1'), ('D3', 'D2'), ('D3', 'D1'))


def paired(cases):
    """Long table of the paired differences between the measured states on the same validation cases,
    one row per (arm a, arm b, model), a minus b: the pairs of PAIRS and every arm against REF."""
    if not len(cases):
        return pd.DataFrame()
    have = set(zip(cases['arm'], cases['model']))
    idx = cases.set_index(['arm', 'model', 'case']).sort_index()
    rows = []
    for a, b in list(PAIRS) + [(k, 'REF') for k in ARMS if k != 'REF']:
        for model, _ in MODELS:
            if (a, model) not in have or (b, model) not in have:
                continue
            p = _join(idx.loc[(a, model)].reset_index(), idx.loc[(b, model)])
            if len(p):
                rows.append(dict(arm_a=a, arm_b=b, model=model, **_pair_block(p)))
    return pd.DataFrame(rows)


def summarize(cases):
    """Mean over the validation cases by arm and model; for a branch, the
    paired difference against REF on the same cases (positive d_ce = a higher
    loss than REF, positive d_dice = a higher Dice than REF); for D1-D3 also
    the paired difference against the natural anchor D0 (columns d0_*)."""
    rows = []
    ref = cases[cases['arm'] == 'REF'].set_index(['model', 'case']) if len(cases) else None
    d0 = cases[cases['arm'] == 'D0'].set_index(['model', 'case']) if len(cases) else None
    for (arm, model), x in (cases.groupby(['arm', 'model']) if len(cases) else []):
        lg = logged_dice(arm).get(model, np.nan)
        row = dict(arm=arm, model=model, epoch=EPOCH, n_cases=int(len(x)),
                   dice_mean=float(x['dice'].mean()), ce_all_mean=float(x['ce_all'].mean()),
                   ce_fg_mean=float(x['ce_fg'].mean()), err_all_mean=float(x['err_all'].mean()),
                   logged_dice=lg, dice_minus_logged=float(x['dice'].mean()) - lg if lg == lg else np.nan)
        for base, skip, s in ((ref, ('REF',), ''), (d0, ('D0', 'REF'), 'd0_')):
            if arm in skip or base is None or model not in base.index.get_level_values(0):
                continue
            p = _join(x, base.loc[model])
            if len(p):
                row.update(_pair_block(p, s))
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    """Measures what can be measured; returns the arms still waited for."""
    todo = todo_pairs()
    missing = waiting_for()
    if not todo and missing:
        return missing
    import torch
    from semi.experiments import umech_v2_probe as P
    from semi.experiments.sgdyna import offline_common as O

    cfg, args = O.ref_config()
    cfgc = cfg['cfg']
    nclass, patch = int(cfgc['nclass']), list(cfgc['val_patch_size'])
    cases_path = os.path.join(O.OFFLINE_DIR, CASES_CSV)
    _, old = done_pairs(cases_path)
    rows = [r for r in old.to_dict('records')] if len(old) else []
    volumes = validation_volumes(cfg, args)
    O.log(f'V: {len(volumes)} validation volumes, patch {patch}, nclass {nclass}; to measure '
          f'{todo}; endpoint state missing for {missing}')
    for arm in ARMS:
        path = endpoint_file(arm)
        if path is None or not any(a == arm for a, _ in todo):
            continue
        ck = torch.load(path, map_location='cpu', weights_only=False)
        for model_name, key in MODELS:
            if (arm, model_name) not in todo:
                continue
            model = P.load_model(ck[key], nclass)
            model.eval()
            for img, mask, name in volumes:
                met = volume_metrics(model, img.cuda(), mask.cuda(), nclass, patch)
                per_class = met.pop('dice_c1_c13')
                rows.append(dict(arm=arm, model=model_name, epoch=EPOCH, case=name, checkpoint=path, **met,
                                 **{f'dice_c{k + 1}': v for k, v in enumerate(per_class)}))
            del model
            torch.cuda.empty_cache()
            O.write_csv(pd.DataFrame(rows), cases_path)          # saved after every arm and model
            O.log(f'V: {arm} {model_name} measured on {len(volumes)} cases')
        del ck
    summary = summarize(pd.DataFrame(rows))
    missing = waiting_for()
    if missing:
        # a provisional name: the final file is what tells the registry that V is complete
        O.write_csv(summary, os.path.join(O.OFFLINE_DIR, '_V_val_loss_summary_partial.csv'))
        O.log(f'V: waiting for the epoch-44 state of {missing}; the summary is provisional')
    else:
        O.write_csv(summary, os.path.join(O.OFFLINE_DIR, SUMMARY_CSV))
        O.log(f'V: wrote {SUMMARY_CSV} ({len(summary)} rows)')
    return missing


def main():
    return 4 if run() else 0

# Statistics helpers (numpy-only; no scipy dependency so the repo's env 'new'
# plus stock numpy suffices). Used by the probe entries and the offline
# analysis tools. All functions tolerate NaN inputs by pairwise deletion.
import numpy as np


def _clean(*arrays):
    arrs = [np.asarray(a, dtype=float) for a in arrays]
    mask = np.ones(arrs[0].shape, dtype=bool)
    for a in arrs:
        mask &= np.isfinite(a)
    return [a[mask] for a in arrs], int(mask.sum())


def _rankdata(x):
    """Average ranks (ties share the mean rank) — scipy.stats.rankdata parity."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def pearson(x, y):
    (xc, yc), n = _clean(x, y)
    if n < 2:
        return float('nan')
    xc = xc - xc.mean()
    yc = yc - yc.mean()
    denom = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    if denom == 0:
        return float('nan')
    return float((xc * yc).sum() / denom)


def spearman(x, y):
    (xc, yc), n = _clean(x, y)
    if n < 3:
        return float('nan')
    return pearson(_rankdata(xc), _rankdata(yc))


def auroc(scores, labels):
    """Rank-based AUROC (Mann-Whitney U / (n_pos * n_neg))."""
    (sc, lb), n = _clean(scores, labels)
    if n < 2:
        return float('nan')
    pos = lb > 0.5
    neg = ~pos
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = _rankdata(sc)
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def paired_bootstrap_ci(diffs, n_boot=2000, ci=0.95, seed=0):
    """Bootstrap CI for the MEAN of paired differences."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo = float(np.quantile(means, (1 - ci) / 2))
    hi = float(np.quantile(means, 1 - (1 - ci) / 2))
    return float(d.mean()), lo, hi


def interaction_estimands(dice_by_branch):
    """Phase-2 estimands from a 2x2 probe.

    dice_by_branch: {'00': D(L-off,U-off), '01': D(L-off,U-on),
                     '10': D(L-on,U-off), '11': D(L-on,U-on)}
      (L-on means GT supervision PRESENT; the probe's L_positive=off branch
       deletes the target class's GT-positive loss positions.)

    Returns G_L, G_U, interaction, mask_advantage, maintenance_gain with the
    task-book definitions:
      G_L      = D10 - D00   (labelled marginal at U-off)
      G_U      = D01 - D00   (unlabeled marginal at L-off)
      Interact = D11 - D10 - D01 + D00
      MaskAdvantage  = D(L-off, U-on) - D(L-on, U-on) = D01 - D11
      MaintenanceGain= D(L-off, U-on) - D(L-off, U-off) = D01 - D00
    """
    d = {k: float(v) for k, v in dice_by_branch.items() if np.isfinite(float(v))}
    if len(d) != 4:
        missing = {'00', '01', '10', '11'} - set(d)
        return {'status': 'INCOMPLETE', 'missing_branches': sorted(missing)}
    g_l = d['10'] - d['00']
    g_u = d['01'] - d['00']
    inter = d['11'] - d['10'] - d['01'] + d['00']
    mask_adv = d['01'] - d['11']
    maint = d['01'] - d['00']
    return {
        'status': 'OK',
        'D00': d['00'], 'D01': d['01'], 'D10': d['10'], 'D11': d['11'],
        'G_L': g_l, 'G_U': g_u, 'interaction': inter,
        'mask_advantage': mask_adv,
        'maintenance_gain': maint,
        'interpretation_note': (
            'finite-step training utility under the current pseudo-label '
            'process; NOT an upper bound on semantic capability'),
    }


def forgetting(dice_t0, dice_tH):
    """Forgetting = max(0, D(t0) - D(t0+H))."""
    a, b = float(dice_t0), float(dice_tH)
    if not (np.isfinite(a) and np.isfinite(b)):
        return float('nan')
    return max(0.0, a - b)


def stratified_correlation(df, x_col, y_col, strata_col, corr=spearman):
    """Per-stratum correlation. df: dict of columns (equal length)."""
    strata = np.asarray(df[strata_col])
    ux = sorted(set(strata.tolist()))
    out = {}
    for s in ux:
        m = strata == s
        out[str(s)] = corr(np.asarray(df[x_col])[m], np.asarray(df[y_col])[m])
    return out

# Phase-1 mask builders: every builder returns (voxel_weight, info).
#
# ``voxel_weight`` is a float tensor shaped like ``target`` with values in [0, 1]:
#   1.0 = fully supervised voxel, 0.0 = weaned (GT removed), fractional = soft.
# The supervised loss adapter multiplies this weight into CE and Dice (see
# supervised_loss_adapter.weighted_supervised_loss); weight==1 on all valid
# voxels reproduces the unmasked TMV2 loss exactly, and a binary weight equal
# to TMV2's ``labeled_valid_mask`` reproduces ``masked_supervised_loss`` exactly
# (both properties are unit-tested in tests/test_loss_equivalence.py).
#
# Budget bookkeeping: ``info['removed_per_class']`` counts weaned GT voxels per
# foreground class, ``info['valid_gt_per_class']`` counts available GT voxels,
# and ``info['budget_mismatch_per_class']`` records voxels that could not be
# removed because the class ran out of candidates (replay honesty requirement).
import torch

from . import tmv2

# Mask modes whose removal schedule can serve as a budget reference for the
# random controls. NOTE: `all_mastered` removes ALL GT voxels of a mastered
# class, so a per-class-count-matched random control is degenerate (identical
# to the original mask); see assert_non_degenerate_reference().
REFERENCE_ELIGIBLE_MODES = {'all_mastered', 'high_conf_mastered'}


def valid_gt_per_class(target, nclass, ignore_index=255):
    """Count valid GT voxels per class (index 0 = background)."""
    target = target.long()
    valid = target != ignore_index
    counts = {}
    for cid in range(nclass):
        counts[cid] = int((valid & (target == cid)).sum().item())
    return counts


def _random_subset_indices(candidate_mask, count, generator=None):
    """Indices (flattened, on the mask's device) of `count` uniformly random
    True positions. Permutation happens on CPU with an optional torch.Generator
    so GPU global RNG state is never disturbed."""
    flat = candidate_mask.reshape(-1)
    cand = torch.nonzero(flat, as_tuple=False).flatten()
    count = int(min(count, cand.numel()))
    if count <= 0:
        return cand[:0], int(cand.numel())
    perm = torch.randperm(cand.numel(), generator=generator)
    chosen = cand[perm[:count].to(cand.device)]
    return chosen, int(cand.numel())


def mask_weight_nomask(target, nclass, ignore_index=255):
    """No intervention: weight 1 everywhere (loss adapter re-applies validity)."""
    weight = torch.ones_like(target, dtype=torch.float32)
    info = {
        'mode': 'nomask',
        'removed_per_class': {c: 0 for c in range(nclass)},
        'valid_gt_per_class': valid_gt_per_class(target, nclass, ignore_index),
        'budget_mismatch_per_class': {},
        'disabled_voxels': 0,
    }
    return weight, info


def mask_weight_tm2(target, mastered_classes, teacher_confidence, teacher_prediction,
                    mode, confidence_threshold, nclass, ignore_index=255):
    """Exact TMV2 hard mask (delegates to tmv2.build_labeled_valid_mask),
    converted to the weight-map representation."""
    labeled_valid, tmv2_info = tmv2.build_labeled_valid_mask(
        target, mastered_classes, teacher_confidence, teacher_prediction,
        mode, confidence_threshold, ignore_index=ignore_index)
    weight = labeled_valid.float()
    removed = _per_class_removed(target, labeled_valid, nclass, ignore_index)
    info = dict(tmv2_info)
    info.update({
        'mode': f'tm2:{mode}',
        'removed_per_class': removed,
        'valid_gt_per_class': valid_gt_per_class(target, nclass, ignore_index),
        'budget_mismatch_per_class': {},
    })
    return weight, info


def _per_class_removed(target, labeled_valid, nclass, ignore_index=255):
    target = target.long()
    valid = (target != ignore_index) & ~labeled_valid.bool()
    removed = {}
    for cid in range(1, nclass):
        removed[cid] = int((valid & (target == cid)).sum().item())
    removed[0] = 0
    return removed


def mask_weight_random_global(target, budget_voxels, nclass, scope='gt_foreground',
                              generator=None, ignore_index=255):
    """Delete exactly `budget_voxels` voxels chosen uniformly at random.

    scope='gt_foreground' (default): candidates are valid GT voxels of ANY
    foreground class (tests whether *which class* loses supervision matters).
    scope='any_valid': candidates are all valid voxels incl. background
    (additionally tests whether losing GT-positive voxels vs arbitrary voxels
    matters); background deletion is still disallowed by default because the
    TMV2 contract never weans background — pass scope='any_valid' explicitly
    to include it and the report must flag the contract deviation.
    """
    if budget_voxels is None:
        raise ValueError('random_global_budget requires an integer budget')
    target = target.long()
    valid = target != ignore_index
    if scope == 'gt_foreground':
        candidates = valid & (target > 0)
    elif scope == 'any_valid':
        candidates = valid
    else:
        raise ValueError(f'unknown random budget scope: {scope}')

    weight = torch.ones_like(target, dtype=torch.float32)
    chosen, available = _random_subset_indices(candidates, budget_voxels, generator)
    if chosen.numel():
        flat = weight.reshape(-1)
        flat[chosen] = 0.0

    removed = valid_gt_per_class(target, nclass, ignore_index)
    removed_now = {c: 0 for c in range(nclass)}
    if chosen.numel():
        chosen_classes = target.reshape(-1)[chosen]
        for cid in range(nclass):
            removed_now[cid] = int((chosen_classes == cid).sum().item())
    mismatch = {}
    if int(budget_voxels) > available:
        mismatch['global'] = int(budget_voxels) - available
    info = {
        'mode': f'random_global_budget:{scope}',
        'removed_per_class': removed_now,
        'valid_gt_per_class': removed,
        'budget_mismatch_per_class': mismatch,
        'budget_requested': int(budget_voxels),
        'budget_available': available,
        'budget_removed': int(chosen.numel()),
        'disabled_voxels': int(chosen.numel()),
    }
    return weight, info


def mask_weight_random_per_class(target, class_budgets, nclass, generator=None,
                                 ignore_index=255):
    """Per-class budget-matched random deletion: for every foreground class c
    remove exactly ``class_budgets[c]`` of its GT voxels chosen uniformly at
    random inside the class (partial-voxel-masking control, reference must be
    a *partial* mask mode such as high_conf_mastered — see
    assert_non_degenerate_reference)."""
    target = target.long()
    valid = target != ignore_index
    weight = torch.ones_like(target, dtype=torch.float32)
    flat = weight.reshape(-1)
    removed_now = {c: 0 for c in range(nclass)}
    mismatch = {}
    for cid, budget in sorted((class_budgets or {}).items()):
        cid = int(cid)
        budget = int(budget)
        if cid <= 0:
            if budget > 0:
                raise ValueError('background (class 0) must never be weaned')
            continue
        candidates = valid & (target == cid)
        chosen, available = _random_subset_indices(candidates, budget, generator)
        if chosen.numel():
            flat[chosen] = 0.0
        removed_now[cid] = int(chosen.numel())
        if budget > available:
            mismatch[str(cid)] = budget - available
    info = {
        'mode': 'random_class_budget',
        'removed_per_class': removed_now,
        'valid_gt_per_class': valid_gt_per_class(target, nclass, ignore_index),
        'budget_mismatch_per_class': mismatch,
        'disabled_voxels': int(sum(removed_now.values())),
    }
    return weight, info


def _allocate_total_across_classes(available, total, generator=None):
    """Random allocation of `total` deletion units across classes with per-class
    caps: per round draw `min(remaining, 4096)` class picks (multinomial with
    replacement), bin them, clamp to caps, redistribute the residual."""
    keys = list(available)
    alloc = {c: 0 for c in keys}
    remaining = int(total)
    for _ in range(10):
        if remaining <= 0:
            break
        caps = [max(available[c] - alloc[c], 0) for c in keys]
        if sum(caps) <= 0:
            break
        probs = torch.tensor(caps, dtype=torch.float)
        probs = probs / probs.sum()
        n_draw = min(remaining, 4096)
        draw = torch.multinomial(probs, n_draw, replacement=True, generator=generator)
        counts = torch.bincount(draw, minlength=len(keys)).tolist()
        progressed = False
        for i, c in enumerate(keys):
            take = min(counts[i], caps[i])
            if take > 0:
                alloc[c] += take
                remaining -= take
                progressed = True
        if not progressed:
            break
    return alloc, remaining


def mask_weight_temporal_shuffle(target, total_budget, nclass, generator=None,
                                 ignore_index=255):
    """Match this step's TOTAL deletion budget but re-allocate it at random
    across the GT-present foreground classes (tests whether the timing/class
    allocation of the trigger schedule matters; the harness may additionally
    time-shuffle the budget sequence across a window before calling this)."""
    if total_budget is None or total_budget <= 0:
        return mask_weight_nomask(target, nclass, ignore_index)

    target = target.long()
    valid = target != ignore_index
    available = {}
    for c in range(1, nclass):
        n = int((valid & (target == c)).sum().item())
        if n > 0:
            available[c] = n
    weight = torch.ones_like(target, dtype=torch.float32)
    alloc, residual = _allocate_total_across_classes(available, total_budget, generator)
    for cid, count in alloc.items():
        if count <= 0:
            continue
        candidates = valid & (target == cid)
        chosen, _avail = _random_subset_indices(candidates, count, generator)
        if chosen.numel():
            flat = weight.reshape(-1)
            flat[chosen] = 0.0
    mismatch = {}
    if residual > 0:
        mismatch['global'] = residual  # budget exceeding all availability
    info = {
        'mode': 'random_temporal_budget',
        'removed_per_class': {c: int(v) for c, v in alloc.items()}
        | {c: 0 for c in range(nclass) if c not in alloc},
        'valid_gt_per_class': valid_gt_per_class(target, nclass, ignore_index),
        'budget_mismatch_per_class': mismatch,
        'budget_requested': int(total_budget),
        'budget_removed': int(sum(alloc.values())),
        'disabled_voxels': int(sum(alloc.values())),
    }
    return weight, info


def class_wean_fraction_from_recall(ema_recall, fn='linear', lo=0.85, hi=0.95,
                                    nclass=None, background_value=0.0):
    """Continuous class-level weaning fraction w_c = g(EMA recall) in [0, 1].

    linear:   w_c = clip((R_c - lo) / (hi - lo), 0, 1)  — R<=lo -> 0 (no wean),
              R>=hi -> 1 (fully weaned, identical to all_mastered for that class).
    sigmoid:  w_c = 1 / (1 + exp(-k*(R_c - mid)), k=10/(hi-lo), mid=(lo+hi)/2,
              clipped to [0,1].

    w_c == 0 for every class reproduces the nomask control exactly (tested).
    Background is pinned to `background_value` (0 by default: never weaned).
    """
    if nclass is not None and len(ema_recall) < nclass:
        raise ValueError('ema_recall shorter than nclass')
    r = torch.as_tensor(ema_recall, dtype=torch.float64).clamp(0.0, 1.0)
    if fn == 'linear':
        if not hi > lo:
            raise ValueError(f'continuous weight requires hi>lo, got lo={lo} hi={hi}')
        w = (r - float(lo)) / (float(hi) - float(lo))
    elif fn == 'sigmoid':
        span = max(float(hi) - float(lo), 1e-6)
        k = 10.0 / span
        mid = 0.5 * (float(lo) + float(hi))
        w = 1.0 / (1.0 + torch.exp(-k * (r - mid)))
    else:
        raise ValueError(f'unknown continuous weight fn: {fn}')
    w = w.clamp(0.0, 1.0)
    w[0] = float(background_value)
    return w


def mask_weight_from_class_wean(target, wean_fraction_per_class, nclass,
                                ignore_index=255):
    """Voxel weight = 1 - wean_fraction[target] on valid foreground voxels.

    With binary wean fractions this equals the TMV2 hard mask; with w_c in
    (0,1) it is the soft routing used by continuous_recall_weight."""
    wean = torch.as_tensor(wean_fraction_per_class, dtype=torch.float32)
    if wean.numel() < nclass:
        raise ValueError('wean_fraction_per_class shorter than nclass')
    target = target.long()
    valid = target != ignore_index
    safe_target = target.clamp(min=0, max=nclass - 1)
    weight = 1.0 - wean.to(target.device)[safe_target]
    weight = weight * valid.to(torch.float32)
    # bookkeeping: effective removed mass per class
    removed_mass = {}
    for cid in range(1, nclass):
        gt = (valid & (target == cid)).float()
        removed_mass[cid] = float((gt * (1.0 - weight)).sum().item())
    removed_mass[0] = 0.0
    info = {
        'mode': 'continuous_class_weight',
        'removed_per_class': {c: int(v) for c, v in removed_mass.items()},
        'removed_mass_per_class': removed_mass,
        'valid_gt_per_class': valid_gt_per_class(target, nclass, ignore_index),
        'budget_mismatch_per_class': {},
        'mean_wean_fraction_fg': float(
            wean[1:nclass].mean().item()) if nclass > 1 else 0.0,
    }
    return weight, info


def assert_non_degenerate_reference(reference_mode, allow_degenerate=False):
    """`all_mastered` deletes a mastered class's ENTIRE GT voxel set, so a
    per-class-count-matched random control removes exactly the same voxels and
    is NOT independent evidence (task book §3). Refuse unless explicitly
    allowed for diagnostic purposes."""
    if reference_mode == 'all_mastered' and not allow_degenerate:
        raise ValueError(
            '[masks] random_class_budget against reference mode all_mastered is '
            'degenerate (class-internal budget == full class GT => random mask '
            'identical to the original). Use the high_conf_mastered reference or '
            'pass --allow_degenerate_class_budget to acknowledge.')


def reference_schedule_entry(iter_num, epoch, mode, removed_per_class,
                             valid_gt_per_class, extra=None):
    """One mask_schedule.jsonl record for budget replay by control branches."""
    entry = {
        'iter': int(iter_num),
        'epoch': int(epoch),
        'mode': mode,
        'removed_per_class': {str(c): int(v) for c, v in removed_per_class.items() if v},
        'total_removed': int(sum(removed_per_class.values())),
        'valid_gt_per_class': {str(c): int(v) for c, v in valid_gt_per_class.items()},
    }
    if extra:
        entry.update(extra)
    return entry


class ReferenceSchedulePlayer:
    """Replay a recorded mask schedule (mask_schedule.jsonl from a reference
    run). `record_every`>1 in the reference marks replay as approximate;
    between recorded steps the last record is held (strict_matched=False)."""

    def __init__(self, entries, record_every=1):
        self.by_iter = {}
        for e in entries:
            self.by_iter[int(e['iter'])] = e
        self.iters = sorted(self.by_iter)
        self.record_every = int(record_every)
        self.strict_matched = self.record_every <= 1
        self._cursor = 0

    @classmethod
    def load(cls, path):
        import json
        entries, record_every = [], 1
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                entries.append(e)
                record_every = max(record_every, int(e.get('record_every', 1)))
        return cls(entries, record_every)

    def at(self, iter_num):
        """Latest recorded entry at or before iter_num (None before first)."""
        while self._cursor + 1 < len(self.iters) and self.iters[self._cursor + 1] <= iter_num:
            self._cursor += 1
        if not self.iters or self.iters[0] > iter_num:
            return None
        return self.by_iter[self.iters[self._cursor]]

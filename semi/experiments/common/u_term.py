# Unsupervised-term (U) interventions and diagnostics as PURE functions.
#
# Everything here operates on tensors / python scalars and has NO access to the
# training loop. train_core.py reaches it only through ResearchHarness hooks
# whose defaults reproduce TMV2's U term exactly, so a study arm and its
# reference arm differ in exactly ONE knob.
#
# Canonical U term (semi/TriggerMatchV2.py / FixMatch):
#     teacher logits = EMA(img_w)                     -> softmax -> (conf, pseudo)
#     selected       = (conf >= tau) & valid_u         (binary gate)
#     loss_u         = sum(CE(student(img_s), pseudo) * selected) / sum(valid_u)
#     loss           = loss_l + loss_u * lambda_u
#
# The five levers studied here map onto that expression one-to-one:
#     lambda_u(t)   -> lambda_u_at()          (dose, timing)
#     selected      -> select_weights()       (threshold, class / voxel routing)
#     denominator   -> normalize_u()
#     teacher       -> UGainHarness.u_teacher_forward
#     pseudo        -> transform_targets()
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

SELECT_MODES = ('binary', 'gaussian', 'linear')
CLASS_MODES = ('all', 'only', 'exclude', 'non_mastered', 'mastered')
BOUNDARY_MODES = ('all', 'erode', 'boundary_only')
BALANCE_MODES = ('none', 'inverse_frequency', 'inverse_frequency_fg')
NORM_MODES = ('valid', 'selected')
TARGET_MODES = ('teacher', 'permute_batch', 'spatial_roll', 'gt')
TEACHER_MODES = ('ema', 'student', 'frozen')
STUDENT_VIEWS = ('strong', 'weak')
SCHEDULES = ('constant', 'switch_down', 'switch_up', 'window', 'linear_ramp')


# ---------------------------------------------------------------------------
# Spec: one validated, loggable description of a study arm
# ---------------------------------------------------------------------------

@dataclass
class UTermSpec:
    # selection (numerator weights)
    select_mode: str = 'binary'
    tau: float = None            # None -> cfg['conf_thresh'] at resolve time
    sigma: float = 0.1
    boundary_mode: str = 'all'
    boundary_radius: int = 1
    class_mode: str = 'all'
    class_ids: tuple = ()        # resolved FOREGROUND class ids (only / exclude)
    balance: str = 'none'
    keep_frac: float = 1.0
    # denominator
    norm: str = 'valid'
    # lambda_u schedule
    schedule: str = 'constant'
    schedule_hi: float = None
    schedule_bounds: tuple = ()
    # teacher / targets / student view
    teacher: str = 'ema'
    freeze_epoch: int = 0
    targets: str = 'teacher'
    student_view: str = 'strong'
    forward_min_weight: float = -1.0   # skip the U forward when lambda < this

    @classmethod
    def from_args(cls, args, cfg, class_id_of=None):
        """Build from parsed CLI args. `class_id_of(name) -> id` resolves
        --u_class_names; unknown names are a hard error (never silently dropped)."""
        names = [n.strip() for n in
                 (getattr(args, 'u_class_names', '') or '').split(',') if n.strip()]
        ids = tuple(sorted({int(class_id_of(n)) for n in names})) if names else ()
        bounds = parse_bounds(getattr(args, 'u_schedule_bounds', '') or '')
        return cls(
            select_mode=args.u_select_mode,
            tau=None if args.u_conf_thresh is None else float(args.u_conf_thresh),
            sigma=float(args.u_select_sigma),
            boundary_mode=args.u_boundary_mode,
            boundary_radius=int(args.u_boundary_radius),
            class_mode=args.u_class_mode,
            class_ids=ids,
            balance=args.u_balance,
            keep_frac=float(args.u_keep_frac),
            norm=args.u_norm,
            schedule=args.loss_u_schedule,
            schedule_hi=(None if args.u_schedule_hi is None
                         else float(args.u_schedule_hi)),
            schedule_bounds=bounds,
            teacher=args.u_teacher,
            freeze_epoch=int(args.u_freeze_epoch),
            targets=args.u_targets,
            student_view=args.u_student_view,
            forward_min_weight=float(args.u_forward_min_weight),
        )

    def validate(self):
        v = self
        _in(v.select_mode, SELECT_MODES, 'u_select_mode')
        _in(v.boundary_mode, BOUNDARY_MODES, 'u_boundary_mode')
        _in(v.class_mode, CLASS_MODES, 'u_class_mode')
        _in(v.balance, BALANCE_MODES, 'u_balance')
        _in(v.norm, NORM_MODES, 'u_norm')
        _in(v.schedule, SCHEDULES, 'loss_u_schedule')
        _in(v.teacher, TEACHER_MODES, 'u_teacher')
        _in(v.targets, TARGET_MODES, 'u_targets')
        _in(v.student_view, STUDENT_VIEWS, 'u_student_view')
        if v.tau is not None and not 0.0 < v.tau <= 1.0:
            raise ValueError(f'u_conf_thresh must be in (0, 1], got {v.tau}')
        if not v.sigma > 0:
            raise ValueError(f'u_select_sigma must be > 0, got {v.sigma}')
        if v.boundary_radius < 1:
            raise ValueError(f'u_boundary_radius must be >= 1, got {v.boundary_radius}')
        if v.class_mode in ('only', 'exclude') and not v.class_ids:
            raise ValueError(f'u_class_mode={v.class_mode!r} needs --u_class_names')
        if v.class_ids and any(c < 1 for c in v.class_ids):
            raise ValueError(f'class ids must be foreground (>= 1), got {v.class_ids}')
        if not 0.0 < v.keep_frac <= 1.0:
            raise ValueError(f'u_keep_frac must be in (0, 1], got {v.keep_frac}')
        a, b = (v.schedule_bounds + (None, None))[:2]
        if v.schedule == 'constant':
            if v.schedule_hi is not None or v.schedule_bounds:
                raise ValueError('constant schedule takes no --u_schedule_hi / bounds')
        else:
            if v.schedule_hi is None:
                raise ValueError(f'loss_u_schedule={v.schedule!r} needs --u_schedule_hi')
            if v.schedule_hi < 0:
                raise ValueError(f'u_schedule_hi must be >= 0, got {v.schedule_hi}')
            if a is None:
                raise ValueError(f'loss_u_schedule={v.schedule!r} needs --u_schedule_bounds')
            if v.schedule in ('window', 'linear_ramp') and (b is None or not a < b):
                raise ValueError(f'{v.schedule} needs bounds "a:b" with a < b, '
                                 f'got {v.schedule_bounds}')
        if v.teacher == 'frozen' and v.freeze_epoch < 0:
            raise ValueError('u_freeze_epoch must be >= 0')
        return self

    def describe(self):
        return {
            'select_mode': self.select_mode, 'tau': self.tau, 'sigma': self.sigma,
            'boundary_mode': self.boundary_mode,
            'boundary_radius': self.boundary_radius,
            'class_mode': self.class_mode, 'class_ids': list(self.class_ids),
            'balance': self.balance, 'keep_frac': self.keep_frac,
            'norm': self.norm, 'schedule': self.schedule,
            'schedule_hi': self.schedule_hi,
            'schedule_bounds': list(self.schedule_bounds),
            'teacher': self.teacher, 'freeze_epoch': self.freeze_epoch,
            'targets': self.targets, 'student_view': self.student_view,
            'forward_min_weight': self.forward_min_weight,
        }


def _in(value, allowed, name):
    if value not in allowed:
        raise ValueError(f'{name}={value!r} not in {allowed}')


def parse_bounds(text):
    """'0.3' -> (0.3,);  '0.1:0.3' -> (0.1, 0.3). Fractions of training in [0, 1]."""
    text = (text or '').strip()
    if not text:
        return ()
    parts = [p for p in text.replace(',', ':').split(':') if p != '']
    if len(parts) > 2:
        raise ValueError(f'u_schedule_bounds={text!r}: expected "a" or "a:b"')
    vals = tuple(float(p) for p in parts)
    if any(not 0.0 <= x <= 1.0 for x in vals):
        raise ValueError(f'u_schedule_bounds={text!r}: fractions must be in [0, 1]')
    if len(vals) == 2 and not vals[0] < vals[1]:
        raise ValueError(f'u_schedule_bounds={text!r}: need a < b')
    return vals


# ---------------------------------------------------------------------------
# lambda_u(t)
# ---------------------------------------------------------------------------

def lambda_u_at(progress, schedule='constant', lo=1.0, hi=None, bounds=()):
    """Effective lambda_u at training progress in [0, 1).

    constant      -> lo
    switch_down   -> hi before bounds[0], lo after
    switch_up     -> lo before bounds[0], hi after
    window        -> hi inside [a, b), lo outside
    linear_ramp   -> lo -> hi linearly over [a, b], flat outside
    """
    p = float(progress)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f'progress must be in [0, 1], got {p}')
    lo = float(lo)
    if schedule == 'constant':
        return lo
    if hi is None or not bounds:
        raise ValueError(f'schedule {schedule!r} needs hi and bounds')
    hi = float(hi)
    if schedule == 'switch_down':
        return hi if p < bounds[0] else lo
    if schedule == 'switch_up':
        return lo if p < bounds[0] else hi
    if schedule == 'window':
        return hi if bounds[0] <= p < bounds[1] else lo
    if schedule == 'linear_ramp':
        a, b = bounds
        return lo + (hi - lo) * min(max((p - a) / (b - a), 0.0), 1.0)
    raise ValueError(f'unknown schedule {schedule!r}')


# ---------------------------------------------------------------------------
# Selection weights (the numerator of the U loss)
# ---------------------------------------------------------------------------

def conf_gate(conf, mode='binary', tau=0.95, sigma=0.1):
    """Per-voxel confidence weight in [0, 1], BEFORE the validity mask.

    binary   : 1 if conf >= tau else 0                 (FixMatch / TMV2)
    gaussian : 1 above tau, exp(-(tau-conf)^2 / 2s^2) below (SoftMatch-like tail)
    linear   : 1 above tau, linear ramp from tau-sigma to tau
    """
    if mode == 'binary':
        return (conf >= tau).to(conf.dtype)
    if mode == 'gaussian':
        deficit = (float(tau) - conf).clamp_min(0.0)
        return torch.exp(-deficit.pow(2) / (2.0 * float(sigma) ** 2))
    if mode == 'linear':
        return ((conf - (float(tau) - float(sigma))) / float(sigma)).clamp(0.0, 1.0)
    raise ValueError(f'unknown select mode {mode!r}')


def boundary_band(pseudo, valid, radius):
    """True on valid voxels whose (2r+1)^3 neighbourhood contains another
    pseudo-label class. Invalid voxels count as a distinct class, so a
    pseudo-label region touching padding is a boundary there."""
    if int(radius) < 1:
        raise ValueError('radius must be >= 1')
    r = int(radius)
    k = 2 * r + 1
    out = []
    for lab, ok in zip(pseudo.long(), valid.bool()):
        nclass = int(lab.max().item()) + 2          # 0..C-1 plus "invalid"
        lab = torch.where(ok, lab, torch.full_like(lab, nclass - 1))
        onehot = F.one_hot(lab, nclass).permute(3, 0, 1, 2).unsqueeze(0).float()
        other = F.max_pool3d(1.0 - onehot, k, stride=1, padding=r)
        touches = other.squeeze(0).gather(0, lab.unsqueeze(0)).squeeze(0) > 0
        out.append(ok & touches)
    return torch.stack(out)


def class_gate(pseudo, keep_class):
    """Per-voxel 0/1 from a bool/float vector `keep_class[nclass]` indexed by
    the voxel's PSEUDO-LABEL class (the true class is unknown at U time)."""
    return keep_class.to(dtype=torch.float32, device=pseudo.device)[pseudo]


def balance_weights(pseudo, gate, valid, nclass, mode='inverse_frequency'):
    """Per-voxel weight that equalises the selected-voxel MASS across classes.

    inverse_frequency     : every class present in the selection (background
                            included) contributes the same total weight
    inverse_frequency_fg  : foreground classes equalised; background weight 1
    Returns zeros on non-selected voxels (multiply, never add)."""
    sel = gate.bool() & valid.bool()
    counts = torch.bincount(pseudo[sel], minlength=int(nclass)).float()
    weights = torch.ones_like(counts)
    fg = torch.zeros(int(nclass), dtype=torch.bool, device=counts.device)
    fg[1:] = True
    if mode == 'inverse_frequency':
        pool = counts
    elif mode == 'inverse_frequency_fg':
        pool = torch.where(fg, counts, torch.zeros_like(counts))
    else:
        raise ValueError(f'unknown balance mode {mode!r}')
    present = pool > 0
    k = int(present.sum().item())
    if k > 1:
        target = pool.sum() / float(k)
        weights = torch.where(present, target / pool.clamp_min(1.0), weights)
    if mode == 'inverse_frequency_fg':
        weights = torch.where(fg, weights, torch.ones_like(weights))
    return weights[pseudo] * sel.to(weights.dtype)


def select_weights(conf, pseudo, valid, nclass, spec, class_mask=None,
                   generator=None):
    """Numerator weights W (float, same shape as conf) for the U loss.

    With a default spec this is exactly `(conf >= tau) & valid` as float, i.e.
    the TMV2 selection. `class_mask` (bool [nclass]) is supplied by the caller
    for the state-dependent modes (non_mastered / mastered)."""
    w = conf_gate(conf, spec.select_mode,
                  spec.tau if spec.tau is not None else 0.95, spec.sigma)
    if spec.boundary_mode != 'all':
        band = boundary_band(pseudo, valid, spec.boundary_radius)
        keep_band = band if spec.boundary_mode == 'boundary_only' else ~band
        w = w * keep_band.to(w.dtype)
    if class_mask is not None:
        w = w * class_gate(pseudo, class_mask)
    w = w * valid.to(w.dtype)
    if spec.balance != 'none':
        w = w * balance_weights(pseudo, w > 0, valid, nclass, spec.balance)
    if spec.keep_frac < 1.0:
        keep = torch.rand(valid.shape, generator=generator, device=valid.device)
        w = w * (keep < spec.keep_frac).to(w.dtype)
    return w


def normalize_u(loss_map, w, valid, mode='valid'):
    """Scalar U loss from per-voxel CE `loss_map`.

    valid    : sum(ce * w) / sum(valid)      (FixMatch / TMV2: the denominator
               ignores how many voxels were selected)
    selected : sum(ce * w) / sum(w)          (weighted mean over selected voxels)
    Both return 0 when nothing is selected (never NaN)."""
    num = (loss_map * w).sum()
    if mode == 'valid':
        return num / valid.sum().clamp_min(1)
    if mode == 'selected':
        return num / w.sum().clamp_min(1e-8)
    raise ValueError(f'unknown norm mode {mode!r}')


# ---------------------------------------------------------------------------
# Target transforms (keep the selection, change what it points at)
# ---------------------------------------------------------------------------

def transform_targets(pseudo, mode='teacher'):
    if mode == 'teacher':
        return pseudo
    if mode == 'permute_batch':
        if pseudo.shape[0] < 2:
            raise ValueError('u_targets=permute_batch needs an unlabeled batch >= 2')
        return torch.roll(pseudo, shifts=1, dims=0)
    if mode == 'spatial_roll':
        shifts = tuple(s // 2 for s in pseudo.shape[1:])
        return torch.roll(pseudo, shifts=shifts, dims=tuple(range(1, pseudo.dim())))
    raise ValueError(f'unknown target mode {mode!r} (gt is resolved by the harness)')


# ---------------------------------------------------------------------------
# Diagnostics (label-free unless stated; never used by the loss)
# ---------------------------------------------------------------------------

def teacher_confidence_stats(teacher_logits, valid, tau):
    """Teacher softmax statistics over valid voxels: mean/10th-percentile
    confidence, mean entropy (nats), fraction above tau."""
    probs = teacher_logits.detach().float().softmax(dim=1)
    conf = probs.max(dim=1).values
    v = valid.bool()
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
    cv = conf[v]
    return {
        'conf_mean': float(cv.mean().item()),
        'conf_p10': float(cv.quantile(0.1).item()),
        'entropy_mean': float(entropy[v].mean().item()),
        'sel_rate': float((cv >= tau).float().mean().item()),
    }


def consistency_stats(student_logits, pseudo, valid, selected):
    """Fraction of voxels where the student's (strong-view) prediction equals
    the teacher pseudo-label, over all valid voxels and over the selection.
    Uses a forward pass the loop already performed (no extra RNG draws)."""
    if student_logits is None:
        return {'agree_all': float('nan'), 'agree_selected': float('nan')}
    eq = student_logits.detach().argmax(dim=1) == pseudo
    v = valid.bool()
    s = v & selected.bool()
    return {
        'agree_all': float(eq[v].float().mean().item()),
        'agree_selected': float(eq[s].float().mean().item()) if bool(s.any()) else float('nan'),
    }


def pseudo_label_counts(pseudo, conf, valid, tau, nclass):
    """Integer counts for epoch-level accumulation (exact, order-free):
    per-class pseudo-label histogram over valid voxels, per-class selected
    counts at the run's threshold, and the totals."""
    v = valid.bool()
    sel = (conf >= tau) & v
    return {
        'n_valid': int(v.sum().item()),
        'n_selected': int(sel.sum().item()),
        'pseudo_per_class': torch.bincount(pseudo[v], minlength=int(nclass)).cpu(),
        'selected_per_class': torch.bincount(pseudo[sel], minlength=int(nclass)).cpu(),
    }


def pseudo_label_quality(pseudo, gt, valid, selected, nclass, ignore=255):
    """GT-verified pseudo-label counts (DIAGNOSTIC ONLY; needs labels for the
    "unlabeled" volumes). Foreground classes c in 1..C-1:
        gt_n[c], pl_n[c], correct[c], sel_n[c], sel_correct[c]
    precision_c = sel_correct/sel_n, recall_sel_c = sel_correct/gt_n,
    recall_argmax_c = correct/gt_n (what a threshold of 0 would reach)."""
    v = valid.bool() & (gt != ignore)
    s = v & selected.bool()
    fg = v & (gt > 0)
    hit = v & (pseudo == gt)          # includes background: overall pixel accuracy
    return {
        'n_valid': int(v.sum().item()),
        'n_correct_all': int(hit.sum().item()),
        'n_selected': int(s.sum().item()),
        'n_selected_correct': int((s & (pseudo == gt)).sum().item()),
        'gt_n': torch.bincount(gt[fg], minlength=int(nclass)).cpu(),
        'pl_n': torch.bincount(pseudo[v & (pseudo > 0)], minlength=int(nclass)).cpu(),
        'correct': torch.bincount(gt[hit & (gt > 0)], minlength=int(nclass)).cpu(),
        'sel_n': torch.bincount(pseudo[s & (pseudo > 0)], minlength=int(nclass)).cpu(),
        'sel_correct': torch.bincount(gt[s & (pseudo == gt) & (gt > 0)],
                                      minlength=int(nclass)).cpu(),
    }


def grad_split_stats(grads_l, grads_u):
    """||gL||, ||gU||, cos(gL, gU) and the squared-norm share of U from two
    gradient lists (same layout; entries may be None for untouched params)."""
    dot = nl = nu = 0.0
    for a, b in zip(grads_l, grads_u):
        if a is None and b is None:
            continue
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        a = a.detach().float()
        b = b.detach().float()
        dot = dot + float((a * b).sum().item())
        nl = nl + float(a.pow(2).sum().item())
        nu = nu + float(b.pow(2).sum().item())
    nl, nu = math.sqrt(nl), math.sqrt(nu)
    denom = nl * nu
    return {
        'grad_norm_l': nl,
        'grad_norm_u': nu,
        'grad_cos_lu': dot / denom if denom > 0 else float('nan'),
        'grad_ratio_u_l': nu / nl if nl > 0 else float('nan'),
        'grad_share_u': nu * nu / (nl * nl + nu * nu) if (nl + nu) > 0 else float('nan'),
    }


class RunningMean:
    """Exact mean of a float stream keyed by name (NaN samples skipped)."""

    def __init__(self):
        self._sum = {}
        self._n = {}

    def update(self, **kw):
        for k, v in kw.items():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            self._sum[k] = self._sum.get(k, 0.0) + float(v)
            self._n[k] = self._n.get(k, 0) + 1

    def mean(self, key):
        n = self._n.get(key, 0)
        return self._sum[key] / n if n else float('nan')


class UDiagCollector:
    """Per-iteration rows + exact per-epoch aggregates for the U term.

    Label-free for every arm; the GT-verified block is added only when the
    run's "unlabeled" pool carries ground truth (has_gt=True)."""

    BASE_COLUMNS = [
        'iter_num', 'epoch', 'n_valid', 'n_selected', 'sel_rate',
        'conf_mean', 'conf_p10', 'entropy_mean',
        'agree_all', 'agree_selected',
        'grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u',
        'grad_cos_lu', 'pseudo_fg_frac',
    ]
    GT_COLUMNS = ['pl_acc_all', 'pl_acc_selected']

    def __init__(self, nclass, tau, has_gt=False):
        self.nclass = int(nclass)
        self.tau = float(tau)
        self.has_gt = bool(has_gt)
        self.columns = list(self.BASE_COLUMNS) + (list(self.GT_COLUMNS) if has_gt else [])
        per_class = ([f'selrate_c{c}' for c in range(1, self.nclass)]
                     + [f'plhist_c{c}' for c in range(self.nclass)])
        if has_gt:
            per_class += ([f'plprec_c{c}' for c in range(1, self.nclass)]
                          + [f'plrecall_sel_c{c}' for c in range(1, self.nclass)]
                          + [f'plrecall_argmax_c{c}' for c in range(1, self.nclass)])
        self.epoch_columns = ['epoch', 'n_steps'] + [
            c for c in self.columns if c not in ('iter_num', 'epoch', 'n_valid',
                                                 'n_selected')] + per_class
        self._epoch_mean = RunningMean()
        self._epoch_steps = 0
        self._cnt = {}

    # -- one logged iteration ---------------------------------------------
    def step(self, *, iter_num, epoch, teacher_logits, student_logits, pseudo,
             conf, valid, selected, gt=None, grad_split=None):
        row = {'iter_num': int(iter_num), 'epoch': int(epoch)}
        row.update(teacher_confidence_stats(teacher_logits, valid, self.tau))
        row.update(consistency_stats(student_logits, pseudo, valid, selected))
        cnt = pseudo_label_counts(pseudo, conf, valid, self.tau, self.nclass)
        row['n_valid'] = cnt['n_valid']
        row['n_selected'] = cnt['n_selected']
        hist = cnt['pseudo_per_class']
        row['pseudo_fg_frac'] = float(hist[1:].sum().item()) / max(cnt['n_valid'], 1)
        if grad_split is not None:
            row.update(grad_split)
        if self.has_gt and gt is not None:
            q = pseudo_label_quality(pseudo, gt, valid, selected, self.nclass)
            row['pl_acc_all'] = q['n_correct_all'] / max(q['n_valid'], 1)
            row['pl_acc_selected'] = (q['n_selected_correct']
                                      / max(q['n_selected'], 1))
            # n_valid / n_selected are the same totals as in `cnt`: never add twice
            self._accumulate({k: v for k, v in q.items()
                              if k not in ('n_valid', 'n_selected')})
        self._accumulate(cnt)
        self._epoch_steps += 1
        self._epoch_mean.update(**{k: row.get(k) for k in self.columns})
        return row

    def _accumulate(self, counts):
        for k, v in counts.items():
            if isinstance(v, torch.Tensor):
                self._cnt[k] = self._cnt.get(k, torch.zeros_like(v)) + v
            else:
                self._cnt[k] = self._cnt.get(k, 0) + v

    # -- epoch aggregate ---------------------------------------------------
    def epoch_row(self, epoch):
        row = {'epoch': int(epoch), 'n_steps': int(self._epoch_steps)}
        for c in self.epoch_columns:
            if c not in row and c in self.columns:
                row[c] = self._epoch_mean.mean(c)
        c = self._cnt
        if c:
            n_sel = max(c.get('n_selected', 0), 1)
            n_valid = max(c.get('n_valid', 0), 1)
            for k in range(self.nclass):
                if f'plhist_c{k}' in self.epoch_columns:
                    row[f'plhist_c{k}'] = float(c['pseudo_per_class'][k]) / n_valid
                if k >= 1 and f'selrate_c{k}' in self.epoch_columns:
                    row[f'selrate_c{k}'] = float(c['selected_per_class'][k]) / n_sel
            if self.has_gt and 'gt_n' in c:
                for k in range(1, self.nclass):
                    row[f'plprec_c{k}'] = _ratio(c['sel_correct'][k], c['sel_n'][k])
                    row[f'plrecall_sel_c{k}'] = _ratio(c['sel_correct'][k], c['gt_n'][k])
                    row[f'plrecall_argmax_c{k}'] = _ratio(c['correct'][k], c['gt_n'][k])
        self._epoch_mean = RunningMean()
        self._epoch_steps = 0
        self._cnt = {}
        return row


def _ratio(num, den):
    num = float(num)
    den = float(den)
    return num / den if den > 0 else float('nan')


# ---------------------------------------------------------------------------
# Gradient split (exact additivity)
# ---------------------------------------------------------------------------

def backward_split(loss_l, loss_u_weighted, params):
    """backward(loss_l) then backward(loss_u_weighted): p.grad ends up as
    grad(L) + grad(w*U) == grad(L + w*U) because gradients are additive and
    the two losses come from disjoint forward graphs. Returns the split
    statistics without touching the accumulated gradients."""
    loss_l.backward()
    g_l = [None if p.grad is None else p.grad.detach().clone() for p in params]
    if loss_u_weighted is not None and loss_u_weighted.requires_grad:
        loss_u_weighted.backward()      # autograd ACCUMULATES onto p.grad
    g_u = [None if p.grad is None
           else (p.grad.detach() - gl if gl is not None else p.grad.detach().clone())
           for p, gl in zip(params, g_l)]
    return grad_split_stats(g_l, g_u)

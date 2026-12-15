# sgdyna_harness.py — Research Task SGDyna, the D0-D3 training harness of
# train_u_mech.py (--umech_v2 --sgdyna_mode D0|D1|D2|D3).
#
# The reference loop of train_core.run_training, plus ONE intervention at the
# optimizer step. Everything else (AdamW, native poly LR, EMA teacher,
# CE+Dice labelled loss, FixMatch pseudo-labels, confidence gate, valid-voxel
# denominator, augmentation, validation) is the reference's.
#
#   data    each optimizer step carries K = --sgdyna_group unlabelled batches
#           next to the labelled batches the reference sampler paired with
#           them (GroupBatchSampler, sgdyna/group_stream.py)
#   step    1. the anchor batch (one random member of the group) is processed
#              EXACTLY as the loop would: teacher pseudo-labels, student strong
#              view, U loss; the natural step gradient is g_s + g_anchor (the
#              split backward of u_mech)
#           2. the other K-1 candidates: teacher + student forward and the same
#              U loss expression, each on its own; their dropout realizations
#              come from a dedicated per-(step, candidate) seed and the global
#              RNG states are put back afterwards, so the anchor stream (data
#              order, dropout, augmentation workers) is the one of a natural run
#           3. g_effective = the composition of the mode (stochastic_interventions)
#           4. p.grad <- g_s + g_effective; the loop's optimizer.step() follows
#
# D0 only collects the group where a diagnostics row is due (it does not need
# it for the update); the auxiliary passes it skips are counted.
#
# Run artifacts added next to the U-mech / V2 ones:
#   sgdyna_grad.csv / sgdyna_grad_epoch.csv   gradient-group and noise statistics
import collections
import math

import torch
import torch.nn.functional as F

from semi.experiments.common import u_mech as M
from semi.experiments.common import umech_v2 as V
from semi.experiments.sgdyna import stochastic_interventions as SI
from semi.experiments.sgdyna.group_stream import split_grouped
from semi.experiments.train_u_mech import UMechHarness, _RunningSum
from semi.experiments.umech_v2_harness import UMechV2Harness

SGDYNA_ENTRY = 'train_u_mech --umech_v2 --sgdyna_mode'
BLOCKS = SI.ALL_BLOCKS
# statistics of every optimizer step
STEP_KEYS = ('grad_norm_l', 'grad_norm_u', 'grad_norm_u_after', 'grad_norm_total_after',
             'grad_cos_lu', 'grad_cos_after', 'lambda_eff', 'joint_conflict_after')
# statistics that need the collected group
GROUP_KEYS = ('grad_norm_gbar', 'norm_ratio_gbar_anchor', 'coherence_u', 'cos_pair_mean',
              'cos_pair_min', 'cos_pair_max', 'centered_energy', 'noise_energy_target',
              'anchor_dev_ratio', 'norm_dev', 'cos_anchor_gbar', 'cos_s_dev', 'dev_energy',
              'dev_energy_ratio', 'loss_u_candidates_mean', 'loss_u_candidates_max',
              'loss_u_candidates_min', 'energy_d2', 'energy_d3', 'energy_d2_ratio',
              'energy_d3_ratio', 'cos_s_d2', 'cos_s_d3')
BLOCK_KEYS = tuple(f'{q}_{b}' for b in BLOCKS
                   for q in ('noise_target', 'noise_real', 'noise_d2', 'noise_d3'))
COUNT_KEYS = ('n_steps', 'n_collected', 'n_candidates', 'fb_nonfinite', 'fb_no_group',
              'n_fwd_teacher', 'n_fwd_student', 'n_bwd', 'n_optimizer_steps',
              'u_samples_forwarded', 'u_grads_used', 'u_samples_loaded')
SGDYNA_COLUMNS = (('iter_num', 'iters', 'epoch', 'mode', 'anchor', 'k_group', 'n_candidates',
                  'loss_u_anchor') + STEP_KEYS + GROUP_KEYS + BLOCK_KEYS)
SGDYNA_EPOCH_COLUMNS = ('epoch', 'mode') + COUNT_KEYS + STEP_KEYS + GROUP_KEYS + BLOCK_KEYS


def add_sgdyna_args(parser):
    g = parser.add_argument_group('Research Task SGDyna (D0-D3 gradient-group dynamics)')
    g.add_argument('--sgdyna_mode', type=str, default='none', choices=('none',) + SI.MODES,
                   help='U gradient handed to the optimizer at every step: D0 natural '
                        'anchor (one random member of the group), D1 group mean, D2 mean '
                        '+ block-isotropic noise, D3 mean + structured low-rank noise.')
    g.add_argument('--sgdyna_group', type=int, default=4,
                   help='K real unlabelled batches per optimizer step (fixed: 4).')
    g.add_argument('--sgdyna_log_every', type=int, default=25,
                   help='Gradient-group diagnostics row every N iters (D0 collects the '
                        'group only there).')
    return parser


def _finite_or_nan(x):
    return float(x) if x is not None else float('nan')


def group_row(named, grads, g_s, g_a, g_eff, losses, mode):
    """Group statistics of one collected step. The 'deviation' is what the arm
    adds to the group mean: the anchor's own deviation in D0, nothing in D1,
    the block-isotropic noise in D2, the structured noise in D3. The D2 and D3
    columns are one diagnostic sample of each noise type drawn from the same
    group (identical definition in every arm)."""
    k = len(grads)
    g_bar = SI.mean_gradient(grads)
    centered = SI.centered_gradients(grads, g_bar)
    stats, _, _ = SI.group_stats(grads, named)
    dev = [None if (x is None and y is None) else (x if y is None else y if x is None else x - y)
           for x, y in zip(g_eff, g_bar)]
    nb, nd, ns = V.gradient_norm(g_bar), V.gradient_norm(dev), V.gradient_norm(g_s)
    per_dev = SI.block_sq(named, dev)
    den = math.sqrt(max(stats['centered_energy'], 0.0))
    cand = [v for i, v in enumerate(losses) if v is not None and math.isfinite(v)]
    row = dict(stats)
    row.update(
        grad_norm_gbar=nb, norm_ratio_gbar_anchor=nb / V.gradient_norm(g_a) if V.gradient_norm(g_a) > 0 else float('nan'),
        anchor_dev_ratio=nd / den if den > 0 else 0.0, norm_dev=nd, dev_energy=nd ** 2,
        dev_energy_ratio=nd ** 2 / stats['noise_energy_target'] if stats['noise_energy_target'] > 0 else float('nan'),
        cos_anchor_gbar=V.gradient_cosine(g_a, g_bar),
        cos_s_dev=V.gradient_cosine(g_s, dev) if nd > 0 and mode != 'D1' else float('nan'),
        loss_u_candidates_mean=sum(cand) / len(cand) if cand else float('nan'),
        loss_u_candidates_min=min(cand) if cand else float('nan'),
        loss_u_candidates_max=max(cand) if cand else float('nan'))
    for b in BLOCKS:
        row[f'noise_real_{b}'] = per_dev.get(b, 0.0)
        row[f'noise_target_{b}'] = stats.get(f'noise_target_{b}', float('nan'))
    return row, centered, dev


def noise_controls(named, centered, g_s, generator_factory):
    """One block-isotropic (D2) and one structured (D3) noise sample of the
    same group: energies, energies per module and alignment with g_s."""
    d2 = SI.sample_blockwise_isotropic_noise(named, centered, generator_factory(101))
    d3 = SI.sample_structured_covariance_noise(centered, generator_factory(202))
    e2, e3 = SI.noise_energy(named, d2)[0], SI.noise_energy(named, d3)[0]
    target = sum(SI.noise_targets(named, centered).values())
    out = dict(energy_d2=e2, energy_d3=e3,
               energy_d2_ratio=e2 / target if target > 0 else float('nan'),
               energy_d3_ratio=e3 / target if target > 0 else float('nan'),
               cos_s_d2=V.gradient_cosine(g_s, d2) if e2 > 0 else float('nan'),
               cos_s_d3=V.gradient_cosine(g_s, d3) if e3 > 0 else float('nan'))
    b2, b3 = SI.block_sq(named, d2), SI.block_sq(named, d3)
    for b in BLOCKS:
        out[f'noise_d2_{b}'], out[f'noise_d3_{b}'] = b2.get(b, 0.0), b3.get(b, 0.0)
    return out


class SGDynaHarness(UMechV2Harness):
    """Reference loop + the D0-D3 gradient-group intervention."""

    def __init__(self, args, cfg):
        super().__init__(args, cfg)
        a = args
        self.mode = a.sgdyna_mode
        self.K = int(a.sgdyna_group)
        self.log_every = int(a.sgdyna_log_every or 0)
        if self.K < 2:
            raise ValueError('--sgdyna_group must be >= 2')
        if self.v2_mode is not None or self.corrupt != 'none' or self.feature \
                or self.target != 'teacher':
            raise ValueError('--sgdyna_mode is the ONE intervention of its arm: no '
                             '--grad_mode, --v2_corrupt, --mech_feature, --mech_target')
        if a.loss_u_mode != 'fixed' or float(a.loss_u_weight) != 1.0:
            raise ValueError('SGDyna runs FixMatch with lambda_u = 1.0 '
                             '(--loss_u_mode fixed --loss_u_weight 1.0)')
        if self.lr_mode != 'native':
            raise ValueError('D0-D3 continue the native learning-rate schedule '
                             '(no --lr_mode override)')
        if not getattr(a, 'fork_continue', False) or not getattr(a, 'init_checkpoint', None):
            raise ValueError('D0-D3 are branches: --init_checkpoint <full state> --fork_continue')
        self.u_group_size = self.K          # read by train_core (batch stream)
        self.conf_thresh = float(cfg['conf_thresh'])
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'   # cpu: tests only
        self._ema, self._group, self._anchor = None, None, 0
        self._reset_epoch()

    # -- provenance ---------------------------------------------------------
    def u_term_spec(self):
        d = super().u_term_spec()
        d['sgdyna'] = {
            'task': 'Research Task SGDyna, Experiment D', 'mode': self.mode,
            'group_size': self.K, 'log_every': self.log_every,
            'lambda_u': float(self.args.loss_u_weight), 'lr_schedule': 'native continuation',
            'note': ('K real unlabelled batches per optimizer step; p.grad = g_s + the U '
                     'gradient of the mode. D0 = natural anchor (one random member), D1 = '
                     'group mean, D2 = mean + block-isotropic noise of the natural per-module '
                     'energy, D3 = mean + low-rank noise of the group. Auxiliary forwards use '
                     'a dedicated dropout seed and restore the global RNG states.'),
        }
        return d

    # -- data: the anchor's batches and the group ---------------------------
    def u_teacher_forward(self, model_ema, img_w, ctx):
        self._ema = model_ema
        return super().u_teacher_forward(model_ema, img_w, ctx)

    def split_group(self, labeled_data, unlabeled_data, iters):
        it = int(iters)
        gen = torch.Generator(device='cpu')
        gen.manual_seed(int(self.args.mask_rng_seed) * 1000003 + it * 17 + SI.SALT_ANCHOR)
        self._anchor = int(torch.randint(self.K, (1,), generator=gen).item())
        labeled, unlabeled, self._group = split_grouped(
            labeled_data, unlabeled_data, self.K, self._anchor, device=self.device)
        return labeled, unlabeled

    # -- one candidate: the reference U loss on its own batch ---------------
    def candidate_loss(self, model, model_ema, ub):
        """Teacher pseudo-labels on the weak view, student CE on the strong
        view, FixMatch numerator and valid-voxel denominator: the loop's own
        expression (binary gate as float weights, lambda_u = 1.0)."""
        with torch.no_grad():
            conf, pseudo = model_ema(ub['img_w']).softmax(dim=1).max(dim=1)
        valid = ub['ignore'] != 255
        sel = ((conf >= self.conf_thresh) & valid).to(torch.float32)
        pred = model(ub['img_s'])
        loss_u_map = F.cross_entropy(pred, pseudo, reduction='none')
        loss_u = (loss_u_map * sel).sum() / valid.sum().clamp_min(1)
        return loss_u * float(self.args.loss_u_weight), int(sel.sum().item())

    def _seed(self, it, salt, k=0):
        return int(self.args.mask_rng_seed) * 1000003 + it * 17 + salt * 1009 + k

    def _generator(self, it, salt, device):
        gen = torch.Generator(device=device)
        gen.manual_seed(self._seed(it, salt))
        return gen

    # -- the optimizer step -----------------------------------------------------
    def backward_override(self, loss_l, loss_u_weighted, u_ctx, probe=False):
        named = u_ctx['named_params']
        params = [p for _, p in named]
        model, model_ema, opt = u_ctx['model'], self._ema, u_ctx['optimizer']
        it, K, anchor = int(u_ctx['iters']), self.K, self._anchor
        bs_u = self._group[0]['img_s'].shape[0]
        dev = params[0].device
        due = bool(self.log_every) and it % self.log_every == 0

        # 1. the natural step: exactly the loop's split (p.grad = g_s + g_anchor)
        _, g_s, g_a = M.split_backward(loss_l, loss_u_weighted, named)
        pre = M.grad_stats(g_s, g_a)
        collect = self.mode != 'D0' or due
        grads = [None] * K
        grads[anchor] = g_a
        losses = [None] * K
        losses[anchor] = float(loss_u_weighted.item())
        cnt = self._cnt
        cnt['n_steps'] += 1
        cnt['n_optimizer_steps'] += 1
        cnt['u_samples_loaded'] += K * bs_u
        cnt['u_samples_forwarded'] += bs_u               # the anchor's strong view
        cnt['u_grads_used'] += 1 if self.mode == 'D0' else K
        if collect:
            # 2. the other candidates; the global RNG stream is put back after
            #    them, so the anchor sees what a natural run would see next
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None
            try:
                for k in range(K):
                    if k == anchor:
                        continue
                    opt.zero_grad(set_to_none=True)
                    torch.manual_seed(self._seed(it, SI.SALT_CANDIDATE, k))
                    loss_k, _ = self.candidate_loss(model, model_ema, self._group[k])
                    loss_k.backward()
                    grads[k] = [None if p.grad is None else p.grad.detach() for p in params]
                    losses[k] = float(loss_k.item())
            finally:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, dev)
                opt.zero_grad(set_to_none=True)
            cnt['n_collected'] += 1
            cnt['n_candidates'] += K - 1
            cnt['n_fwd_teacher'] += K - 1
            cnt['n_fwd_student'] += K - 1
            cnt['n_bwd'] += K - 1
            cnt['u_samples_forwarded'] += (K - 1) * bs_u

        group_ok = collect and all(g is not None for g in grads)
        if group_ok:
            g_eff, ninfo = SI.compose_group(self.mode, grads, named,
                                            self._generator(it, SI.SALT_NOISE, dev), anchor)
        else:
            g_eff, ninfo = list(g_a), dict(fallback='no_group' if self.mode != 'D0' else '',
                                           noise_energy=0.0)
        if ninfo['fallback']:
            cnt['fb_' + ninfo['fallback']] += 1

        # 3. p.grad <- g_s + g_effective
        M.write_grads(params, g_s, g_eff)
        total = V.combine_gradients(g_s, g_eff)
        ns, na, ne, nt = (V.gradient_norm(x) for x in (g_s, g_a, g_eff, total))
        step = dict(
            grad_norm_l=ns, grad_norm_u=na, grad_norm_u_after=ne, grad_norm_total_after=nt,
            grad_cos_lu=pre['grad_cos_lu'], grad_cos_after=V.gradient_cosine(g_s, g_eff),
            lambda_eff=ne / na if na > 0 else 1.0,
            joint_conflict_after=float(V.gradient_dot(g_s, total) < 0))
        self._acc_step.add(**step)
        info = dict(pre, **step)
        info.update(
            grad_norm_u_after=ne, grad_cos_after=step['grad_cos_after'],
            grad_norm_total_after=nt, lambda_eff=step['lambda_eff'],
            norm_match_err=abs(ne - na) / na if na > 0 else 0.0, r_target=float('nan'),
            removed_norm=0.0, intervened=0.0 if self.mode == 'D0' else 1.0,
            proj_cos=V.gradient_cosine(g_a, g_eff), fallback=ninfo['fallback'])

        group = None
        if group_ok:
            group, centered, _ = group_row(named, grads, g_s, g_a, g_eff, losses, self.mode)
            group.update(noise_controls(named, centered, g_s,
                                         lambda off: self._generator(it, SI.SALT_NOISE + off, dev)))
            group.update(loss_u_anchor=losses[anchor], k_group=K, n_candidates=K - 1)
            self._acc_group.add(**group)
        if probe:
            extra = M.group_stats(named, g_s, g_a)
            extra.update(M.probe_stats(g_s, g_a, u_ctx, g_eff))
            if self.upd_every and it % self.upd_every == 0:
                # what the V2 update diagnostics read the coming step against
                self._upd_probe = (g_s, g_a, g_eff, [p.detach().clone() for _, p in named], named)
            extra.update(UMechHarness.probe_extra(self, g_s, g_a, u_ctx))
            info.update(extra)
        if group is not None:
            art = u_ctx.get('artifacts')
            if art is not None:
                art.extra_csv('sgdyna_grad', SGDYNA_COLUMNS).row(
                    iter_num=int(u_ctx['iter_num']) + 1, iters=it, epoch=int(u_ctx['epoch']),
                    mode=self.mode, anchor=anchor,
                    **{k: v for k, v in {**step, **group}.items() if k in SGDYNA_COLUMNS})
        return (dict(pre, **extra) if probe else None), info

    def probe_extra(self, g_s, h_u, ctx):
        # never reached with a V2 update probe: backward_override sets it
        return UMechHarness.probe_extra(self, g_s, h_u, ctx)

    # -- logging ----------------------------------------------------------------
    def _reset_epoch(self):
        self._acc_step, self._acc_group, self._cnt = _RunningSum(), _RunningSum(), collections.Counter()

    def on_epoch_end(self, epoch, trigger_state, artifacts):
        super().on_epoch_end(epoch, trigger_state, artifacts)
        if artifacts is None:
            return
        row = {'epoch': int(epoch), 'mode': self.mode}
        row.update(self._acc_step.means())
        row.update(self._acc_group.means())
        for k in COUNT_KEYS:
            row[k] = int(self._cnt.get(k, 0))
        artifacts.extra_csv('sgdyna_grad_epoch', SGDYNA_EPOCH_COLUMNS).row(**row)
        artifacts.flush_extras()
        self._reset_epoch()

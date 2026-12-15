# umech_v2_harness.py — Research Task V2 harness of train_u_mech.py.
#
# Selected with --umech_v2. On its own the flag only ADDS diagnostics to the
# reference loop (plain FixMatch, lambda_u = 1.0): the update the optimizer
# actually makes, read against the gradients of the step, and the confidence /
# coverage statistics of the pseudo-labels. The arms add ONE knob each:
#
#   U5-G   --grad_mode {v2_supervised_aligned, v2_natural_orthogonal,
#                       v2_random_orthogonal, v2_remove_conflict, v2_magnitude_regulated}
#          --r_target r_ref (v2_magnitude_regulated only)
#   U4-A   --v2_corrupt shift        U4-B  --v2_corrupt permute
#   U4-C   --mech_target soft        U4-D  --mech_feature
#   U6-T   --init_checkpoint <fork_ep10|34> --fork_continue --lr_mode const
#          --lr_restart_frac 0.466667 (LR-M) | 0.8 (LR-L) [--grad_mode
#          v2_supervised_aligned]
#
# Run artifacts added next to the U-mech ones:
#   v2_update.csv / v2_update_epoch.csv   sampled steps: -delta against g_s,
#                                          g_u and the applied U gradient,
#                                          relative and per-part update norms
#   v2_pseudo_label.csv                   every U-diagnostics step: foreground /
#                                          background / per-class confidence,
#                                          mask coverage
#   v2_corruption_epoch.csv               U4-A / U4-B: what the corruption did
import collections

import torch

from semi.experiments.common import u_mech as M
from semi.experiments.common import umech_v2 as V
from semi.experiments.train_u_mech import UMechHarness, _RunningSum

V2_ENTRY = 'train_u_mech --umech_v2'
G4_KEYS = (('g4_tensor_err_max', 'g4_tensor_err_mean')
           + tuple(k for g in M.GROUPS + ('other',)
                   for k in (f'g3_norm_{g}', f'g4_norm_{g}', f'g4_err_{g}'))
           + tuple(f'g4_block_err_{b}' for b in V.BLOCKS))
AFTER_KEYS = ('grad_norm_u_after', 'grad_cos_after', 'lambda_eff', 'norm_match_err',
              'removed_norm', 'intervened', 'proj_cos', 'g4_tensor_err_max',
              'g4_tensor_err_mean') + tuple(f'g4_block_err_{b}' for b in V.BLOCKS)
UPDATE_COLUMNS = (('iter_num', 'iters', 'epoch', 'update_norm', 'lr', 'fallback')
                  + V.UPDATE_KEYS + AFTER_KEYS)
# Fixed column sets: a CSV is keyed by its column list, so it must not vary.
UPDATE_EPOCH_COLUMNS = (('epoch', 'n_steps', 'n_upd_steps') + V.UPDATE_KEYS
                        + tuple(f'fb_{f}' for f in V.FALLBACKS[1:]) + G4_KEYS)
CORRUPTION_COLUMNS = ('epoch', 'n_steps', 'coverage_actual', 'region_frac_of_valid',
                      'changed_rate', 'fg_changed_rate', 'bg_changed_rate')


def pseudo_columns(nclass):
    return (('iter_num', 'iters', 'epoch') + V.PSEUDO_KEYS
            + tuple(k for c in range(int(nclass))
                    for k in (f'conf_c{c}', f'plfrac_c{c}')))


def corruption_columns(nclass):
    return CORRUPTION_COLUMNS + tuple(
        k for c in range(int(nclass))
        for k in (f'corrupt_rate_c{c}', f'target_dice_c{c}',
                  f'plfrac_before_c{c}', f'plfrac_after_c{c}'))


class UMechV2Harness(UMechHarness):
    """Reference loop + ONE V2 intervention + the V2 diagnostics."""

    def __init__(self, args, cfg):
        super().__init__(args, cfg)
        a = args
        self.v2_mode = (a.grad_mode if a.grad_mode in V.V2_MODES
                        and a.grad_mode != 'natural' else None)
        if a.grad_mode != 'natural' and self.v2_mode is None:
            raise ValueError(f'--umech_v2 runs the V2 gradient arms only: '
                             f'--grad_mode {a.grad_mode} is not in {V.V2_MODES}')
        self.r_ref = (float(a.r_target)
                      if a.grad_mode == 'v2_magnitude_regulated' and a.r_target else None)
        if a.grad_mode == 'v2_magnitude_regulated' and not (a.r_target or 0) > 0:
            raise ValueError('--grad_mode v2_magnitude_regulated needs --r_target r_ref > 0')
        self.corrupt = a.v2_corrupt
        self.cell = tuple(int(x) for x in str(a.corrupt_cell).split(','))
        if len(self.cell) != 3:
            raise ValueError('--corrupt_cell is D,H,W')
        if self.corrupt != 'none':
            if self.feature or self.v2_mode is not None or a.mech_target != 'teacher':
                raise ValueError('--v2_corrupt is the ONE intervention of its arm: '
                                 'no --mech_feature, --grad_mode or --mech_target')
            self.target = 'v2_corrupt'
        self.hard_probe_factor = 1            # natural-CE reference at every probe
        self.pl_every = int(getattr(a, 'log_u_diag_every', 0) or 0)
        self._upd_probe = None
        self._upd_acc = _RunningSum()
        self._fb = collections.Counter()
        self._g4_acc = _RunningSum()
        self._c_tot = {}
        self._c_steps = 0

    # -- provenance ---------------------------------------------------------
    def u_term_spec(self):
        d = super().u_term_spec()
        d['mech']['entry'] = V2_ENTRY
        d['v2'] = {
            'task': 'Research Task V2', 'grad_mode': self.v2_mode or 'natural',
            'r_ref': self.r_ref, 'corrupt': self.corrupt,
            'corrupt_coverage': float(self.args.corrupt_coverage),
            'corrupt_shift_frac': float(self.args.corrupt_shift_frac),
            'corrupt_cell': list(self.cell), 'lambda_u': float(self.args.loss_u_weight),
            'lr_const': (self.lr_mid if self.lr_mode == 'const' else None),
            'lr_restart_frac': float(self.args.lr_restart_frac),
        }
        return d

    # -- G6: the one ratio held at every step -------------------------------
    def r_target(self, ctx):
        if self.args.grad_mode == 'v2_magnitude_regulated':
            return self.r_ref
        return super().r_target(ctx)

    # -- pseudo-label statistics --------------------------------------------
    def u_select(self, selected_u, conf_u_w, mask_u_w, valid_u, ctx):
        self._valid_u, self._sel = valid_u, selected_u
        if (self.pl_every and self._t_probs is not None
                and int(ctx['iters']) % self.pl_every == 0):
            art = ctx.get('artifacts')
            if art is not None:
                row = V.pseudo_label_stats(self._t_probs, self._t_pseudo, valid_u,
                                           selected_u, self.nclass)
                art.extra_csv('v2_pseudo_label', pseudo_columns(self.nclass)).row(
                    iter_num=int(ctx['iter_num']) + 1, iters=int(ctx['iters']),
                    epoch=int(ctx['epoch']), **row)
        return super().u_select(selected_u, conf_u_w, mask_u_w, valid_u, ctx)

    # -- U4-A / U4-B targets -------------------------------------------------
    def _make_targets(self, ctx):
        if self.target != 'v2_corrupt':
            return super()._make_targets(ctx)
        new, st = V.structured_corruption(
            self._t_pseudo, self._valid_u, self._sel, self._generator(ctx, 61),
            self.nclass, coverage=float(self.args.corrupt_coverage),
            shift_frac=float(self.args.corrupt_shift_frac), cell=self.cell,
            mode=self.corrupt)
        self._c_steps += 1
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                old = self._c_tot.get(k)
                self._c_tot[k] = v.clone() if old is None else old + v
            else:
                self._c_tot[k] = self._c_tot.get(k, 0) + v
        return new

    # -- the gradients of a probe step, kept for the update they produce ------
    def probe_extra(self, g_s, h_u, ctx):
        out = super().probe_extra(g_s, h_u, ctx)
        it = int(ctx['iters'])
        if self.upd_every and it % self.upd_every == 0:
            # The loop measures the update of this step (log_update_norm_every):
            # keep what it should be read against. Still before optimizer.step().
            named = ctx['named_params']
            h_app = h_u
            if self.v2_mode is not None:
                op = V.GradientIntervention(self.v2_mode, r_ref=self.r_ref)
                h_app, extra = op.transform(g_s, h_u, named=named,
                                            generator=self.intervention_generator(ctx))
                out.update({k: v for k, v in extra.items()
                            if k.startswith(('g3_', 'g4_'))})
            self._upd_probe = (g_s, h_u, h_app,
                               [p.detach().clone() for _, p in named], named)
        return out

    # -- per-step logging ------------------------------------------------------
    def note_grad_step(self, split_stats, interv_stats, update_norm, ctx):
        upd, after = None, {}
        if self._upd_probe is not None:
            g_s, h_nat, h_app, before, named = self._upd_probe
            self._upd_probe = None
            if update_norm is not None:
                upd = V.update_stats([p for _, p in named], before, g_s, h_nat,
                                     h_app, named)
                self._upd_acc.add(**upd)
                # the optimizer's LR is still the one of the step just taken
                lr = float(ctx['optimizer'].param_groups[0]['lr'])
                after = {k: (interv_stats or split_stats or {}).get(k) for k in AFTER_KEYS}
                fb = str((interv_stats or {}).get('fallback', ''))
                art = ctx.get('artifacts')
                if art is not None:
                    art.extra_csv('v2_update', UPDATE_COLUMNS).row(
                        iter_num=int(ctx['iter_num']) + 1, iters=int(ctx['iters']),
                        epoch=int(ctx['epoch']), update_norm=update_norm, lr=lr,
                        fallback=fb, **upd, **after)
        if interv_stats is not None and self.v2_mode is not None:
            fb = str(interv_stats.get('fallback', ''))
            if fb:
                self._fb[fb] += 1
            self._g4_acc.add(**{k: v for k, v in interv_stats.items()
                               if k in G4_KEYS})      # g3 / g4 match (probe steps)
        super().note_grad_step(split_stats, interv_stats, update_norm, ctx)

    def on_epoch_end(self, epoch, trigger_state, artifacts):
        steps = int(self._steps)             # the U-mech harness zeroes it in super()
        super().on_epoch_end(epoch, trigger_state, artifacts)
        if artifacts is None:
            return
        row = {'epoch': int(epoch), 'n_steps': steps,
               'n_upd_steps': int(self._upd_acc.n.get('upd_rel_norm', 0))}
        row.update(self._upd_acc.means())
        row.update({f'fb_{f}': int(self._fb.get(f, 0)) for f in V.FALLBACKS[1:]})
        row.update(self._g4_acc.means())
        artifacts.extra_csv('v2_update_epoch', UPDATE_EPOCH_COLUMNS).row(**row)
        if self._c_steps:
            tot = dict(self._c_tot)
            crow = {'epoch': int(epoch), 'n_steps': int(self._c_steps)}
            crow.update(V.corruption_epoch_stats(tot, self.nclass))
            artifacts.extra_csv('v2_corruption_epoch', corruption_columns(self.nclass)).row(**crow)
            self._c_tot, self._c_steps = {}, 0
        artifacts.flush_extras()
        self._upd_acc, self._fb, self._g4_acc = _RunningSum(), collections.Counter(), _RunningSum()

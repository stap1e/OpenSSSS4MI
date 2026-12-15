# u_mech_arms.py — the SINGLE source of truth of the U-mech study: every arm
# with its command, its run directory, its dependencies and its registry text.
#
# The dispatcher (u_mech_dispatch.py) builds the jobs from here, the analyzer
# (analyze_u_mech.py) finds the runs with the same helpers, and the registry
# document (MECHANISM_EXPERIMENT_REGISTRY.yaml) is EMITTED from here, so the
# three can never disagree. The design part of an arm is frozen at
# pre-registration; `--emit` rewrites only the live `status` fields and appends
# to `changes` what was changed, why and which conclusion it touches.
#
# Namespaces
#   new      <NEW_ROOT>/train_u_mech/Ep75bs4_flare22_seed{S}_label10/
#            thresh0.95_um_FLARE10_s{S}_{name}[_r{k}]
#   shared   the U-gain study's own planned arms, run with the chain's own
#            command into ITS root under ITS lock (nothing is run twice)
#   reuse    existing U-gain runs, read only
import sys
import collections
import os

SEEDS = (1026, 2026, 1024)
EPOCHS = 75
FORK_EARLY, FORK_MID, FORK_LATE = 10, 34, 52     # validated epochs of the donors
WINDOW = 12                                      # epochs of a T2 / T3 branch
R_TARGET = 0.7929                                # see ref/gradient_reference.json
NEW_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'U_gain_mechanisms')
PROD_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2')
PY = sys.executable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REF_DIR = os.path.join(PROJECT_ROOT, 'semi', 'experiments', 'ref')
OUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'u_gain_mechanisms')

TRIGGER = ('--trigger_enter_recall_thresh', '0.95', '--trigger_exit_recall_thresh', '0.85',
           '--trigger_conf_thresh', '0.95', '--loss_u_mode', 'fixed',
           '--trigger_patience_iters', '5', '--restore_patience_iters', '5',
           '--no_prediction_restore_patience_iters', '5', '--trigger_warmup_epochs', '10')
# The U-gain study's diagnostics cadence + the mechanism layer's own probes.
DIAG = ('--val_start_frac', '0', '--val_every', '2', '--log_u_diag_every', '25',
        '--log_grad_split_every', '100', '--log_grad_layer_every', '100',
        '--log_update_norm_every', '100', '--log_grad_interv_every', '25',
        '--train_eval_max_cases', '3', '--schedule_record_every', '1000000')
R_REF_TABLE = os.path.join(REF_DIR, 'r_ref_lu1.0.csv')
HIDDEN = ('--u_names_from', 'train_l_hidden', '--u_gt_diagnostic')


class Arm:
    """One experiment arm. `args` is the CLI beyond the shared base."""

    def __init__(self, id, group, name, kind, title, question, hypothesis,
                 intervention, independent, dependent, controlled, reference,
                 init, budget, diagnostics, comparison, alternatives,
                 args=(), deps=(), priority='P0', core=True, oracle=False,
                 exploratory=False, variant=None, notes='', stage=None):
        self.id = id
        self.group = group
        self.name = name
        self.kind = kind                    # new | shared | reuse
        self.title = title
        self.question = question
        self.hypothesis = hypothesis
        self.intervention = intervention
        self.independent = independent
        self.dependent = dependent
        self.controlled = controlled
        self.reference = reference
        self.init = init
        self.budget = budget
        self.diagnostics = diagnostics
        self.comparison = comparison
        self.alternatives = alternatives
        self.args = tuple(args)
        self.deps = tuple(deps)              # (donor arm id, fork epoch)
        self.priority = priority
        self.core = core
        self.oracle = oracle
        self.exploratory = exploratory
        self.variant = variant              # U-gain variant of shared / reuse arms
        self.notes = notes
        self.stage = stage

    # -- naming ------------------------------------------------------------
    def exp(self, seed, replica=''):
        return f'um_FLARE10_s{seed}_{self.name}{replica}'

    def run_dir(self, seed, new_root=NEW_ROOT, prod_root=PROD_ROOT, replica=''):
        if self.kind == 'new':
            return os.path.join(new_root, 'train_u_mech',
                                f'Ep{EPOCHS}bs4_flare22_seed{seed}_label10',
                                'thresh0.95_' + self.exp(seed, replica))
        return prod_run_dir(prod_root, seed, self.variant + replica)

    def command(self, seed, new_root=NEW_ROOT, prod_root=PROD_ROOT, replica='',
                gpu=0, forks=None):
        """Full CLI of the arm (the dispatcher appends --device / --resume)."""
        if self.kind != 'new':
            raise ValueError(f'{self.id} is a {self.kind} arm: no command here')
        forks = forks or {}
        args = []
        it = iter(self.args)
        for a in it:
            if a == '@r_ref':
                args.append(R_REF_TABLE)
            elif a in ('@prod_lu1.0', '@prod_lu8'):        # completed U-gain run, epoch 74
                args.append(os.path.join(prod_run_dir(prod_root, seed, a[5:]), 'latest.pth'))
            elif a.startswith('@'):            # @donor:epoch -> fork_ep{e}.pth
                d, e = a[1:].split(':')
                args.append(os.path.join(forks[d], f'fork_ep{int(e)}.pth'))
            else:
                args.append(a)
        return [PY, 'semi/experiments/train_u_mech.py', '--cli_dataset', 'FLARE10',
                '--seed', str(seed), '--checkpoint_path', new_root, *TRIGGER, *DIAG,
                *args, '--exp', self.exp(seed, replica), '--device', f'cuda:{gpu}']

    def donors(self):
        return {d for d, _ in self.deps}


def prod_run_dir(root, seed, variant):
    """The U-gain chain's own run-directory rule (research_chain_lib.sh)."""
    return os.path.join(root, 'train_u_gain', f'Ep{EPOCHS}bs4_flare22_seed{seed}_label10',
                        'thresh0.95_' + f'ug_FLARE10_s{seed}_{variant}')


CONTROLLED = ('FLARE10 split (10 labelled / 2000 unlabeled / 20 val), crop 64x128x128, '
              'batch 4+4, sampling ratio, augmentation, backbone init (seed), AdamW '
              '(lr 0.1 poly 0.9, wd 1e-3), EMA min(1-1/(t+1), 0.996), CE+Dice '
              'labelled loss (never masked), tau 0.95 binary gate, valid_u denominator, '
              'fp32, 500 iterations / epoch, validation every 2 epochs from epoch 0, '
              'seeds 1026 / 2026 / 1024')
FINAL = ('final EMA val Dice (epoch 74 of the 75-epoch schedule, the U-gain primary '
         'metric), best EMA Dice, student Dice, per-class Dice, Dice AUC, train-val gap')
GRAD = ('per-step gradient norms / ratio r / cosine / cross term, per-part statistics, '
        'Adam-metric cosine, optimizer update norm, norms before / after the '
        'intervention, lambda_eff, degenerate and intervention frequency')
PL = ('selection rate, teacher confidence / entropy, class histogram, student-teacher '
     'agreement; GT-verified quality only on the hidden-label pool')


def _reuse(variant, id, group, title, question, hypothesis, comparison, seeds=SEEDS):
    return Arm(id, group, variant, 'reuse', title, question, hypothesis,
               intervention='none: the existing U-gain run is read as it is',
               independent='-' if id.startswith('R') else 'lambda_u / window',
               dependent=FINAL, controlled=CONTROLLED, reference='itself',
               init='from scratch (completed U-gain run)', budget='75 epochs',
               diagnostics='U-gain diagnostics of the run', comparison=comparison,
               alternatives='run-to-run noise (same-seed replicate range up to 0.0091)',
               variant=variant, notes='Do not re-run.')


def _shared(variant, id, group, title, question, hypothesis, intervention,
            comparison, alternatives, oracle=False, core=True, notes='',
            block='source', priority='P0'):
    return Arm(id, group, variant, 'shared', title, question, hypothesis,
               intervention=intervention,
               independent='the U-gain knob of the arm',
               dependent=FINAL + '; ' + PL + ('; GT-verified pseudo-label quality'
                                               if oracle else ''),
               controlled=CONTROLLED, reference='lu0_nofwd / lu0.1 / lu1.0 of the same seed',
               init='from scratch', budget='75 epochs', diagnostics=PL + '; ' + GRAD,
               comparison=comparison, alternatives=alternatives, oracle=oracle,
               core=core, variant=variant, notes=notes, stage=block, priority=priority)


def build_arms():
    A = []
    full = '75 epochs (500 iterations each)'
    fork_hi = '@donor_hi:%d' % FORK_LATE
    fork_lo_e, fork_lo_m = '@donor_lo:%d' % FORK_EARLY, '@donor_lo:%d' % FORK_MID

    # ---- references and context: existing runs, read only -----------------
    A.append(_reuse('lu0_nofwd', 'U4-R0', 'U4', 'Supervised-only floor', 'what does no U term give',
                    'H1 reference', 'reference of every arm'))
    A.append(_reuse('lu0.1', 'U4-R1', 'U4', 'FixMatch weighting lambda_u=0.1', 'low-dose reference',
                    'H1 reference', 'reference of every arm'))
    A.append(_reuse('lu1.0', 'U4-R2', 'U4', 'lambda_u=1.0', 'normal semantic supervision',
                    'H1 reference', 'reference of every arm (= G1)'))
    A.append(_reuse('lu4', 'U8-REF4', 'U8', 'lambda_u=4 at 75 epochs', 'is lambda_u=4 also delayed',
                    'H5', 'dose reference (lambda_u=4 at 75 epochs)'))
    A.append(_reuse('lu8', 'U8-REF8', 'U8', 'lambda_u=8 at 75 epochs',
                    'the high-dose arm whose deficit H5 is about',
                    'H5', 'dose reference (lambda_u=8 at 75 epochs)'))
    for v in ('lu0.03', 'lu0.3', 'lu0.5', 'lu2'):
        A.append(_reuse(v, f'DOSE-{v[2:]}', 'U4', f'lambda_u={v[2:]}', 'dose-response context',
                        'H1/H2 context', 'dose-response figure'))
    for v in ('win_0_0.1', 'win_0.1_0.3', 'win_0.3_0.5', 'win_0.5_0.7', 'win_0.7_1.0',
              'win_0_0.3', 'win_0_0.7', 'win_0.3_1.0'):
        A.append(_reuse(v, f'WIN-{v[4:]}', 'U6', f'lambda_u=1.0 inside {v[4:].replace(".", ":")}',
                        'when is the gain made (native LR schedule)',
                        'H3 context', 'context of T1 / T2'))

    # ---- donors: trajectories with forkable checkpoints --------------------
    for key, lam, forks, hyp in (('donor_hi', 1.0, (FORK_EARLY, FORK_MID, FORK_LATE), 'H3'),
                                 ('donor_lo', 0.1, (FORK_EARLY, FORK_MID, FORK_LATE), 'H3')):
        A.append(Arm(f'DONOR-{key[-2:].upper()}', 'U6', key, 'new',
                     f'Donor trajectory lambda_u={lam}',
                     'which training state makes the U term effective',
                     hyp,
                     f'none beyond lambda_u={lam}: the natural trajectory, with full '
                     'checkpoints (student, EMA, optimizer, RNG) at epochs '
                     + ', '.join(map(str, forks)),
                     'training state at the fork', FINAL + '; fork checkpoints',
                     CONTROLLED, 'production lu%s' % lam,
                     'from scratch', full,
                     'all U-gain diagnostics; its final Dice is an independent replicate '
                     'of the reference arm (and a check of the new code path)',
                     'T1 / T2 / T3 branch from it; final Dice vs production lu%s' % lam,
                     'a donor is one trajectory: fork pairs share its whole history',
                     args=('--loss_u_weight', str(lam), '--save_full_epochs',
                           ','.join(map(str, forks))), stage=0))

    # ---- shared: the U-gain study's own planned arms -----------------------
    A.append(_shared('sham_perm', 'U4-A', 'U4', 'Cross-image pseudo-label permutation',
                     'is the image - pseudo-label correspondence necessary?',
                     'H1', 'pseudo-labels rolled by one sample in the unlabeled batch '
                     '(x_i, y_hat_i) -> (x_i, y_hat_{i+1}); selection, mask mass, '
                     'class histogram of the batch and the teacher forward unchanged',
                     'U4-A vs U4-R2 and vs U4-R0',
                     'a permuted target is an active WRONG supervision, not a missing one: '
                     'a drop below U4-R0 means harm, a match with U4-R0 means the U term '
                     'was neutralised; neither proves that all of the gain is semantic',
                     block='source'))
    A.append(_shared('sham_roll', 'U4-A2', 'U4', 'Half-field spatial roll of the pseudo-labels',
                     'do intact but displaced organs keep any gain?',
                     'H1', 'pseudo-labels rolled by half the field in every axis; shapes '
                     'intact, displaced; histogram unchanged',
                     'U4-A2 vs U4-R0 / U4-R2', 'same as U4-A', core=False, block='source'))
    A.append(_shared('uonL_teacher', 'U4-E', 'U4', 'Consistency on the labelled cases only',
                     'is the extra unlabeled image coverage necessary?',
                     'H1', 'the U pool is the 10 labelled training volumes (cycled to '
                     '2000 so iterations / epoch are unchanged); targets are the '
                     'teacher pseudo-labels; the labelled loss is unchanged',
                     'U4-E vs U4-R0 and vs U4-R2',
                     '10 volumes vs 2000: quantity and diversity change together with '
                     '"unlabeled" status; the teacher fits these volumes well',
                     block='pool'))
    A.append(_shared('teacher_student', 'SUP-TS', 'U6', 'Student (stop-grad) as teacher',
                     'is the EMA teacher needed?', 'H3',
                     'pseudo-labels from the student itself in eval mode',
                     'vs lu1.0', 'dropout RNG stream differs (eval forward draws none)',
                     core=False, block='source'))
    A.append(_shared('frozen_f10', 'SUP-F10', 'U6', 'EMA teacher frozen at 10% of training',
                     'does information injected after 10% matter?', 'H3',
                     'pseudo-labels from the EMA snapshot of epoch 7',
                     'vs lu1.0', 'teacher - student mismatch grows', core=False, block='source'))
    A.append(_shared('frozen_f25', 'SUP-F25', 'U6', 'EMA teacher frozen at 25% of training',
                     'does information injected after 25% matter?', 'H3',
                     'pseudo-labels from the EMA snapshot of epoch 18',
                     'vs lu1.0', 'teacher - student mismatch grows', core=False, block='source'))
    A.append(_shared('view_weak', 'SUP-VW', 'U6', 'No strong-view consistency',
                     'is the strong augmentation needed?', 'H1',
                     'student trained on the weak view', 'vs lu1.0',
                     'removes the cut-out holes from the U loss', core=False, block='source'))
    for k in (10, 50, 200):
        A.append(_shared(f'pool{k}', f'SUP-P{k}', 'U4', f'{k} unique unlabeled volumes',
                         'how much unlabeled data is needed?', 'H1',
                         f'the U pool cycled to {k} unique volumes', 'vs lu1.0',
                         'diversity and repetition change together', core=False, block='pool'))
    A.append(_shared('uonL_gt', 'SUP-LGT', 'U7', 'True labels of the labelled cases as U targets',
                     'ceiling of consistency on the labelled cases', 'H1',
                     'U pool = labelled cases, targets = ground truth', 'vs uonL_teacher',
                     'ORACLE arm: true labels of the labelled cases as targets, a '
                     'reference and never a method; the teacher already fits these volumes',
                     oracle=True, core=False, block='pool'))
    A.append(_shared('gt_teacher', 'U7-Q0', 'U7', 'Natural teacher pseudo-labels on the hidden-label pool',
                     'what is the true quality of the pseudo-labels?', 'H4',
                     'U pool = the 10 hidden-label volumes (train_l_hidden); GT is read by '
                     'the DIAGNOSTICS only, never by the loss',
                     'Q0 vs lu1.0; quality axis of Q1-Q3',
                     'a 10-volume in-domain labelled pool, not the production unlabeled pool',
                     oracle=True, priority='P1', block='gt'))
    A.append(_shared('gt_oracle', 'U7-Q2', 'U7', 'Oracle targets on the original mask',
                     'how much is left on the table by pseudo-label errors?', 'H4',
                     'targets = ground truth inside the original selection mask',
                     'Q2 vs Q0', 'ORACLE: extra supervision, a reference, never a method',
                     oracle=True, priority='P1', block='gt'))

    # ---- U4: new arms -------------------------------------------------------
    A.append(Arm('U4-B', 'U4', 'u4b_voxperm', 'new',
                 'Within-image voxel permutation of the pseudo-labels',
                 'is spatial semantic organisation necessary?', 'H1',
                 'per volume, the pseudo-labels are shuffled over the valid voxels: '
                 'class histogram exact, spatial structure destroyed; image, mask, '
                 'lambda_u, loss and normalisation unchanged',
                 'spatial structure of the targets', FINAL + '; ' + PL + '; ' + GRAD
                 + '; changed-voxel fractions, selected mass per class before / after, '
                 'connected components, boundary fraction',
                 CONTROLLED, 'U4-R2 (lu1.0), U4-R0 (lu0), U4-A',
                 'from scratch', full, 'target statistics per epoch, U diagnostics, gradient probes',
                 'U4-B vs U4-R0 and vs U4-R2; vs U4-A (coherent wrong organs vs noise)',
                 'background dominates the permuted targets: the intervention also '
                 'changes which voxels carry foreground, i.e. it is an active wrong '
                 'suppression signal; recorded per class',
                 args=('--loss_u_weight', '1.0', '--mech_target', 'voxel_permute'), stage=2))
    A.append(Arm('U4-C', 'U4', 'u4c_soft', 'new',
                 'Soft (probability) targets instead of the argmax',
                 'is a discrete class target necessary?', 'H1',
                 'the U cross-entropy reads the teacher softmax (T=1) instead of the '
                 'argmax; SAME binary mask and SAME valid_u denominator',
                 'target discreteness', FINAL + '; ' + PL + '; ' + GRAD
                 + '; KL(one-hot || soft) of the targets',
                 CONTROLLED, 'U4-R2 (lu1.1.0 hard targets)',
                 'from scratch', full, 'U diagnostics, gradient probes with the hard-CE '
                 'reference gradient (cos, norm ratio)',
                 'U4-C vs U4-R2',
                 'still class-semantic information; selected targets are already almost '
                 'one-hot (conf >= 0.95), so a null result only says the argmax is '
                 'redundant ON THE SELECTED SET',
                 args=('--loss_u_weight', '1.0', '--mech_target', 'soft'), stage=2))
    for suffix, extra, hyp in (('', (), 'H1'),
                               ('_NM', ('--grad_mode', 'ratio_hold_ref', '--r_ref_table', '@r_ref'),
                                'H1 / H2')):
        aid = 'U4-D' + ('-NM' if suffix else '')
        A.append(Arm(aid, 'U4', 'u4d_feat' + suffix.lower(), 'new',
                     'Bottleneck feature consistency without class targets'
                     + (' (norm-matched)' if suffix else ' (natural scale)'),
                     'does consistency without class targets improve segmentation?',
                     hyp,
                     'U loss = mean over valid bottleneck cells of the squared distance '
                     'between the L2-normalised teacher (weak view) and student (strong '
                     'view) features; no pseudo-label, no mask' + (
                         '; the U gradient is rescaled at every step to the reference '
                         'ratio trajectory r_ref(t) of lambda_u=1.0' if suffix else
                         '; lambda_u=1.0 on the raw loss'),
                     'U objective (class target vs feature)' + (' and its gradient scale'
                                                                  if not suffix else ''),
                     FINAL + '; feature cosine, feature variance (collapse), ' + GRAD
                     + '; hard-CE reference gradient',
                     CONTROLLED, 'U4-R2 (lu1.0) and U4-R0', 'from scratch', full,
                     'U diagnostics, feature statistics, gradient probes',
                     'U4-D-NM vs U4-R2 at matched gradient magnitude; U4-D vs U4-D-NM '
                     '(scale confound)',
                     'bottleneck features carry class information implicitly; one layer, '
                     'one normalisation; teacher and student see different augmentations',
                     args=('--loss_u_weight', '1.0', '--mech_feature') + extra, stage=2))

    # ---- U5: gradient composition -------------------------------------------
    G = (('G2', 'g2_aligned', 'aligned', 'Supervised-aligned, norm-matched U gradient',
          'is the gain just a larger step along the supervised gradient?',
          'h_u replaced by ||h_u|| * g_s / ||g_s||',
          'G1 vs G2: the real direction vs amplification of the supervised step',
          'Adam does not turn this into a plain LR scale-up (recorded: update norm); '
          'the combined gradient norm is larger than in G1 (G2b controls it)'),
         ('G3', 'g3_orth', 'orthogonal', 'Orthogonal U gradient, norm restored',
          'is the component parallel to the supervised gradient needed?',
          'h_u projected off g_s, rescaled to ||h_u||',
          'G1 vs G3',
          'with cos ~ 0.27 only ~7% of the U energy is parallel: G3 is close to G1 by '
          'construction, so a null result is expected and uninformative'),
         ('G4', 'g4_randorth', 'random_orthogonal', 'Random U gradient, orthogonal, norm-matched',
          'is the real U direction informative, or is any perturbation of that size enough?',
          'per parameter tensor, a Gaussian direction with the norm of h_u in that '
          'tensor, projected off the tensor s own g_s (exact block and global norms, '
          'globally orthogonal to g_s); reproducible RNG',
          'G3 vs G4, G1 vs G4',
          'a random direction has no layer-internal structure (e.g. no spatial '
          'smoothness): it is a noise injection, which may be more damaging than '
          'an uninformative one'),
         ('G5', 'g5_conflictrm', 'conflict_remove', 'Conflict-removed U gradient',
          'is conflict with the supervised gradient what limits performance?',
          'h_u -> h_perp when <g_s, h_u> < 0, unchanged otherwise (norm NOT restored)',
          'G1 vs G5',
          'changes direction and norm together on ~20% of the steps; if it helps, the '
          'norm-restored control (optional) is needed to say why'),
         ('G6', 'g6_ratiohold', 'ratio_hold', 'U gradient ratio held at r_target',
          'is regulating the actual gradient ratio better than a fixed lambda_u?',
          f'h_u rescaled at every step to ratio {R_TARGET} (= the mid-training mean '
          'per-step ratio of lambda_u=1.0, epochs 30-45, three seeds)',
          'G1 vs G6, G6 vs lu0.5 / lu2',
          'a held ratio removes the batch-to-batch variability; the natural mean is '
          '0.79 but its median 0.55, so the typical step carries more U than in G1'))
    for gid, name, mode, title, q, interv, comp, alt in G:
        A.append(Arm(gid, 'U5', name, 'new', title, q, 'H2',
                     interv, 'composition of the weighted U gradient',
                     FINAL + '; ' + GRAD + ' on every step',
                     CONTROLLED, 'G1 = lu1.0 (production), G0 = lu0_nofwd; ' + comp,
                     'from scratch', full, 'gradient intervention statistics (all steps), '
                     'per-part statistics, update norm', comp,
                     alt, args=('--loss_u_weight', '1.0', '--grad_mode', mode)
                     + (('--r_target', str(R_TARGET)) if mode == 'ratio_hold' else ()),
                     stage=3))
    A.append(Arm('G2b', 'U5', 'g2b_aligned_nm', 'new',
                 'Supervised-aligned U gradient, combined norm matched to G1',
                 'is a G2 gain explained by the larger total update?', 'H2',
                 'h_u replaced by a (signed) multiple of g_s such that ||g_s + h~|| '
                 'equals the natural combined norm of the step',
                 'composition of the U gradient (scale-controlled)', FINAL + '; ' + GRAD,
                 CONTROLLED, 'G2, G1', 'from scratch', full, GRAD,
                 'G2b vs G2 and vs G1', 'OPTIONAL: run only if G2 differs from G1',
                 args=('--loss_u_weight', '1.0', '--grad_mode', 'aligned_normmatch'),
                 core=False, exploratory=True, priority='P2', stage=3))

    # ---- U6: checkpoint branches ----------------------------------------------
    common_t = ('same student, EMA, optimizer state and (for the family) the same RNG '
                'state at the fork; same 12-epoch horizon; paired within a seed')
    native_lr = ('the native poly LR at its own scheduled position (0.035 at epoch 52, '
                 'decaying towards 0 by epoch 75)')
    restart_lr = ('LR restarted at LR_mid (the native poly LR at 50% = 0.0536) then '
                  'poly-decayed towards 0 by epoch 75')
    T1 = (('T1-A', 't1a_lo_lr0.1', '0.1', 'native', native_lr, 'low LR x lambda 0.1'),
          ('T1-B', 't1b_lo_lr1.0', '1.0', 'native', native_lr, 'low LR x lambda 1.0'),
          ('T1-C', 't1c_hi_lr0.1', '0.1', 'restart_poly', restart_lr, 'high LR x lambda 0.1'),
          ('T1-D', 't1d_hi_lr1.0', '1.0', 'restart_poly', restart_lr, 'high LR x lambda 1.0'))
    for tid, name, lam, lr, lrtext, cell in T1:
        A.append(Arm(tid, 'U6', name, 'new', f'Late fork from lambda_u=1.0 at epoch {FORK_LATE}: {cell}',
                     'in the late state (epoch 52) does the U term still help once the '
                     'learning rate is restored, or is the late state itself unable to use it? '
                     'And does an acquired gain persist when lambda_u is lowered?', 'H3',
                     f'branch of donor_hi at epoch {FORK_LATE} (70% of training), '
                     f'{EPOCHS - FORK_LATE - 1} epochs to the end of the schedule; '
                     f'lambda_u={lam}; LR = {lrtext}',
                     'learning rate (low / restarted) x lambda_u (0.1 / 1.0)',
                     'EMA / student Dice every 2 epochs after the fork, Dice drop and '
                     'recovery, train-val gap, gradient cosine, ' + GRAD,
                     CONTROLLED + '; ' + common_t,
                     'T1 arms among themselves; T1-B vs the donor s own continuation '
                     '(fork fidelity); T1-A_r2 (fork noise floor)',
                     f'donor_hi fork_ep{FORK_LATE}', f'{EPOCHS - FORK_LATE - 1} epochs (53-74)',
                     'validation curve after the fork, gradient probes, update norm',
                     f'interaction I_LR = (D_highLR,1.0 - D_highLR,0.1) - (D_lowLR,1.0 - D_lowLR,0.1)',
                     'the restarted LR is applied to a state that never saw it at that '
                     'point; Adam moments are restored but their statistics belong to the '
                     'low-LR regime',
                     args=('--loss_u_weight', lam, '--init_checkpoint', fork_hi,
                           '--fork_continue', '--max_epochs', '75')
                     + (('--lr_mode', lr) if lr != 'native' else ()),
                     deps=(('donor_hi', FORK_LATE),), stage=1))
    A.append(Arm('T1-A-R2', 'U6', 't1a_lo_lr0.1_r2', 'new',
                 'Replicate of T1-A (fork noise floor)', 'how big is a branch-to-branch '
                 'difference with no intervention at all?', 'H3',
                 'identical to T1-A from the same checkpoint and RNG state',
                 'none (replicate)', 'T1-A-R2 minus T1-A', CONTROLLED + '; ' + common_t,
                 'T1-A', f'donor_hi fork_ep{FORK_LATE}', f'{EPOCHS - FORK_LATE - 1} epochs',
                 'same as T1-A', 'T1-A-R2 vs T1-A: the noise floor of every T1 contrast',
                 'GPU non-determinism only', args=('--loss_u_weight', '0.1', '--init_checkpoint',
                                                  fork_hi, '--fork_continue', '--max_epochs', '75'),
                 deps=(('donor_hi', FORK_LATE),), core=False, exploratory=True, stage=1))
    T2 = (('T2-A', 't2a_early_0.1', fork_lo_e, '0.1', 'early (epoch %d, 15%%)' % FORK_EARLY),
          ('T2-B', 't2b_early_1.0', fork_lo_e, '1.0', 'early (epoch %d, 15%%)' % FORK_EARLY),
          ('T2-C', 't2c_mid_0.1', fork_lo_m, '0.1', 'middle (epoch %d, 47%%)' % FORK_MID),
          ('T2-D', 't2d_mid_1.0', fork_lo_m, '1.0', 'middle (epoch %d, 47%%)' % FORK_MID))
    for tid, name, fork, lam, state in T2:
        e = FORK_EARLY if fork is fork_lo_e else FORK_MID
        A.append(Arm(tid, 'U6', name, 'new', f'Matched-duration intervention from the {state} of lambda_u=0.1',
                     'is the mid-training state more responsive to the SAME U dose than '
                     'the early state when LR, horizon and data order are matched?', 'H3',
                     f'branch of donor_lo at {state}; lambda_u={lam} for {WINDOW} epochs; '
                     'LR held at LR_mid for all four arms; all four branches start from the '
                     'RNG state of the early checkpoint (same batch order)',
                     'training state (early / middle) x lambda_u (0.1 / 1.0)',
                     'EMA Dice at the end of the window, Dice trajectory, train-val gap, '
                     'gradient ratio / cosine, ' + GRAD,
                     CONTROLLED + '; ' + common_t,
                     'Delta_early = D(T2-B) - D(T2-A); Delta_middle = D(T2-D) - D(T2-C); '
                     'I_state = Delta_middle - Delta_early; T2-A-R2 (fork noise floor)',
                     f'donor_lo fork_ep{e}', f'{WINDOW} epochs',
                     'validation every 2 epochs inside the window, gradient probes',
                     'Delta_middle vs Delta_early',
                     'the middle state also has a more mature teacher and optimizer; '
                     'absolute Dice levels of the two states are not compared',
                     args=('--loss_u_weight', lam, '--init_checkpoint', fork, '--fork_continue',
                           '--fork_rng_from', fork_lo_e, '--lr_mode', 'const',
                           '--max_epochs', str(e + 1 + WINDOW)),
                     deps=(('donor_lo', e), ('donor_lo', FORK_EARLY)), stage=1))
    A.append(Arm('T2-A-R2', 'U6', 't2a_early_0.1_r2', 'new',
                 'Replicate of T2-A (fork noise floor)', 'how big is a branch-to-branch '
                 'difference with no intervention at all?', 'H3',
                 'identical to T2-A from the same checkpoint and RNG state', 'none (replicate)',
                 'T2-A-R2 minus T2-A', CONTROLLED + '; ' + common_t, 'T2-A',
                 f'donor_lo fork_ep{FORK_EARLY}', f'{WINDOW} epochs', 'same as T2-A',
                 'T2-A-R2 vs T2-A: the noise floor of every T2 / T3 contrast',
                 'GPU non-determinism only',
                 args=('--loss_u_weight', '0.1', '--init_checkpoint', fork_lo_e, '--fork_continue',
                       '--fork_rng_from', fork_lo_e, '--lr_mode', 'const',
                       '--max_epochs', str(FORK_EARLY + 1 + WINDOW)),
                 deps=(('donor_lo', FORK_EARLY),), core=False, exploratory=True, stage=1))
    for tid, name, extra, teacher in (
            ('T3-A', 't3a_frozen_earlyT', (), 'the early EMA (frozen at the fork)'),
            ('T3-B', 't3b_frozen_midT', ('--fork_teacher_from', fork_lo_m),
             'the middle EMA of the same trajectory (epoch %d), frozen' % FORK_MID)):
        A.append(Arm(tid, 'U6', name, 'new', f'Early student, frozen {teacher}',
                     'does a more mature teacher let an early student use the U term '
                     'better than its own teacher?', 'H3',
                     f'branch of donor_lo at epoch {FORK_EARLY}; lambda_u=1.0; LR_mid; '
                     f'{WINDOW} epochs; pseudo-labels from a FROZEN teacher: {teacher}',
                     'teacher maturity (early vs middle) at fixed student state',
                     'EMA Dice at the end of the window, pseudo-label confidence / '
                     'selection / foreground fraction, teacher quality on the hidden '
                     'pool (offline), ' + GRAD,
                     CONTROLLED + '; ' + common_t,
                     'T3-B vs T3-A; T3-A vs T2-B (frozen vs live early teacher)',
                     f'donor_lo fork_ep{FORK_EARLY}', f'{WINDOW} epochs',
                     'same as T2; frozen-teacher state in the checkpoint',
                     'T3-B vs T3-A',
                     'a checkpoint intervention, not a deployable schedule: the future '
                     'teacher is used for causal diagnosis only; teacher - student mismatch',
                     args=('--loss_u_weight', '1.0', '--init_checkpoint', fork_lo_e,
                           '--fork_continue', '--fork_rng_from', fork_lo_e, '--lr_mode', 'const',
                           '--max_epochs', str(FORK_EARLY + 1 + WINDOW),
                           '--u_teacher', 'frozen', '--u_freeze_epoch', '0') + extra,
                     deps=(('donor_lo', FORK_EARLY), ('donor_lo', FORK_MID)), stage=1))

    # ---- U7: pseudo-label quality on the hidden-label pool ------------------
    qdep = 'same 10-volume pool, same lambda_u=1.0, same selection mask'
    for qid, name, target, title, interv, comp, alt in (
            ('U7-Q1', 'q1_fix50', 'q1_fix50', 'Partial semantic correction',
             'a random half of the WRONG selected voxels replaced by the ground truth; '
             'everything else unchanged', 'Q1 vs Q0 (and Q2)',
             'the measured corrected fraction is logged, the nominal 50% is not assumed'),
            ('U7-Q3', 'q3_degrade', 'q3_degrade', 'Controlled target degradation',
             'per volume, 2 x the natural number of wrong selected voxels are ADDED: '
             'correct selected foreground voxels are sent to the teacher s own second '
             'choice (anywhere in the organ); error rate x3', 'Q3 vs Q0',
             'the wrong class is the teacher s second choice, a proxy of its confusion '
             'distribution; only foreground voxels are flipped'),
            ('U7-Q4A', 'q4a_boundary', 'q4a_boundary', 'Boundary corruption',
             'as Q3 but the flipped voxels are drawn from the organ BOUNDARY band '
             '(2.5 mm), count-matched with Q4-B', 'Q4-A vs Q4-B',
             'the boundary pool spans all organs, the interior pool is dominated by '
             'large ones: organ composition is not matched (logged per class)'),
            ('U7-Q4B', 'q4b_interior', 'q4b_interior', 'Interior corruption',
             'as Q3 but the flipped voxels are drawn from the organ INTERIOR, '
             'count-matched with Q4-A', 'Q4-A vs Q4-B',
             'see Q4-A')):
        A.append(Arm(qid, 'U7', name, 'new', title,
                     'how does final performance move with the true correctness and the '
                     'spatial structure of the errors in the targets?', 'H4',
                     interv, 'pseudo-label correctness (measured) and error structure',
                     FINAL + '; per-class Dice; GT-verified target quality before / after '
                     'the intervention on every epoch; boundary / interior error counts',
                     CONTROLLED + '; ' + qdep, 'U7-Q0 (gt_teacher) on the same pool',
                     'from scratch', full,
                     'GT-verified target statistics per epoch, U diagnostics',
                     comp + '; quality - performance curve with the MEASURED quality on '
                     'the x-axis (Q3, Q0, Q1, Q2)',
                     alt + '; DIAGNOSTIC / ORACLE arm on the 10-volume hidden-label '
                     'pool, not the production unlabeled pool',
                     args=('--loss_u_weight', '1.0', *HIDDEN, '--mech_target', target),
                     oracle=True, priority='P1', stage=5))

    # ---- U8: extended training ------------------------------------------------
    for lid, name, lam, var in (('L1-A', 'l1a_lu1.0_cont', '1.0', 'lu1.0'),
                                ('L1-B', 'l1b_lu8.0_cont', '8.0', 'lu8')):
        A.append(Arm(lid, 'U8', name, 'new', f'Continuation of lambda_u={lam} from epoch 74',
                     'is the lambda_u=8 deficit a slower convergence or a lasting cost?',
                     'H5',
                     f'branch of the completed production {var} run (epoch 74, full '
                     'state: student, EMA, optimizer, RNG); lambda_u={lam} for 75 more '
                     'epochs; continuation LR = LR_mid * (1 - u)^0.9 over the 75 epochs',
                     'training budget (75 -> 150 epochs) at lambda_u 1.0 vs 8.0',
                     'EMA / student Dice every 2 epochs over 75 more epochs, train Dice, '
                     'losses, gradient ratio, per-class Dice, train-val gap, ' + GRAD,
                     CONTROLLED + '; identical continuation schedule for both arms',
                     'the other L1 arm; the own 75-epoch value',
                     f'production {var} latest.pth (epoch 74)',
                     '75 continuation epochs (75-149)',
                     'full diagnostics over the continuation',
                     'L1-A vs L1-B at epoch 149; each vs its own 75-epoch value',
                     'a warm restart is not a 150-epoch schedule from scratch (L2, '
                     'optional, decides); the LR restart may itself change the ranking',
                     args=('--loss_u_weight', lam, '--init_checkpoint', '@prod_' + var,
                           '--fork_continue', '--schedule_epochs', '150', '--lr_mode',
                           'restart_poly'),
                     core=False, exploratory=True, priority='P2', stage=None,
                     notes=('CANCELLED 2026-12-09 (user): meaningless as a test of H5. The '
                            'schedule has ended at epoch 74 (LR ~0.002); continuing needs a '
                            'warm restart, which is a new optimisation regime, not a longer '
                            'budget. Never run. L2 is the only clean test left.')))
    for lid, name, lam in (('L2-A', 'l2a_lu1.0_150', '1.0'), ('L2-B', 'l2b_lu8.0_150', '8.0')):
        A.append(Arm(lid, 'U8', name, 'new', f'lambda_u={lam}, 150 epochs from scratch',
                     'does a longer schedule remove the high-dose deficit?', 'H5',
                     f'the native schedule stretched to 150 epochs; lambda_u={lam}',
                     'training budget from scratch', FINAL + '; full curves',
                     CONTROLLED.replace('75-epoch', '150-epoch').replace(
                         'seeds 1026 / 2026 / 1024', 'seeds 1026 / 2026 / 1024'),
                     'L2-A vs L2-B at epoch 149; vs the 75-epoch arms U4-R2 / U8-REF8',
                     'from scratch', '150 epochs (75000 iterations)',
                     'full diagnostics', 'L2-A vs L2-B at epoch 149',
                     'OPTIONAL and the ONLY clean test of H5 (L1 was cancelled): about '
                     '13 GPU-hours per run, 78 GPU-hours for 3 seeds; not run unless asked',
                     args=('--loss_u_weight', lam, '--schedule_epochs', '150'),
                     core=False, exploratory=True, priority='P2', stage=6))
    return A


# Execution order (the dispatcher takes the first runnable job in it; one job
# per arm and seed). A new arm carries its stage on the Arm; a shared arm gets
# its stage here because the U-gain chain names blocks, not stages. Shared arms
# are ONE job each and run with the chain's own command into the chain's own
# run directory under the chain's `.chain_running` lock, so the running
# production chains skip what is complete or locked (nothing is run twice).
#   0 donors -> 1 T (forks) -> 2 U4 targets -> 3 gradient arms -> 5 pseudo-label
#   quality -> 6 supplementary / optional.  (Stage 4, extended training, is empty:
#   L1 was cancelled; L2 is optional and waits for a decision.)
SHARED_STAGE = {'U4-A': 2, 'U4-E': 2, 'U4-A2': 2, 'U7-Q0': 5, 'U7-Q2': 5}
SUP_STAGE = 6
RUN_ORDER = (
    'DONOR-HI', 'DONOR-LO',
    'T1-A', 'T1-B', 'T1-C', 'T1-D', 'T1-A-R2', 'T2-A', 'T2-B', 'T2-C', 'T2-D', 'T2-A-R2',
    'T3-A', 'T3-B',
    'U4-A', 'U4-B', 'U4-E', 'U4-C', 'U4-D', 'U4-A2', 'U4-D-NM',
    'G3', 'G2', 'G4', 'G5', 'G6', 'G2b',
    'U7-Q1', 'U7-Q0', 'U7-Q2', 'U7-Q3', 'U7-Q4A', 'U7-Q4B',
    'SUP-TS', 'SUP-F10', 'SUP-F25', 'SUP-VW', 'SUP-P10', 'SUP-P50', 'SUP-P200', 'SUP-LGT',
    'L2-A', 'L2-B',
)
Job = collections.namedtuple('Job', 'key kind stage seq arm seed')


def stage_of(arm):
    """Execution stage of a runnable arm (None for arms that are only read)."""
    if arm.kind == 'new':
        return arm.stage
    if arm.kind == 'shared':
        return SHARED_STAGE.get(arm.id, SUP_STAGE)
    return None


def build_jobs(extra=()):
    """(key, stage, seq, arm, seed) for every runnable (arm, seed), in
    priority order. OPTIONAL arms (priority P2: G2b, L2) stay out of the plan
    until they are named in `extra` (UMECH_EXTRA_ARMS)."""
    extra = set(extra)
    rank = {a: i for i, a in enumerate(RUN_ORDER)}
    jobs = []
    for i, a in enumerate(build_arms()):
        stage = stage_of(a)
        if stage is None:
            continue
        if a.priority == 'P2' and a.id not in extra:
            continue
        for seed in SEEDS:
            jobs.append(Job(f'{a.kind}:{a.id}:{seed}', a.kind, stage, rank.get(a.id, 100 + i),
                            a, seed))
    return sorted(jobs, key=lambda j: (j.stage, j.seq))


def donor_fork_path(donor_name, epoch, seed, new_root=NEW_ROOT):
    return os.path.join(new_root, 'train_u_mech',
                        f'Ep{EPOCHS}bs4_flare22_seed{seed}_label10',
                        'thresh0.95_' + f'um_FLARE10_s{seed}_{donor_name}',
                        f'fork_ep{epoch}.pth')


def arms_by_id():
    return {a.id: a for a in build_arms()}

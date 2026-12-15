# Research Task SGDyna: the experiment registry.
#
# One entry per experiment of the three families (U-gain, U-mech V2, SGDyna)
# with an explicit status, a research priority and the provenance the task
# sheet asks for. The static decisions (what is paused and why, what is kept,
# the commands) live in this file; the live state (completed / running /
# failed) is read from the run directories and from the process table every
# time the registry is loaded, so
#
#   * the scheduler re-reads the EFFECTIVE task list before every claim
#     (is_runnable), whatever an older launcher still has in memory;
#   * the trainers themselves refuse to start a paused arm (guard), the same
#     hot-update principle as refuse_cancelled() of train_u_mech.py;
#   * the chain script asks `registry.py may-run --exp` right before a launch.
#
# Paused experiments keep their configuration, their run directory and every
# result: nothing is deleted, nothing is redefined.
import collections
import json
import os
import re
import subprocess
import sys
import time

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from semi.experiments.sgdyna import config as C  # noqa: E402

STATUS = C.STATUS
PAUSED, ACTIVE, CONDITIONAL = 'PAUSED_BY_RESEARCH_SCOPE', 'PENDING_ACTIVE', 'PENDING_CONDITIONAL'
RUNNING, DONE, FAILED, BLOCKED = 'RUNNING', 'COMPLETED', 'FAILED', 'BLOCKED'
NOT_RUNNABLE = (PAUSED, RUNNING, DONE, FAILED, BLOCKED)

QUEUE_DIR = os.path.join(C.OUT_DIR, 'queue_state')
PROJECT = C.PROJECT_ROOT
PY = C.PY
# U-gain run layout: METHOD/Ep{epochs}bs{bs}_{cfg}_seed{seed}_label{label}/thresh0.95_{exp}
PROTO = {'FLARE5': (75, 4, 'flare22', 5), 'FLARE10': (75, 4, 'flare22', 10),
         'FLARE20': (75, 4, 'flare22', 20), 'SYP2': (3000, 2, 'synapse', 2)}
MECH_SEED, OTHER_SEEDS = 1026, (2026, 1024)
PER_SEED_BLOCKS = ('ref', 'dose', 'timing', 'quantity')
BLOCKS = {
    'ref': ('lu0_nofwd', 'lu0.1', 'lu1.0'),
    'dose': ('lu0.03', 'lu0.3', 'lu0.5', 'lu2', 'lu4', 'lu8'),
    'timing': ('win_0_0.1', 'win_0.1_0.3', 'win_0.3_0.5', 'win_0.5_0.7', 'win_0.7_1.0',
               'win_0_0.3', 'win_0_0.7', 'win_0.3_1.0'),
    'quantity': ('soft_gauss', 'soft_lin', 'normsel_0.1', 'normsel_1.0'),
    'source': ('teacher_student', 'frozen_f10', 'frozen_f25', 'sham_perm', 'sham_roll', 'view_weak'),
    'routing': ('route_nonmastered', 'route_mastered', 'route_small', 'route_nobig', 'balance',
                'balance_fg', 'core_erode1', 'band_only1'),
    'pool': ('pool10', 'pool50', 'pool200', 'pool2', 'pool7', 'uonL_teacher', 'uonL_gt'),
    'gt': ('gt_teacher', 'gt_oracle'),
}
BLOCK_QUESTION = {
    'ref': 'What are the supervised-only floor and the lambda_u = 0.1 / 1.0 FixMatch references?',
    'dose': 'How does the final Dice respond to the unlabeled loss weight lambda_u?',
    'timing': 'In which phase of training is the unlabeled gain made?',
    'quantity': 'Does effective supervised mass (soft gates, selected-voxel normalization) '
                'rather than pseudo-label quality set the gain?',
    'source': 'Who has to make the targets (EMA / student / frozen teacher) and what may they point at?',
    'routing': 'Which pseudo-label classes / voxels carry the gain?',
    'pool': 'How many and which unlabeled volumes are needed: does real unlabeled data add '
            'learning constraints that labelled-case consistency cannot?',
    'gt': 'With ground truth available for the U pool: GT-verified pseudo-labels and a '
          'ground-truth-target oracle of the same pool.',
}
BLOCK_HYP = {'ref': 'reference', 'dose': 'reference', 'timing': 'reference', 'quantity': 'reference',
             'source': 'H2', 'routing': 'H2', 'pool': 'H3', 'gt': 'H1'}
PAUSE = {
    'routing': ('Class routing changes supervised coverage, gradient magnitude and gradient '
                'direction at once; it cannot isolate the gradient-dynamic mechanism of '
                'SGDyna.', 'explicit re-activation by the research lead (not automatic)'),
    'pool_small': ('A pool-size sweep (10 / 50) is a dose experiment; SGDyna keeps ONE '
                   'intermediate pool (pool200) against Full2000 and the labelled pool.',
                   'explicit re-activation by the research lead (not automatic)'),
    'uonL_gt': ('The GT-target arm on the labelled cases duplicates the hidden-GT arms of the '
                'gt block; only the label-free counterpart uonL_teacher is kept.',
                'explicit re-activation by the research lead (not automatic)'),
    'quantity': ('Soft confidence gating and selected-voxel normalization were completed on '
                 'seed 1026; the cross-seed repetitions add no mechanism evidence.',
                 'explicit re-activation by the research lead (not automatic)'),
    'syp2': ('SYP2 has ground truth for its real unlabeled pool and stays valuable; it is not '
             'run in this round. At most a few targeted replications are proposed after the '
             'FLARE10 results, never the full set automatically.',
             'FLARE10 mechanism results; then a small named subset only'),
    'transfer': ('No cross-label-count / cross-seed dose study in this round.',
                 'explicit re-activation by the research lead (not automatic)'),
}
# 2026-12-10: the explicit re-activation the three resume conditions above ask for. The research
# lead restored the five remaining routing arms and the three small-pool arms and had them queued
# LAST: P1, after the four retained arms of the sheet. Nothing else of the paused scope moves
# (quantity 8, SYP2 27, transfer 18 stay paused); route_small keeps its place in the paused
# routing scope (it was running at the reorganization and a running training is never stopped).
REACTIVATED_AT = '2026-12-10 15:35'
REACTIVATED = ('route_nobig', 'balance', 'balance_fg', 'core_erode1', 'band_only1',       # routing (5)
               'pool10', 'pool50', 'uonL_gt')                                            # data pool (3)
HIDDEN_GT = dict(
    source='train_l.txt lines 11-20 (labelled-list cases NOT used as labelled; u_data.resolve_u_pool)',
    category='B',
    finding=('10 in-domain volumes with ground truth in labeled_h5. They are NOT part of the '
             '2000-volume real unlabeled pool (train_u.txt: Case_00001 ... Case_02000, disjoint), '
             'they never received ground-truth supervision in the FLARE10 runs (labelnum = 10), '
             'and they do not overlap the validation set (val.txt, disjoint). They are therefore '
             'an independent extra 10-case pool (category B), not hidden-GT members of the real U '
             'pool: results on them cannot stand for the learning state of the 2000-volume pool.'),
    oracle=('gt_oracle keeps the teacher-confidence selection (conf >= 0.95 & valid computed '
            'from the EMA teacher on the weak view) and only swaps the target for the ground '
            'truth: it is a MASKED oracle, not a full-supervision upper bound. The definition is '
            'left as registered; no full-oracle training is added.'),
    evidence=dict(n_hidden=10, n_hidden_with_gt=10, hidden_in_real_u_pool=0,
                  hidden_previously_supervised=0, hidden_in_validation=0))


# ---------------------------------------------------------------------------
# the U-gain arm catalog, read off the chain's list mode
# ---------------------------------------------------------------------------

def u_gain_catalog():
    """Every arm the U-gain chain can launch, with its exact command."""
    env = dict(os.environ, U_GAIN_PRINT='1')
    out = subprocess.run(['bash', os.path.join(PROJECT, 'scripts', 'run_u_gain_chain.sh'),
                          '6', 'list'], cwd=PROJECT, env=env, capture_output=True, text=True).stdout
    arms, setting, blocks = [], None, ()
    for line in out.splitlines():
        m = re.match(r'# research chain: u-gain (\S+) seed(\d+) blocks=(.*)$', line)
        if m:
            setting, blocks = m.group(1), tuple(m.group(3).split())
            continue
        if not line or line.startswith('#') or line.startswith('='):
            continue
        parts = line.split()
        variant, argv = parts[0], parts[1:]
        seeds = (int(argv[argv.index('--seed') + 1]),)
        block = next(b for b, names in BLOCKS.items() if variant in names)
        if setting in ('FLARE10', 'FLARE5', 'FLARE20') and block in PER_SEED_BLOCKS:
            seeds = (MECH_SEED,) + OTHER_SEEDS
        for seed in seeds:
            a = list(argv)
            a[a.index('--seed') + 1] = str(seed)
            i = a.index('--exp')
            exp = a[i + 1]
            if seed != int(argv[argv.index('--seed') + 1]):
                exp = re.sub(r'_s\d+_', f'_s{seed}_', exp)
                a[i + 1] = exp
            arms.append(dict(setting=setting, seed=seed, variant=variant, block=block,
                             exp=exp, argv=a))
    # the replicate runs of the noise profile (same seed and settings, run again)
    for setting in ('FLARE10',):
        for seed in (MECH_SEED,) + OTHER_SEEDS:
            for variant in BLOCKS['ref']:
                base = next(x for x in arms if x['setting'] == setting and x['seed'] == seed
                            and x['variant'] == variant)
                a = list(base['argv'])
                i = a.index('--exp')
                a[i + 1] = a[i + 1] + '_r2'
                arms.append(dict(setting=setting, seed=seed, variant=variant + '_r2',
                                 block='replicate', exp=a[i + 1], argv=a))
    return arms


def ug_run_dir(arm):
    epochs, bs, ds, label = PROTO[arm['setting']]
    return os.path.join(C.UGAIN_ROOT, 'train_u_gain',
                        f'Ep{epochs}bs{bs}_{ds}_seed{arm["seed"]}_label{label}',
                        f'thresh0.95_{arm["exp"]}')


# launch order inside P1: the sheet lists pool200 and uonL_teacher before the conditionally retained
# GT arms; the eight arms restored on 2026-12-10 (REACTIVATED_AT) come after all four of them
UG_ORDER = {'active': 10, 'conditional': 20, 'restored': 30}


def _ug_overrides(arm):
    """The ONE change of a kept arm relative to its original command: every pool-size arm draws a
    case-level random sample (the sorted prefix of train_u may carry a source or order bias)."""
    if arm['setting'] == 'FLARE10' and arm['seed'] == MECH_SEED \
            and arm['variant'] in ('pool200', 'pool10', 'pool50') and '--u_pool_sample' not in arm['argv']:
        # (the chain catalog carries the flags for pool200 since 2026-12-10; never twice)
        return ['--u_pool_sample', 'random', '--u_pool_seed', str(arm['seed'])]
    return []


def _ug_decision(arm):
    v, b, s = arm['variant'], arm['block'], arm['seed']
    ref = f'ug_FLARE10_s{s}_lu1.0'
    if b == 'replicate':
        return dict(priority='P2', status=None, hyp='reference', group='noise_floor',
                    question='Run-to-run noise floor: the same seed and settings run again.',
                    reference=ref, origin='from scratch (replicate)')
    if setting_paused(arm) and b == 'gt':
        reason, resume = PAUSE['syp2'], PAUSE['syp2'][1]
        return dict(priority='P2', status=PAUSED, hyp=BLOCK_HYP['gt'], group=arm['setting'],
                    question=BLOCK_QUESTION['gt'], reference=f'ug_{arm["setting"]}_s{s}_lu1.0',
                    origin='from scratch', pause_reason=reason, resume_condition=resume, note='')
    # the restored arms exist on FLARE10 only: the SYP2 arms of the same names and seed stay paused
    if arm['setting'] == 'FLARE10' and s == MECH_SEED and v in REACTIVATED:
        was = 'routing' if b == 'routing' else ('pool_small' if v != 'uonL_gt' else 'uonL_gt')
        return dict(priority='P1', status=ACTIVE, hyp=BLOCK_HYP[b], group=b,
                    question=BLOCK_QUESTION[b], reference=ref, origin='from scratch',
                    order=UG_ORDER['restored'] + REACTIVATED.index(v),
                    note=(f'Restored at {REACTIVATED_AT} by the research lead and queued last (P1, after the '
                          f'four retained arms). Paused at the reorganization because: {PAUSE[was][0]}'))
    if v in ('pool200', 'uonL_teacher'):
        if v == 'pool200':
            q = ('Does a 200-volume pool give the gain of the full 2000-volume pool? '
                 'Fixed-model and trained-model gradient diversity of a smaller real pool (Experiment E).')
            note = ('PROTOCOL CHANGE (SGDyna): the real train_u list is sorted (Case_00001 ...), '
                    'so the sorted first 200 volumes may carry a source or order bias. pool200 now '
                    'draws a case-level random sample without replacement, numpy RandomState(1026), '
                    'fixed once and recorded (pool200_random_s1026.txt). Optimizer steps, batch size, '
                    'augmentation and budget are unchanged. pool10 and pool50 (restored '
                    f'{REACTIVATED_AT}) follow the same rule at their own sizes: three independent '
                    'draws of the same seed, not nested samples.')
        else:
            q = ('Does extra pseudo-label consistency on the 10 cases that already carry ground-truth '
                 'supervision replace the constraints of 2000 additional real images?')
            note = ('Not a pure data-amount control: the labelled cases differ from the U pool in '
                    'training exposure and fit, and they are not part of the random samples of the pool arms.')
        return dict(priority='P1', status=ACTIVE, hyp='H3', group='data_pool', question=q,
                    reference=ref, origin='from scratch', note=note, order=UG_ORDER['active'])
    if b == 'gt':
        return dict(priority='P1', status=CONDITIONAL, order=UG_ORDER['conditional'], hyp='H1', group='hidden_gt',
                    question=BLOCK_QUESTION['gt'] + ' Pool: the 10 hidden-GT labelled-list cases.',
                    reference=f'ug_FLARE10_s{s}_lu1.0 (same seed; not the same pool)',
                    origin='from scratch; same seed, initial model state, sampling, augmentation, '
                           'budget, U loss type and lambda_u = 1.0 as the other gt arm',
                    condition='hidden-GT provenance verified as category B (see hidden_gt)',
                    name=('masked oracle (teacher-confidence mask kept)' if v == 'gt_oracle'
                          else 'teacher pseudo-labels with GT-verified quality'),
                    note='Results stand for an independent extra 10-case pool, not for the 2000-volume U pool.')
    reason, resume, note = None, None, ''
    if setting_paused(arm):
        reason, resume = PAUSE['syp2'] if arm['setting'] == 'SYP2' else PAUSE['transfer']
    elif b == 'routing' and v not in ('route_nonmastered', 'route_mastered'):
        reason, resume = PAUSE['routing']
        if v == 'route_small':
            note = ('Started at 2026-12-10 10:59 by the GPU-5 chain launcher that was already '
                    'alive when the reorganization began; that launcher (and the GPU-6 one) was '
                    'stopped at 11:15 so that it could claim no further arm. A running training '
                    'is never stopped: route_small is left to complete and is reported as RUNNING '
                    f'inside the paused routing scope. The five other routing arms were restored at '
                    f'{REACTIVATED_AT} (REACTIVATED); route_small stays in the paused scope.')
    elif b == 'pool' and v in ('pool10', 'pool50'):
        reason, resume = PAUSE['pool_small']
    elif v == 'uonL_gt':
        reason, resume = PAUSE['uonL_gt']
    elif b == 'quantity' and s != MECH_SEED:
        reason, resume = PAUSE['quantity']
    status = PAUSED if reason else None
    # every other arm (ref / dose / timing / quantity 1026 / source / route_nonmastered /
    # route_mastered) is a completed historical result: reference only, never re-run
    historical = status is None and v not in ('pool200', 'uonL_teacher')
    return dict(priority='P2' if (status or historical) else 'P1', status=status,
                hyp=BLOCK_HYP.get(b, 'reference'),
                group=arm['setting'] if status else b,
                question=BLOCK_QUESTION.get(b, ''), reference=ref,
                origin='from scratch', pause_reason=reason, resume_condition=resume, note=note)


def setting_paused(arm):
    return arm['setting'] in ('SYP2', 'FLARE5', 'FLARE20')


# ---------------------------------------------------------------------------
# the U-mech V2 arms (registry of Research Task V2) and the SGDyna experiments
# ---------------------------------------------------------------------------

def v2_entries():
    from semi.experiments import umech_v2_arms as A
    out = []
    for a in A.build_arms():
        exp = a.argv[a.argv.index('--exp') + 1] if a.argv else None
        run_dir = A.run_dir(a) if a.argv else None
        train = a.kind in ('train', 'reuse')
        out.append(dict(
            id=f'v2:{a.id}', family='umech_v2', label=a.id, kind='train' if train else 'offline',
            group=a.group, seed=C.SEED, exp=exp, run_dir=run_dir,
            command=(list(a.argv) if train else None),
            research_priority='P0' if train else 'P1',
            end_epoch=((int(a.argv[a.argv.index('--max_epochs') + 1]) - 1) if a.group == 'U6' else None),
            status=None, hypothesis_id='H1-H6 (V2 registry)',
            scientific_question=a.question[:300], comparison_group=a.group,
            reference_run=C.REF_EXP if a.id != 'REF' else 'itself',
            checkpoint_origin=(a.init or 'none'),
            offline_outputs=[os.path.join(C.V2_RESULTS, f) for f in _V2_OFFLINE.get(a.id, [])],
            notes=a.intervention[:300]))
    return out


_V2_OFFLINE = {'PROBE': ['offline/probe_summary.csv'], 'Q': ['offline/quality_checkpoints.csv'],
               'REP': ['offline/representation.csv'], 'SCALE': ['offline/adam_scale_summary.csv'],
               'EPS': ['offline/adam_epsilon.csv']}

D_TAG = {'D0': 'natural_anchor', 'D1': 'group_mean', 'D2': 'block_isotropic', 'D3': 'structured'}
D_ORDER = {'D3': 0, 'D2': 1, 'D1': 2, 'D0': 3}       # launch order: the D2-D3 contrast first
D_QUESTION = {
    'D0': 'Natural FixMatch branch (one uniformly drawn member of the K = 4 group per step): the in-matrix reference.',
    'D1': 'Is the conditional mean U gradient alone enough to keep the natural learning behaviour (variance reduced 4x)?',
    'D2': 'Does generic block-isotropic noise of the natural per-module energy restore what the mean loses?',
    'D3': 'Does the structured low-rank covariance of the real U gradients matter beyond their energy (same first two conditional moments as D0)?'}


def d_command(mode):
    return [PY, 'semi/experiments/train_u_mech.py', *C.FIXED, *C.DIAG,
            '--save_full_epochs', C.BRANCH_SAVE_EPOCHS, '--exp', d_exp(mode), '--resume',
            '--init_checkpoint', C.fork(C.BRANCH_FORK_EPOCH), '--fork_continue',
            '--max_epochs', str(C.BRANCH_MAX_EPOCHS), '--sgdyna_mode', mode,
            '--sgdyna_group', str(C.GROUP_SIZE), '--sgdyna_log_every', str(C.SGDYNA_LOG_EVERY)]


def d_exp(mode):
    return f'sg_{C.DATASET}_s{C.SEED}_{mode}_{D_TAG[mode]}'


def sgdyna_entries():
    out = []
    for mode in ('D0', 'D1', 'D2', 'D3'):
        out.append(dict(
            id=f'D:{mode}', family='sgdyna', label=f'{mode} {D_TAG[mode]}', kind='train',
            group='drift_diffusion', seed=C.SEED, exp=d_exp(mode), run_dir=C.ref_dir(d_exp(mode)),
            command=d_command(mode), research_priority='P0', order=D_ORDER[mode], status=ACTIVE,
            hypothesis_id='H5', scientific_question=D_QUESTION[mode], comparison_group='D0-D3',
            reference_run=f'REF at epochs 35-44 ({C.REF_EXP}); T3 is NOT the reference '
                          '(constant LR-M instead of the native schedule)',
            checkpoint_origin=C.fork(C.BRANCH_FORK_EPOCH),
            budget=f'{C.BRANCH_DURATION_EPOCHS} epochs x {C.ITERS_PER_EPOCH} steps = {C.BRANCH_STEPS} '
                   f'optimizer steps, K = {C.GROUP_SIZE} U batches per step, lambda_u = 1.0, native poly LR',
            notes='Branch of the full REF state at the end of epoch 34 (student, EMA teacher, AdamW '
                  'moments, optimizer step, trigger state, python / numpy / torch CPU / torch CUDA RNG). '
                  'Not saved by the checkpoint format and therefore not restored: AMP GradScaler '
                  '(the reference loop uses no AMP), sampler / DataLoader state (the fork lies on an '
                  'epoch boundary). The loop applies no gradient clipping.'))
    eps = [c[0] for c in C.CHECKPOINTS]

    # memory cap of a job next to a running training (GB reserved by PyTorch): the default
    # is the scheduler's; a pass needs more when its peak comes close to the default
    MEM_GB = {'C:adamw_counterfactual': C.PASS_MEM_GB['C'], 'F:function_space': C.PASS_MEM_GB['C'],
              'G:local_curvature': C.PASS_MEM_GB['G']}

    # passes that read the states of a whole training trajectory rather than the four REF checkpoints
    ORIGIN = {'temporal': ('REF (natural FixMatch, seed 2026) and its D0-D3 branches',
                           'REF snapshots at epochs 34 / 40 / 44 and the full states fork_ep39 / fork_ep44 of D0-D3'),
              'endpoint_val_loss': ('REF (natural FixMatch, seed 2026) at epoch 44 against its D0-D3 branches',
                                    'REF snapshot at epoch 44 (ep44_*.pth) and fork_ep44.pth of D0-D3'),
              'pool_val_loss': ('the seed-1026 natural runs (Full2000) and their pool arms',
                                'saved states ep<E>.pth of the runs at their common epoch; latest.pth of a finished run')}

    def diag(exp):
        return [PY, 'semi/experiments/sgdyna_diagnostics.py', '--experiment', exp]

    offline = [
        ('A:counterfactual_supervision', 'Experiment A: counterfactual supervision gradient decomposition',
         'H1', 'P0', 10, 'counterfactual_supervision', diag('A'),
         'What of the true supervised gradient does the pseudo-label gradient keep, what does '
         'confidence filtering remove, and how much do wrong pseudo-labels add?',
         [f'offline/A_counterfactual_{e}.csv' for e in eps] + ['tables/08_GT_Gradient_Recovery.csv']),
        ('B:gradient_distribution', 'Experiment B: real unlabeled gradient diversity',
         'H3', 'P0', 11, 'gradient_distribution', diag('B'),
         'Do real U gradients carry directions outside the empirical supervised subspace, more than '
         'held-out supervised batches and than norm-matched random gradients?',
         [f'offline/B_distribution_{e}.csv' for e in eps]
         + [f'offline/B_subspace_{e}.csv' for e in eps] + ['tables/13_Gradient_Subspace.csv']),
        ('C:adamw_counterfactual', 'Experiment C: task utility and real AdamW counterfactual updates',
         'H4', 'P0', 12, 'adamw_counterfactual', diag('C'),
         'Do the complementary directions have independent task utility under the real AdamW update (C0-C8)?',
         [f'offline/C_adamw_{e}.csv' for e in eps] + [f'offline/C_organ_{e}.csv' for e in eps]
         + [f'offline/C_case_{e}.csv' for e in eps] + ['tables/16_AdamW_Virtual_Update.csv']),
        ('F:function_space', 'Experiment F: function-space evolution (written by the Experiment C pass: '
         'AdamW virtual update, centered logits, true-class margin, correction / regression)',
         'H4/H6', 'P1', 13, 'function_space', diag('C'),
         'Do parameter-space differences change the prediction function, and do they correct '
         'initially wrong voxels?', [f'offline/F_function_{e}.csv' for e in eps]
         + ['tables/14_Functional_Diversity.csv']),
        ('P:paired_sets', 'Experiment P: paired gradient sets on one state (Full GT / Masked GT / Masked pseudo '
         'against Real U / Joint, same K and batch size) and the data-variation decomposition '
         '(augmentation / patch / patient, middle checkpoint)',
         'H2/H3', 'P1', 15, 'paired_sets', diag('P'),
         'Do the counterfactual supervision gradients span the directions real U gradients have, and how much of '
         'the U gradient variance comes from augmentation, patch content and patient identity?',
         [f'offline/P_sets_{e}.csv' for e in eps] + [f'offline/P_overlap_{e}.csv' for e in eps]
         + ['offline/P_variation_ep34.csv', 'tables/12_Covariance_Spectrum.csv']),
        ('T:temporal_coherence', 'Experiment (13.5): actual trajectory coherence of REF and D0-D3 from the saved '
         'epoch 34 / 39 (40) / 44 checkpoints (needs the epoch-44 checkpoints of all D arms)',
         'H5/H6', 'P0', 17, 'temporal', diag('T'),
         'How coherent are consecutive parameter / function displacements and fixed-batch gradients across 2500-step intervals?',
         ['offline/T_temporal.csv', 'offline/T_cross_arm.csv', 'tables/21_Temporal_Coherence.csv']),
        ('V:endpoint_val_loss', 'Validation loss (cross-entropy) and Dice of the epoch-44 states of REF and '
         'D0-D3 on the validation set (the training loop validates Dice only; needs the epoch-44 state '
         'of every arm; measured arms are kept, a missing arm is waited for)',
         'H5', 'P0', 18, 'endpoint_val_loss', diag('V'),
         'Do the branches differ from REF in validation loss at the endpoint, and does the loss rank them '
         'as the Dice does?',
         ['offline/V_val_loss_cases.csv', 'offline/V_val_loss_summary.csv', 'tables/18_Drift_Diffusion.csv']),
        ('W:pool_val_loss', 'Trained-model comparison of the data pools (11.3): validation loss of the saved states of the '
         'natural runs and of the pool arms at the latest epoch common to every started run, and of the final state of a '
         'finished run (a snapshot: the pool arms are still training when the pass runs)',
         'H3', 'P1', 19, 'pool_val_loss', diag('W'),
         'Do the trained pool arms differ from the natural runs in validation loss at the same training stage?',
         ['offline/W_pool_val_loss_summary.csv', 'tables/20_Data_Pool_Diversity.csv']),
        ('G:local_curvature', 'Experiment G: directional supervised curvature and gradient coherence',
         'H6', 'P1', 14, 'curvature', diag('G'),
         'Are useful complementary directions weakly constrained by the supervised loss? (not a proof '
         'of escaping a local minimum)', ['offline/G_curvature_ep34.csv', 'tables/22_Local_Curvature.csv']),
        ('E:data_pool_fixed', 'Experiment E (fixed model): gradient diversity of Full2000 / Pool200 / LPool10',
         'H3', 'P1', 15, 'data_pool', diag('E'),
         'At a fixed seed-1026 reference state, how does the input pool change the gradient distribution?',
         ['offline/E_pool_full2000.csv', 'offline/E_pool_pool200.csv', 'offline/E_pool_lpool10.csv',
          'offline/E_pool_summary.csv', 'offline/E_pool_utility.csv', 'tables/pool200_random_s1026.txt',
          'tables/20_Data_Pool_Diversity.csv']),
        ('C:g5_conflict', 'G5 detailed conflict analysis (existing mech_grad.csv of REF and G5)',
         'H4', 'P0', 20, 'g5_conflict',
         [PY, 'semi/experiments/sgdyna_report.py', '--g5'],
         'How much gradient energy does conflict removal take away, and does it lower the joint '
         'gradient norm or the actual AdamW update?', ['tables/17_G5_Conflict_Analysis.csv']),
        ('X:existing_results', 'Integration of existing results (REF, G1-G6, U4, T1-T6, routes, '
         'PROBE / Q / REP / SCALE / EPS)', 'H1-H6', 'P0', 21, 'integration',
         [PY, 'semi/experiments/sgdyna_report.py', '--integrate'],
         'What is already known before SGDyna (final EMA Dice as the primary metric; G2 best vs final)?',
         ['tables/05_Existing_U4_G_T.csv', 'tables/21_Temporal_Coherence.csv']),
    ]
    for iid, label, hyp, pri, order, group, cmd, q, files in offline:
        needs_gpu = any('sgdyna_diagnostics.py' in x for x in cmd)
        # what proves that the job finished: the offline/ files of a GPU job (its tables/ files
        # are made by the report step), or, for a report-style job, the tables it writes itself
        own = [f for f in files if f.startswith('offline/')] if needs_gpu else list(files)
        out.append(dict(
            id=iid, family='sgdyna', label=label, kind='offline', group=group, seed=None,
            exp=None, run_dir=None, command=cmd, research_priority=pri, order=order,
            status=ACTIVE, hypothesis_id=hyp, scientific_question=q, comparison_group=group,
            reference_run=(C.UGAIN_REF_DIR if group == 'data_pool' else
                           ORIGIN[group][0] if group in ORIGIN else 'REF checkpoints 10 / 34 / 52 / 74'),
            checkpoint_origin=('seed-1026 lu1.0 final state' if group == 'data_pool'
                               else ORIGIN[group][1] if group in ORIGIN
                               else 'REF full states (fork_ep10 / 34 / 52, latest.pth)'),
            offline_outputs=[os.path.join(C.OUT_DIR, f) for f in own],
            needs_gpu=needs_gpu, mem_gb=MEM_GB.get(iid),
            notes='Outputs: ' + ', '.join(files[:2]) + (' ...' if len(files) > 2 else '')))
    return out


# ---------------------------------------------------------------------------
# live state
# ---------------------------------------------------------------------------

def _summary(run_dir):
    try:
        with open(os.path.join(run_dir, 'experiment_summary.json')) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _final_ema(run_dir, epoch=None):
    """Final EMA Dice: last validation row of validation_curve.csv."""
    path = os.path.join(run_dir, 'validation_curve.csv')
    try:
        import csv
        best = None
        with open(path) as fh:
            for row in csv.DictReader(fh):
                if row.get('model') == 'ema' and row.get('mdice') not in ('', None):
                    if epoch is None or int(float(row['epoch'])) <= epoch:
                        best = (int(float(row['epoch'])), float(row['mdice']))
        return best
    except (OSError, ValueError, KeyError):
        return None


def live_exps():
    """{--exp value: [pid, ...]} of every live training process (workers included)."""
    out = collections.defaultdict(list)
    me = os.getpid()
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as fh:
                cmd = fh.read().split(b'\0')
        except OSError:
            continue
        if b'--exp' in cmd and any(b'train_u_gain.py' in x or b'train_u_mech.py' in x
                                   for x in cmd):
            i = cmd.index(b'--exp')
            if i + 1 < len(cmd):
                out[cmd[i + 1].decode(errors='ignore')].append(int(d))
    return out


def _alive(pid):
    try:
        os.kill(int(pid), 0)                  # signal 0: an existence probe, never a signal
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    try:
        # a process that ended and was not reaped yet by its parent (a zombie, e.g. a probe the scheduler
        # has not polled yet) exists for signal 0 but is not alive
        with open(f'/proc/{int(pid)}/stat') as fh:
            return fh.read().rsplit(')', 1)[-1].split()[0] != 'Z'
    except (OSError, ValueError, IndexError):
        return True


def chain_lock_active(run_dir):
    """The U-gain chain's .chain_running lock with a live holder."""
    try:
        holder = open(os.path.join(run_dir, '.chain_running')).read().strip()
    except OSError:
        return False
    return bool(holder) and _alive(holder)


def expected_end(entry):
    if entry['id'].startswith('D:'):
        return C.BRANCH_LAST_EPOCH
    if entry['family'] == 'umech_v2':
        from semi.experiments import umech_v2_arms as A
        return entry.get('end_epoch') or A.EPOCHS - 1
    if entry['family'] == 'u_gain':
        return PROTO.get(entry.get('setting'), PROTO['FLARE10'])[0] - 1
    return entry.get('end_epoch')


def done_marker(eid):
    """Time at which the scheduler saw this job exit with code 0 (queue_state/done.json)."""
    try:
        with open(os.path.join(C.OUT_DIR, 'queue_state', 'done.json')) as fh:
            return json.load(fh).get(eid)
    except (OSError, ValueError):
        return None


def claimed_alive(eid):
    """Is the job process the scheduler launched for this entry alive?"""
    try:
        with open(os.path.join(C.OUT_DIR, 'queue_state', 'claims.json')) as fh:
            c = json.load(fh).get(eid) or {}
    except (OSError, ValueError):
        return False
    return bool(c.get('pid')) and _alive(c.get('pid'))


def live_state(entry):
    """(state, info) from the run directory and the process table."""
    if entry['kind'] == 'offline':
        files = entry.get('offline_outputs') or []
        done = (bool(files) and all(os.path.exists(f) for f in files)) or bool(done_marker(entry.get('id')))
        return (DONE if done else RUNNING if claimed_alive(entry.get('id')) else None), dict(outputs=files)
    run_dir = entry.get('run_dir')
    if not run_dir:
        return None, {}
    s = _summary(run_dir)
    end = expected_end(entry)
    info = dict(final_epoch=None, final_ema=None, best_ema=None, live=False)
    if s:
        info.update(status=s.get('status'), final_epoch=s.get('final_epoch'),
                    best_ema=s.get('best_mdice_ema'))
    if s and s.get('status') == 'completed' and (end is None or int(s.get('final_epoch', -1)) == end):
        fin = _final_ema(run_dir, end)
        info['final_ema'] = fin[1] if fin else None
        info['final_epoch'] = fin[0] if fin else s.get('final_epoch')
        return DONE, info
    pids = live_exps().get(entry.get('exp') or '', []) if entry.get('exp') else []
    if pids or chain_lock_active(run_dir):
        info['live'], info['pids'] = True, pids
        return RUNNING, info
    if s and s.get('status') not in (None, 'completed') and str(s.get('status', '')).startswith('failed'):
        return FAILED, info
    return None, info


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

def build(with_state=True):
    entries = []
    for arm in u_gain_catalog():
        dec = _ug_decision(arm)
        argv = arm['argv'] + _ug_overrides(arm)
        entries.append(dict(
            id=f"ug:{arm['setting']}:s{arm['seed']}:{arm['variant']}", family='u_gain',
            label=f"{arm['setting']} s{arm['seed']} {arm['variant']}", kind='train',
            group=dec['group'], setting=arm['setting'], seed=arm['seed'], block=arm['block'],
            exp=arm['exp'], run_dir=ug_run_dir(arm), command=[PY, *argv],
            research_priority=dec['priority'], status=dec['status'] or ACTIVE, order=dec.get('order', 50),
            hypothesis_id=dec['hyp'], scientific_question=dec['question'],
            comparison_group=dec['group'], reference_run=dec['reference'],
            checkpoint_origin=dec['origin'],
            pause_reason=dec.get('pause_reason'), resume_condition=dec.get('resume_condition'),
            notes=dec.get('note', '')))
        if dec.get('condition'):
            entries[-1]['condition'] = dec['condition']
            entries[-1]['condition_met'] = hidden_gt_ok()
            entries[-1]['display_name'] = dec.get('name', '')
    entries += v2_entries() + sgdyna_entries()
    hidden_gt_evidence()
    for e in entries:
        e.setdefault('pause_reason', None)
        e.setdefault('resume_condition', None)
        e.setdefault('notes', '')
        e.setdefault('order', 50)
        if e['kind'] == 'offline' and e['status'] is None:
            e['status'] = ACTIVE
    for e in entries:
        e['base_status'] = e['status']          # the decision, before any live state
    if with_state:
        refresh(dict(experiments=entries))
    return dict(
        task='Research Task SGDyna: Understanding Semi-Supervised Learning through Structured '
             'Gradient Dynamics', written=time.strftime('%Y-%m-%d %H:%M:%S'),
        status_vocabulary=list(STATUS),
        fixed_configuration=dict(C.SHEET, verified_against_ref=verify_ref()),
        queues_at_reorganization=snapshot_counts(),
        reactivation=dict(
            when=REACTIVATED_AT, by='research lead',
            what='eight paused U-gain arms restored and queued last',
            arms=[f'ug:FLARE10:s{MECH_SEED}:{v}' for v in REACTIVATED],
            scope=dict(routing=5, data_pool=3), still_paused=dict(quantity=8, SYP2=27, transfer=18),
            order=('P1, order %d..%d, after the four retained arms of the sheet'
                   % (UG_ORDER['restored'], UG_ORDER['restored'] + len(REACTIVATED) - 1)),
            protocol='pool10 / pool50 use the pool200 sampling rule (case-level random sample, seed = run seed)',
            reason='request of the research lead (2026-12-10): run the routing and data-pool arms after the '
                   'retained ones'),
        hidden_gt=HIDDEN_GT,
        gpu_policy=dict(authorised=list(C.AUTHORISED_GPUS),
                        refused='3 / 4 / 7 belong to other users',
                        rule='a GPU is used only when it is free; nothing is ever killed'),
        experiments=entries)


def hidden_gt_evidence(base_dir='./data/FLARE22-320', labelnum=10):
    """Category of the hidden-GT pool, computed from the split files: A = inside the
    real U pool, B = independent extra cases, C = previously supervised, D = validation."""
    try:
        from semi.experiments.common.u_data import read_split
        lab, unlab, val = (read_split(base_dir, n) for n in ('train_l', 'train_u', 'val'))
    except OSError:
        return HIDDEN_GT['category']            # keep the recorded finding
    hidden, labelled = lab[labelnum:], lab[:labelnum]
    ev = dict(n_hidden=len(hidden), n_hidden_with_gt=sum(
        'label' in _h5_keys(os.path.join(base_dir, 'labeled_h5', f'{n}.h5')) for n in hidden),
        hidden_in_real_u_pool=len(set(hidden) & set(unlab)),
        hidden_previously_supervised=len(set(hidden) & set(labelled)),
        hidden_in_validation=len(set(hidden) & set(val)))
    if ev['hidden_in_validation']:
        cat = 'D'
    elif ev['hidden_previously_supervised']:
        cat = 'C'
    elif ev['hidden_in_real_u_pool']:
        cat = 'A'
    else:
        cat = 'B'
    HIDDEN_GT.update(category=cat, evidence=ev)
    return cat


def _h5_keys(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return set(f.keys())


def hidden_gt_ok():
    return HIDDEN_GT['category'] in ('A', 'B') and not HIDDEN_GT['evidence'].get('hidden_in_validation')


def verify_ref():
    try:
        observed, diffs = C.verify_against_ref()
        return dict(observed=observed, differences_from_task_sheet=diffs)
    except (OSError, ValueError, KeyError) as exc:       # no data root on this machine
        return dict(error=repr(exc))


def snapshot_counts():
    return dict(
        at_task_sheet=dict(pending_u_gain=66, pending_umech_v2=4,
                           paused=dict(routing=6, data_pool=3, quantity=8, SYP2=27, transfer=18),
                           total_paused=62, retained_u_gain=4, retained_umech_v2=4),
        running_at_task_sheet=['route_nonmastered', 'route_mastered', 'U4D_feat', 'T1', 'T2'],
        note=('Recounted from the live state at the reorganization: T1-T4 had completed and T5 / T6 '
              'started at 11:08, route_nonmastered completed and the stale GPU-5 launcher had started '
              'route_small (10:59), route_mastered finished at 11:16. route_small is left running '
              '(a running training is never stopped); it belongs to the paused routing scope.'))


def write(path=C.REGISTRY):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    reg = build(with_state=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        yaml.safe_dump(reg, fh, sort_keys=False, allow_unicode=True, width=1000)
    os.replace(tmp, path)                      # a reader never sees a half-written file
    return reg


def safe(eid):
    return str(eid).replace(':', '-').replace('/', '_')


def refresh(reg):
    """Recompute the live state of every entry of a registry loaded from disk.
    The status becomes COMPLETED / RUNNING / FAILED from what is observed, and
    falls back to the registered decision (base_status) otherwise."""
    exps = live_exps()
    for e in reg.get('experiments', []):
        base = e.get('base_status') or e.get('status')
        if e.get('kind') == 'offline':
            files = e.get('offline_outputs') or []
            e['state'] = dict(outputs=files)
            finished = bool(files) and all(os.path.exists(f) for f in files)
            if (finished or done_marker(e.get('id'))) and base not in (PAUSED, BLOCKED):
                e['status'] = DONE
            elif e.get('status') == DONE:
                e['status'] = base
            if e['status'] not in (DONE, PAUSED, BLOCKED) and claimed_alive(e.get('id')):
                e['status'] = RUNNING               # a job process of this entry is alive right now
            elif e.get('status') == RUNNING:
                # a RUNNING written into the YAML while a short-lived probe was still claimed: no job process
                # is alive now, so the entry falls back to its registered decision (and becomes runnable again)
                e['status'] = base if base not in (None, RUNNING) else ACTIVE
            continue
        run_dir = e.get('run_dir')
        if not run_dir or not e.get('exp'):
            continue
        s = _summary(run_dir)
        end = expected_end(e)
        info = dict(final_epoch=None, final_ema=None, best_ema=None, live=False)
        if s:
            info.update(status=s.get('status'), final_epoch=s.get('final_epoch'),
                        best_ema=s.get('best_mdice_ema'))
        if s and s.get('status') == 'completed' and (end is None or int(s.get('final_epoch', -1)) == end):
            fin = _final_ema(run_dir, end)
            info['final_ema'] = fin[1] if fin else None
            info['final_epoch'] = fin[0] if fin else s.get('final_epoch')
            e['status'] = DONE
        elif exps.get(e['exp']) or chain_lock_active(run_dir):
            info.update(live=True, pids=exps.get(e['exp']) or [])
            e['status'] = RUNNING
        elif base in (PAUSED, BLOCKED):
            e['status'] = base
        e['state'] = info
    return reg


def load(path=C.REGISTRY):
    """Re-read the registry file from disk (never a cached copy)."""
    with open(path) as fh:
        return yaml.safe_load(fh)


def by_id(reg):
    return {e['id']: e for e in reg['experiments']}


def runnable_status(entry):
    st = entry.get('status')
    if st == ACTIVE:
        return True
    if st == CONDITIONAL:
        return bool(entry.get('condition_met', False))
    return False


def is_runnable(entry, reg=None):
    """The rule of the task sheet, on the entry as it is on disk RIGHT NOW."""
    if not runnable_status(entry):
        return False
    if entry.get('state', {}).get('status') == 'completed':
        return False                      # a completed result is never re-run
    if entry.get('state', {}).get('live') or chain_lock_active(entry.get('run_dir') or ''):
        return False                      # an active lock / a live training
    if not dependencies_satisfied(entry, reg):
        return False
    return True


def dependencies_satisfied(entry, reg=None):
    for dep in entry.get('depends_on', []) or []:
        if reg is None:
            return False
        other = by_id(reg).get(dep)
        if other is None or other.get('status') != DONE:
            return False
    return True


def priority_rank(p):
    return {'P0': 0, 'P1': 1, 'P2': 2, 'reference': 3}.get(p, 4)


def runnable(reg=None):
    reg = reg or load()
    return sorted((e for e in reg['experiments'] if is_runnable(e, reg)),
                  key=lambda e: (priority_rank(e.get('research_priority')), e.get('order', 50),
                                 e['id']))


# ---------------------------------------------------------------------------
# gates for the trainers and the chain
# ---------------------------------------------------------------------------

def exp_of(argv):
    return argv[argv.index('--exp') + 1] if '--exp' in argv and argv.index('--exp') + 1 < len(argv) else None


def guard(argv, path=C.REGISTRY):
    """Refuse to START a paused experiment, whatever launcher asks for it. Called
    with sys.argv by train_u_gain.py / train_u_mech.py before anything is built.
    Unknown --exp values (smoke runs, other studies) are not this registry's
    business; an unreadable registry never blocks a legitimate run."""
    exp = exp_of(argv)
    if not exp or not os.path.exists(path) or os.environ.get('SGDYNA_ALLOW_PAUSED') == '1':
        return
    try:
        reg = load(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f'[sgdyna] registry unreadable ({exc!r}): {exp} is not blocked by it', flush=True)
        return
    for e in reg.get('experiments', []):
        if e.get('exp') == exp and e.get('status') in (PAUSED, BLOCKED):
            sys.exit(f'REFUSED (SGDyna registry): {e["id"]} is {e["status"]}. '
                     f'pause_reason: {e.get("pause_reason")} '
                     f'resume_condition: {e.get("resume_condition")}')


def may_run(exp, path=C.REGISTRY):
    """(runnable now?, why) for one --exp, on the registry as it is on disk with
    its live state: the gate the chain script asks right before a launch."""
    if not os.path.exists(path):
        return True, 'no registry'
    reg = refresh(load(path))
    for e in reg['experiments']:
        if e.get('exp') == exp:
            return is_runnable(e, reg), (f'{e["id"]} status={e["status"]} '
                                         f'priority={e.get("research_priority")}')
    return True, 'not in the registry'


def status_table(reg=None):
    reg = reg or load()
    rows = []
    for e in sorted(reg['experiments'], key=lambda x: (priority_rank(x.get('research_priority')), x['id'])):
        st = e.get('status')
        info = e.get('state') or {}
        rows.append(f'{e["id"]:42s} {st:28s} {str(e.get("research_priority")):10s} '
                    f'final_ema={info.get("final_ema")} live={info.get("live", False)}')
    return rows


def counts(reg=None):
    reg = reg or load()
    c = collections.Counter((e['family'], e['status']) for e in reg['experiments'])
    return dict(c)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write', action='store_true', help='re-read the live state and write the YAML')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--runnable', action='store_true')
    ap.add_argument('--counts', action='store_true')
    ap.add_argument('--may-run', metavar='EXP', help='exit 0 iff this --exp may be launched now')
    a = ap.parse_args()
    if a.may_run:
        ok, why = may_run(a.may_run)
        print(('MAY RUN ' if ok else 'SKIP    ') + f'{a.may_run}: {why}')
        sys.exit(0 if ok else 1)
    if a.write:
        write()
        print('wrote', C.REGISTRY)
    if a.status:
        print('\n'.join(status_table()))
    if a.runnable:
        for e in runnable():
            print(f'{e.get("research_priority")} {e["id"]:40s} {e.get("exp")}')
    if a.counts or not (a.write or a.status or a.runnable):
        print(json.dumps({f'{k[0]}:{k[1]}': v for k, v in counts().items()}, indent=1))

# umech_v2_arms.py — the pre-registered experiment registry of Research Task V2
# ("Understanding How Unlabeled Data Improves Learning through Gradient
# Dynamics in Semi-Supervised 3D Medical Image Segmentation").
#
# Single source of truth of the V2 matrix: one entry per experiment with its
# question, hypothesis, intervention, variables, reference, seed, checkpoint,
# budget, diagnostics, primary comparison and confounders, plus the exact
# command. The registry YAML (MECHANISM_V2_EXPERIMENT_REGISTRY.yaml) is
# WRITTEN FROM THIS FILE before any training starts, and the dispatcher
# (umech_v2_dispatch.py) builds its plan from it. Arms are not added, removed
# or re-defined because of a result; every change is appended to CHANGES with
# its time and reason.
#
# FIXED FOR THE WHOLE TASK: FLARE10, 10 labelled cases, backbone unet_3D_wtcls,
# FixMatch / EMA teacher, lambda_u = 1.0 in every training arm, 75 epochs,
# seed 2026 (the ONLY seed), the U-gain validation protocol, primary metric =
# final EMA validation Dice at epoch 74. Three GPUs (0 / 1 / 2); never 5 / 6.
import sys
import collections
import os

import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SEED = 2026
DATASET = 'FLARE10'
EPOCHS, ITERS_PER_EPOCH = 75, 500
NEW_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'U_gain_mechanisms_v2')
OUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'u_gain_mechanisms_v2')
REGISTRY = os.path.join(OUT_DIR, 'MECHANISM_V2_EXPERIMENT_REGISTRY.yaml')
METHOD = 'train_u_mech'
RUN_FAMILY = os.path.join(METHOD, 'Ep75bs4_flare22_seed2026_label10')
PY = sys.executable
ENTRY = 'semi/experiments/train_u_mech.py'
GPUS = (0, 1, 2)
REFUSED_GPUS = (5, 6)                # the production chains

# The reference trajectory: the lambda_u = 1.0 diagnostic run of seed 2026
# (full checkpoints incl. optimizer / RNG at epochs 10, 34, 52 and 74).
REF_EXP = 'um_FLARE10_s2026_donor_hi'
REF_DIR = (os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'U_gain_mechanisms/train_u_mech/Ep75bs4_flare22_seed2026_label10/thresh0.95_') + REF_EXP)
# Historical lambda_u = 1.0 runs of the SAME seed (multi-run fluctuation
# reference and Historical_Reference sheet; background, not the primary G1).
HIST_EXP = ('ug_FLARE10_s2026_lu1.0', 'ug_FLARE10_s2026_lu1.0_r2')
HIST_DIR = (os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2/train_u_gain/Ep75bs4_flare22_seed2026_label10/thresh0.95_%s'))

# ---- why seed 2026 (checkpoint completeness only; no Dice was looked at) ----
SEED_RULE = (
    'All three seeds have a completed FixMatch lambda_u = 1.0 run. The offline '
    'diagnostics need snapshots near epochs 10, 35 and 60: seed 1024 has no epoch-60 '
    'snapshot in its primary run (nearest 62) and none in its replicate; seeds 1026 and '
    '2026 have all three; seed 2026 has the most complete primary run (31 epoch '
    'snapshots against 28) and its replicate also carries 10 / 34 / 60. Chosen by that '
    'count, never by a Dice value. No second seed is added, whatever a result looks like.')

# ---- G6: r_ref, determined ONCE -------------------------------------------
# r_t = ||lambda_u * grad L_u|| / ||grad L_s||, lambda_u = 1.0, L_s = (CE + Dice) / 2,
# from the completed historical lambda_u = 1.0 run of seed 2026 (u_diagnostics.csv,
# column grad_ratio_u_l, one sample per 100 iterations), median over the training
# progress 30%-70% (iterations 11251-26226, epochs 22-52): 150 finite samples.
R_REF = 0.5057
R_REF_PROVENANCE = {
    'run': HIST_DIR % HIST_EXP[0], 'column': 'grad_ratio_u_l',
    'window': 'progress 0.30-0.70 (iters 11251-26226)', 'n_samples': 150,
    'median': R_REF, 'mean': 0.7319, 'p25': 0.3154, 'p75': 0.9235,
    'note': ('The task sheet quotes a "mid-training U gradient ratio of 36%" for '
             'lambda_u = 1.0; it is not the median of r_t in this window and it is not '
             'the median of the squared-norm share either (0.204), so 0.75 was NOT used. '
             'The definition of r_t was checked against the logged columns '
             '(norm_u / norm_l reproduces grad_ratio_u_l to 1.5e-5).')}
LR_M_FRAC, LR_L_FRAC = 35 / 75, 60 / 75        # constant LRs of U6-T (native poly at epoch 35 / 60)
LR_M, LR_L = 0.1 * (1 - LR_M_FRAC) ** 0.9, 0.1 * (1 - LR_L_FRAC) ** 0.9

# ---- the reference loop, exactly as the U-gain study ran it ----------------
TRIGGER = ('--trigger_enter_recall_thresh', '0.95', '--trigger_exit_recall_thresh', '0.85',
           '--trigger_conf_thresh', '0.95', '--loss_u_mode', 'fixed',
           '--trigger_patience_iters', '5', '--restore_patience_iters', '5',
           '--no_prediction_restore_patience_iters', '5', '--trigger_warmup_epochs', '10')
DIAG = ('--val_start_frac', '0', '--val_every', '2', '--log_u_diag_every', '25',
        '--log_grad_split_every', '100', '--log_grad_layer_every', '100',
        '--log_update_norm_every', '100', '--log_grad_interv_every', '25',
        '--train_eval_max_cases', '3', '--schedule_record_every', '1000000',
        '--save_full_epochs', '10,34,52')
FIXED = ('--cli_dataset', DATASET, '--seed', str(SEED), '--checkpoint_path', NEW_ROOT,
         *TRIGGER, '--loss_u_weight', '1.0', '--umech_v2')

CONTROLLED = ('FLARE10 split (10 labelled / 40 unlabelled / 20 validation)',
              'unet_3D_wtcls', 'FixMatch weak/strong views, EMA teacher, conf >= 0.95 & valid',
              'lambda_u = 1.0', 'AdamW lr 0.1 poly 0.9, wd 1e-3', 'batch 4 + 4, patch 64x128x128',
              'seed 2026: init, data order, augmentation', 'CE+Dice supervised loss unmasked',
              'validation every 2 epochs, final EMA Dice at epoch 74')
GRAD_DIAG = ('global: ||g_s||, ||g_u||, r, rho, cos, cross term, ||g_par+||, ||g_par-||, ||g_perp||, E_perp, '
             'conflict frequency; applied U gradient: norm, cosine, effective scaling lambda_eff, '
             'removed norm, fallback counts; per part (enc1-4, bottleneck, dec4-1, head) every 100 iters; '
             'actual update every 100 iters: ||dtheta||, ||dtheta||/||theta||, cos(-dtheta, g_s / g_u / g_u,applied), '
             'per-part update norms; pseudo-label stats every 25 iters; validation every 2 epochs')

Arm = collections.namedtuple(
    'Arm', 'id group kind priority question hypothesis intervention independent dependent '
           'reference init budget diagnostics comparison confounders notes argv')


def _full(exp, *extra):
    """Argv of a fresh arm: the reference loop + its one knob + --exp. --resume
    only matters when the run directory already holds a latest.pth (restart of
    an interrupted arm); it never reuses another arm's directory."""
    return [PY, ENTRY, *FIXED, *DIAG, '--exp', exp, '--resume', *extra]


def fork(epoch):
    return os.path.join(REF_DIR, f'fork_ep{epoch}.pth')


def build_arms():
    """Every experiment of V2, in priority order."""
    A = []
    add = A.append

    # ------------------------------------------------------------------ reference
    add(Arm('REF', 'ref', 'reuse', 0,
            'Does the plain FixMatch lambda_u = 1.0 loop of seed 2026 provide the trajectory, the '
            'checkpoints and the diagnostics every group is read against?',
            'H1-H5 (shared reference, not a test)',
            'None: plain FixMatch, lambda_u = 1.0, 75 epochs. Epochs 0-47 ran under the V1 harness '
            '(same loop); epochs 48-74 resume from latest.pth (epoch 47) with the V2 harness, which '
            'only ADDS diagnostics (actual update, pseudo-label statistics).',
            'none', 'final EMA Dice; gradient / update / pseudo-label diagnostics along training',
            'itself (G1 of U5-G, U4-R of U4, parent of U6-T); historical lambda_u = 1.0 runs of seed 2026',
            'none (from scratch; resumed at epoch 48 from its own latest.pth)',
            f'{EPOCHS} epochs x {ITERS_PER_EPOCH} iters (27 of them after the V2 start)',
            GRAD_DIAG,
            'final EMA Dice of every arm minus REF; diagnostics of every arm next to REF at the same epoch',
            'an interruption at the end of epoch 47 (resumed with full optimizer / RNG state); the '
            'update diagnostics cover epochs 48-74 only, earlier epochs are rebuilt offline at the '
            'full checkpoints 10 / 34 / 52',
            'lambda_u = 1.0, grad_mode natural, no corruption. The resume re-runs nothing: latest.pth '
            'holds epoch 47 with optimizer and RNG states.',
            [PY, ENTRY, '--cli_dataset', DATASET, '--seed', str(SEED),
             '--checkpoint_path', os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'U_gain_mechanisms'),
             *TRIGGER, *DIAG, '--loss_u_weight', '1.0', '--umech_v2',
             '--exp', REF_EXP, '--resume']))

    # ------------------------------------------------------------------ U5-G
    G_INT = {
        'G2': ('Supervised-aligned U gradient g~ = ||g_u|| g_s / ||g_s||: same magnitude as the '
               'natural U gradient, the direction of the supervised gradient.',
               'v2_supervised_aligned'),
        'G3': ('Natural orthogonal component g~ = ||g_u|| g_perp / ||g_perp||: magnitude and the '
               'natural orthogonal DIRECTION of the U gradient, nothing along g_s.',
               'v2_natural_orthogonal'),
        'G4': ('Random orthogonal gradient: Gaussian noise carrying, per parameter tensor, the RMS '
               'of G3, one global projection off g_s, one global norm match to ||g_u||. Same norm '
               'and block scales as G3, an unrelated direction.',
               'v2_random_orthogonal'),
        'G5': ('Conflict removal: on steps with <g_s, g_u> < 0 the U gradient is replaced by its '
               'orthogonal component (norm NOT restored); other steps unchanged.',
               'v2_remove_conflict'),
        'G6': ('Magnitude regulation: g~ = r_ref ||g_s|| e_u with the direction e_u of the natural '
               'U gradient and the CONSTANT ratio r_ref (median logged r_t over progress 30-70% '
               f'of the historical lambda_u = 1.0 run: {R_REF}).',
               'v2_magnitude_regulated'),
    }
    G_QUESTIONS = {
        'G2': 'Is the benefit of the U term carried by its magnitude along the supervised '
              'direction (supervised amplification) rather than by its own direction? '
              'Also the direction control of U6-T.',
        'G3': 'Is the natural orthogonal component of the U gradient (the part that is not '
              'supervised amplification) useful on its own?',
        'G4': 'Is the SPECIFIC orthogonal direction of the U gradient useful, or would any '
              'orthogonal gradient of the same size and block distribution do (noise as an '
              'implicit regulariser)?',
        'G5': 'Is the part of the U gradient that opposes the supervised gradient harmful '
              '(removing it should help) or useful (removing it should hurt)?',
        'G6': 'Is a constant U / S magnitude ratio sufficient (direction kept, magnitude '
              'held at the mid-training median), i.e. does the natural magnitude matter?',
    }
    G_DEP = {
        'G2': 'final EMA Dice; along training: cos(g~, g_s) = 1, ||g~|| = ||g_u||; update cosines',
        'G3': 'final EMA Dice; <g~, g_s> = 0, ||g~|| = ||g_u||; update cosines',
        'G4': 'final EMA Dice; <g~, g_s> = 0, ||g~|| = ||g_u||, per-tensor / per-block norm '
              'error against G3; update cosines',
        'G5': 'final EMA Dice; conflict frequency, removed norm, ||g~|| / ||g_u||; update cosines',
        'G6': 'final EMA Dice; r_t after = r_ref, effective scaling alpha_t = r_ref ||g_s|| / ||g_u||',
    }
    G_CONF = {
        'G2': 'the U gradient loses its own information entirely, so the arm also removes every '
              'other role of the U term; a gain would show amplification is sufficient, not '
              'that it is the mechanism of FixMatch',
        'G3': 'the natural orthogonal direction still carries the pseudo-label semantics in the '
              'subspace orthogonal to g_s; identical to G4 in norm, different in direction',
        'G4': 'Gaussian noise is isotropic within a tensor; per-tensor scale control only matches '
              'the block distribution, not the correlation structure of G3',
        'G5': 'intervenes on ~20% of the steps only; changes the U magnitude on those steps '
              '(norm not restored by design); a difference to REF mixes "no conflict" with '
              '"smaller U on those steps"',
        'G6': 'r_ref comes from the historical run, not from the diagnostic reference; the arm '
              'changes the U magnitude at EVERY step (effective scaling recorded as alpha_t)',
    }
    G_NOTES = {
        'G2': 'lambda_u stays 1.0: the configured weight, the raw U gradient and the gradient '
              'handed to the optimizer are logged separately (lambda_eff = 1, direction replaced).',
        'G3': 'Degenerate orthogonal component (< 1e-2 of ||g_u||): natural gradient (counted).',
        'G4': 'Independent torch.Generator seeded by (seed, iteration); degenerate cases fall '
              'back to the natural gradient (counted). The scale control copies the per-TENSOR '
              'RMS of G3, which fixes the encoder / bottleneck / decoder / head block RMS as '
              'well; the per-block matching error is recorded.',
        'G5': 'Only the conflicting component is removed; the positive parallel component and '
              'the orthogonal component are kept.',
        'G6': f'r_ref = {R_REF} fixed once before training; no search. The 0.75 of the task '
              'sheet (sqrt(0.36/0.64)) was not used: the 36% is not the median r_t.',
    }
    for i, gid in enumerate(('G2', 'G3', 'G4', 'G5', 'G6')):
        text, mode = G_INT[gid]
        extra = ['--grad_mode', mode]
        if gid == 'G6':
            extra += ['--r_target', str(R_REF)]
        add(Arm(gid, 'U5', 'train', 1 + i, G_QUESTIONS[gid], 'H2' if gid == 'G2' else
                ('H3' if gid in ('G3', 'G4') else ('H4' if gid == 'G5' else 'H2/H5')),
                text, f'gradient composition = {mode}',
                G_DEP[gid], 'REF (G1, natural FixMatch lambda_u = 1.0, seed 2026)', 'none (from scratch)',
                f'{EPOCHS} epochs x {ITERS_PER_EPOCH} iters', GRAD_DIAG,
                f'final EMA Dice of {gid} minus REF; the five arms are compared only through REF',
                G_CONF[gid], G_NOTES[gid],
                _full(f'v2_{DATASET}_s{SEED}_{gid}_{mode.replace("v2_", "")}', *extra)))

    # ------------------------------------------------------------------ U4
    U4 = {
        'U4-A': ('Structured local corruption of the pseudo-labels: inside a coarse 3D region '
                 'M_c (~20% of the supervised foreground voxels and, separately, ~20% of the '
                 'supervised background voxels) the target is the pseudo-label of a position '
                 'shifted by 10% of the patch, direction from an independent RNG.',
                 'H1',
                 'Does the U term need the correct spatial correspondence between image and '
                 'label, or only class statistics / a consistent local structure?'),
        'U4-B': ('Random spatial corruption: the SAME region M_c; inside it the labels of the '
                 'U4-A target are randomly permuted over the supervised voxels (same coverage, '
                 'same region, same class histogram as U4-A, no spatial organisation left).',
                 'H1',
                 'Is the difference between a locally coherent wrong label and an incoherent '
                 'wrong label what matters (structure versus noise at equal class statistics)?'),
        'U4-C': ('Soft prediction consistency: detached teacher probabilities (T = 1) as the '
                 'target of a soft cross-entropy, original confidence mask, lambda_u = 1.0.',
                 'H1',
                 'Does the full distribution of the teacher carry information that the hard '
                 'argmax pseudo-label does not?'),
        'U4-D': ('Feature consistency at one existing layer (the encoder bottleneck): '
                 'L_feat = mean || norm(F_S) - stopgrad(norm(F_T)) ||^2 between the student '
                 '(strong view) and the teacher (weak view); replaces the class-target U loss, '
                 'lambda_u = 1.0, no projection head, no new parameters.',
                 'H1',
                 'Can a class-free feature-level consistency replace the class-target U loss?'),
    }
    U4_ARGS = {'U4-A': ['--v2_corrupt', 'shift'], 'U4-B': ['--v2_corrupt', 'permute'],
               'U4-C': ['--mech_target', 'soft'], 'U4-D': ['--mech_feature']}
    U4_TAGS = {'U4-A': 'shift', 'U4-B': 'permute', 'U4-C': 'soft', 'U4-D': 'feat'}
    for i, uid in enumerate(('U4-A', 'U4-B', 'U4-C', 'U4-D')):
        text, hyp, q = U4[uid]
        dep = ('final EMA Dice; per-class Dice; what the corruption did per epoch (actual '
               'coverage, changed fraction all / foreground / background, per-class corruption '
               'rate, Dice between the original and the new target, class distribution before / '
               'after); gradient magnitude and cosine against the natural hard-CE U gradient '
               'every 100 iters' if uid in ('U4-A', 'U4-B') else
               ('final EMA Dice; per-class Dice; soft-target statistics (max prob, KL to the '
                'hard label); gradient magnitude and cosine against the natural hard-CE U gradient'
                if uid == 'U4-C' else
                'final EMA Dice; per-class Dice; feature similarity / variance; gradient magnitude '
                'and cosine against the natural hard-CE U gradient'))
        conf = {'U4-A': 'the shift changes boundaries and thin structures much more than large '
                        'homogeneous regions; the changed-voxel rate is recorded, not assumed',
                'U4-B': 'the permutation changes almost every non-dominant voxel, so the '
                        'effective corruption is stronger than in U4-A at equal nominal coverage: '
                        'U4-B against U4-A compares structure at equal class histogram, not at '
                        'equal number of changed voxels',
                'U4-C': 'the soft target lowers the effective learning signal per voxel; a loss '
                        'would not separate "no extra information" from "weaker signal"',
                'U4-D': 'no norm matching in training (per task); the feature loss has its own '
                        'scale, so the arm is not magnitude-matched to the CE arms'}[uid]
        add(Arm(uid, 'U4', 'train', 10 + i, q, hyp, text,
                'U loss target = ' + ('corrupted pseudo-labels (' + U4_TAGS[uid] + ')'
                                      if uid < 'U4-C' else U4_TAGS[uid]),
                dep, 'REF (U4-R: natural FixMatch lambda_u = 1.0, seed 2026)', 'none (from scratch)',
                f'{EPOCHS} epochs x {ITERS_PER_EPOCH} iters',
                'validation every 2 epochs; gradient split every 100 iters with the natural hard-CE '
                'U gradient of the same step as the reference; pseudo-label statistics every 25 '
                'iters' + ('; corruption counts every step' if uid < 'U4-C' else ''),
                f'final EMA Dice of {uid} minus REF' + ('; U4-B minus U4-A' if uid == 'U4-B' else ''),
                conf, 'lambda_u = 1.0, image / teacher / confidence mask / valid-voxel denominator '
                'unchanged; no dynamic lambda_u, no gradient norm matching in training.',
                _full(f'v2_{DATASET}_s{SEED}_{uid.replace("-", "")}_{U4_TAGS[uid]}',
                                  *U4_ARGS[uid])))

    # ------------------------------------------------------------------ U6-T
    T = {   # id: (fork epoch, LR, grad mode, tag)
        'T1': (10, 'M', 'natural', 'early_lrm_natural'),
        'T2': (10, 'M', 'v2_supervised_aligned', 'early_lrm_aligned'),
        'T3': (34, 'M', 'natural', 'middle_lrm_natural'),
        'T4': (34, 'M', 'v2_supervised_aligned', 'middle_lrm_aligned'),
        'T5': (34, 'L', 'natural', 'middle_lrl_natural'),
        'T6': (34, 'L', 'v2_supervised_aligned', 'middle_lrl_aligned'),
    }
    for i, tid in enumerate(('T1', 'T2', 'T3', 'T4', 'T5', 'T6')):
        ep, lrtag, mode, tag = T[tid]
        frac = LR_M_FRAC if lrtag == 'M' else LR_L_FRAC
        lr = LR_M if lrtag == 'M' else LR_L
        state = 'early (epoch 10)' if ep == 10 else 'middle (epoch 34, nearest to 35)'
        lr_description = ('LR-M (the native LR at epoch 35)' if lrtag == 'M'
                          else 'LR-L (the native LR at epoch 60)')
        extra = ['--init_checkpoint', fork(ep), '--fork_continue', '--lr_mode', 'const',
                 '--lr_restart_frac', f'{frac:.6f}', '--max_epochs', str(ep + 11)]
        if mode != 'natural':
            extra += ['--grad_mode', mode]
        add(Arm(tid, 'U6', 'train', 20 + i,
                f'Does the value of the U term depend on the training state and on the learning '
                f'rate? Branch of the {state} checkpoint, constant LR = {lr:.4f} (LR-{lrtag}), '
                f'{"natural U gradient (G1)" if mode == "natural" else "supervised-aligned U gradient (G2)"}.',
                'H5',
                f'Fork of REF at the end of epoch {ep} (student, EMA teacher, AdamW moments, RNG '
                f'states, global step); 10 epochs at a constant learning rate {lr_description}; U '
                f'gradient = {mode}.',
                f'training state ({state}); learning rate ({lrtag}); U gradient direction ({mode})',
                'EMA validation Dice every 2 epochs of the window and at its end (epoch '
                f'{ep + 10}); gradient and update diagnostics',
                'the other member of the pair (same checkpoint, same batches, same RNG stream); '
                'REF at the same epochs', f'{fork(ep)} (full state)',
                f'10 epochs x {ITERS_PER_EPOCH} iters (epochs {ep + 1}-{ep + 10})',
                'same diagnostics as the gradient arms', (
                    'I_state = [D(T3) - D(T4)] - [D(T1) - D(T2)] (early versus middle at LR-M); '
                    'I_LR = [D(T3) - D(T4)] - [D(T5) - D(T6)] (LR-M versus LR-L in the middle state)'),
                'GPU nondeterminism separates the two members of a pair gradually; a 10-epoch '
                'window at a constant LR is not the native schedule; this group does not say '
                'whether a gain survives when U is switched off, and it has no lambda_u = 0.1 arm',
                'lambda_u = 1.0; validation every 2 epochs as in the reference; no teacher change, '
                'no late-stage restart, no extra LR dose.',
                _full(f'v2_{DATASET}_s{SEED}_{tid}_{tag}', *extra)))

    # ------------------------------------------------------------------ offline (0 training)
    add(Arm('PROBE', 'U5', 'offline', 30,
            'At a fixed training state, what would each gradient composition do? Same state, '
            'same batches: G1-G6 and the two offline controls, against a validation gradient g_v '
            '(diagnostic only) and through one virtual optimizer step.',
            'H2/H3/H4 (offline counterfactual)',
            'No training. Full checkpoints of REF at epochs 10 / 34 / 52 / 74 (weights snapshots '
            '20 / 60 where the optimizer state is missing); fixed labelled and unlabelled batches '
            'from the training pools.',
            'gradient composition (natural, v2_supervised_aligned, v2_natural_orthogonal, '
            'v2_random_orthogonal, v2_remove_conflict, v2_magnitude_regulated, '
            'supervised_aligned_totalnorm, remove_conflict_normrestored)',
            'norms, cosines, decomposition (g_par+, g_par-, g_perp), cos / dot with g_v, the '
            'virtual update and the losses after it, per-part quantities',
            'REF checkpoints', 'REF checkpoints 10 / 34 / 52 / 74', '0 training (GPU minutes)',
            'offline script umech_v2_probe.py; g_v never enters training, a projection, a weight, '
            'a selection or any hyper-parameter',
            'differences between the compositions at the same state',
            'a single step cannot show accumulation over training; batches are few', '',
            None))
    add(Arm('Q', 'U7', 'offline', 31,
            'What is the quality of the natural pseudo-labels, how does confidence relate to '
            'correctness, and how does pseudo-label quality relate to gradient utility?',
            'H1 (quality) / H4 (gradient)',
            'No training. The VALIDATION set as a simulated unlabelled diagnostic set: teacher '
            'pseudo-labels against the validation ground truth (read by the offline evaluator only).',
            'checkpoint (early / middle / late / final); target (natural, oracle, corrupted, half '
            'of the errors corrected); region (boundary / interior / background)',
            'pseudo-label Dice, per-class Dice, precision / recall, confusion, FP / FN; '
            'reliability (10 bins), ECE overall / foreground / boundary / interior; boundary versus '
            'interior errors (distance transform, ~2 mm band); gradient alignment of each target '
            'with the true gradient; correct / incorrect and region gradient decomposition; '
            'quality versus alignment',
            'REF checkpoints; historical lambda_u = 1.0 snapshots of seed 2026 (10 / 34 / 60)',
            'weights-only snapshots', '0 training (GPU minutes)', 'offline script umech_v2_quality.py',
            'trends across checkpoints and between targets at the same checkpoint',
            'validation cases are not in the training pools, so "simulated unlabelled" is a proxy',
            'Strict isolation: the validation ground truth is never a training target, never in an '
            'optimizer, a controller, a projection or any selection; copies are frozen / disposable.',
            None))
    add(Arm('REP', 'U5', 'offline', 32,
            'Do the gradient arms differ in what the features encode?',
            'H2/H3 (lightweight)',
            'No training. Final checkpoints of REF, G2-G6: features of fixed labelled samples.',
            'arm',
            'feature variance, intra- / inter-class distance and their ratio, boundary versus '
            'interior separability',
            'REF final checkpoint', 'final checkpoints', '0 training',
            'offline script umech_v2_representation.py', 'arm versus REF',
            'single seed, one checkpoint per arm', 'No t-SNE-only conclusions.', None))
    add(Arm('SCALE', 'U5', 'offline', 33,
            'Does the scale of a gradient change the AdamW step in this network, and how far is the step '
            'of each arm from the natural step when both are taken at the same state?',
            'H2 (effective-step confound) / H3 / H4 / magnitude',
            'No training. One AdamW step on a deep copy of the reference model, with the saved optimiser '
            'state, for every candidate gradient; the parameter changes are compared.',
            'gradient handed to the optimizer (g_s, natural, G2-G6, G2tn; g_s rescaled by 0.1, 10 and 1 + r)',
            'per rescaling: cosine and norm ratio against the plain supervised step; per candidate: cosine '
            'with the natural step, relative change, norm ratio, lambda_eff; share of the step the U term '
            'adds per network part',
            'REF checkpoints 10 / 34 / 52 / 74 with the saved AdamW state',
            'REF checkpoints (student weights and optimiser state)',
            '0 training (GPU minutes: 1.5 on one GPU, peak 3.57 GB)',
            'offline script umech_v2_adam_scale.py; 10 fixed training batches of 4 labelled + 4 unlabelled '
            'crops (each batch computed in groups of 2 and averaged); no validation data; nothing written '
            'into a run directory',
            'every candidate against the step of the natural gradient on the same batches',
            'one state per checkpoint, 10 batches drawn with replacement; one step says nothing about '
            'accumulation over training',
            'Designed and run on 2026-12-10 04:24 UTC, after all five U5-G arms had completed and their '
            'runaway U / S ratios were seen; it measures, it selects nothing.', None))
    add(Arm('EPS', 'U5', 'offline', 34,
            'In which AdamW regime does a run operate: is the step absorbed by the optimiser or '
            'proportional to the gradient?',
            'H2 (effective-step confound) / magnitude',
            'No training. CPU read of the saved AdamW state of the reference checkpoints and of the last '
            'saved state of every arm.',
            'arm and checkpoint',
            'median / 90th / 99th percentile of sqrt(v_hat), share of parameters below epsilon and 100 '
            'epsilon, step norm with epsilon / without (all and per part), first-moment energy per part',
            'REF checkpoints 10 / 34 / 52 / 74; latest.pth of every arm',
            'saved optimiser states', '0 training (CPU minutes)',
            'adam_epsilon() in umech_v2_analyze.py, cached in offline/adam_epsilon.csv and re-read when a '
            'checkpoint changes',
            'arm against REF',
            'one state per checkpoint; latest.pth of a running arm is not final',
            'Same motivation and date as SCALE (2026-12-10); the table for a completed arm is its final '
            'state.', None))
    return A


def run_dir(arm):
    if arm.id == 'REF':
        return REF_DIR
    return os.path.join(NEW_ROOT, RUN_FAMILY, f'thresh0.95_{arm.argv[arm.argv.index("--exp") + 1]}')


def command(arm, gpu):
    """Full argv of a training arm on GPU `gpu` (numactl binds the GPU's NUMA node)."""
    assert arm.kind == 'train' or (arm.kind == 'reuse' and arm.id == 'REF'), arm.id
    return ['numactl', f'--cpunodebind={0 if gpu <= 3 else 1}', *arm.argv, '--device', f'cuda:{gpu}']


def arm_by_id(aid):
    for a in build_arms():
        if a.id == aid:
            return a
    raise KeyError(aid)


def training_arms():
    return [a for a in build_arms() if a.kind in ('train', 'reuse')]


def dependencies(arm):
    """Arms that must be complete before `arm` may start. None: r_ref of G6 is
    fixed once from the historical run and the U6-T forks already exist."""
    return []


def registry_dict():
    out = {
        'task': 'Research Task V2: Understanding How Unlabeled Data Improves Learning through '
                'Gradient Dynamics in Semi-Supervised 3D Medical Image Segmentation',
        'written': _now(),
        'fixed_setting': {
            'dataset': 'FLARE10 (10 labelled / 40 unlabelled / 20 validation)',
            'backbone': 'unet_3D_wtcls', 'method': 'FixMatch + EMA teacher, conf >= 0.95 & valid',
            'lambda_u': '1.0 in every training arm (no re-test of 0 / 0.1 / 0.5 / 2 / 4 / 8, no '
                        'grid, no dynamic schedule, no per-organ weight)',
            'seed': SEED, 'seed_rule': SEED_RULE,
            'epochs': EPOCHS, 'iterations_per_epoch': ITERS_PER_EPOCH,
            'primary_metric': 'final EMA validation Dice at epoch 74 (mean over 13 organs)',
            'gpus': list(GPUS), 'gpus_refused': list(REFUSED_GPUS),
            'new_results_namespace': OUT_DIR,
            'new_checkpoint_namespace': NEW_ROOT,
        },
        'gradient_definitions': {
            'g_s': 'grad of L_s = (CE + Dice) / 2 on the labelled batch',
            'g_u': 'grad of lambda_u * L_u, lambda_u = 1.0; L_u = sum(CE * selected) / sum(valid)',
            'r_t': '||g_u|| / ||g_s||', 'rho': '||g_u||^2 / (||g_s||^2 + ||g_u||^2) (gradient '
                                             'energy share; NOT the share of the update)',
            'cos': '<g_s, g_u> / (||g_s|| ||g_u||)',
            'g_par_pos / g_par_neg': 'the part of g_u along / against g_s (one of them is 0)',
            'g_perp': 'g_u - (<g_u, g_s> / ||g_s||^2) g_s', 'E_perp': '||g_perp||^2 / ||g_u||^2',
            'r_ref': {'value': R_REF, **R_REF_PROVENANCE},
            'LR_M / LR_L': {'LR_M': LR_M, 'LR_L': LR_L, 'definition': 'native poly LR at epoch 35 / 60'},
        },
        'single_seed_rules': [
            'no standard error across seeds is reported (no replicate exists)',
            'epochs, voxels and organs are not replicates',
            'the spread of the existing lambda_u = 1.0 runs of seed 2026 (historical r1 / r2 and '
            'REF) is reported as an empirical fluctuation reference, not as a threshold',
            'verdicts use: Supported in current setting / Partially supported / Inconclusive / '
            'Not supported / Contradicted / Blocked',
        ],
        'experiments': [], 'changes': list(CHANGES),
    }
    for a in build_arms():
        out['experiments'].append({
            'ID': a.id, 'group': a.group, 'kind': a.kind, 'priority': a.priority,
            'status': 'registered',
            'research_question': a.question, 'hypothesis': a.hypothesis,
            'intervention': a.intervention,
            'independent_variables': a.independent, 'dependent_variables': a.dependent,
            'controlled_variables': list(CONTROLLED), 'shared_reference': a.reference,
            'seed': SEED, 'initial_checkpoint': a.init, 'budget': a.budget,
            'diagnostics': a.diagnostics, 'primary_comparison': a.comparison,
            'confounders': a.confounders, 'notes': a.notes,
            'command': ' '.join(command(a, 0)) if a.argv else None,
            'run_dir': run_dir(a) if a.argv else None,
        })
    return out


def write_registry(path=REGISTRY):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        yaml.safe_dump(registry_dict(), fh, sort_keys=False, allow_unicode=True, width=1000)
    return path


def _now():
    import time
    return time.strftime('%Y-%m-%d %H:%M:%S')


CHANGES = [
    {'time': '2026-12-09 16:42', 'change': 'Registry created before any V2 training started.',
     'reason': 'Research Task V2 supersedes the V1 matrix (single seed 2026, lambda_u = 1.0 only).'},
    {'time': '2026-12-09 16:58', 'change': (
        'Registry re-written before the first launch. The V2 gradient modes carry the v2_ prefix '
        '(the name random_orthogonal clashed with a V1 composition and shadowed it; found by the '
        'V1 test suite) and the run names of G2-G6 were tidied. No arm, question, comparison or '
        'hyper-parameter changed; no V2 training had started. Smoke runs (12 iterations, '
        'throwaway root) found and fixed: a missing r_ref hook in G6, the norm of the hard-CE '
        'reference gradient (a V1 bug: wrong reduction component, cosine could exceed 1) and the '
        'encoder / decoder block sums of the update diagnostics.'),
     'reason': 'correctness fixes found by the 12-iteration smoke of every arm type'},
    {'time': '2026-12-09 18:15', 'change': (
        'Offline probe (PROBE, zero training): an additional offline control G0 = the supervised '
        'gradient alone was added to the candidate list of umech_v2_probe.py for the second pass '
        '(reference checkpoints 10 / 34 / 52 / 74 and the two historical snapshots). The probe '
        'pass 2 also uses the training batch size (4 labelled + 4 unlabelled crops, drawn with '
        'replacement because the labelled pool has 10 cases) and 2 validation crops behind every '
        'diagnostic gradient (all 20 validation cases), and the candidates are compared with the '
        'natural gradient by PAIRED per-batch differences because the raw cosines vary strongly '
        'between batches. No training arm, question, comparison, seed or hyper-parameter changed.'),
     'reason': 'Question B / C need the update without any U gradient as the baseline of the '
               'same-state comparison; paired differences are the stable quantity under a large '
               'between-batch spread. Offline diagnostics only.'},
    {'time': '2026-12-10 04:05', 'change': (
        'Offline passes per training arm (final quality incl. HD95, representation) are run by a watcher '
        '(semi/scripts/umech_v2_after_arm.py) as soon as an arm completes, on GPUs 0 / 1 / 2 next to the '
        'training runs, with the same scripts and outputs as for REF. No training arm changed.'),
     'reason': 'the offline results of every arm should exist without waiting for the end of the queue'},
    {'time': '2026-12-10 04:24', 'change': (
        'Two offline checks added (SCALE, EPS; zero training): one AdamW step per candidate gradient at '
        'the saved reference state (umech_v2_adam_scale.py) and the epsilon regime of the saved optimiser '
        'states. They were designed and run after all five U5-G arms had completed, motivated by the '
        'runaway U / S ratio of G2 and G4; they measure and select nothing. No training arm, question, '
        'comparison, seed or hyper-parameter changed.'),
     'reason': 'whether the optimiser absorbs the scale of a gradient decides how G2 - REF and G6 - REF '
               'can be read; that was not known when the arms were registered'},
    {'time': '2026-12-10 05:00', 'change': (
        'Reading notes. (a) Arm-level verdict of G6: "Partially supported". The band-only label would '
        'read "Supported in current setting" (-0.83 against REF); under the registered single-seed rule '
        'the three natural lambda_u = 1.0 runs of seed 2026 (85.00, 84.66, 84.44) are the reference and '
        'G6 (83.61) lies 1.39 and 1.06 points below the two earlier ones, and the rule caused one training '
        'collapse (iteration 9901). This is a deviation from the label the band rule alone gives and is '
        'flagged as such in the record, the U5 report and the final report. (b) The record of G2 names '
        'the effective-step confound next to its verdict. (c) Labels corrected: the share of steps on '
        'which G5 intervened is counted at every step (21.0 %), the sampled rows give 19.9 %; the '
        'gradient diagnostics are logged every 100 iterations in the natural arms and every 25 in the '
        'intervention arms.'),
     'reason': 'evidence grades must carry all the evidence that exists, and a post-hoc change of a '
               'verdict must be visible as such'},
]


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    if a.write:
        print('wrote', write_registry())
    if a.list or not a.write:
        for arm in build_arms():
            print(f'{arm.priority:>2} {arm.id:6s} {arm.kind:6s} {arm.hypothesis:16s} '
                  f'{arm.argv[arm.argv.index("--exp") + 1] if arm.argv else "-"}')

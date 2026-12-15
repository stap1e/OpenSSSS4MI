# Research Task SGDyna ("Understanding Semi-Supervised Learning through
# Structured Gradient Dynamics"): shared fixed configuration.
#
# Every SGDyna experiment uses the REF configuration of Research Task V2
# (natural FixMatch, lambda_u = 1.0, seed 2026, FLARE10) and differs from it
# in the one intervention named in its registry entry. The values below are
# the ones of the task sheet; `verify_against_ref()` reads them off the
# reference run itself, and any difference is reported, never silently fixed.
import sys
import json
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEED = 2026
DATASET = 'FLARE10'
EPOCHS, ITERS_PER_EPOCH = 75, 500
LAMBDA_U = 1.0
BASE_LR, POLY_POWER, WEIGHT_DECAY, ADAM_BETAS = 0.1, 0.9, 0.001, (0.9, 0.999)
BATCH_LABELED, BATCH_UNLABELED = 4, 4
PATCH = (64, 128, 128)
CONF_THRESH = 0.95
METHOD = 'train_u_mech'
PY = sys.executable

# ---- namespaces ---------------------------------------------------------
OUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'structured_gradient_dynamics')
TABLE_DIR = os.path.join(OUT_DIR, 'tables')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
REGISTRY = os.path.join(OUT_DIR, 'SGDYNA_EXPERIMENT_REGISTRY.yaml')
# the checkpoint namespace of Research Task V2 (read) and of the D branches (write)
V2_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'U_gain_mechanisms_v2')
RUN_FAMILY = os.path.join(METHOD, 'Ep75bs4_flare22_seed2026_label10')
REF_EXP = 'um_FLARE10_s2026_donor_hi'
REF_DIR = (os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'U_gain_mechanisms/train_u_mech/Ep75bs4_flare22_seed2026_label10/thresh0.95_') + REF_EXP)
# seed-1026 U-gain reference (lambda_u = 1.0): the state of the pool comparison
UGAIN_ROOT = os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2')
UGAIN_FAMILY = os.path.join('train_u_gain', 'Ep75bs4_flare22_seed1026_label10')
UGAIN_REF_EXP = 'ug_FLARE10_s1026_lu1.0'
UGAIN_REF_DIR = os.path.join(UGAIN_ROOT, UGAIN_FAMILY, 'thresh0.95_' + UGAIN_REF_EXP)
UGAIN_RESULTS = os.path.join(UGAIN_ROOT, 'results_summary')
V2_RESULTS = os.path.join(PROJECT_ROOT, 'results', 'u_gain_mechanisms_v2')


def ref_dir(exp):
    return os.path.join(V2_ROOT, RUN_FAMILY, f'thresh0.95_{exp}')


def fork(epoch):
    """Full forkable state of REF at the end of `epoch` (student, EMA teacher,
    AdamW moments, optimizer step, trigger state, python / numpy / torch RNG)."""
    return os.path.join(REF_DIR, f'fork_ep{epoch}.pth')


# ---- the reference loop, exactly as the V2 arms ran it ---------------------
TRIGGER = ('--trigger_enter_recall_thresh', '0.95', '--trigger_exit_recall_thresh', '0.85',
           '--trigger_conf_thresh', '0.95', '--loss_u_mode', 'fixed',
           '--trigger_patience_iters', '5', '--restore_patience_iters', '5',
           '--no_prediction_restore_patience_iters', '5', '--trigger_warmup_epochs', '10')
DIAG = ('--val_start_frac', '0', '--val_every', '2', '--log_u_diag_every', '25',
        '--log_grad_split_every', '100', '--log_grad_layer_every', '100',
        '--log_update_norm_every', '100', '--log_grad_interv_every', '25',
        '--train_eval_max_cases', '3', '--schedule_record_every', '1000000')
FIXED = ('--cli_dataset', DATASET, '--seed', str(SEED), '--checkpoint_path', V2_ROOT,
         *TRIGGER, '--loss_u_weight', str(LAMBDA_U), '--umech_v2')

# ---- Experiment D: fixed, not tuned ----------------------------------------
# FLARE22 label order 1..13 (utils/classes.py); names of sheet / figure columns
ORGAN_NAMES = ('Liver', 'Right kidney', 'Spleen', 'Pancreas', 'Aorta', 'IVC', 'RAG', 'LAG',
               'Gallbladder', 'Esophagus', 'Stomach', 'Duodenum', 'Left kidney')
GROUP_SIZE = 4                       # K real U batches per optimizer step
BRANCH_FORK_EPOCH = 34               # REF fork_ep34.pth: nearest full state to epoch 35
BRANCH_DURATION_EPOCHS = 10
BRANCH_FIRST_EPOCH = BRANCH_FORK_EPOCH + 1            # 35
BRANCH_LAST_EPOCH = BRANCH_FORK_EPOCH + BRANCH_DURATION_EPOCHS   # 44
BRANCH_MAX_EPOCHS = BRANCH_LAST_EPOCH + 1             # --max_epochs (exclusive)
BRANCH_STEPS = BRANCH_DURATION_EPOCHS * ITERS_PER_EPOCH         # 5000 optimizer steps
BRANCH_SAVE_EPOCHS = '39,44'         # full forkable snapshots (middle, endpoint)
SGDYNA_LOG_EVERY = 25                # gradient-group diagnostics row every N iters

# ---- offline diagnostics: budgets, not hyper-parameters ---------------------
PAIRED_GRADIENT_BATCHES = 16         # Experiment A
DISTRIBUTION_GRADIENT_BATCHES = 32   # Experiment B (supervised reference, held-out, real U)
HELDOUT_SUPERVISED_BATCHES = 32
VIRTUAL_OPTIMIZER_PROBE_GROUPS = 8   # Experiment C
# REF full states with optimizer: epochs 10 / 34 / 52 / 74. The sheet asks for
# ~10 / ~35 / ~60 / 74: 34 is the nearest full state to 35 (the D branch point),
# 52 the nearest full state to 60 (the epoch-60 file is weights-only).
CHECKPOINTS = (('ep10', 10, 'fork_ep10.pth'), ('ep34', 34, 'fork_ep34.pth'),
               ('ep52', 52, 'fork_ep52.pth'), ('ep74', 74, 'latest.pth'))
# memory cap (GB) of a pass that runs next to a training: the Experiment C pass
# peaked at 3.77 GB allocated and then failed on 1.46 GB "reserved but
# unallocated" under the 4 GB default, so it gets 5; Experiment G keeps a
# float64 copy of the student for finite differences (5; its first version with
# a float32 double-backward Hessian-vector product needed 6.8 GB and was
# numerically useless, see local_curvature.py)
PASS_MEM_GB = {'C': 5.0, 'G': 5.0}
# Experiment E: norm to which the AdamW displacements of the final state are
# rescaled for the "equal size" utility (the natural step norm of the middle
# REF state, epoch 34; replaced by the measured value when the Experiment C
# table of that state exists)
E_SCALED_STEP_NORM = 16.0

# ---- GPUs -------------------------------------------------------------------
AUTHORISED_GPUS = (0, 1, 2, 5, 6)    # this research; 3 / 4 / 7 belong to other users
BUSY_MIB = 2000                      # a GPU above this is in use (never touched)

STATUS = ('RUNNING', 'PENDING_ACTIVE', 'PENDING_CONDITIONAL', 'PAUSED_BY_RESEARCH_SCOPE',
          'COMPLETED', 'FAILED', 'BLOCKED')

# The task sheet's fixed configuration, checked against the REF run.
SHEET = dict(dataset=DATASET, labeled_cases=10, unlabeled_cases=2000, validation_cases=20,
             seed=SEED, unlabeled_loss_weight=LAMBDA_U, base_lr=BASE_LR, poly_power=POLY_POWER,
             weight_decay=WEIGHT_DECAY, labeled_batch_size=BATCH_LABELED,
             unlabeled_batch_size=BATCH_UNLABELED, patch_size=list(PATCH),
             reference_epochs=EPOCHS, iterations_per_epoch=ITERS_PER_EPOCH)


def ref_config():
    with open(os.path.join(REF_DIR, 'config_effective.json')) as fh:
        return json.load(fh)


def verify_against_ref(base_dir='./data/FLARE22-320'):
    """Read the effective configuration of the REF run and compare it with the
    sheet. Returns (observed, differences): every difference is a finding to
    report; the REF configuration is what the experiments use."""
    cfg = ref_config()
    c, a = cfg['cfg'], cfg['args_effective']
    lines = {}
    for split in ('train_l', 'train_u', 'val'):
        with open(os.path.join(base_dir, f'{split}.txt')) as fh:
            lines[split] = [x.strip() for x in fh if x.strip()]
    observed = dict(
        dataset=c['dataset'], labeled_cases=int(a['labelnum']),
        labeled_listed=len(lines['train_l']),
        unlabeled_cases=len(lines['train_u'][:int(a['num'])]) if a.get('num') is not None
        else len(lines['train_u']),
        validation_cases=len(lines['val']), seed=int(a['seed']),
        unlabeled_loss_weight=float(a['loss_u_weight']), base_lr=float(c['lr']),
        poly_power=POLY_POWER,                    # closed form in train_core.run_training
        weight_decay=WEIGHT_DECAY,                # AdamW(...) in run_training
        labeled_batch_size=int(c['batch_size']), unlabeled_batch_size=int(c['batch_size']),
        patch_size=list(c['crop_size']), reference_epochs=int(c['epochs']),
        iterations_per_epoch=len(lines['train_u']) // int(c['batch_size']),
        optimizer='AdamW betas (0.9, 0.999), decoupled weight decay 1e-3',
        amp='none (fp32 autograd, no GradScaler)', gradient_clipping='none',
        normalization='InstanceNorm3d without running statistics',
        dropout='p=0.3 at the encoder bottleneck (train mode)',
        labeled_validation_overlap=sorted(set(lines['train_l'][:int(a['labelnum'])])
                                          & set(lines['val'])),
        u_validation_overlap=sorted(set(lines['train_u']) & set(lines['val'])))
    diffs = {k: dict(sheet=v, ref=observed[k]) for k, v in SHEET.items() if observed[k] != v}
    return observed, diffs

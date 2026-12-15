# Run-preparation protocol: fail-fast dataset/alias validation, experiment ids,
# effective-argument capture and config hashing.
#
# Everything here is read-only with respect to the repository; the only writes
# happen inside the caller-provided experiment output directory.
import argparse
import hashlib
import json
import os
import time

from . import tmv2

# Aliases whose on-disk train_l.txt does not hold the advertised label count
# (repo_audit R4: FLARE train_l.txt has 20 lines; label40/60 silently truncate
# to 20). Research launchers must refuse these by default.
BROKEN_LABEL_ALIASES = {'FLARE40', 'FLARE60'}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode())


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def git_state(project_root=None):
    """Best-effort git provenance (never fails when git is unavailable)."""
    import subprocess
    root = project_root or tmv2.PROJECT_ROOT
    info = {'git_available': True, 'head': None, 'dirty': None, 'short': None}
    try:
        info['head'] = subprocess.run(
            ['git', '-C', root, 'rev-parse', 'HEAD'],
            capture_output=True, text=True, timeout=10).stdout.strip() or None
        status = subprocess.run(
            ['git', '-C', root, 'status', '--porcelain'],
            capture_output=True, text=True, timeout=10).stdout
        info['dirty'] = bool(status.strip())
        info['short'] = subprocess.run(
            ['git', '-C', root, 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        info['git_available'] = False
    return info


def read_split_names(base_dir, mode, limit=None):
    path = os.path.join(base_dir, f'{mode}.txt')
    with open(path, 'r') as f:
        names = [line.strip() for line in f if line.strip()]
    if limit is not None:
        names = names[:limit]
    return names


def validate_dataset(alias, cfg, labelnum, num, logger=None,
                     allow_broken_label_aliases=False, base_dir=None):
    """Validate a DATASET_CONFIGS alias against the real on-disk split files.

    base_dir resolution order: explicit arg > cfg['base_dir'] (dataset YAMLs
    do not always carry it) > DATASET_CONFIGS[alias]['base_dir'].

    Fail-fast checks (raise ValueError):
      * alias in BROKEN_LABEL_ALIASES (unless explicitly allowed);
      * train_l.txt has fewer than `labelnum` case IDs (silent truncation guard);
      * train_u.txt has fewer than `num` case IDs;
      * empty val split;
      * duplicate case IDs inside any split;
      * train_l / train_u overlap (semi-supervised leakage);
      * nclass sanity (>= 2);
      * every sliced train_l/train_u/val h5 file exists.

    Returns a dict describing the split (recorded into case_split_hash.json).
    """
    def fail(msg):
        raise ValueError(f'[protocol] dataset validation failed for {alias}: {msg}')

    if alias in BROKEN_LABEL_ALIASES and not allow_broken_label_aliases:
        fail(f"alias {alias} is known-broken (train_l.txt holds fewer case IDs "
             f"than the advertised labelnum; repo_audit R4). Refusing to run. "
             f"Pass allow_broken_label_aliases=True to override explicitly.")

    if base_dir is None:
        base_dir = cfg.get('base_dir')
    if base_dir is None:
        from utils.datasets import DATASET_CONFIGS
        base_dir = DATASET_CONFIGS.get(alias, {}).get('base_dir')
    if not base_dir:
        fail('no base_dir resolved from args/cfg/DATASET_CONFIGS')
    nclass = int(cfg.get('nclass', 0))
    if not os.path.isdir(base_dir):
        fail(f'base_dir {base_dir} does not exist')
    if nclass < 2:
        fail(f'cfg nclass={nclass} < 2')

    try:
        train_l = read_split_names(base_dir, 'train_l', limit=labelnum)
        train_u = read_split_names(base_dir, 'train_u', limit=num)
        val = read_split_names(base_dir, 'val')
    except FileNotFoundError as e:
        fail(f'split file missing: {e}')

    if len(train_l) < labelnum:
        fail(f'train_l.txt has {len(train_l)} case IDs < labelnum={labelnum}')
    if len(train_u) < num:
        fail(f'train_u.txt has {len(train_u)} case IDs < num={num}')
    if not val:
        fail('val split is empty')

    for mode, names in (('train_l', train_l), ('train_u', train_u), ('val', val)):
        if len(set(names)) != len(names):
            fail(f'{mode} contains duplicate case IDs')

    overlap_lu = sorted(set(train_l) & set(train_u))
    if overlap_lu:
        fail(f'train_l/train_u overlap ({len(overlap_lu)} cases): {overlap_lu[:5]}...')
    overlap_lv = sorted(set(train_l) & set(val))
    if overlap_lv:
        fail(f'train_l/val overlap ({len(overlap_lv)} cases): {overlap_lv[:5]}...')

    for sub, names in (('labeled_h5', train_l), ('unlabeled_h5', train_u),
                       ('labeled_h5', val)):
        missing = [n for n in names if not os.path.exists(os.path.join(base_dir, sub, f'{n}.h5'))]
        if missing:
            fail(f'{len(missing)} h5 files missing under {sub}/, e.g. {missing[:3]}')

    info = {
        'alias': alias,
        'base_dir': base_dir,
        'nclass': nclass,
        'labelnum_requested': labelnum,
        'labelnum_effective': len(train_l),
        'num_requested': num,
        'num_effective': len(train_u),
        'val_count': len(val),
        'train_l_hash': sha256_json(sorted(train_l)),
        'train_u_hash': sha256_json(sorted(train_u)),
        'val_hash': sha256_json(sorted(val)),
        'train_l_ids': train_l,
        'train_u_first10': train_u[:10],
        'val_first10': val[:10],
    }
    if logger is not None:
        logger.info('[protocol] dataset %s validated: L=%d U=%d val=%d nclass=%d',
                    alias, len(train_l), len(train_u), len(val), nclass)
    return info


def experiment_id(prefix, dataset, seed, tag):
    """DETERMINISTIC metadata id (kept in config_effective.json / summaries for
    cross-referencing; NOT part of the run directory any more — the directory
    now uses the canonical TMV2 layout, see aligned_cp_path)."""
    body = sha256_json([prefix, dataset, seed, tag])[:8]
    return f'{prefix}_{dataset}_seed{seed}_{tag}_{body}'


def aligned_cp_path(checkpoint_path, method_name, cfg, args, exp):
    """Run directory in the canonical semi/TriggerMatchV2.py layout
    (:1061-1078): <root>/<METHOD>/Ep{epochs}bs{bs}_{dataset}_seed{seed}_label
    {labelnum}/thresh{conf_thresh}_{exp}. Aligning the research layer to this
    layout lets the result collector and the historical-log tooling share one
    glob family. --exp is REQUIRED (it names the run directory)."""
    if not exp:
        raise ValueError(
            '[protocol] --exp is required: it names the run directory '
            '(TMV2-family layout thresh{conf}_{exp}).')
    return os.path.join(
        args.checkpoint_path if checkpoint_path is None else checkpoint_path,
        method_name,
        'Ep{}bs{}_{}_seed{}_label{}'.format(
            cfg['epochs'], cfg['batch_size'], cfg['dataset'],
            args.seed, args.labelnum),
        'thresh{}_{}'.format(cfg['conf_thresh'], exp))


def effective_args(parser, args):
    """Capture the override chain: argparse default -> effective CLI value."""
    defaults = {}
    for action in parser._actions:
        if action.dest in (argparse.SUPPRESS, 'help'):
            continue
        try:
            defaults[action.dest] = action.default
        except Exception:
            pass
    effective = vars(args).copy()
    overrides = {k: {'default': defaults.get(k, None), 'effective': v}
                 for k, v in effective.items()
                 if defaults.get(k, None) != v and not k.startswith('_')}
    return {'effective': effective, 'argparse_defaults': defaults,
            'overridden': overrides}


def ensure_fresh_dir(path, resume=False):
    """Refuse to (auto-)resume into an existing experiment dir (task contract:
    no silent auto-resume into old runs)."""
    if os.path.exists(path) and not resume:
        raise FileExistsError(
            f'[protocol] output dir already exists: {path}. '
            f'Pass --resume to continue it, or choose a new --exp / checkpoint path.')
    os.makedirs(path, exist_ok=True)
    return path


def fail_fast_config_match(planned, effective, strict_keys=()):
    """Compare planned vs effective config; mismatch on strict keys -> ValueError."""
    for key in strict_keys:
        if key in planned and key in effective and str(planned[key]) != str(effective[key]):
            raise ValueError(
                f'[protocol] config mismatch on {key}: planned={planned[key]!r} '
                f'effective={effective[key]!r}. Refusing to run (fail-fast).')

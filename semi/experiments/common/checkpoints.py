# Checkpoint compatibility layer.
#
# Loads canonical TMV2 checkpoints (model / model_ema / optimizer / epoch /
# iter_num / trigger_state / trigger_args — semi/TriggerMatchV2.py:977-1009)
# and saves research checkpoints that ADD rng_states + research_meta on top of
# the same schema. Old checkpoints have no RNG state: loading one must never be
# reported as an exact resume (test viii).
import hashlib
import os

import torch

from . import tmv2

RESEARCH_CKPT_VERSION = 1


def sha256_of_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_checkpoint_file(path, map_location='cpu'):
    return torch.load(path, map_location=map_location, weights_only=False)


def load_tmv2_run(path, model=None, model_ema=None, optimizer=None, nclass=None,
                  logger=None, load_weights=True):
    """Load a TMV2-format checkpoint. Returns a dict with the run bookkeeping
    and an explicit exact_resume=False marker when RNG state is absent
    (always, for existing historical checkpoints)."""
    ckpt = load_checkpoint_file(path)
    missing = [k for k in ('model', 'model_ema') if k not in ckpt]
    if missing:
        raise KeyError(f'checkpoint {path} lacks required keys: {missing}')
    if load_weights:
        if model is not None:
            model.load_state_dict(ckpt['model'])
        if model_ema is not None:
            model_ema.load_state_dict(ckpt['model_ema'])
        if optimizer is not None and 'optimizer' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer'])
            except ValueError:
                if logger:
                    logger.info('Skip loading optimizer state (param groups changed).')

    import logging
    _log = logger or logging.getLogger('research_checkpoints')
    trigger_state = None
    if nclass is not None:
        trigger_state = tmv2.load_trigger_state(ckpt, nclass, _log)

    has_rng = 'rng_states' in ckpt
    info = {
        'path': path,
        'epoch': int(ckpt.get('epoch', -1)),
        'iter_num': int(ckpt.get('iter_num', 0)),
        'previous_best': float(ckpt.get('previous_best', 0.0)),
        'previous_best_ema': float(ckpt.get('previous_best_ema', 0.0)),
        'best_epoch': int(ckpt.get('best_epoch', 0)),
        'best_epoch_ema': int(ckpt.get('best_epoch_ema', 0)),
        'start_time': ckpt.get('start_time', None),
        'conf_thresh': (float(torch.as_tensor(ckpt['conf_thresh']).mean().item())
                        if 'conf_thresh' in ckpt else None),
        'trigger_state': trigger_state,
        'trigger_args': ckpt.get('trigger_args', None),
        'has_rng_states': has_rng,
        # Old TMV2 checkpoints never carry RNG/sampler state: continuation is
        # statistically matched, never exact (repo_audit R6).
        'exact_resume': bool(has_rng),
        'research_meta': ckpt.get('research_meta', None),
    }
    return info


def make_research_checkpoint(model, model_ema, optimizer, epoch, iter_num,
                             trigger_state, extra, save_rng=True):
    """TMV2-compatible checkpoint + rng_states + research_meta."""
    ckpt = {
        'model': model.state_dict(),
        'model_ema': model_ema.state_dict(),
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'epoch': int(epoch),
        'iter_num': int(iter_num),
        'trigger_state': tmv2.trigger_state_to_checkpoint(trigger_state),
        'research_meta': dict(extra or {}),
        'research_ckpt_version': RESEARCH_CKPT_VERSION,
    }
    if save_rng:
        from .paired_stream import capture_rng_states
        ckpt['rng_states'] = capture_rng_states()
    return ckpt


def save_research_checkpoint(ckpt, path):
    tmp = path + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    return path


def assert_output_checkpoint_isolated(cp_path, forbidden_markers=(
        'TMV2_ablation', 'V2_1', 'V2_2', 'FLARE_NEW', 'Ablation0')):
    """Refuse to write into any historical/running experiment family."""
    norm = os.path.abspath(cp_path)
    for marker in forbidden_markers:
        if marker in norm:
            raise ValueError(
                f'[checkpoints] refusing to write into protected/historical '
                f'checkpoint family ({marker}): {norm}')
    return norm

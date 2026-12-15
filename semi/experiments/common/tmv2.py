# Canonical import shim for semi/TriggerMatchV2.py.
#
# All research entries reuse the *exact* controller / mask / loss code from the
# canonical harness instead of re-implementing it, so every equivalence claim
# (tests/test_loss_equivalence.py) is checked against a single source of truth.
#
# Importing this module does NOT execute training: TriggerMatchV2.py keeps all
# run behaviour behind ``if __name__ == '__main__'``; module level code only
# sets TF_ONEDNN opts and imports utils/models.
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEMI_DIR = os.path.join(PROJECT_ROOT, 'semi')
for _p in (PROJECT_ROOT, SEMI_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import TriggerMatchV2 as _tmv2  # noqa: E402

TMV2_PATH = _tmv2.__file__

# Re-exported verbatim from the canonical harness (single source of truth).
create_trigger_state = _tmv2.create_trigger_state
load_trigger_state = _tmv2.load_trigger_state
trigger_state_to_checkpoint = _tmv2.trigger_state_to_checkpoint
new_epoch_trigger_stats = _tmv2.new_epoch_trigger_stats
compute_trigger_batch_metrics = _tmv2.compute_trigger_batch_metrics
accumulate_epoch_trigger_stats = _tmv2.accumulate_epoch_trigger_stats
update_trigger_state_iteration = _tmv2.update_trigger_state_iteration
build_labeled_valid_mask = _tmv2.build_labeled_valid_mask
masked_supervised_loss = _tmv2.masked_supervised_loss
get_parser = _tmv2.get_parser
_class_name = _tmv2._class_name
_tb_name = _tmv2._tb_name
_ema_update = _tmv2._ema_update


def tmv2_source_fingerprint():
    """Return (path, size, mtime) of the canonical harness for provenance logs."""
    st = os.stat(TMV2_PATH)
    return {'path': TMV2_PATH, 'size_bytes': st.st_size, 'mtime': st.st_mtime}

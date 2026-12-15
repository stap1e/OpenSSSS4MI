# Structured run artifacts: config_effective.json / source_sha.txt /
# case_split_hash.json / training_log.txt / per_iteration_metrics.csv /
# per_class_epoch.csv / transition_events.jsonl / validation_metrics.csv /
# mask_schedule.jsonl / experiment_summary.json (+ branch_manifest.json).
#
# Voxel-level dumps are deliberately avoided: only sufficient statistics and
# per-class counts are written (task book §7).
import json
import os
import time


class CsvWriter:
    def __init__(self, path, columns, bufsize=256, append=False):
        """append=True keeps rows written before a --resume (the file keeps its
        first header and new rows are appended); readers take the LAST row per
        key when an epoch was re-run. The legacy per-run writers stay
        append=False so their on-disk format is unchanged."""
        self.path = path
        self.columns = list(columns)
        self.buf = []
        self.bufsize = bufsize
        self.n = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not (append and os.path.exists(path) and os.path.getsize(path) > 0):
            with open(path, 'w') as f:
                f.write(','.join(self.columns) + '\n')

    def row(self, **kwargs):
        vals = []
        for c in self.columns:
            v = kwargs.get(c, '')
            if isinstance(v, float):
                vals.append(f'{v:.6g}')
            elif isinstance(v, bool):
                vals.append('1' if v else '0')
            else:
                vals.append(str(v))
        self.buf.append(','.join(vals))
        self.n += 1
        if len(self.buf) >= self.bufsize:
            self.flush()

    def flush(self):
        if self.buf:
            with open(self.path, 'a') as f:
                f.write('\n'.join(self.buf) + '\n')
            self.buf = []


class JsonlWriter:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f = open(path, 'a')

    def write(self, obj):
        self._f.write(json.dumps(obj, default=str) + '\n')
        self._f.flush()

    def close(self):
        self._f.close()


PER_ITER_COLUMNS = [
    'iter_num', 'iters', 'epoch', 'loss', 'loss_l', 'loss_ce', 'loss_dice',
    'loss_u', 'effective_w_u', 'lr', 'mastered_count',
    'active_voxel_ratio', 'disabled_voxel_ratio', 'u_selected_ratio',
    'removed_gt_vox_total', 'budget_mismatch_vox', 'grad_norm',
]

PER_CLASS_EPOCH_COLUMNS = [
    'epoch', 'class_id', 'class_name', 'state', 'raw_recall', 'raw_error',
    'ema_recall', 'ema_error', 'ema_precision', 'evidence_updates',
    'no_gt_iters', 'no_pred_iters', 'restores', 'tau_c', 'cum_removed_gt_voxels',
]

VALIDATION_COLUMNS = [
    'epoch', 'model', 'mdice', 'mhd95',
]  # + per-class dices appended as dice_c{cid} by the harness

TRANSITION_EVENT_KEYS = (
    'iter_num', 'epoch', 'class_id', 'class_name', 'action', 'reason',
    'policy', 'evidence_type', 'gt_pixels', 'selected_pixels',
    'correct_hc_pixels', 'wrong_hc_pixels', 'batch_recall', 'batch_error',
    'batch_precision', 'ema_recall', 'ema_error_rate', 'tau_c',
)


class RunArtifacts:
    """All per-run artifact writers bound to one experiment directory."""

    def __init__(self, out_dir, experiment_id, validation_class_ids=()):
        self.out_dir = out_dir
        self.experiment_id = experiment_id
        os.makedirs(out_dir, exist_ok=True)
        val_cols = VALIDATION_COLUMNS + [f'dice_c{c}' for c in validation_class_ids]
        self.per_iteration = CsvWriter(
            os.path.join(out_dir, 'per_iteration_metrics.csv'), PER_ITER_COLUMNS)
        self.per_class_epoch = CsvWriter(
            os.path.join(out_dir, 'per_class_epoch.csv'), PER_CLASS_EPOCH_COLUMNS)
        self.validation = CsvWriter(
            os.path.join(out_dir, 'validation_metrics.csv'), val_cols)
        self.transitions = JsonlWriter(
            os.path.join(out_dir, 'transition_events.jsonl'))
        self.mask_schedule = JsonlWriter(
            os.path.join(out_dir, 'mask_schedule.jsonl'))
        self._extra_csvs = {}
        self._summary_extra = {}
        self._enter_count = 0
        self._restore_count = 0
        self.start_time = time.time()

    def extra_csv(self, name, columns, append=True):
        """Lazily-created additional CSV (<name>.csv) with a fixed column set.
        Append-safe by default, so a resumed run keeps its earlier rows."""
        key = (name, tuple(columns))
        if key not in self._extra_csvs:
            self._extra_csvs[key] = CsvWriter(
                os.path.join(self.out_dir, f'{name}.csv'), columns, append=append)
        return self._extra_csvs[key]

    def flush_extras(self):
        """Push low-frequency extra rows (per-epoch / per-validation) to disk
        immediately: a crash must not lose the early-epoch curves."""
        for w in self._extra_csvs.values():
            w.flush()

    # -- one-time artifacts ------------------------------------------------
    def write_config_effective(self, payload):
        path = os.path.join(self.out_dir, 'config_effective.json')
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2, default=str)

    def write_source_sha(self, git_info, files):
        lines = [f'git_head: {git_info.get("head")}',
                 f'git_dirty: {git_info.get("dirty")}',
                 f'captured_utc: {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}']
        for label, path in files:
            try:
                from .protocol import sha256_file
                lines.append(f'{label}: {path} sha256={sha256_file(path)}')
            except Exception as e:
                lines.append(f'{label}: {path} (hash failed: {e})')
        with open(os.path.join(self.out_dir, 'source_sha.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')

    def write_case_split_hash(self, split_info):
        slim = {k: v for k, v in split_info.items()
                if k not in ('train_l_ids', 'train_u_first10', 'val_first10')}
        slim['train_l_ids'] = split_info.get('train_l_ids', [])
        with open(os.path.join(self.out_dir, 'case_split_hash.json'), 'w') as f:
            json.dump(slim, f, indent=2)

    def write_branch_manifest(self, manifest):
        with open(os.path.join(self.out_dir, 'branch_manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=2, default=str)

    # -- streaming ---------------------------------------------------------
    def transition_event(self, ev):
        rec = {k: ev.get(k, '') for k in TRANSITION_EVENT_KEYS}
        self.transitions.write(rec)
        if ev.get('action') == 'ENTER_MASTERED':
            self._enter_count += 1
        if ev.get('action') == 'RESTORE_LABELED':
            self._restore_count += 1

    def schedule_entry(self, entry):
        self.mask_schedule.write(entry)

    # -- finalize ----------------------------------------------------------
    def set_summary_extra(self, **kw):
        self._summary_extra.update(kw)

    def close(self):
        self.per_iteration.flush()
        self.per_class_epoch.flush()
        self.validation.flush()
        for w in self._extra_csvs.values():
            w.flush()
        self.transitions.close()

    def write_summary(self, **kw):
        self.close()
        summary = {
            'experiment_id': self.experiment_id,
            'wall_time_sec': time.time() - self.start_time,
            'enter_events': self._enter_count,
            'restore_events': self._restore_count,
            # A run whose controller never fired cannot support claims that the
            # method beats random/weighting controls (task book §3).
            'controller_status': ('ACTIVE' if self._enter_count > 0
                                  else 'INACTIVE_CONTROLLER'),
            **self._summary_extra,
            **kw,
        }
        with open(os.path.join(self.out_dir, 'experiment_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        return summary

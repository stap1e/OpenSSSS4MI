# FixMatchSCD: classification-head study on the shared FixMatch loop.
#
# Stage-1 arms of docs/SCD_HEAD_STAGE1_EXPERIMENTS.md; `--head` takes the ID or the name:
#
#   ID  --head         logit z_ic                           scale s
#   A0  linear         w_c^T f_i + b_c                      -
#   A1  w_norm_linear  (w_c / |w_c|)^T f_i + b_c            -
#   A2  scd_fixed      s * (w_c^T f_i) / (|w_c| |f_i|)      fixed at --scd_scale_init
#   A3  scd            same, s learned and kept positive
#
# Everything else is utils/semi_runner.py unchanged (init order, data order, augmentation,
# AMP, AdamW, poly LR, EMA, validation, logging), so for one seed the arms start from the
# same weights and differ only in the head's functional form. All arms report the same
# per-epoch diagnostics: logit scale, decoder feature norm, class-weight norm, and the
# teacher's pseudo-label acceptance rate (utils/head_stats.py).

import argparse
import csv
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.model import (  # noqa: E402
    SCD_SCALE_INIT,
    SCDHead,
    unet_3D_wtcls,
    unet_3D_wtcls_scd,
    unet_3D_wtcls_wn,
)
from utils.head_stats import SAMPLE_STRIDES, HeadStats  # noqa: E402, F401
from utils.scd_arms import ARM_IDS, HEADS, METHOD_NAME, exp_name, normalize_head  # noqa: E402, F401
from utils.semi_runner import (  # noqa: E402, F401
    _make_grad_scaler,
    _parse_bool_flag,
    _resolve_amp_config,
    get_parser as _base_get_parser,
    run_cli,
    train_main,
)

DEFAULT_PARADIGM = 'ema_teacher'


def _conf_thresh(value):
    value = float(value)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError('conf_thresh must lie in (0, 1]')
    return value


def build_model(class_num, head='linear', scale_init=SCD_SCALE_INIT):
    """`unet_3D_wtcls` with the requested head. Every head is built from the standard class
    conv, so for one seed all of them start from the weights `unet_3D_wtcls` starts from."""
    head = normalize_head(head)
    if head == 'linear':
        return unet_3D_wtcls(in_chns=1, class_num=class_num)
    if head == 'w_norm_linear':
        return unet_3D_wtcls_wn(in_chns=1, class_num=class_num)
    return unet_3D_wtcls_scd(in_chns=1, class_num=class_num, scale_init=scale_init, learn_scale=head == 'scd')


class SCDRun:
    """Model factory, command-line overrides and diagnostics of one run; the hooks handed to `run_cli`."""

    def __init__(self):
        self.stats = None
        self.last = {}
        self.csv_path = None

    def make_model(self, args, cfg):
        model = build_model(cfg['nclass'], args.head, scale_init=args.scd_scale_init)
        if self.stats is None:  # follow `model` (the EMA teacher is its deepcopy)
            self.stats = HeadStats(model.classifier, cfg['conf_thresh'])
        return model

    def epoch_metrics(self, model, model_ema, epoch):
        row = self.stats.take()
        if isinstance(getattr(model_ema, 'classifier', None), SCDHead):
            row['scd_scale_ema'] = model_ema.classifier.scale.item()
        self.last = row
        self._append_csv(epoch, row)
        return row

    def _append_csv(self, epoch, row):
        """The per-epoch series behind the last-epoch values in `summary.json`."""
        if self.csv_path is None:  # the hooks were used without `train` (no run directory)
            return
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', *row], extrasaction='raise')
            if new:
                writer.writeheader()
            writer.writerow({'epoch': epoch, **row})

    def extra_summary(self, args):
        return {
            'head': args.head,
            'scd_scale_init': args.scd_scale_init,
            'scd_learn_scale': args.head == 'scd',
            **{f'last_{name}': value for name, value in self.last.items()},
        }

    def train(self, args, cfg, save_path, cp_path):
        self.csv_path = os.path.join(cp_path, 'epoch_metrics.csv')
        return train_main(
            args, cfg, save_path, cp_path,
            method_name=METHOD_NAME,
            extra_summary_fn=self.extra_summary,
            make_model_fn=self.make_model,
            epoch_metrics_fn=self.epoch_metrics,
        )


def apply_overrides(args, cfg):
    """`run_cli` hook: a command-line value replaces the YAML one before the run directory
    is named, so the directory's `thresh<τ>` and the protocol record follow the override."""
    if args.conf_thresh is not None:
        cfg['conf_thresh'] = args.conf_thresh


def default_exp(args, method_name):
    return exp_name(args.head, args.dataset, args.seed, args.scd_scale_init, args.conf_thresh, method_name)


def _add_scd_args(parser):
    group = parser.add_argument_group('classification head')
    group.add_argument(
        '--head', type=normalize_head, choices=HEADS, default='linear',
        help='linear (A0, default): w_c^T f + b. w_norm_linear (A1): class weights L2-normalised, feature and '
             'bias unchanged. scd_fixed (A2): s * cos(w_c, f) with s frozen at --scd_scale_init. '
             'scd (A3): same with a learned positive scale s. IDs A0..A3 are accepted as aliases.',
    )
    group.add_argument(
        '--scd_scale_init', type=float, default=SCD_SCALE_INIT,
        help='Starting value of the scale s for --head scd / scd_fixed (default: %(default)s).',
    )
    group.add_argument(
        '--conf_thresh', type=_conf_thresh, default=None,
        help='Override the pseudo-label threshold of the dataset YAML, e.g. for an acceptance-rate '
             'sweep. The run directory gets its own thresh tag.',
    )


def get_parser(datasetname):
    return _base_get_parser(datasetname, default_paradigm=DEFAULT_PARADIGM, extra_args_fn=_add_scd_args)


def main(args, cfg, save_path, cp_path):
    return SCDRun().train(args, cfg, save_path, cp_path)


def cli():
    run = SCDRun()
    run_cli(
        __file__,
        default_paradigm=DEFAULT_PARADIGM,
        extra_args_fn=_add_scd_args,
        extra_summary_fn=run.extra_summary,
        default_exp_fn=default_exp,
        make_model_fn=run.make_model,
        make_epoch_metrics_fn=lambda args: run.epoch_metrics,
        config_fn=apply_overrides,
    )


if __name__ == '__main__':
    cli()

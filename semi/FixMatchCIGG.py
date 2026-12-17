# FixMatchCIGG: classifier-induced gradient geometry on the shared FixMatch loop.
#
# Arms of docs/CIGG_EXPERIMENTS.md; `--u_grad_mode` takes the ID or the name. With
# e = dL_U/dz_u the error the unlabeled loss leaves at the strong-view logits, the gradient
# that reaches the decoder features from the unlabeled loss is:
#
#   ID  --u_grad_mode     gradient of the unlabeled loss at the decoder features
#   B0  original          Wᵀ e                                      control: FixMatch's own step
#   B1  norm              Wᵀ e / ‖Wᵀ e‖                              norm normalised, direction kept
#   B2  precond           Ŵᵀ A e,  A = (Ŵ Ŵᵀ + εI)^(-1/2), ε = --cigg_eps
#   B3  precond_match     ‖Wᵀ e‖ / (‖Ŵᵀ A e‖ + δ) · Ŵᵀ A e           B2 with B0's norm, per voxel
#
# Forward predictions, the supervised gradient and the classifier's own gradient are those of
# FixMatch. The step is utils/semi_runner._step_ema_teacher, unchanged; utils/cigg.py only
# hooks the student's classifier. Fast protocol only. All arms log the same per-epoch
# diagnostics: the teacher's pseudo-label acceptance rate, decoder feature and class-weight
# norms, and the geometry of the unlabeled gradient (utils/cigg.STATS).

import argparse
import csv
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.model import unet_3D_wtcls  # noqa: E402
from utils.cigg import UGradTreatment, make_step_ema_teacher_cigg  # noqa: E402
from utils.cigg_arms import (  # noqa: E402, F401
    ARM_IDS,
    DEFAULT_RIDGE,
    METHOD_NAME,
    MODES,
    exp_name,
    normalize_mode,
)
from utils.head_stats import HeadStats  # noqa: E402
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


def _positive(value):
    value = float(value)
    if not value > 0:
        raise argparse.ArgumentTypeError(f'must be positive, got {value}')
    return value


def validate_args(args):
    """CIGG acts inside the merged student step of the fast protocol; the reference protocol is
    the unmodified FixMatch step by definition."""
    if args.paradigm != 'ema_teacher':
        raise ValueError('CIGG treats the gradient of the EMA-teacher step: use --paradigm ema_teacher')
    if args.protocol != 'fast':
        raise ValueError('CIGG acts inside the merged student step and needs --protocol fast '
                         '(the reference protocol is the unmodified FixMatch step)')


class CIGGRun:
    """Model factory, command-line overrides and diagnostics of one run; the hooks handed to `run_cli`."""

    def __init__(self):
        self.stats = None
        self.grad = None
        self.last = {}
        self.csv_path = None

    def make_model(self, args, cfg):
        model = unet_3D_wtcls(in_chns=1, class_num=cfg['nclass'])
        if self.stats is None:  # follow `model` (the EMA teacher is its deepcopy)
            self.stats = HeadStats(model.classifier, cfg['conf_thresh'])
            self.grad = UGradTreatment(args.u_grad_mode, args.cigg_eps)
        return model

    def make_step(self):
        """`run_cli` asks for the step before the model exists; the treatment is looked up per step."""
        def step(*args, **kwargs):
            return make_step_ema_teacher_cigg(self.grad)(*args, **kwargs)
        return step

    def epoch_metrics(self, model, model_ema, epoch):
        row = {**self.stats.take(), **self.grad.take()}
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
            'u_grad_mode': args.u_grad_mode,
            'cigg_ridge': args.cigg_eps,
            **{f'last_{name}': value for name, value in self.last.items()},
        }

    def train(self, args, cfg, save_path, cp_path):
        validate_args(args)
        self.csv_path = os.path.join(cp_path, 'epoch_metrics.csv')
        return train_main(
            args, cfg, save_path, cp_path,
            method_name=METHOD_NAME,
            ema_step_fn=self.make_step(),
            extra_summary_fn=self.extra_summary,
            make_model_fn=self.make_model,
            epoch_metrics_fn=self.epoch_metrics,
        )


def apply_overrides(args, cfg):
    """`run_cli` hook: fail fast on a protocol CIGG cannot act in, and let a command-line value
    replace the YAML threshold before the run directory is named."""
    validate_args(args)
    if args.conf_thresh is not None:
        cfg['conf_thresh'] = args.conf_thresh


def default_exp(args, method_name):
    return exp_name(args.u_grad_mode, args.dataset, args.seed, args.cigg_eps, args.conf_thresh, method_name)


def _add_cigg_args(parser):
    group = parser.add_argument_group('unlabeled feature gradient')
    group.add_argument(
        '--u_grad_mode', type=normalize_mode, choices=MODES, default='original',
        help='original (B0, default): the gradient FixMatch sends into the features. norm (B1): the same '
             'gradient with unit norm over the step. precond (B2): class-space preconditioning '
             'Ŵᵀ (Ŵ Ŵᵀ + εI)^(-1/2) e. precond_match (B3): B2 rescaled to B0\'s norm at every voxel. '
             'IDs B0..B3 are accepted as aliases.',
    )
    group.add_argument(
        '--cigg_eps', type=_positive, default=DEFAULT_RIDGE,
        help='Ridge ε of A = (Ŵ Ŵᵀ + εI)^(-1/2) for --u_grad_mode precond / precond_match. The Gram matrix '
             'Ŵ Ŵᵀ has mean eigenvalue 1, so the default caps the amplification of a class direction at '
             'about 1/sqrt(0.1) (default: %(default)s).',
    )
    group.add_argument(
        '--conf_thresh', type=_conf_thresh, default=None,
        help='Override the pseudo-label threshold of the dataset YAML, e.g. for an acceptance-rate '
             'sweep. The run directory gets its own thresh tag.',
    )


def get_parser(datasetname):
    return _base_get_parser(datasetname, default_paradigm=DEFAULT_PARADIGM, extra_args_fn=_add_cigg_args)


def main(args, cfg, save_path, cp_path):
    return CIGGRun().train(args, cfg, save_path, cp_path)


def cli():
    run = CIGGRun()
    run_cli(
        __file__,
        default_paradigm=DEFAULT_PARADIGM,
        extra_args_fn=_add_cigg_args,
        make_ema_step_fn=lambda args: run.make_step(),
        extra_summary_fn=run.extra_summary,
        default_exp_fn=default_exp,
        make_model_fn=run.make_model,
        make_epoch_metrics_fn=lambda args: run.epoch_metrics,
        config_fn=apply_overrides,
    )


if __name__ == '__main__':
    cli()

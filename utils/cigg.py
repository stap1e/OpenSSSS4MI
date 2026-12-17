"""Classifier-induced gradient geometry (CIGG): treat the gradient that the unlabeled loss
sends into the feature network, and nothing else. Arms of docs/CIGG_EXPERIMENTS.md.

FixMatch maps an error e = dL_U/dz_u in class space to the decoder features through the
classifier weights: g_f = Wᵀ e. Here that map is replaced per arm:

    B0  original       Wᵀ e
    B1  norm           Wᵀ e / ‖Wᵀ e‖                      norm of the whole step's gradient
    B2  precond        Ŵᵀ A e,   A = (Ŵ Ŵᵀ + εI)^(-1/2)   Ŵ: class weights with unit-norm rows
    B3  precond_match  ‖Wᵀ e‖ / ‖Ŵᵀ A e‖ · Ŵᵀ A e         norms per voxel

The "+ ε" of the matching formula guards a zero denominator. A voxel's gradient under
FixMatch's loss is about 1e-8, so an absolute ε would not be small next to it; the guard is
taken to its limit (exact zero test, `_ratio`), as for every other denominator of a gradient
norm here.

Forward predictions, the supervised gradient and the classifier's own gradient from the
unlabeled loss are those of FixMatch. The mechanism is a forward hook on the student's
classifier that adds exact zeros to the unlabeled logits (so that a backward hook sees e in
fp32) and a tensor hook on the decoder features that swaps the unlabeled rows of their
gradient for the treated one. B0 changes nothing: its step is bit-identical to FixMatch's.

Every arm also records what the gradient geometry looks like (`UGradTreatment.STATS`):
the spectrum of the class-direction Gram matrix, how far the preconditioning would turn
the unlabeled gradient, and how its norm compares with FixMatch's.

Fast protocol only: the hook relies on the merged student forward, whose last
`n_unlabeled` samples are the strong views.
"""
import torch
import torch.nn.functional as F
from torch import nn

from utils.cigg_arms import DEFAULT_RIDGE, normalize_mode
from utils.semi_runner import _step_ema_teacher

# eps of the class-weight normalisation only. Gradient-norm denominators use `_ratio`: an
# absolute constant is not small next to a voxel's 1e-8 gradient.
NORM_EPS = 1e-8

STATS = (
    # Classifier geometry: eigenvalues of Ŵ Ŵᵀ (mean 1 by construction), mean |cos| between
    # distinct class directions, smallest and largest class-weight norm.
    'gram_eig_min', 'gram_eig_max', 'gram_offdiag_abs_mean', 'w_norm_min', 'w_norm_max',
    # Gradient reaching the decoder features, labelled rows (supervised) and unlabelled rows
    # (after treatment), and their ratio.
    'feat_grad_l_norm', 'feat_grad_u_norm', 'feat_grad_u_over_l',
    # The unlabeled gradient at the features, computed from e: FixMatch's, with the weight
    # norms removed, fully preconditioned, and the one actually applied.
    'u_grad_norm_orig', 'u_grad_norm_wnorm', 'u_grad_norm_white', 'u_grad_norm_applied',
    'u_grad_cos_wnorm', 'u_grad_cos_white', 'u_grad_cos_applied',
)


def whitening_kernel(weight, ridge):
    """(K, eigenvalues) for class weights `weight` [C, F]: K = (Ŵ Ŵᵀ + εI)^(-1/2) Ŵ, so that
    Kᵀ e = Ŵᵀ A e. The eigenvalues are those of the Gram matrix Ŵ Ŵᵀ. fp32, also under autocast."""
    with torch.autocast(device_type=weight.device.type, enabled=False):
        unit = F.normalize(weight.detach().float(), dim=1, eps=NORM_EPS)
        gram = unit @ unit.t()
        evals, evecs = torch.linalg.eigh(gram)
        inverse_sqrt = (evecs * torch.rsqrt(evals.clamp_min(0.0) + ridge)) @ evecs.t()
        return inverse_sqrt @ unit, evals


def class_backprop(kernel, error):
    """kernelᵀ e at every voxel: [C, F] and [N, C, D, H, W] -> [N, F, D, H, W], in fp32."""
    with torch.autocast(device_type=error.device.type, enabled=False):
        error = error.float()
        n, c, *space = error.shape
        flat = error.permute(0, 2, 3, 4, 1).reshape(-1, c) @ kernel.float()
        return flat.reshape(n, *space, kernel.shape[1]).permute(0, 4, 1, 2, 3)


def _ratio(numerator, denominator):
    """numerator / denominator where the denominator is positive, 0 where it is 0."""
    return torch.where(denominator > 0, numerator / denominator.clamp_min(torch.finfo(numerator.dtype).tiny),
                       torch.zeros_like(numerator))


def treat_gradient(original, whitened, mode):
    """The gradient the unlabeled loss sends into the decoder features: `original` is Wᵀ e and
    `whitened` is Ŵᵀ A e, both [N, F, D, H, W]."""
    mode = normalize_mode(mode)
    if mode == 'original':
        return original
    if mode == 'norm':
        return _ratio(original, original.norm())
    if mode == 'precond':
        return whitened
    dims = (1,)  # every voxel keeps the norm FixMatch would give its F-dimensional gradient
    scale = _ratio(torch.linalg.vector_norm(original, dim=dims, keepdim=True),
                   torch.linalg.vector_norm(whitened, dim=dims, keepdim=True))
    return whitened * scale


def _cosine(a, b):
    return _ratio((a * b).sum(), a.norm() * b.norm()).clamp(-1.0, 1.0)  # rounding can leave 1


class UGradTreatment:
    """The treatment of one run: the hook on the student's classifier and the step statistics.

    `attach` after the EMA teacher exists (the runner's step wrapper does so on its first
    call), so only the student is hooked. The hook skips forwards without gradients (teacher,
    validation) and forwards that end with no strong views. Sums stay on the device and are
    read once per epoch.
    """

    def __init__(self, mode='original', ridge=DEFAULT_RIDGE):
        self.mode = normalize_mode(mode)
        self.ridge = float(ridge)
        if not self.ridge > 0:
            raise ValueError(f'the ridge of the preconditioner must be positive, got {ridge}')
        self.classifier = None
        self.handle = None
        self.n_unlabeled = 0
        self._reset()

    def __deepcopy__(self, memo):
        return self  # per-run state: a copy of a model carrying the hook must not act

    def attach(self, classifier):
        """Hook the student's classifier, which must be the plain pointwise class conv."""
        if self.handle is not None:
            return
        if not isinstance(classifier, nn.Conv3d) or tuple(classifier.kernel_size) != (1, 1, 1):
            raise ValueError('CIGG treats the gradient of a plain 1x1x1 class conv; '
                             f'got {type(classifier).__name__}')
        self.classifier = classifier
        self.handle = classifier.register_forward_hook(self._on_forward)

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
            self.classifier = None

    def begin_step(self, n_unlabeled):
        """Strong-view samples at the end of the merged student batch of the coming step."""
        self.n_unlabeled = int(n_unlabeled)

    def _reset(self):
        self.sums = None
        self.steps = 0

    def _on_forward(self, module, inputs, output):
        if module is not self.classifier or not torch.is_grad_enabled() or self.n_unlabeled == 0:
            return None
        n_labeled = output.shape[0] - self.n_unlabeled
        if n_labeled <= 0:
            raise ValueError(f'the student batch has {output.shape[0]} samples, '
                             f'{self.n_unlabeled} of them strong views: no labelled samples')
        feature = inputs[0]
        if not feature.requires_grad:
            return None
        weight = module.weight.detach().float().flatten(1)
        kernel, evals = whitening_kernel(weight, self.ridge)
        seen = {}
        # Exact zeros: the logits keep their values, and a backward hook now sees e in fp32.
        logits_u = output[n_labeled:] + torch.zeros_like(output[n_labeled:], dtype=torch.float32)
        logits_u.register_hook(lambda grad: seen.__setitem__('error', grad))
        feature.register_hook(lambda grad: self._on_feature_grad(grad, n_labeled, weight, kernel, evals, seen))
        return torch.cat([output[:n_labeled], logits_u], dim=0)

    def _on_feature_grad(self, grad, n_labeled, weight, kernel, evals, seen):
        with torch.no_grad():  # a gradient transform: nothing here is differentiated
            error = seen['error']  # dL_U/dz_u with lambda_u and the loss normalisation included
            unit = F.normalize(weight, dim=1, eps=NORM_EPS)
            original = class_backprop(weight, error)
            without_norms = class_backprop(unit, error)
            whitened = class_backprop(kernel, error)
            applied = treat_gradient(original, whitened, self.mode)
            if self.mode == 'original':
                treated = grad
            else:
                treated = torch.cat([grad[:n_labeled], applied.to(grad.dtype)], dim=0)
            supervised = grad[:n_labeled].float().norm()
            unsupervised = treated[n_labeled:].float().norm()
            gram = unit @ unit.t()
            offdiag = gram - torch.diag(torch.diag(gram))
            total = torch.stack([
                evals.min(), evals.max(), offdiag.abs().sum() / (gram.numel() - gram.shape[0]),
                weight.norm(dim=1).min(), weight.norm(dim=1).max(),
                supervised, unsupervised, _ratio(unsupervised, supervised),
                original.norm(), without_norms.norm(), whitened.norm(), applied.norm(),
                _cosine(original, without_norms), _cosine(original, whitened), _cosine(original, applied),
            ])
            self.sums = total if self.sums is None else self.sums + total
            self.steps += 1
            seen.clear()  # the hook closures live as long as the step's graph nodes: drop e now
        if self.mode == 'original':
            return None
        return treated

    def take(self):
        """Means over the steps since the last call, then opens a new window."""
        row = {}
        if self.steps:
            row = dict(zip(STATS, (self.sums / self.steps).tolist()))
        self._reset()
        return row


def make_step_ema_teacher_cigg(treatment):
    """EMA step for `train_main(ema_step_fn=...)`: the runner's own step, with `treatment` told
    where the strong views end in the merged student batch. Nothing else differs."""
    def step(model, model_ema, optimizer, scaler, use_scaler,
             criterion_l, criterion_u, diceloss,
             img_x, mask_x, img_w, img_s, ignore_mask, *rest, **kwargs):
        treatment.attach(model.classifier)
        treatment.begin_step(0 if img_s is None else img_s.shape[0])
        return _step_ema_teacher(
            model, model_ema, optimizer, scaler, use_scaler,
            criterion_l, criterion_u, diceloss,
            img_x, mask_x, img_w, img_s, ignore_mask, *rest, **kwargs)

    return step

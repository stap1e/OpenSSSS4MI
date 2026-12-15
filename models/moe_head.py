"""Mixture-of-Experts (MoE) classification head for the 3D U-Net decoder.

The head in ``docs/MOE_HEAD_EXPERIMENT_DESIGN.md`` (figure: *16-ch voxel feature ->
4 linear heads (14 logits each) -> adaptive head fusion -> final prediction*) is
implemented here without changing ``models/model.py``. ``unet_3D_wtcls_moe`` inherits
``unet_3D_wtcls`` and replaces only its pointwise classifier with :class:`MoEHead`.

Fusions (``--head``):

    single    z = w_c^T f + b_c                                  baseline, plain unet_3D_wtcls
    avg       z = sqrt(K) * mean_k (W_k f + b_k)                 K linear heads, averaged
    concat    z = C [z_1; ...; z_K],  z_k = W_k f + b_k          projections, linear concatenation
    split     z = sum_k (W_k f_k + b_k)                          f split into K channel groups
    adaptive  z = sqrt(K) * sum_k alpha_k(f) (W_k f + b_k)       figure; input-dependent fusion

``avg``/``adaptive`` use a fixed output factor (``head_scale='variance'``) so that at
initialisation the fused logit variance equals the single-head baseline; the factor is
absorbed by the trainable weights, so the function class is the plain average/sum. With
``head_scale='unit'`` the exact average/sum is used; initial logit std is then roughly
1/sqrt(K) of the baseline for full avg/adaptive and 1/K for grouped avg/adaptive.
``split`` uses factor 1 in both modes (kaiming-normal blocks already sum to the baseline
variance). ``concat`` puts the equivalent factor into its combiner initialisation.

Two expert layouts (``expert_prior``):

* ``full``: K experts read the whole feature. Expert 0 is the network's original
  classifier conv; experts 1..K-1 are pointwise experts created by this module.
* ``grouped``: expert k reads feature channels ``[k*C/K, (k+1)*C/K)`` (K | C). The
  network's original classifier weight is viewed as K channel blocks of one weight bank
  plus K independent output biases; its bias is replaced by the K group biases. This is
  the same function class and parameter count (``C_out*C + K*C_out``) as K independent
  group heads and the same initial distribution as K separate group convs divided by
  ``sqrt(K)``, while still containing exactly one ``nn.Conv3d`` head module.

Initialisation parity: the parent constructor builds the encoder, decoder and original
classifier conv exactly as ``unet_3D_wtcls`` does. The MoE head keeps that conv as its
only ``nn.Conv3d`` head module (expert 0 / weight bank); extra full experts are plain
``nn.Module`` pointwise experts and the gate/combiner are ``nn.Linear``, all of which
``kaiming_normal_init_weight`` ignores. The discarded constructor draws of the
``nn.Linear`` gate/combiner are neutralised by snapshotting and restoring the RNG state,
and the extra experts / group biases / gate weights are initialised from an independent
generator seeded from the run seed (so they are not correlated with the encoder, decoder
or baseline-classifier draws, which reuse the same global RNG stream). Therefore, for one seed,
``kaiming_normal_init_weight(unet_3D_wtcls_moe(..))`` has bit-identical encoder, decoder
and original-classifier weights (and the same RNG state afterwards) as
``kaiming_normal_init_weight(unet_3D_wtcls(..))``; only the head's extra parameters differ.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from models.model import unet_3D_wtcls

MOE_FUSIONS = ('avg', 'concat', 'split', 'adaptive')
MOE_HEADS = ('single',) + MOE_FUSIONS
MOE_EXPERT_PRIORS = ('full', 'grouped')
MOE_HEAD_SCALES = ('variance', 'unit')
MOE_GATE_SCOPES = ('voxel', 'sample')
MOE_GATE_NORMS = ('none', 'l2')

DEFAULT_HEAD = 'single'
DEFAULT_NUM_HEADS = 4
DEFAULT_EXPERT_PRIOR = 'full'
DEFAULT_HEAD_SCALE = 'variance'
DEFAULT_GATE_SCOPE = 'voxel'
DEFAULT_GATE_HIDDEN = 0
DEFAULT_GATE_TEMP = 1.0
DEFAULT_GATE_INIT_STD = 0.0
DEFAULT_GATE_NORM = 'none'
DEFAULT_DIV_WEIGHT = 0.0
DEFAULT_BALANCE_WEIGHT = 0.0
DEFAULT_ENTROPY_WEIGHT = 0.0
# Strides of the diagnostic subsample (1/32 of the voxels) for routing/diversity stats.
DIAG_STRIDES = (2, 4, 4)

_RNG_EPS = 1e-8


def _snapshot_rng():
    """CPU RNG state, plus CUDA states if CUDA was already initialised."""
    state = {'cpu': torch.get_rng_state(), 'cuda': None}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def _init_generator():
    """Independent CPU generator for the head's extra parameters.

    Seeded from the current global torch seed with a fixed offset, so the extra experts
    are a deterministic function of the run seed and do not consume the global RNG stream
    that ``kaiming_normal_init_weight`` replays for encoder/decoder/expert-0.
    """
    generator = torch.Generator(device='cpu')
    generator.manual_seed((int(torch.initial_seed()) + 0x9E3779B1) & 0xFFFFFFFFFFFFFFFF)
    return generator


def _class_conv(conv):
    """The network's pointwise class conv: 1x1x1, one group."""
    if not isinstance(conv, nn.Conv3d):
        raise TypeError(f'MoEHead expects the classifier conv, got {type(conv).__name__}')
    if tuple(conv.kernel_size) != (1, 1, 1) or conv.groups != 1:
        raise ValueError('MoEHead expects a pointwise (1x1x1) classifier conv with groups=1')
    return conv


class _Expert(nn.Module):
    """Pointwise linear expert kept outside ``nn.Conv3d`` so kaiming init ignores it.

    It is initialised by :class:`MoEHead` itself inside the RNG snapshot; the forward is
    the same 1x1x1 convolution as the baseline classifier.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, feature):
        return F.conv3d(feature, self.weight.view(self.weight.shape[0], self.weight.shape[1], 1, 1, 1),
                        self.bias)


def default_head_kwargs(head=DEFAULT_HEAD):
    """Default ``unet_3D_wtcls_moe`` keyword arguments for one fusion."""
    if head == 'single':
        return {}
    return {
        'fusion': head,
        'num_heads': DEFAULT_NUM_HEADS,
        'expert_prior': DEFAULT_EXPERT_PRIOR,
        'head_scale': DEFAULT_HEAD_SCALE,
        'gate_scope': DEFAULT_GATE_SCOPE,
        'gate_hidden': DEFAULT_GATE_HIDDEN,
        'gate_temp': DEFAULT_GATE_TEMP,
        'gate_init_std': DEFAULT_GATE_INIT_STD,
        'gate_norm': DEFAULT_GATE_NORM,
        'div_weight': DEFAULT_DIV_WEIGHT,
        'balance_weight': DEFAULT_BALANCE_WEIGHT,
        'gate_entropy_weight': DEFAULT_ENTROPY_WEIGHT,
    }


class MoEHead(nn.Module):
    r"""K linear heads with averaged, concatenated, split-group or adaptive fusion.

    Parameters
    ----------
    conv:
        The pointwise classifier conv of ``unet_3D_wtcls``; supplies the feature-channel
        count, the class count and the weight bank (full expert 0 / grouped blocks).
    fusion:
        One of ``MOE_FUSIONS``.
    num_heads:
        Number of experts K.
    expert_prior:
        ``full``: every expert reads all feature channels. ``grouped``: expert k reads
        feature channels ``[k*C/K, (k+1)*C/K)`` (requires K | C); ``split`` forces it.
    head_scale:
        ``variance``: fixed factor so initial logit variance matches the single head;
        ``unit``: exact average/sum without the factor.
    gate_scope / gate_hidden / gate_temp / gate_init_std / gate_norm:
        Gate of ``adaptive``: per-voxel ``softmax((U f + c)/tau)`` or per-sample weights
        from the spatially averaged feature; optional hidden layer, initial weight std
        (0 -> uniform alpha = 1/K exactly) and input L2 normalisation (``none``/``l2``).
    div_weight / balance_weight / gate_entropy_weight:
        Auxiliary losses (all default 0, i.e. the pure fused classifier):
        ``div`` = mean_{k<l} cos^2(vec(W_k), vec(W_l))`` (all MoE fusions),
        ``balance`` = K * sum_k (mean_voxels alpha_k)^2 - 1 (adaptive only),
        ``entropy`` = mean_voxels H(alpha) (adaptive only; a positive weight sharpens routing).
    """

    def __init__(
        self,
        conv,
        class_num=None,
        fusion='adaptive',
        num_heads=DEFAULT_NUM_HEADS,
        expert_prior=DEFAULT_EXPERT_PRIOR,
        head_scale=DEFAULT_HEAD_SCALE,
        gate_scope=DEFAULT_GATE_SCOPE,
        gate_hidden=DEFAULT_GATE_HIDDEN,
        gate_temp=DEFAULT_GATE_TEMP,
        gate_init_std=DEFAULT_GATE_INIT_STD,
        gate_norm=DEFAULT_GATE_NORM,
        div_weight=DEFAULT_DIV_WEIGHT,
        balance_weight=DEFAULT_BALANCE_WEIGHT,
        gate_entropy_weight=DEFAULT_ENTROPY_WEIGHT,
        eps=_RNG_EPS,
    ):
        super().__init__()
        conv = _class_conv(conv)
        if fusion not in MOE_FUSIONS:
            raise ValueError(f'fusion must be one of {MOE_FUSIONS}, got {fusion!r}')
        if int(num_heads) < 1:
            raise ValueError(f'num_heads must be >= 1, got {num_heads}')
        if expert_prior not in MOE_EXPERT_PRIORS:
            raise ValueError(f'expert_prior must be one of {MOE_EXPERT_PRIORS}, got {expert_prior!r}')
        if head_scale not in MOE_HEAD_SCALES:
            raise ValueError(f'head_scale must be one of {MOE_HEAD_SCALES}, got {head_scale!r}')
        if gate_scope not in MOE_GATE_SCOPES:
            raise ValueError(f'gate_scope must be one of {MOE_GATE_SCOPES}, got {gate_scope!r}')
        if gate_norm not in MOE_GATE_NORMS:
            raise ValueError(f'gate_norm must be one of {MOE_GATE_NORMS}, got {gate_norm!r}')
        if int(gate_hidden) < 0:
            raise ValueError(f'gate_hidden must be >= 0, got {gate_hidden}')
        if not float(gate_temp) > 0:
            raise ValueError(f'gate_temp must be > 0, got {gate_temp}')
        if float(gate_init_std) < 0:
            raise ValueError(f'gate_init_std must be >= 0, got {gate_init_std}')
        for name, value in (('div_weight', div_weight), ('balance_weight', balance_weight),
                            ('gate_entropy_weight', gate_entropy_weight)):
            if float(value) < 0:
                raise ValueError(f'{name} must be >= 0, got {value}')
        if fusion == 'split':
            expert_prior = 'grouped'
        if fusion != 'adaptive' and (float(balance_weight) > 0 or float(gate_entropy_weight) > 0):
            raise ValueError('balance_weight / gate_entropy_weight require fusion=adaptive')

        self.fusion = fusion
        self.num_heads = int(num_heads)
        self.num_classes = int(conv.out_channels if class_num is None else class_num)
        if self.num_classes != conv.out_channels:
            raise ValueError(f'class_num={self.num_classes} does not match the classifier conv '
                             f'({conv.out_channels} output channels)')
        self.in_channels = int(conv.in_channels)
        self.expert_prior = expert_prior
        self.head_scale = head_scale
        self.gate_scope = gate_scope
        self.gate_hidden = int(gate_hidden)
        self.gate_temp = float(gate_temp)
        self.gate_init_std = float(gate_init_std)
        self.gate_norm = gate_norm
        self.div_weight = float(div_weight)
        self.balance_weight = float(balance_weight)
        self.gate_entropy_weight = float(gate_entropy_weight)
        self.eps = float(eps)

        if expert_prior == 'grouped':
            if self.in_channels % self.num_heads != 0:
                raise ValueError(f'grouped experts need num_heads ({self.num_heads}) to divide '
                                 f'feature channels ({self.in_channels})')
            self.group_size = self.in_channels // self.num_heads
        else:
            self.group_size = self.in_channels

        self.heads = nn.ModuleList()
        self.weight_bank = None
        self.group_bias = None
        self.combiner = None
        self.gate = None
        self._build_experts(conv)
        self._build_combiner()
        self._build_gate()
        self.logit_scale = self._compute_logit_scale()

        self.config = {
            'fusion': self.fusion,
            'num_heads': self.num_heads,
            'num_classes': self.num_classes,
            'in_channels': self.in_channels,
            'expert_prior': self.expert_prior,
            'head_scale': self.head_scale,
            'gate_scope': self.gate_scope,
            'gate_hidden': self.gate_hidden,
            'gate_temp': self.gate_temp,
            'gate_init_std': self.gate_init_std,
            'gate_norm': self.gate_norm,
            'div_weight': self.div_weight,
            'balance_weight': self.balance_weight,
            'gate_entropy_weight': self.gate_entropy_weight,
            'logit_scale': self.logit_scale,
        }

    # ------------------------------------------------------------------ construction
    def _build_experts(self, conv):
        bound = 1.0 / math.sqrt(self.in_channels)
        generator = _init_generator()
        if self.expert_prior == 'grouped':
            # One weight bank whose channel blocks are the experts; kaiming init on the
            # single conv gives every block the same initial distribution as a group conv
            # of that fan-in up to the fixed output factor (see _compute_logit_scale).
            conv.bias = None
            self.weight_bank = conv
            self.group_bias = nn.Parameter(torch.empty(self.num_heads, self.num_classes))
            with torch.no_grad():
                group_bound = 1.0 / math.sqrt(self.num_heads * self.in_channels)
                self.group_bias.uniform_(-group_bound, group_bound, generator=generator)
            return
        # full experts: expert 0 is the original classifier conv (untouched, so its init
        # and RNG consumption match the baseline), the rest are pointwise experts.
        self.heads.append(conv)
        for _ in range(self.num_heads - 1):
            expert = _Expert(self.in_channels, self.num_classes)
            with torch.no_grad():
                expert.weight.normal_(0.0, math.sqrt(2.0 / self.in_channels), generator=generator)
                expert.bias.uniform_(-bound, bound, generator=generator)
            self.heads.append(expert)

    def _build_combiner(self):
        if self.fusion != 'concat':
            return
        self.combiner = nn.Linear(self.num_heads * self.num_classes, self.num_classes)
        grouped = self.expert_prior == 'grouped'
        if self.head_scale == 'variance':
            block = 1.0 if grouped else 1.0 / math.sqrt(self.num_heads)
        else:
            block = 1.0 / self.num_heads
        with torch.no_grad():
            weight = torch.zeros(self.num_classes, self.num_heads * self.num_classes)
            eye = torch.eye(self.num_classes)
            for k in range(self.num_heads):
                weight[:, k * self.num_classes:(k + 1) * self.num_classes] = block * eye
            self.combiner.weight.copy_(weight)
            self.combiner.bias.zero_()

    def _build_gate(self):
        if self.fusion != 'adaptive':
            return
        generator = _init_generator()
        if self.gate_hidden > 0:
            self.gate = nn.Sequential(
                nn.Linear(self.in_channels, self.gate_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.gate_hidden, self.num_heads),
            )
            first, last = self.gate[0], self.gate[-1]
            with torch.no_grad():
                first_bound = 1.0 / math.sqrt(self.in_channels)
                first.weight.uniform_(-first_bound, first_bound, generator=generator)
                if first.bias is not None:
                    first.bias.zero_()
                if self.gate_init_std > 0:
                    last.weight.normal_(0.0, self.gate_init_std, generator=generator)
                else:
                    last.weight.zero_()
                if last.bias is not None:
                    last.bias.zero_()
        else:
            self.gate = nn.Linear(self.in_channels, self.num_heads)
            with torch.no_grad():
                if self.gate_init_std > 0:
                    self.gate.weight.normal_(0.0, self.gate_init_std, generator=generator)
                else:
                    self.gate.weight.zero_()
                self.gate.bias.zero_()

    def _compute_logit_scale(self):
        """Fixed output factor matching initial logit variance to the single head.

        Full experts: each expert has the baseline logit variance v; avg/adaptive apply
        sqrt(K) so mean/sum over K experts keeps v. Grouped experts use the baseline conv
        weight blocks, so each expert has variance v/K and avg/adaptive apply the factor K
        (equivalent to separate group convs with fan-in C/K); split sums the blocks without
        a factor (variance K * v/K = v). ``concat`` folds its factor into the combiner.
        """
        if self.fusion == 'concat' or self.head_scale != 'variance':
            return 1.0
        grouped = self.expert_prior == 'grouped'
        if self.fusion in ('avg', 'adaptive'):
            return float(self.num_heads) if grouped else math.sqrt(self.num_heads)
        return 1.0  # split: sum of K grouped logits

    # ------------------------------------------------------------------ forward
    def _expert_logits(self, feature):
        """List of K raw head logits, each ``[N, C, D, H, W]`` (or a broadcasted shape)."""
        if self.weight_bank is not None:
            w = self.weight_bank.weight
            outs = []
            for k, group in enumerate(feature.chunk(self.num_heads, dim=1)):
                block = w[:, k * self.group_size:(k + 1) * self.group_size].contiguous()
                outs.append(F.conv3d(group, block, self.group_bias[k]))
            return outs
        return [head(feature) for head in self.heads]

    def _expert_weights(self):
        """The K expert weight tensors (views into the weight bank when grouped)."""
        if self.weight_bank is not None:
            w = self.weight_bank.weight
            return [w[:, k * self.group_size:(k + 1) * self.group_size]
                    for k in range(self.num_heads)]
        return [head.weight for head in self.heads]

    def _expert_biases(self):
        """The K expert bias tensors (views into ``group_bias`` when grouped)."""
        if self.weight_bank is not None:
            return [self.group_bias[k] for k in range(self.num_heads)]
        return [head.bias for head in self.heads]

    def _gate_logits(self, feature):
        """Gate logits in fp32, ``[N, K, D, H, W]`` (voxel) or ``[N, K, 1, 1, 1]`` (sample)."""
        n, _, d, h, w = feature.shape
        with torch.autocast(device_type=feature.device.type, enabled=False):
            x = feature.float()
            if self.gate_scope == 'voxel':
                x = x.flatten(2).transpose(1, 2)  # [N, V, C]
                if self.gate_norm == 'l2':
                    x = F.normalize(x, p=2, dim=-1, eps=self.eps)
                logits = self.gate(x).transpose(1, 2).reshape(n, self.num_heads, d, h, w)
            else:
                x = x.mean(dim=(2, 3, 4))  # [N, C]
                if self.gate_norm == 'l2':
                    x = F.normalize(x, p=2, dim=-1, eps=self.eps)
                logits = self.gate(x).view(n, self.num_heads, 1, 1, 1)
        return logits / self.gate_temp

    def _gate_alpha(self, feature):
        """Routing weights in fp32: ``[N, K, D, H, W]`` (voxel) or ``[N, K, 1, 1, 1]`` (sample)."""
        return torch.softmax(self._gate_logits(feature), dim=1)

    def forward(self, feature, return_aux=False):
        expert_logits = self._expert_logits(feature)
        alpha = None
        if self.fusion == 'adaptive':
            alpha = self._gate_alpha(feature)
            alpha_out = alpha.to(expert_logits[0].dtype)
            fused = expert_logits[0] * alpha_out[:, 0:1]
            for k in range(1, self.num_heads):
                fused = fused + expert_logits[k] * alpha_out[:, k:k + 1]
            fused = fused * self.logit_scale
        elif self.fusion == 'avg':
            fused = expert_logits[0]
            for logits in expert_logits[1:]:
                fused = fused + logits
            fused = fused * (self.logit_scale / self.num_heads)
        elif self.fusion == 'split':
            fused = expert_logits[0]
            for logits in expert_logits[1:]:
                fused = fused + logits
            fused = fused * self.logit_scale
        else:  # concat
            stacked = torch.cat(expert_logits, dim=1)  # [N, K*C, D, H, W]
            n, _, d, h, w = stacked.shape
            flat = stacked.flatten(2).transpose(1, 2)  # [N, V, K*C]
            fused = self.combiner(flat).transpose(1, 2).reshape(n, self.num_classes, d, h, w)

        if return_aux:
            return fused, self._aux_losses(alpha)
        return fused

    # ------------------------------------------------------------------ auxiliaries
    def weight_cosines(self):
        """Pairwise cosine similarity of flattened expert weights, detached fp32 ``[K, K]``."""
        with torch.no_grad():
            if self.num_heads < 2:
                return torch.zeros(0, dtype=torch.float32)
            weights = torch.stack([w.detach().float().flatten() for w in self._expert_weights()])
            unit = F.normalize(weights, p=2, dim=1, eps=self.eps)
            return (unit @ unit.t()).clamp(-1.0, 1.0)

    def divergence(self):
        """``L_div = mean_{k<l} cos^2(W_k, W_l)`` as a Python float (0 for K < 2)."""
        cosines = self.weight_cosines()
        if cosines.numel() == 0:
            return 0.0
        off_diagonal = cosines[torch.triu(torch.ones_like(cosines, dtype=torch.bool), diagonal=1)]
        return float((off_diagonal ** 2).mean())

    def _aux_losses(self, alpha):
        """Auxiliary losses for ``return_aux=True``; every term is differentiable."""
        device = self._expert_weights()[0].device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        aux = {'loss': zero, 'div': zero.clone(), 'balance': None, 'entropy': None}

        if self.num_heads >= 2:
            weights = self._expert_weights()
            cosines = []
            for k in range(self.num_heads):
                a = weights[k].float().flatten()
                for l in range(k + 1, self.num_heads):
                    b = weights[l].float().flatten()
                    cosines.append(F.cosine_similarity(a, b, dim=0, eps=self.eps))
            div = torch.stack(cosines).pow(2).mean()
            aux['div'] = div
            aux['loss'] = aux['loss'] + self.div_weight * div

        if self.fusion == 'adaptive' and alpha is not None:
            alpha = alpha.float()
            mean_alpha = alpha.mean(dim=(0, 2, 3, 4))
            balance = self.num_heads * mean_alpha.pow(2).sum() - 1.0
            entropy = -(alpha * alpha.clamp_min(1e-12).log()).sum(dim=1).mean()
            aux['balance'] = balance
            aux['entropy'] = entropy
            aux['loss'] = (aux['loss'] + self.balance_weight * balance
                           + self.gate_entropy_weight * entropy)
        return aux

    # ------------------------------------------------------------------ diagnostics
    def diagnostics(self, feature, strides=DIAG_STRIDES):
        """Detached routing/diversity samples for epoch metrics and the routing probe.

        Returns ``head_logits`` ``[K, N*S, C]`` and, for adaptive, ``alpha`` ``[N*S, K]``
        evaluated on a strided spatial subsample (``S`` voxels per item). The gate for
        ``gate_scope='sample'`` is computed on the full feature before subsampling.
        """
        with torch.no_grad():
            f = feature
            if strides is not None and tuple(strides) != (1, 1, 1):
                f = f[:, :, ::int(strides[0]), ::int(strides[1]), ::int(strides[2])]
            n, _, d, h, w = f.shape
            logits = self._expert_logits(f)
            stacked = torch.stack([z.float().flatten(2) for z in logits], dim=0)  # [K, N, C, S]
            head_logits = stacked.permute(0, 1, 3, 2).reshape(self.num_heads, n * d * h * w, self.num_classes)
            alpha = None
            if self.fusion == 'adaptive':
                if self.gate_scope == 'voxel':
                    a = self._gate_alpha(f)  # [N, K, d, h, w]
                else:
                    a = self._gate_alpha(feature)  # [N, K, 1, 1, 1]
                    a = a.expand(-1, -1, d, h, w)
                alpha = a.permute(0, 2, 3, 4, 1).reshape(-1, self.num_heads)
        return {'head_logits': head_logits, 'alpha': alpha}

    def head_weight_norm(self):
        """Mean L2 norm of the expert weights (diagnostic only)."""
        with torch.no_grad():
            norms = [w.detach().float().flatten(1).norm(dim=1).mean() for w in self._expert_weights()]
            return float(torch.stack(norms).mean())

    def gate_weight_norm(self):
        """L2 norm of all gate parameters (0 when there is no gate)."""
        if self.gate is None:
            return 0.0
        with torch.no_grad():
            return float(sum(p.detach().float().pow(2).sum() for p in self.gate.parameters()).sqrt())


class unet_3D_wtcls_moe(unet_3D_wtcls):
    """``unet_3D_wtcls`` with its pointwise classifier replaced by :class:`MoEHead`.

    The parent construction (encoder, decoder and the original classifier conv) and the
    RNG state on return are identical to ``unet_3D_wtcls`` for the same seed, so
    ``kaiming_normal_init_weight`` initialises encoder, decoder and the original
    classifier weight identically and leaves the RNG in the same state.
    """

    def __init__(self, in_chns, class_num, fusion='adaptive', **head_kwargs):
        super().__init__(in_chns, class_num)
        state = _snapshot_rng()
        try:
            self.classifier = MoEHead(self.classifier, class_num=class_num, fusion=fusion, **head_kwargs)
        finally:
            _restore_rng(state)

    @property
    def moe_config(self):
        return dict(getattr(self.classifier, 'config', {}))

    def forward(self, inputs, feature_need=False, return_aux=False):
        features = self.encoder(inputs)
        feature_final = self.decoder(features)
        if return_aux:
            out, aux = self.classifier(feature_final, return_aux=True)
            if feature_need:
                return out, feature_final, aux
            return out, aux
        out = self.classifier(feature_final)
        if feature_need:
            return out, feature_final
        return out


def build_moe_model(in_chns, class_num, head=DEFAULT_HEAD, **head_kwargs):
    """Build the plain baseline head (``single``) or an MoE-wrapped ``unet_3D_wtcls``."""
    if head == 'single':
        return unet_3D_wtcls(in_chns=in_chns, class_num=class_num)
    if head not in MOE_FUSIONS:
        raise ValueError(f'head must be one of {MOE_HEADS}, got {head!r}')
    return unet_3D_wtcls_moe(in_chns=in_chns, class_num=class_num, fusion=head, **head_kwargs)

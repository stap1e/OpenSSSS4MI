"""Weight-tied, full encoder-decoder iteration. A step is one complete pass."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.model import kaiming_normal_init_weight
from models.unet_3d_capacity import Body, STANDARD, WIDE, normalize

DIRECT = ("recurrent_unet", "stacked_unet")
UNTIED = ("cascade", "stacked_unet")
BOUNDED = ("baseline", "wide") + UNTIED
VARIANTS = ("baseline", "wide", "feature", "prediction", "cascade", "bottleneck", "multiscale") + DIRECT
INTERVENTIONS = ("none", "reset", "permute", "swap", "noise", "no_image")


def perturb(h, initial, mode):
    if mode == "reset":
        return initial
    if mode == "swap":
        if len(h) < 2:
            raise ValueError("swap requires paired cases")
        return h.roll(1, 0)
    if mode == "permute":
        order = torch.randperm(h[0, 0].numel(), device=h.device)
        return h.flatten(2)[:, :, order].reshape_as(h)
    if mode == "noise":
        return h + torch.randn_like(h) * (0.1 * h.detach().float().std()).to(h.dtype)
    return h


class RecurrentUNet3D(nn.Module):
    """Select recurrent_unet for D(E(...D(E(stem(x))))) with tied weights.

    stacked_unet is the same computation with separate encoder-decoder weights.
    The legacy feature variant keeps its residual update and input injection.
    """
    def __init__(self, in_chns=1, class_num=14, variant="feature", steps=None,
                 widths=None, norm="group", update=None, alpha=None,
                 truncate=False, checkpointing=False, inject_image=None):
        super().__init__()
        self.direct = variant in DIRECT
        if steps is None:
            steps = 4 if self.direct else 2
        if self.direct:
            if update not in (None, "replace") or alpha is not None or inject_image:
                raise ValueError("direct stacks pass decoder features unchanged")
            update, inject_image = "replace", False
        else:
            update = "residual" if update is None else update
            alpha = 0.5 if alpha is None else alpha
            inject_image = True if inject_image is None else inject_image
        if variant not in VARIANTS or steps < 1:
            raise ValueError((variant, steps))
        if variant in ("baseline", "wide") and steps != 1:
            raise ValueError("single-pass controls require steps=1")
        if norm == "batch" and checkpointing:
            raise ValueError("checkpoint recomputation would update BatchNorm twice")
        if update not in ("residual", "replace", "gated"):
            raise ValueError(update)
        self.variant, self.steps, self.classes = variant, steps, class_num
        self.truncate, self.checkpointing = truncate, checkpointing
        self.inject_image, self.update, self.alpha = inject_image, update, alpha
        w = tuple(widths or (WIDE if variant == "wide" else STANDARD))
        if len(w) != 5:
            raise ValueError("expected five U-Net widths")
        self.latent = variant in ("feature", "cascade", "multiscale")
        if self.direct:
            # Lift the input ONCE. Every encoder (including the first) takes w[0].
            channels = w[0]
            self.stem = nn.Conv3d(in_chns, channels, 1)
        elif self.latent:
            self.stem = nn.Conv3d(in_chns, w[0], 3, padding=1)
            self.pre = normalize(w[0], norm)
            self.fuse = nn.Conv3d(w[0] * 2, w[0], 1)
            # Decoder terminates in ReLU. Allow signed corrections to the state.
            self.delta = nn.Conv3d(w[0], w[0], 1, bias=False)
            channels = w[0]
        else:
            channels = in_chns + (class_num if variant == "prediction" else 0)
        self.bodies = nn.ModuleList(Body(channels, w, class_num, norm)
                                    for _ in range(steps if variant in UNTIED else 1))
        if variant == "bottleneck":
            self.middle = nn.Sequential(normalize(w[-1], norm),
                                        nn.Conv3d(w[-1], w[-1], 3, padding=1))
        if update == "gated" and (self.latent or variant == "bottleneck"):
            self.gate = nn.Parameter(torch.zeros(()))
        self.head = nn.Conv3d(w[0], class_num, 1)
        kaiming_normal_init_weight(self)

    def _update(self, h, delta):
        if self.update == "replace":
            return delta
        if self.update == "gated":
            return torch.lerp(h, delta, self.gate.sigmoid().to(delta.dtype))
        return h + self.alpha * delta

    def _run(self, fn, *args):
        if self.training and self.checkpointing and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x, steps=None, return_steps=False, return_states=False,
                intervention="none", feature_need=False, observer=None):
        n = self.steps if steps is None else steps
        v = self.variant
        if n < 1 or (v in BOUNDED and n > len(self.bodies)):
            raise ValueError(f"unsupported depth {n} for {v}")
        if intervention not in INTERVENTIONS:
            raise ValueError(intervention)
        if intervention == "no_image" and not (self.latent or v == "prediction"):
            raise ValueError("no repeated image injection in this model")
        if any(size % 16 for size in x.shape[-3:]):
            raise ValueError("U-Net patch dimensions must be divisible by 16")
        outputs, states = [], []
        body = self.bodies[0]
        pyramid = None
        if self.direct or self.latent:
            initial = self.stem(x)
        elif v == "prediction":
            initial = x.new_zeros(len(x), self.classes, *x.shape[2:])
        elif v == "bottleneck":
            skips = body.encoder(x)
            initial = skips[-1]
        else:
            initial = x
        h = initial
        # h 保存跨轮状态。直接循环传递解码特征，prediction 传递类别概率，
        # bottleneck 仅更新最深层。比较轮数时必须同时说明传递的对象。
        for i in range(n):
            if i:
                # 截断只切断跨轮梯度，不改变传入下一轮的数值。reset 则会改变前向信息，
                # 两种干预分别检验反向信用分配与前向记忆。
                h = perturb(h.detach() if self.truncate else h, initial, intervention)
                if pyramid is not None:
                    if intervention == "reset":
                        pyramid = None
                    else:
                        pyramid = [perturb(a.detach() if self.truncate else a, None, intervention)
                                   for a in pyramid]
            prev = h
            inject = not i or (self.inject_image and intervention != "no_image")
            if self.direct:
                # Body.forward is exactly decoder(encoder(h)); its skips stay local.
                # Do not feed logits, the stem, a side projection or a residual here.
                # stacked_unet 每轮取独立参数，recurrent_unet 重用同一网络。
                # 共享参数节省的是参数存储，仍需执行每一轮编码和解码。
                block = self.bodies[i] if v == "stacked_unet" else body
                feature = h = self._run(block, h)
            elif self.latent:
                image = initial if inject else torch.zeros_like(initial)
                fused = self.fuse(torch.cat([self.pre(h), image], 1))
                body = self.bodies[i] if v == "cascade" else self.bodies[0]
                if v == "multiscale":
                    encoded = self._run(body.encoder, fused)
                    pyramid = encoded if pyramid is None else [
                        self._update(a, b) for a, b in zip(pyramid, encoded)]
                    delta = self._run(body.decode, pyramid)
                else:
                    delta = self._run(body, fused)
                feature = h = self._update(h, self.delta(delta))
            elif v == "prediction":
                image = x if inject else torch.zeros_like(x)
                feature = self._run(body, torch.cat([image, h], 1))
            elif v == "bottleneck":
                h = self._update(h, self._run(self.middle, h))
                feature = self._run(body.decode, skips[:-1] + [h]) if (
                    i == n - 1 or return_steps or observer is not None) else None
            else:
                feature = h = self._run(body, x)
            if i == n - 1 or return_steps or observer is not None or v == "prediction":
                logits = self.head(feature)
                if v == "prediction":
                    h = logits.softmax(1)
                if return_steps:
                    outputs.append(logits)
                if observer is not None:
                    observer(i, logits, prev, h)
            if return_states:
                states.append(h)
        result = outputs if return_steps else logits
        if return_states:
            return result, states
        if feature_need:
            return result, feature
        return result

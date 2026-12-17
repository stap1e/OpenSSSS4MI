"""Per-epoch statistics of what the two FixMatch classifiers see. Shared by the
classification-head entries (semi/FixMatchSCD.py, semi/FixMatchCIGG.py)."""
import math

import torch

from models.model import SCDHead

# Teacher confidence is evaluated on this strided subset of every weak batch (1/32 of the voxels).
SAMPLE_STRIDES = (2, 4, 4)


def strided_sample(strides=SAMPLE_STRIDES):
    """Index that keeps every `s`-th position of each spatial dimension. (Plain integers would
    select one position per dimension, i.e. a single voxel per sample.)"""
    return (slice(None), slice(None), *(slice(None, None, int(s)) for s in strides))


class HeadStats:
    """Per-epoch statistics of what the two classifiers see.

    Student forwards (grad enabled): decoder feature norm, class-weight norm and, for the
    SCD head, the logit scale. Teacher forwards: ``select_rate``, the share of weak-view
    voxels whose confidence clears ``conf_thresh`` (FixMatch's pseudo-label gate), and
    ``select_fg_share``, the share of those voxels that are not background.

    Observation only. Forward hooks; they draw no random numbers and nothing reads their
    outputs, so training is unchanged. The EMA teacher is a deepcopy of the student, and
    its copied hook reports to this same object. A teacher forward is counted when the next
    forward is a grad-enabled student forward, which is the order of the training step, so
    validation forwards never count. Sums are built without a graph, stay on the device and
    are read once per epoch.
    """

    def __init__(self, classifier, conf_thresh):
        self.student = classifier
        self.is_scd = isinstance(classifier, SCDHead)
        self.conf_thresh = float(conf_thresh)
        classifier.register_forward_hook(self._collect)
        self._reset()

    def __deepcopy__(self, memo):
        return self  # per-run state, not model state: the EMA copy's hook reports here too

    def _reset(self):
        self.sums = None
        self.teacher_sums = None
        self.pending = None
        self.voxels = 0
        self.forwards = 0
        self.teacher_voxels = 0

    def _collect(self, module, inputs, output):
        if module is not self.student:
            if not torch.is_grad_enabled():
                self.pending = output[strided_sample()].clone()  # a copy, so the teacher logits can be freed
            return
        if not torch.is_grad_enabled():
            return  # validation of the student
        # No graph: a sum built from tensors that require grad would keep every step's decoder
        # features alive until `take()`, i.e. leak the activations of a whole epoch.
        with torch.no_grad():
            norms = torch.linalg.vector_norm(inputs[0], dim=1).float()
            head = getattr(module, 'proj', module)  # the wrapped heads keep the class conv in `proj`
            parts = [norms.sum(), norms.square().sum(), head.weight.float().flatten(1).norm(dim=1).sum()]
            if self.is_scd:
                parts.append(module.scale.detach())
            elif head.bias is not None:
                parts.append(head.bias.float().abs().sum())
            total = torch.stack(parts)
            self.sums = total if self.sums is None else self.sums + total
            self.voxels += norms.numel()
            self.forwards += 1
            if self.pending is not None:
                conf, pred = self.pending.float().softmax(1).max(1)
                selected = conf >= self.conf_thresh
                total = torch.stack([selected.sum(), (selected & (pred > 0)).sum()]).float()
                self.teacher_sums = total if self.teacher_sums is None else self.teacher_sums + total
                self.teacher_voxels += pred.numel()
                self.pending = None

    def take(self):
        """Means over the forwards since the last call, then opens a new window."""
        row = {}
        if self.forwards:
            sums = self.sums.tolist()
            n = self.voxels
            mean = sums[0] / n
            row = {
                'feat_norm_mean': mean,
                'feat_norm_std': math.sqrt(max(sums[1] / n - mean * mean, 0.0)),
                'head_w_norm_mean': sums[2] / self.forwards,
            }
            if self.is_scd:
                row['scd_scale'] = sums[3] / self.forwards
            elif len(sums) > 3:
                row['head_bias_abs_mean'] = sums[3] / self.forwards
        if self.teacher_sums is not None:
            selected, foreground = self.teacher_sums.tolist()
            row['select_rate'] = selected / self.teacher_voxels
            row['select_fg_share'] = foreground / selected if selected else 0.0
        self._reset()
        return row

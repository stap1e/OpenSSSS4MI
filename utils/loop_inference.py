"""Volume-level metrics with one unroll per patch, CPU slab blending."""
import itertools
import math
import time

import torch
import torch.nn.functional as F


def starts(size, patch):
    n = math.ceil(size / patch)
    step = patch - (patch * n - size) // max(1, n - 1)
    return [min(i * step, size - patch) for i in range(n)]


def pad_volume(x, patch):
    padding = []
    for s, p in zip(reversed(x.shape[-3:]), reversed(patch)):
        gap = max(0, p - s)
        padding.extend([gap // 2, gap - gap // 2])
    return F.pad(x, padding), padding


class Metrics:
    def __init__(self, classes):
        self.classes = classes
        self.hist = torch.zeros(classes, classes, dtype=torch.long)
        self.corrected = self.introduced = self.changed = self.previous_wrong = 0
        self.js = 0.
        self.hc_bg = torch.zeros(classes, dtype=torch.long)
        self.transition = False
        self.rel = self.rel_n = 0

    def accumulate(self, p, y, before):
        pred = p.argmax(0)
        c = self.classes
        self.hist += torch.bincount((y * c + pred).flatten(), minlength=c*c).view(c, c)
        self.hc_bg += torch.bincount(y[p[0] >= 0.95], minlength=c)
        if before is None:
            return
        self.transition = True
        old = before.argmax(0)
        self.changed += int((old != pred).sum())
        self.corrected += int(((old != y) & (pred == y)).sum())
        self.introduced += int(((old == y) & (pred != y)).sum())
        self.previous_wrong += int((old != y).sum())
        m = ((before + p) * 0.5).clamp_min(1e-8).log()
        for a in (before, p):
            self.js += float((a * (a.clamp_min(1e-8).log() - m)).sum()) / 2

    def report(self):
        gt, pred = self.hist.sum(1), self.hist.sum(0)
        dice = (2 * self.hist.diagonal() / (gt + pred + 1e-7))[1:]
        n = int(gt.sum())
        result = dict(mdice=dice.mean().item(), dice=dice.tolist(),
                      foreground_voxels=gt[1:].tolist(), predicted_voxels=pred[1:].tolist(),
                      high_conf_bg=self.hc_bg[1:].tolist(),
                      missed=((gt[1:] > 0) & (pred[1:] == 0)).tolist(),
                      foreground_to_background=self.hist[1:, 0].tolist())
        if self.rel_n:
            result["relative_update"] = float(self.rel / self.rel_n)
        if self.transition:
            wrong = self.previous_wrong
            result.update(corrected=self.corrected, introduced=self.introduced,
                          wrong_before=wrong, correct_before=n - wrong,
                          correction_rate=self.corrected / wrong if wrong else None,
                          error_rate=self.introduced / (n - wrong) if n > wrong else None,
                          changed=self.changed, js_nats=self.js / n)
        return result


@torch.inference_mode()
def evaluate_case(model, image, target, patch, steps, device, *, all_steps=True,
                  intervention="none", donor=None):
    """Batch of one CPU volume. Match SemiGen's mean-softmax sliding-window rule."""
    model.eval()
    if image.shape[0] != 1 or target.shape != image[:, 0].shape:
        raise ValueError("expected image [1,C,D,H,W], target [1,D,H,W]")
    if intervention == "swap" and donor is None:
        raise ValueError("swap requires a different validation volume")
    depths = list(range(1, steps + 1)) if all_steps else [steps]
    metrics = [Metrics(model.classes) for _ in depths]
    img, pad = pad_volume(image, patch)
    y = F.pad(target[0].long(), pad, value=255)
    if donor is not None:
        donor = pad_volume(donor, patch)[0]
    pd, ph, pw = patch
    d, h, w = img.shape[-3:]
    zs, ys, xs = [starts(s, p) for s, p in zip((d, h, w), patch)]
    scores = torch.zeros(len(depths), model.classes, pd, h, w)
    count = torch.zeros(pd, h, w)
    started = time.perf_counter()
    for z, stop in zip(zs, zs[1:] + [d]):
        for a, b in itertools.product(ys, xs):
            crop = img[:, :, z:z+pd, a:a+ph, b:b+pw]
            if donor is not None:
                # Match normalized patch coordinates without using donor labels.
                dz, da, db = [round(pos * (size - p) / max(1, ref - p))
                              for pos, size, ref, p in zip((z, a, b), donor.shape[2:],
                                                           img.shape[2:], patch)]
                crop = torch.cat((crop, donor[:, :, dz:dz+pd, da:da+ph, db:db+pw]))

            def record(i, logits, prev, state):
                score = logits[0].float().softmax(0).cpu()
                scores[i, :, :, a:a+ph, b:b+pw].add_(score)
                if state.shape == prev.shape and model.variant not in ("baseline", "wide"):
                    denom = prev[0].norm()
                    if denom.item() > 0:
                        metrics[i].rel += ((state[0] - prev[0]).norm() / denom).item()
                        metrics[i].rel_n += 1

            out = model(crop.to(device), steps=steps, intervention=intervention,
                        observer=record if all_steps else None)
            if not all_steps:
                scores[0, :, :, a:a+ph, b:b+pw].add_(out[0].float().softmax(0).cpu())
            count[:, a:a+ph, b:b+pw] += 1
        # Future windows cannot touch these planes. Reduce once, then recycle memory.
        advance = stop - z
        for j in range(0, advance, 4):
            span = slice(j, min(j + 4, advance))
            truth = y[z+j:min(z+j+4, stop)]
            valid = truth != 255
            before = None
            for k, meter in enumerate(metrics):
                p = (scores[k, :, span] / count[span])[:, valid]
                meter.accumulate(p, truth[valid], before)
                before = p
        if stop < d:
            # Shift in small blocks to avoid allocating a second full slab.
            for t in (scores, count):
                for j in range(0, pd-advance, advance):
                    length = min(advance, pd-advance-j)
                    t[..., j:j+length, :, :].copy_(t[..., j+advance:j+advance+length, :, :])
                t[..., pd-advance:, :, :].zero_()
    elapsed = time.perf_counter() - started
    return [dict(step=i, **meter.report(), volume_seconds_all_steps=elapsed)
            for i, meter in zip(depths, metrics)]


def aggregate(rows):
    """Macro-average cases for Dice, micro-average voxel transitions."""
    summary = []
    for depth in sorted({r["step"] for r in rows}):
        group = [r for r in rows if r["step"] == depth]
        organs = torch.tensor([r["dice"] for r in group])
        present = torch.tensor([r["foreground_voxels"] for r in group]) > 0
        item = dict(step=depth, cases=len(group), mdice=float(organs.mean()),
                    dice=organs.mean(0).tolist(),
                    missed=torch.tensor([r["missed"] for r in group]).sum(0).tolist(),
                    present_mdice=float(organs[present].mean()) if present.any() else None)
        total_gt = torch.tensor([r["foreground_voxels"] for r in group]).sum(0)
        high_bg = torch.tensor([r["high_conf_bg"] for r in group]).sum(0)
        item["high_conf_bg_rate"] = [h / g if g else None
                                     for h, g in zip(high_bg.tolist(), total_gt.tolist())]
        for name in ("js_nats", "relative_update"):
            values = [r[name] for r in group if name in r]
            if values:
                item[name] = sum(values) / len(values)
        if "corrected" in group[0]:
            for key in ("corrected", "introduced", "wrong_before", "correct_before"):
                item[key] = sum(r[key] for r in group)
            item["correction_rate"] = (item["corrected"] / item["wrong_before"]
                                       if item["wrong_before"] else None)
            item["error_rate"] = (item["introduced"] / item["correct_before"]
                                  if item["correct_before"] else None)
        summary.append(item)
    return summary

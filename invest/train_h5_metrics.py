"""Compact probability diagnostics. All ratios expose empty denominators as null."""
import numpy as np
import torch
from scipy import ndimage

from invest.probe_foreground_erosion import compute_3d_boundary_mask


def ratio(num, den):
    return float(num / den) if den else None


def avg(x):
    return float(x.mean(dtype=np.float64)) if x.size else None


def compact_scores(teacher, student=None):
    """Normalize blended fp16 probabilities in small slabs; JS uses natural logs."""
    if student is not None and teacher.shape != student.shape:
        raise ValueError("student and teacher grids differ")
    shape = tuple(teacher.shape[1:])
    pred = np.empty(shape, np.uint8)
    conf = np.empty(shape, np.float32)
    entropy = np.empty_like(conf)
    js = np.empty_like(conf) if student is not None else None
    other = np.empty_like(pred) if student is not None else None

    def slab(t, s):
        x = t[:, s].float()
        den = x.sum(0, keepdim=True)
        if not torch.isfinite(den).all() or (den <= 0).any() or (x < 0).any():
            raise ValueError("invalid probability slab")
        return x / den

    def ent(p):
        return -(p * p.clamp_min(1e-12).log()).sum(0)

    for z in range(0, shape[0], 4):
        s = slice(z, z+4)
        p = slab(teacher, s)
        c, a = p.max(0)
        pred[s], conf[s] = a.cpu().numpy(), c.cpu().numpy()
        ep = ent(p)
        entropy[s] = ep.cpu().numpy()
        if student is not None:
            q = slab(student, s)
            other[s] = q.argmax(0).cpu().numpy()
            js[s] = (ent((p+q)/2) - (ep+ent(q))/2).clamp_min(0).cpu().numpy()
    return pred, conf, entropy, js, other


def matrix(a, b, n):
    return np.bincount((a.astype(np.int32)*n + b).ravel(), minlength=n*n).reshape(n, n)


def boundary(pred):
    return compute_3d_boundary_mask(torch.as_tensor(pred)).numpy()


def connected(mask):
    """6-connected components on the minimal foreground bounding box."""
    if not mask.any():
        return dict(components=0, largest_fraction=None, center=None)
    roi = ndimage.find_objects(mask.astype(np.uint8), max_label=1)[0]
    component, count = ndimage.label(mask[roi])
    hist = np.bincount(component.ravel())[1:]
    index = hist.argmax() + 1
    center = ndimage.center_of_mass(component == index)
    return dict(components=int(count), largest_fraction=ratio(hist.max(), hist.sum()),
                center=[float((r.start + v + 0.5)/d) for r, v, d in zip(roi, center, mask.shape)])


def strata(pred, conf, entropy, js, other, gt, hc, beta):
    """Define strata using predictions only, so they transfer to real train_u."""
    edge = boundary(pred)
    regions = {"all": np.ones_like(hc), "hc_bg": hc & (pred == 0), "hc_fg": hc & (pred > 0),
               "hc_boundary": hc & edge, "hc_interior_fg": hc & ~edge & (pred > 0)}
    rows = {}
    for name, m in regions.items():
        r = dict(n=int(m.sum()), confidence=avg(conf[m]), entropy=avg(entropy[m]))
        if js is not None:
            r.update(js=avg(js[m]), disagreement=avg(other[m] != pred[m]),
                     mean_js_weight=avg(np.exp(-beta * js[m])))
        if gt is not None:
            err = (pred[m] != gt[m])
            r.update(error=avg(err), wrong=int(err.sum()))
            if js is not None:
                selected = js[m]
                r.update(js_wrong=avg(selected[err]), js_correct=avg(selected[~err]))
        rows[name] = r
    return rows


def organ_metrics(pred, hc, n, gt, voxel_ml):
    hist = matrix(gt, pred, n) if gt is not None else None
    surface = boundary(gt) if gt is not None else None
    counts = np.bincount(pred.ravel(), minlength=n)
    organs = []
    for k in range(1, n):
        mask = pred == k
        size = int(counts[k])
        r = dict(cls=k, predicted=size, hc_predicted=int((mask & hc).sum()),
                 predicted_ml=size * voxel_ml if voxel_ml else None, **connected(mask))
        if gt is not None:
            truth = gt == k
            total, tp = int(hist[k].sum()), int(hist[k, k])
            missed = truth & (pred == 0) & hc
            edge = int((truth & surface).sum())
            r.update(gt=total, tp=tp, dice=ratio(2*tp, size+total) or 0.,
                     recall=ratio(tp, total), precision=ratio(tp, size), vol_ratio=ratio(size, total),
                     absent_fp=bool(total == 0 and size), hc_to_bg=int(missed.sum()),
                     hc_to_other_fg=int((truth & hc & ~mask & (pred != 0)).sum()),
                     gt_surface=edge, hc_bg_surface=int((surface & missed).sum()),
                     hc_bg_interior=int((~surface & missed).sum()))
        organs.append(r)
    return organs


def summarize(pred, conf, entropy, js, other, gt, n, tau=0.95, beta=10., voxel_ml=None):
    hc = conf >= tau
    organs = organ_metrics(pred, hc, n, gt, voxel_ml)
    report = dict(voxels=pred.size, acceptance=avg(hc), fg_fraction=avg(pred > 0),
                  hc_bg_fraction=avg(hc & (pred == 0)), hc_fg_fraction=avg(hc & (pred > 0)),
                  organs=organs, strata=strata(pred, conf, entropy, js, other, gt, hc, beta))
    if gt is not None:
        hist = matrix(gt, pred, n)
        high = matrix(gt[hc], pred[hc], n)
        present = [r["dice"] for r in organs if r["gt"]]
        report.update(confusion_gt_pred=hist.tolist(), hc_confusion_gt_pred=high.tolist(),
                      mdice=float(np.mean([r["dice"] for r in organs])),
                      present_mdice=float(np.mean(present)) if present else None,
                      hc_fn_share=ratio(high[1:, 0].sum(), high.sum()-high.trace()),
                      hc_bg_given_fg=ratio(high[1:, 0].sum(), hist[1:].sum()))
    return report


# 输入必须来自同一病例、同一空间坐标和同一实验分支，先后次序决定迁移方向。
# 无真值时只能判断预测状态变化，不能把前景转背景直接计作错误。
def transition(prev, curr, gt, tau, n):
    """Paired time points of ONE arm, in the original voxel coordinates."""
    p, c, js = prev
    q, d, _ = curr
    old, new = c >= tau, d >= tau
    a, b = (p > 0) & old, (q == 0) & new
    fg, bg = (q > 0) & new, (p == 0) & old
    # 编码 0/1 为低/高置信背景，2/3 为低/高置信前景。矩阵行表示旧状态，
    # 列表示新状态。3→1 和 1→3 要同时查看，净体积变化可能掩盖双向漂移。
    state = lambda x, h: h.astype(np.uint8) + 2*(x > 0).astype(np.uint8)
    r = dict(state_counts=matrix(state(p, old), state(q, new), 4).tolist(),
             changed=int((p != q).sum()), hc_fg_to_hc_bg=int((a & b).sum()),
             hc_bg_to_hc_fg=int((bg & fg).sum()), hc_fg_before=int(a.sum()),
             hc_bg_before=int(bg.sum()), hc_label_flips=matrix(p[old & new], q[old & new], n).tolist())
    if gt is not None:
        right, now = p == gt, q == gt
        r.update(corrected=int((~right & now).sum()), introduced=int((right & ~now).sum()),
                 fg_lost=int((a & b & right).sum()), fp_removed=int((a & b & (gt == 0)).sum()),
                 fg_recovered=int((bg & fg & now).sum()), fp_added=int((bg & fg & (gt == 0)).sum()),
                 persistent_hc_fn=int((bg & b & (gt != 0)).sum()))
    if js is not None:
        # A fixed, interpretable JS cut, unrelated to future predictions.
        r["lagged_js"] = {}
        for label, region in (("fg", a), ("bg", bg)):
            for side, band in (("low", js < 0.01), ("high", js >= 0.01)):
                mask = region & band
                total = int(mask.sum())
                group = dict(n=total, flip_rate=ratio(((p != q) & mask).sum(), total))
                if gt is not None:
                    correct0 = int((mask & right).sum())
                    wrong0 = total - correct0
                    group.update(correct_before=correct0, wrong_before=wrong0,
                                 error_now=ratio(wrong0, total),
                                 loss_rate=ratio((mask & right & ~now).sum(), correct0),
                                 rescue_rate=ratio((mask & ~right & now).sum(), wrong0))
                r["lagged_js"][label+"_"+side] = group
    return r


# 固定锚点用于观察累计漂移，相邻检查点用于定位突变时刻。分支之间不能共用历史。
class AnchorHistory:
    """Keep only anchor labels and two bits of history for each trajectory."""
    def __init__(self, pred, conf, gt, tau):
        self.pred = pred
        self.bg = (pred == 0) & (conf >= tau)
        self.fg = (pred != 0) & (conf >= tau)
        self.switched = np.zeros_like(self.bg)
        self.gt = gt
        self.recovered = np.zeros_like(self.bg) if gt is not None else None
        self.followups = 0

    def observe(self, pred):
        self.followups += 1
        changed = pred != self.pred
        self.switched |= changed
        result = {"followups": self.followups}
        for key, initial in (("hc_bg", self.bg), ("hc_fg", self.fg)):
            denom = int(initial.sum())
            stats = dict(anchor=denom, never_changed=int((initial & ~self.switched).sum()),
                         returned_to_anchor=int((initial & self.switched & ~changed).sum()))
            if self.gt is not None:
                wrong = initial & (self.pred != self.gt)
                right = pred == self.gt
                self.recovered |= wrong & right
                stats.update(anchor_wrong=int(wrong.sum()),
                             never_recovered=int((wrong & ~self.recovered).sum()),
                             recovered_now=int((wrong & right).sum()),
                             relapsed=int((wrong & self.recovered & ~right).sum()))
            result[key] = stats
        return result

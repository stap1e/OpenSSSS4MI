r"""Offline probe: Can bottleneck (encoder.center / up_concat4) unnormalized 3D CAM
detect or correct Region B (high-confidence wrong pseudo-labels) and absent-organ
hallucinations?

Zero training. Validation ground truth is read strictly for offline evaluation.
Benchmarks:
  1) Local probability baselines: 1 - conf, entropy, 1-voxel tt_shift JS
  2) Decoder up_concat1 CAM control (near-equivalent to logits)
  3) Bottleneck encoder.center CAM: Min-Max (pitfall control) vs unnormalized
     GAP-CAM & HiResCAM (both logit-sum and prob-sum objectives)
  4) Intermediate decoder.up_concat4 (1/8 res) unnormalized HiResCAM
  5) Cross-network CPS (net1 vs net2) disagreement on the exact same patches
  6) Offline U7-style gradient-alignment test (suppression & correction)
  7) Whole-volume absent-organ FP separation across all 20 FLARE22 val cases
"""
import argparse
import math
import os
import sys
import time
import yaml
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.model import unet_3D_wtcls
from utils.classes import CLASSES
from utils.datasets import DATASET_CONFIGS
from utils.efficient import SemiOrgan


def fast_auroc_ap(y_true: np.ndarray, y_score: np.ndarray):
    """Exact AUROC and Average Precision without external sklearn dependency."""
    y_true = np.asarray(y_true, dtype=np.int8).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(y_score)
    y_true, y_score = y_true[valid], y_score[valid]
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan'), float('nan'), n_pos, n_neg

    # Subsample negatives deterministically if > 2M for fast exact-ish ranking
    if len(y_true) > 2_000_000:
        rng = np.random.RandomState(2026)
        pos_idx = np.flatnonzero(y_true == 1)
        neg_idx = np.flatnonzero(y_true == 0)
        if len(pos_idx) > 400_000:
            pos_idx = rng.choice(pos_idx, 400_000, replace=False)
        if len(neg_idx) > 1_200_000:
            neg_idx = rng.choice(neg_idx, 1_200_000, replace=False)
        keep = np.concatenate([pos_idx, neg_idx])
        y_true, y_score = y_true[keep], y_score[keep]
        n_pos = int(y_true.sum())
        n_neg = int(len(y_true) - n_pos)

    order = np.argsort(-y_score, kind='mergesort')
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Handle ties properly via group-end indices
    distinct = np.flatnonzero(np.diff(s_sorted))
    threshold_idxs = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    auroc = float(np.trapz(tpr, fpr))

    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    ap = float(np.sum((rec - rec_prev) * prec))
    return auroc, ap, n_pos, n_neg


def load_unet(ckpt_path: str, nclass: int, device: torch.device, key_pref=('model_ema', 'model', 'model_1')):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = None
    used_key = None
    if isinstance(ckpt, dict):
        for k in key_pref:
            if k in ckpt:
                state = ckpt[k]
                used_key = k
                break
    if state is None:
        state = ckpt
        used_key = 'raw'
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, used_key


def build_val_patches(dataset_alias: str, n_crops: int = 30, seed: int = 2026):
    dinfo = DATASET_CONFIGS[dataset_alias]
    cfg = yaml.load(open(os.path.join(PROJECT_ROOT, dinfo['config']), 'r'), Loader=yaml.Loader)
    ns = argparse.Namespace(
        dataset=dataset_alias,
        base_dir=dinfo['base_dir'],
        labelnum=dinfo['labelnum'],
        num=dinfo['num'],
        config=dinfo['config'],
    )
    valset = SemiOrgan('val', ns, cfg['crop_size'])
    cz, cy, cx = [int(x) for x in cfg['crop_size']]
    rng = np.random.RandomState(seed)
    patches = []
    for k in range(n_crops):
        idx = k % len(valset)
        item = valset[idx]
        img_vol, mask_vol = item[0], item[1]
        if not torch.is_tensor(img_vol):
            img_vol = torch.as_tensor(img_vol)
            mask_vol = torch.as_tensor(mask_vol)
        if img_vol.dim() == 4:
            img_vol = img_vol.squeeze(0)
        if mask_vol.dim() == 4:
            mask_vol = mask_vol.squeeze(0)
        d, h, w = img_vol.shape
        pd_z, pd_y, pd_x = max(cz - d, 0), max(cy - h, 0), max(cx - w, 0)
        if pd_z or pd_y or pd_x:
            img_vol = F.pad(img_vol.float().unsqueeze(0).unsqueeze(0),
                            (0, pd_x, 0, pd_y, 0, pd_z), mode='constant', value=0.0).squeeze(0).squeeze(0)
            mask_vol = F.pad(mask_vol.long().unsqueeze(0).unsqueeze(0).float(),
                             (0, pd_x, 0, pd_y, 0, pd_z), mode='constant', value=255.0).squeeze(0).squeeze(0).long()
            d, h, w = img_vol.shape
        fg_pts = (mask_vol > 0) & (mask_vol != 255)
        if bool(fg_pts.any()):
            coords = fg_pts.nonzero(as_tuple=False)
            pick = coords[rng.randint(0, coords.shape[0])]
            z0 = int(np.clip(int(pick[0]) - cz // 2, 0, max(d - cz, 0)))
            y0 = int(np.clip(int(pick[1]) - cy // 2, 0, max(h - cy, 0)))
            x0 = int(np.clip(int(pick[2]) - cx // 2, 0, max(w - cx, 0)))
        else:
            z0 = rng.randint(0, max(d - cz + 1, 1))
            y0 = rng.randint(0, max(h - cy + 1, 1))
            x0 = rng.randint(0, max(w - cx + 1, 1))
        img_crop = img_vol[z0:z0 + cz, y0:y0 + cy, x0:x0 + cx].float().unsqueeze(0).unsqueeze(0)
        gt_crop = mask_vol[z0:z0 + cz, y0:y0 + cy, x0:x0 + cx].long()
        patches.append((idx, img_crop, gt_crop))
    return patches, valset, cfg


def compute_multilayer_cams(model, img_1x1xDHW: torch.Tensor, nclass: int, objective: str = 'logit'):
    """Single forward + per-class decoder-only autograd.grad to compute:
      - GAP Grad-CAM (unnormalized & min-max) at encoder.center
      - HiResCAM (unnormalized) at encoder.center, decoder.up_concat4, decoder.up_concat1
    All returned upsampled to [nclass, D, H, W] on GPU (float32).
    """
    feats = {}
    layer_map = {
        'center': model.encoder.center,
        'up4': model.decoder.up_concat4,
        'up1': model.decoder.up_concat1,
    }
    hooks = [
        mod.register_forward_hook(lambda m, inp, out, k=name: feats.__setitem__(k, out))
        for name, mod in layer_map.items()
    ]
    try:
        model.eval()
        logits = model(img_1x1xDHW)  # [1, C, D, H, W]
        target_size = logits.shape[2:]
        probs = logits.softmax(dim=1)
        f_center = feats['center']
        f_up4 = feats['up4']
        f_up1 = feats['up1']

        gap_center_raw = []
        gap_center_mm = []
        hires_center_raw = []
        hires_up4_raw = []
        hires_up1_raw = []

        for c in range(nclass):
            if objective == 'prob':
                score = probs[0, c].sum()
            else:
                score = logits[0, c].sum()
            g_center, g_up4, g_up1 = torch.autograd.grad(
                score,
                (f_center, f_up4, f_up1),
                retain_graph=(c < nclass - 1),
                create_graph=False,
            )
            with torch.no_grad():
                # 1) Bottleneck GAP Grad-CAM (unnormalized & min-max)
                w_c = g_center.mean(dim=(2, 3, 4), keepdim=True)
                cam_gap = F.relu((w_c * f_center).sum(dim=1, keepdim=True))
                cam_gap_up = F.interpolate(cam_gap, size=target_size, mode='trilinear', align_corners=False)[0, 0]
                gap_center_raw.append(cam_gap_up)
                mn, mx = cam_gap_up.min(), cam_gap_up.max()
                gap_center_mm.append((cam_gap_up - mn) / (mx - mn + 1e-7))

                # 2) Bottleneck HiResCAM (unnormalized, preserves 4x8x8 spatial layout)
                cam_hc = F.relu((g_center * f_center).sum(dim=1, keepdim=True))
                cam_hc_up = F.interpolate(cam_hc, size=target_size, mode='trilinear', align_corners=False)[0, 0]
                hires_center_raw.append(cam_hc_up)

                # 3) Intermediate up_concat4 (8x16x16) HiResCAM (unnormalized)
                cam_u4 = F.relu((g_up4 * f_up4).sum(dim=1, keepdim=True))
                cam_u4_up = F.interpolate(cam_u4, size=target_size, mode='trilinear', align_corners=False)[0, 0]
                hires_up4_raw.append(cam_u4_up)

                # 4) Last decoder up_concat1 (full res) HiResCAM (control)
                cam_u1 = F.relu((g_up1 * f_up1).sum(dim=1))[0]
                hires_up1_raw.append(cam_u1)

        out = {
            'logits': logits.detach()[0],
            'probs': probs.detach()[0],
            'gap_center_raw': torch.stack(gap_center_raw, dim=0),
            'gap_center_mm': torch.stack(gap_center_mm, dim=0),
            'hires_center_raw': torch.stack(hires_center_raw, dim=0),
            'hires_up4_raw': torch.stack(hires_up4_raw, dim=0),
            'hires_up1_raw': torch.stack(hires_up1_raw, dim=0),
        }
        return out
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def shift_js_divergence(model, img_1x1xDHW: torch.Tensor, probs_ref: torch.Tensor, shift=(1, 1, 1)):
    """1-voxel diagonal shift JS divergence (same as Stage 0 tt_shift)."""
    dz, dy, dx = shift
    pad = (abs(dx), abs(dx), abs(dy), abs(dy), abs(dz), abs(dz))
    _, _, d, h, w = img_1x1xDHW.shape
    padded = F.pad(img_1x1xDHW, pad, mode='replicate')
    shifted = padded[:, :, abs(dz) - dz:abs(dz) - dz + d,
                     abs(dy) - dy:abs(dy) - dy + h,
                     abs(dx) - dx:abs(dx) - dx + w]
    probs_s = model(shifted).softmax(dim=1)
    # Inverse shift
    padded_p = F.pad(probs_s, pad, mode='replicate')
    aligned = padded_p[:, :, abs(dz) + dz:abs(dz) + dz + d,
                       abs(dy) + dy:abs(dy) + dy + h,
                       abs(dx) + dx:abs(dx) + dx + w][0]
    p = probs_ref.clamp_min(1e-7)
    q = aligned.clamp_min(1e-7)
    m = 0.5 * (p + q)
    js = 0.5 * ((p * (p.log() - m.log())).sum(dim=0) + (q * (q.log() - m.log())).sum(dim=0))
    return js


def cam_anomaly_scores(cam_cdhw: torch.Tensor, pred_dhw: torch.Tensor):
    """Given [C, D, H, W] non-negative CAM and predicted class map [D, H, W], return:
      - neg_share: 1 - cam[pred] / (sum_c cam[c] + eps)  (higher = less bottleneck support)
      - rival_ratio: max_{j != pred} cam[j] / (cam[pred] + max_{j != pred} cam[j] + eps)
      - disagree: (cam.argmax(0) != pred)
      - cam_argmax: cam.argmax(0)
    """
    cam_pred = cam_cdhw.gather(0, pred_dhw.unsqueeze(0)).squeeze(0)
    cam_sum = cam_cdhw.sum(dim=0)
    share = cam_pred / (cam_sum + 1e-8)
    neg_share = 1.0 - share

    # Max rival class
    one_hot_pred = F.one_hot(pred_dhw.long(), num_classes=cam_cdhw.shape[0]).permute(3, 0, 1, 2).bool()
    cam_rival = cam_cdhw.masked_fill(one_hot_pred, -1.0).max(dim=0).values.clamp_min(0.0)
    rival_ratio = cam_rival / (cam_pred + cam_rival + 1e-8)

    cam_argmax = cam_cdhw.argmax(dim=0)
    disagree = cam_argmax != pred_dhw
    return neg_share, rival_ratio, disagree, cam_argmax, cam_pred


def run_patch_probe(ckpt_path: str, tag: str, patches, nclass: int, device: torch.device,
                    conf_thresh: float = 0.95, cps_models=None, run_grad_check: bool = False):
    print(f'\n' + '=' * 88)
    print(f'[Part 1] Patch Region-B Probe: {tag}  ({len(patches)} patches)')
    print('=' * 88)
    model, used_key = load_unet(ckpt_path, nclass, device)
    print(f'Loaded {os.path.basename(ckpt_path)} (key={used_key})')

    score_names = [
        '1-conf', 'entropy', 'tt_shift_js',
        'up1_logit_hires_negshare',
        'ctr_logit_gap_mm_negshare',
        'ctr_logit_gap_negshare', 'ctr_logit_gap_rival',
        'ctr_logit_hires_negshare', 'ctr_logit_hires_rival',
        'up4_logit_hires_negshare', 'up4_logit_hires_rival',
        'ctr_prob_gap_negshare',
        'ctr_prob_hires_negshare', 'ctr_prob_hires_rival',
        'up4_prob_hires_negshare', 'up4_prob_hires_rival',
    ]
    if cps_models is not None:
        score_names += ['cps_js', 'cps_disagree']

    # Accumulators per subset: all_sel, fg_sel, fg_swap, fg_bgfp
    subsets = ('all_sel', 'fg_sel', 'fg_swap', 'fg_bgfp')
    y_buf = {s: [] for s in subsets}
    s_buf = {s: {nm: [] for nm in score_names} for s in subsets}

    # Correction stats: when argmax(CAM) != pred on high-conf voxels
    corr_keys = ['ctr_logit_gap', 'ctr_logit_hires', 'up4_logit_hires',
                 'ctr_prob_gap', 'ctr_prob_hires', 'up4_prob_hires']
    if cps_models is not None:
        corr_keys.append('cps_net2')
    corr_stats = {
        k: {'hc_total': 0, 'disagree': 0, 'disagree_is_wrong': 0, 'disagree_hits_gt': 0,
            'fg_hc_total': 0, 'fg_disagree': 0, 'fg_disagree_is_wrong': 0, 'fg_disagree_hits_gt': 0}
        for k in corr_keys
    }

    # Optional U7-style gradient check on first 12 patches
    grad_records = {
        'natural': [], 'oracle_drop_B': [],
        'suppress_ctr_prob_hires': [], 'suppress_up4_prob_hires': [],
        'flip_up4_prob_hires': [], 'flip_ctr_prob_hires': [],
    }
    if cps_models is not None:
        grad_records['suppress_cps_disagree'] = []
        grad_records['flip_cps_net2'] = []

    params = list(model.parameters())

    for p_idx, (vol_idx, img_cpu, gt_cpu) in enumerate(patches):
        img = img_cpu.to(device)
        gt = gt_cpu.to(device)
        valid = (gt != 255)

        res_l = compute_multilayer_cams(model, img, nclass, objective='logit')
        res_p = compute_multilayer_cams(model, img, nclass, objective='prob')

        probs = res_l['probs']
        conf, pred = probs.max(dim=0)
        ent = -(probs.clamp_min(1e-7) * probs.clamp_min(1e-7).log()).sum(dim=0)
        js_shift = shift_js_divergence(model, img, probs, shift=(1, 1, 1))

        sel = valid & (conf >= conf_thresh)
        is_wrong = (pred != gt)
        fg_sel = sel & (pred > 0)
        fg_right = fg_sel & (~is_wrong)
        fg_swap = fg_sel & is_wrong & (gt > 0)
        fg_bgfp = fg_sel & is_wrong & (gt == 0)

        sc = {}
        sc['1-conf'] = 1.0 - conf
        sc['entropy'] = ent
        sc['tt_shift_js'] = js_shift

        sc['up1_logit_hires_negshare'], _, _, _, _ = cam_anomaly_scores(res_l['hires_up1_raw'], pred)
        sc['ctr_logit_gap_mm_negshare'], _, _, _, _ = cam_anomaly_scores(res_l['gap_center_mm'], pred)
        sc['ctr_logit_gap_negshare'], sc['ctr_logit_gap_rival'], d_clg, arg_clg, _ = cam_anomaly_scores(res_l['gap_center_raw'], pred)
        sc['ctr_logit_hires_negshare'], sc['ctr_logit_hires_rival'], d_clh, arg_clh, _ = cam_anomaly_scores(res_l['hires_center_raw'], pred)
        sc['up4_logit_hires_negshare'], sc['up4_logit_hires_rival'], d_u4l, arg_u4l, _ = cam_anomaly_scores(res_l['hires_up4_raw'], pred)

        sc['ctr_prob_gap_negshare'], _, d_cpg, arg_cpg, _ = cam_anomaly_scores(res_p['gap_center_raw'], pred)
        sc['ctr_prob_hires_negshare'], sc['ctr_prob_hires_rival'], d_cph, arg_cph, _ = cam_anomaly_scores(res_p['hires_center_raw'], pred)
        sc['up4_prob_hires_negshare'], sc['up4_prob_hires_rival'], d_u4p, arg_u4p, _ = cam_anomaly_scores(res_p['hires_up4_raw'], pred)

        alt_map = {
            'ctr_logit_gap': (d_clg, arg_clg),
            'ctr_logit_hires': (d_clh, arg_clh),
            'up4_logit_hires': (d_u4l, arg_u4l),
            'ctr_prob_gap': (d_cpg, arg_cpg),
            'ctr_prob_hires': (d_cph, arg_cph),
            'up4_prob_hires': (d_u4p, arg_u4p),
        }

        if cps_models is not None:
            m1, m2 = cps_models
            with torch.no_grad():
                p1 = m1(img).softmax(dim=1)[0].clamp_min(1e-7)
                p2 = m2(img).softmax(dim=1)[0].clamp_min(1e-7)
                m12 = 0.5 * (p1 + p2)
                cps_js = 0.5 * ((p1 * (p1.log() - m12.log())).sum(0) + (p2 * (p2.log() - m12.log())).sum(0))
                pred1 = p1.argmax(0)
                pred2 = p2.argmax(0)
                # Note: evaluate CPS net1 vs net2 on net1's own predictions for clean apples-to-apples,
                # OR here we also measure CPS net2 disagreement with REF pred on same voxels;
                # to be strictly apples-to-apples with single-model REF, we report CPS separately below!
                sc['cps_js'] = cps_js
                sc['cps_disagree'] = (pred1 != pred2).float()
                alt_map['cps_net2'] = (pred != pred2, pred2)

        masks_sub = {
            'all_sel': (sel, is_wrong),
            'fg_sel': (fg_sel, is_wrong),
            'fg_swap': (fg_right | fg_swap, fg_swap),
            'fg_bgfp': (fg_right | fg_bgfp, fg_bgfp),
        }
        for sname, (mm, pos_m) in masks_sub.items():
            if not bool(mm.any()):
                continue
            y_buf[sname].append(pos_m[mm].detach().cpu().numpy().astype(np.int8))
            for nm in score_names:
                s_buf[sname][nm].append(sc[nm][mm].detach().cpu().numpy().astype(np.float32))

        for k, (dis_m, arg_m) in alt_map.items():
            st = corr_stats[k]
            st['hc_total'] += int(sel.sum().item())
            dm = sel & dis_m
            st['disagree'] += int(dm.sum().item())
            st['disagree_is_wrong'] += int((dm & is_wrong).sum().item())
            st['disagree_hits_gt'] += int((dm & is_wrong & (arg_m == gt)).sum().item())

            st['fg_hc_total'] += int(fg_sel.sum().item())
            fdm = fg_sel & dis_m
            st['fg_disagree'] += int(fdm.sum().item())
            st['fg_disagree_is_wrong'] += int((fdm & is_wrong).sum().item())
            st['fg_disagree_hits_gt'] += int((fdm & is_wrong & (arg_m == gt)).sum().item())

        # Optional gradient alignment check on first 12 patches (same U7 clean-view protocol)
        if run_grad_check and p_idx < 12 and bool(sel.any()):
            model.train()
            torch.manual_seed(2026 + p_idx)
            logits_s = model(img)
            den = valid.float().sum().clamp_min(1.0)
            g_gt = torch.where(valid, gt, torch.zeros_like(gt))

            def grad_vec(target_map, weight_map):
                ce = F.cross_entropy(logits_s, target_map.unsqueeze(0).long(), reduction='none')[0]
                loss = (ce * weight_map * valid.float()).sum() / den
                gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                return torch.cat([g.reshape(-1) for g in gs if g is not None])

            g_or_sel = grad_vec(g_gt, sel.float())
            g_or_full = grad_vec(g_gt, valid.float())
            n_or_sel = g_or_sel.norm().item()
            n_or_full = g_or_full.norm().item()

            def eval_rule(name, target_map, weight_map):
                g_all = grad_vec(target_map, weight_map)
                g_wrong = grad_vec(target_map, weight_map * (target_map != g_gt).float())
                g_right = grad_vec(target_map, weight_map * (target_map == g_gt).float())
                cos_sel = float((g_all @ g_or_sel).item() / (g_all.norm().item() * n_or_sel + 1e-12))
                cos_full = float((g_all @ g_or_full).item() / (g_all.norm().item() * n_or_full + 1e-12))
                e_err = float(g_wrong.pow(2).sum().item() / (g_wrong.pow(2).sum().item() + g_right.pow(2).sum().item() + 1e-12))
                grad_records[name].append((cos_sel, cos_full, e_err))

            sel_f = sel.float()
            eval_rule('natural', pred, sel_f)
            eval_rule('oracle_drop_B', pred, sel_f * (~is_wrong).float())
            # Soft suppression by bottleneck CAM support
            w_cph = sel_f * (1.0 - sc['ctr_prob_hires_negshare']).clamp(0.0, 1.0)
            w_u4p = sel_f * (1.0 - sc['up4_prob_hires_negshare']).clamp(0.0, 1.0)
            eval_rule('suppress_ctr_prob_hires', pred, w_cph)
            eval_rule('suppress_up4_prob_hires', pred, w_u4p)
            # Hard flip when CAM strongly overrides pred (rival_ratio > 0.7)
            t_flip_u4 = torch.where(sel & (sc['up4_prob_hires_rival'] > 0.7), arg_u4p, pred)
            t_flip_ct = torch.where(sel & (sc['ctr_prob_hires_rival'] > 0.7), arg_cph, pred)
            eval_rule('flip_up4_prob_hires', t_flip_u4, sel_f)
            eval_rule('flip_ctr_prob_hires', t_flip_ct, sel_f)
            if cps_models is not None:
                m1, m2 = cps_models
                with torch.no_grad():
                    p2_lbl = m2(img).argmax(1)[0]
                eval_rule('suppress_cps_disagree', pred, sel_f * (pred == p2_lbl).float())
                eval_rule('flip_cps_net2', torch.where(sel & (pred != p2_lbl), p2_lbl, pred), sel_f)

            del logits_s, g_or_sel, g_or_full
            model.eval()
            torch.cuda.empty_cache()

    # Print AUROC / AP table
    print(f"\n{'Signal':<28s} | {'AllSel AUROC/AP':>16s} | {'FG-Sel AUROC/AP':>16s} | {'FG-Swap AUROC/AP':>16s} | {'FG-BGFp AUROC/AP':>16s}")
    print('-' * 104)
    y_cat = {s: np.concatenate(y_buf[s]) for s in subsets}
    for s in subsets:
        n_pos = int(y_cat[s].sum())
        n_tot = len(y_cat[s])
        print(f"  [subset {s:<7s}] positives={n_pos:7d} / {n_tot:9d} ({100.0 * n_pos / max(n_tot, 1):.2f}%)")
    print('-' * 104)
    for nm in score_names:
        parts = []
        for s in subsets:
            auroc, ap, _, _ = fast_auroc_ap(y_cat[s], np.concatenate(s_buf[s][nm]))
            parts.append(f'{auroc:.4f} / {ap:.4f}')
        print(f"{nm:<28s} | {parts[0]:>16s} | {parts[1]:>16s} | {parts[2]:>16s} | {parts[3]:>16s}")

    print('\n[Q2] Disagreement Precision & Error-Correction Hit Rate (when argmax(alt) != pred on conf>=0.95):')
    print(f"{'Source':<18s} | {'AllDis%':>8s} {'Prec(Err)':>10s} {'HitGT|Dis':>10s} {'HitGT|Err':>10s} | {'FGDis%':>8s} {'FG-Prec':>9s} {'FG-HitGT':>9s}")
    print('-' * 98)
    for k in corr_keys:
        st = corr_stats[k]
        dis_pct = 100.0 * st['disagree'] / max(st['hc_total'], 1)
        prec = 100.0 * st['disagree_is_wrong'] / max(st['disagree'], 1)
        hit_dis = 100.0 * st['disagree_hits_gt'] / max(st['disagree'], 1)
        hit_err = 100.0 * st['disagree_hits_gt'] / max(st['disagree_is_wrong'], 1)
        fg_dis_pct = 100.0 * st['fg_disagree'] / max(st['fg_hc_total'], 1)
        fg_prec = 100.0 * st['fg_disagree_is_wrong'] / max(st['fg_disagree'], 1)
        fg_hit = 100.0 * st['fg_disagree_hits_gt'] / max(st['fg_disagree'], 1)
        print(f"{k:<18s} | {dis_pct:7.2f}% {prec:9.2f}% {hit_dis:9.2f}% {hit_err:9.2f}% | {fg_dis_pct:7.2f}% {fg_prec:8.2f}% {fg_hit:8.2f}%")

    if run_grad_check:
        print('\n[Q3] Offline Gradient Alignment Check (12 patches, U7 protocol):')
        print(f"{'Rule':<26s} | {'cos_oracle_sel':>14s} | {'cos_oracle_full':>15s} | {'err_energy (mean/med)':>22s}")
        print('-' * 86)
        for name, recs in grad_records.items():
            if not recs:
                continue
            arr = np.array(recs)
            print(f"{name:<26s} | {arr[:,0].mean():+14.4f} | {arr[:,1].mean():+15.4f} | {100*arr[:,2].mean():9.2f}% / {100*np.median(arr[:,2]):6.2f}%")


def run_cps_native_probe(cps_ckpt_path: str, patches, nclass: int, device: torch.device, conf_thresh: float = 0.95):
    """Strictly native CPS check: on model_1's own conf>=0.95 predictions, how well does
    model_2 (independent sibling network) detect & correct model_1's Region B?"""
    print(f'\n' + '=' * 88)
    print('[Bonus] Native CPS Cross-Network Disagreement (model_1 vs model_2 on model_1 conf>=0.95)')
    print('=' * 88)
    m1, _ = load_unet(cps_ckpt_path, nclass, device, key_pref=('model_1',))
    m2, _ = load_unet(cps_ckpt_path, nclass, device, key_pref=('model_2',))

    subsets = ('all_sel', 'fg_sel', 'fg_swap', 'fg_bgfp')
    y_buf = {s: [] for s in subsets}
    score_names = ['1-conf1', 'cps_js', '1-p2_at_pred1', 'cps_disagree']
    s_buf = {s: {nm: [] for nm in score_names} for s in subsets}
    st = {'hc': 0, 'dis': 0, 'dis_err': 0, 'dis_hit': 0, 'fg_hc': 0, 'fg_dis': 0, 'fg_dis_err': 0, 'fg_dis_hit': 0}

    with torch.no_grad():
        for _, img_cpu, gt_cpu in patches:
            img = img_cpu.to(device)
            gt = gt_cpu.to(device)
            valid = (gt != 255)
            p1 = m1(img).softmax(dim=1)[0].clamp_min(1e-7)
            p2 = m2(img).softmax(dim=1)[0].clamp_min(1e-7)
            conf1, pred1 = p1.max(dim=0)
            pred2 = p2.argmax(dim=0)
            m12 = 0.5 * (p1 + p2)
            js = 0.5 * ((p1 * (p1.log() - m12.log())).sum(0) + (p2 * (p2.log() - m12.log())).sum(0))
            p2_at_pred1 = p2.gather(0, pred1.unsqueeze(0)).squeeze(0)

            sel = valid & (conf1 >= conf_thresh)
            is_wrong = pred1 != gt
            fg_sel = sel & (pred1 > 0)
            fg_right = fg_sel & (~is_wrong)
            fg_swap = fg_sel & is_wrong & (gt > 0)
            fg_bgfp = fg_sel & is_wrong & (gt == 0)

            sc = {
                '1-conf1': 1.0 - conf1,
                'cps_js': js,
                '1-p2_at_pred1': 1.0 - p2_at_pred1,
                'cps_disagree': (pred1 != pred2).float(),
            }
            for sname, (mm, pos_m) in {
                'all_sel': (sel, is_wrong),
                'fg_sel': (fg_sel, is_wrong),
                'fg_swap': (fg_right | fg_swap, fg_swap),
                'fg_bgfp': (fg_right | fg_bgfp, fg_bgfp),
            }.items():
                if not bool(mm.any()):
                    continue
                y_buf[sname].append(pos_m[mm].cpu().numpy().astype(np.int8))
                for nm in score_names:
                    s_buf[sname][nm].append(sc[nm][mm].cpu().numpy().astype(np.float32))

            dis = sel & (pred1 != pred2)
            st['hc'] += int(sel.sum().item())
            st['dis'] += int(dis.sum().item())
            st['dis_err'] += int((dis & is_wrong).sum().item())
            st['dis_hit'] += int((dis & is_wrong & (pred2 == gt)).sum().item())
            fdis = fg_sel & (pred1 != pred2)
            st['fg_hc'] += int(fg_sel.sum().item())
            st['fg_dis'] += int(fdis.sum().item())
            st['fg_dis_err'] += int((fdis & is_wrong).sum().item())
            st['fg_dis_hit'] += int((fdis & is_wrong & (pred2 == gt)).sum().item())

    y_cat = {s: np.concatenate(y_buf[s]) for s in subsets}
    print(f"{'Signal':<28s} | {'AllSel AUROC/AP':>16s} | {'FG-Sel AUROC/AP':>16s} | {'FG-Swap AUROC/AP':>16s} | {'FG-BGFp AUROC/AP':>16s}")
    print('-' * 104)
    for nm in score_names:
        parts = []
        for s in subsets:
            auroc, ap, _, _ = fast_auroc_ap(y_cat[s], np.concatenate(s_buf[s][nm]))
            parts.append(f'{auroc:.4f} / {ap:.4f}')
        print(f"{nm:<28s} | {parts[0]:>16s} | {parts[1]:>16s} | {parts[2]:>16s} | {parts[3]:>16s}")
    print(
        f"Native CPS net2 disagree: AllDis={100*st['dis']/max(st['hc'],1):.2f}%, "
        f"Prec(Err)={100*st['dis_err']/max(st['dis'],1):.2f}%, "
        f"HitGT|Dis={100*st['dis_hit']/max(st['dis'],1):.2f}%, "
        f"HitGT|Err={100*st['dis_hit']/max(st['dis_err'],1):.2f}% | "
        f"FGDis={100*st['fg_dis']/max(st['fg_hc'],1):.2f}%, "
        f"FG-Prec={100*st['fg_dis_err']/max(st['fg_dis'],1):.2f}%, "
        f"FG-HitGT={100*st['fg_dis_hit']/max(st['fg_dis'],1):.2f}%"
    )
    return m1, m2


def run_whole_volume_absent_organ_probe(ckpt_path: str, valset, cfg, device: torch.device):
    """Part 2: Across all 20 FLARE22 validation volumes, evaluate whether unnormalized
    encoder.center HiResCAM / GAP-CAM or volume/confidence features separate the 5
    absent-GT hallucinated organs from the 255 real present organs."""
    print(f'\n' + '=' * 88)
    print('[Part 2] Whole-Volume Absent-Organ Hallucination Probe (FLARE22 val, 20 cases = 260 cells)')
    print('=' * 88)
    nclass = int(cfg['nclass'])
    class_names = CLASSES[cfg['dataset']]
    model, _ = load_unet(ckpt_path, nclass, device)
    pd, ph, pw = [int(x) for x in cfg['val_patch_size']]

    records = []
    for idx in range(len(valset)):
        item = valset[idx]
        img_vol, mask_vol = item[0], item[1]
        if not torch.is_tensor(img_vol):
            img_vol = torch.as_tensor(img_vol)
            mask_vol = torch.as_tensor(mask_vol)
        if img_vol.dim() == 4:
            img_vol = img_vol.squeeze(0)
        if mask_vol.dim() == 4:
            mask_vol = mask_vol.squeeze(0)
        img = img_vol.float().unsqueeze(0).unsqueeze(0).to(device)
        mask = mask_vol.long().to(device)
        orig_d, orig_h, orig_w = img.shape[2:]
        d_pad = max(0, pd - orig_d)
        h_pad = max(0, ph - orig_h)
        w_pad = max(0, pw - orig_w)
        wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
        hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
        dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
        if d_pad or h_pad or w_pad:
            img = F.pad(img, (wl_pad, wr_pad, hl_pad, hr_pad, dl_pad, dr_pad), mode='constant', value=0)
        d, h, w = img.shape[2:]
        num_d = math.ceil(d / pd)
        num_h = math.ceil(h / ph)
        num_w = math.ceil(w / pw)
        stride_d = pd - ((pd * num_d - d) // (num_d - 1) if num_d > 1 else 0)
        stride_h = ph - ((ph * num_h - h) // (num_h - 1) if num_h > 1 else 0)
        stride_w = pw - ((pw * num_w - w) // (num_w - 1) if num_w > 1 else 0)
        d_starts = [min(i * stride_d, d - pd) for i in range(num_d)]
        h_starts = [min(i * stride_h, h - ph) for i in range(num_h)]
        w_starts = [min(i * stride_w, w - pw) for i in range(num_w)]

        score_map = torch.zeros((nclass, d, h, w), device=device)
        cam_hires_map = torch.zeros((nclass, d, h, w), device=device)
        cam_gap_map = torch.zeros((nclass, d, h, w), device=device)
        count_map = torch.zeros((d, h, w), device=device)

        for a in d_starts:
            for b in h_starts:
                for c in w_starts:
                    patch = img[:, :, a:a + pd, b:b + ph, c:c + pw]
                    res = compute_multilayer_cams(model, patch, nclass, objective='prob')
                    score_map[:, a:a + pd, b:b + ph, c:c + pw] += res['probs']
                    cam_hires_map[:, a:a + pd, b:b + ph, c:c + pw] += res['hires_center_raw']
                    cam_gap_map[:, a:a + pd, b:b + ph, c:c + pw] += res['gap_center_raw']
                    count_map[a:a + pd, b:b + ph, c:c + pw] += 1.0

        score_map /= count_map.clamp_min(1.0)
        cam_hires_map /= count_map.clamp_min(1.0)
        cam_gap_map /= count_map.clamp_min(1.0)
        if d_pad or h_pad or w_pad:
            score_map = score_map[:, dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
            cam_hires_map = cam_hires_map[:, dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
            cam_gap_map = cam_gap_map[:, dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]

        pred_mask = score_map.argmax(dim=0)
        conf_map = score_map.max(dim=0).values
        cam_hires_sum = cam_hires_map.sum(dim=0).clamp_min(1e-8)

        for cls_id in range(1, nclass):
            gt_c = (mask == cls_id)
            pd_c = (pred_mask == cls_id)
            gt_vol = int(gt_c.sum().item())
            pd_vol = int(pd_c.sum().item())
            hc_vol = int((pd_c & (conf_map >= 0.95)).sum().item())
            max_prob = float(score_map[cls_id].max().item())
            mean_prob_pd = float(score_map[cls_id][pd_c].mean().item()) if pd_vol > 0 else 0.0
            hc_peak = float(cam_hires_map[cls_id][pd_c].max().item()) if pd_vol > 0 else 0.0
            hc_mean = float(cam_hires_map[cls_id][pd_c].mean().item()) if pd_vol > 0 else 0.0
            hc_share = float((cam_hires_map[cls_id][pd_c] / cam_hires_sum[pd_c]).mean().item()) if pd_vol > 0 else 0.0
            gap_peak = float(cam_gap_map[cls_id][pd_c].max().item()) if pd_vol > 0 else 0.0
            records.append({
                'case_idx': idx,
                'cls_id': cls_id,
                'organ': class_names[cls_id - 1],
                'gt_absent': int(gt_vol == 0),
                'gt_vol': gt_vol,
                'pd_vol': pd_vol,
                'hc_vol': hc_vol,
                'max_prob': max_prob,
                'mean_prob_pd': mean_prob_pd,
                'hc_peak': hc_peak,
                'hc_mean': hc_mean,
                'hc_share': hc_share,
                'gap_peak': gap_peak,
            })
        del score_map, cam_hires_map, cam_gap_map, count_map
        torch.cuda.empty_cache()

    y_abs = np.array([r['gt_absent'] for r in records], dtype=np.int8)
    print(f'Total cells: {len(records)}, absent-GT cells: {int(y_abs.sum())}, absent-GT with pred>0: {sum(r["gt_absent"] and r["pd_vol"] > 0 for r in records)}')
    print('\nAbsent-GT cells detail:')
    for r in records:
        if r['gt_absent']:
            # Compute same-organ present median for context
            pres_same = [x for x in records if x['cls_id'] == r['cls_id'] and not x['gt_absent']]
            med_vol = float(np.median([x['pd_vol'] for x in pres_same])) if pres_same else 0.0
            med_share = float(np.median([x['hc_share'] for x in pres_same])) if pres_same else 0.0
            med_peak = float(np.median([x['hc_peak'] for x in pres_same])) if pres_same else 0.0
            print(
                f"  case={r['case_idx']:02d} cls={r['cls_id']:2d} {r['organ']:<14s} | "
                f"pd_vol={r['pd_vol']:6d} (med={med_vol:7.0f}) hc_vol={r['hc_vol']:5d} | "
                f"mean_p={r['mean_prob_pd']:.3f} | "
                f"ctr_hires_peak={r['hc_peak']:.4f} (med={med_peak:.4f}) "
                f"ctr_hires_share={r['hc_share']:.3f} (med={med_share:.3f})"
            )

    # Compute AUROC (higher score = more likely absent-GT FP) across all 260 cells (and per-organ normalized)
    # Per-organ relative volume / relative CAM peak
    by_cls_vol = {}
    by_cls_peak = {}
    for cls_id in range(1, nclass):
        vals_v = [r['pd_vol'] for r in records if r['cls_id'] == cls_id]
        vals_p = [r['hc_peak'] for r in records if r['cls_id'] == cls_id]
        by_cls_vol[cls_id] = max(float(np.median(vals_v)), 1.0)
        by_cls_peak[cls_id] = max(float(np.median(vals_p)), 1e-8)

    feats_eval = {
        'neg_pd_vol (raw)': np.array([-r['pd_vol'] for r in records], dtype=np.float64),
        'neg_rel_pd_vol (vs organ med)': np.array([-r['pd_vol'] / by_cls_vol[r['cls_id']] for r in records], dtype=np.float64),
        'neg_hc_vol (raw)': np.array([-r['hc_vol'] for r in records], dtype=np.float64),
        'neg_mean_prob_pd': np.array([-r['mean_prob_pd'] for r in records], dtype=np.float64),
        'neg_ctr_hires_peak (raw)': np.array([-r['hc_peak'] for r in records], dtype=np.float64),
        'neg_rel_ctr_hires_peak': np.array([-r['hc_peak'] / by_cls_peak[r['cls_id']] for r in records], dtype=np.float64),
        'neg_ctr_hires_share': np.array([-r['hc_share'] for r in records], dtype=np.float64),
        'neg_ctr_gap_peak (raw)': np.array([-r['gap_peak'] for r in records], dtype=np.float64),
    }
    print('\nAbsent-GT vs Present-GT separation across all 260 (case, organ) cells:')
    for fname, sc_arr in feats_eval.items():
        auroc, ap, _, _ = fast_auroc_ap(y_abs, sc_arr)
        print(f'  {fname:<32s}: AUROC = {auroc:.4f} | AP = {ap:.4f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:4')
    parser.add_argument('--dataset', type=str, default='FLARE10')
    parser.add_argument('--n_crops', type=int, default=30)
    parser.add_argument('--ckpt_ep34', type=str, required=True)
    parser.add_argument('--ckpt_ep74', type=str, required=True)
    parser.add_argument('--ckpt_cps', type=str, default='')
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    patches, valset, cfg = build_val_patches(args.dataset, n_crops=args.n_crops, seed=2026)
    nclass = int(cfg['nclass'])

    cps_models = None
    if args.ckpt_cps and os.path.exists(args.ckpt_cps):
        cps_models = run_cps_native_probe(args.ckpt_cps, patches, nclass, device)

    run_patch_probe(args.ckpt_ep34, 'REF_ep34 (FLARE10 s2026 lu1.0)', patches, nclass, device,
                    cps_models=None, run_grad_check=True)
    run_patch_probe(args.ckpt_ep74, 'REF_ep74 (FLARE10 s2026 lu1.0)', patches, nclass, device,
                    cps_models=cps_models, run_grad_check=True)

    run_whole_volume_absent_organ_probe(args.ckpt_ep74, valset, cfg, device)
    print(f'\nTotal elapsed: {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()


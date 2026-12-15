#!/usr/bin/env python
# umech_v2_representation.py — lightweight representation analysis of the
# final checkpoints of REF and G2-G6 (Research Task V2 §8.4). Zero training.
#
# Bottleneck features (the `center` output of the encoder of the EMA model,
# captured in eval mode, no dropout) of FIXED labelled training crops, trilinearly upsampled
# and L2-normalised per voxel (cosine geometry, as in the feature-consistency
# loss), on a fixed random sample of organ voxels:
#   var_total   mean over channels of the feature variance over the sample
#   intra       mean cosine distance of a voxel to the centroid of its class
#   inter       mean cosine distance between class centroids
#   ratio       inter / intra                         (larger = more separable)
#   *_bnd, *_int  the same over organ-boundary voxels and organ-interior voxels
#                 (repo boundary definition on the crop's ground truth)
# No t-SNE-only conclusion is drawn from this; it is one of several views.
#
#   python semi/experiments/umech_v2_representation.py --device cuda:2 --crops 8
# The statistics are pooled over the crops (one crop with a single organ no
# longer poisons the mean); per-crop values are written next to them.
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments import umech_v2_probe as P  # noqa: E402
from semi.experiments import umech_v2_quality as Q  # noqa: E402
from models.model import unet_3D_wtcls, kaiming_normal_init_weight  # noqa: E402
from utils.efficient import SemiOrgan  # noqa: E402

OUT_DIR = os.path.join(A.OUT_DIR, 'offline')
ARMS = ('REF', 'G2', 'G3', 'G4', 'G5', 'G6')


def labeled_crops(cfg, args, n, seed=0):
    """Fixed labelled training crops with their ground truth."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds = SemiOrgan('train_l', args, cfg['cfg']['crop_size'])
    idx = torch.randperm(len(ds))[:n].tolist()
    return [(ds[i][0], ds[i][1]) for i in idx]


def features(model, img):
    box = {}
    h = model.encoder.register_forward_hook(lambda m, i, o: box.__setitem__('center', o[4]))
    try:
        model(img)
    finally:
        h.remove()
    return box['center']


def sample_points(feat, gt, sample=150000, seed=0):
    """The fixed random sample of valid voxels of one crop with their feature
    (trilinearly upsampled to the voxel, L2-normalised), class and region. The
    features are read only at the sampled points (grid_sample), so the whole
    upsampled map is never materialised. Voxels whose feature is numerically
    zero carry no direction and are dropped (counted)."""
    B, C = feat.shape[:2]
    D, H, W = gt.shape[-3:]
    g_all = torch.where(gt == 255, torch.zeros_like(gt), gt)
    valid = gt != 255
    bnd = torch.zeros_like(valid)
    interior = torch.zeros_like(valid)
    for b in range(B):
        m, n, _ = Q.band_masks(g_all[b], valid[b])
        bnd[b] = m[0]
        interior[b] = n[0]
    idx = torch.nonzero(valid.reshape(-1)).squeeze(1)
    if idx.numel() > sample:
        pick = torch.randperm(idx.numel(), generator=torch.Generator(device=feat.device)
                              .manual_seed(seed), device=feat.device)[:sample]
        idx = idx[pick]
    bb, zz, yy, xx = torch.unravel_index(idx, (B, D, H, W))       # B = 1: one crop at a time
    grid = torch.stack([2 * (xx.float() + 0.5) / W - 1, 2 * (yy.float() + 0.5) / H - 1,
                        2 * (zz.float() + 0.5) / D - 1], 1).to(feat.device).view(B, -1, 1, 1, 3)
    pts = F.grid_sample(feat.float(), grid, mode='bilinear', padding_mode='border', align_corners=False)
    pts = pts.view(C, -1).T
    nrm = pts.norm(dim=1)
    keep = nrm > 1e-8
    return dict(x=(pts[keep] / nrm[keep, None]).cpu(), g=g_all.reshape(-1)[idx][keep].cpu(),
                bnd=bnd.reshape(-1)[idx][keep].cpu(), interior=interior.reshape(-1)[idx][keep].cpu(),
                n_dropped=int((~keep).sum()), n_sampled=int(idx.numel()))


def geometry(x, g, bnd, interior, nclass, min_vox=50):
    """Cosine geometry of the normalised bottleneck features on a sample of
    voxels: intra-class cosine distance, inter-centroid cosine distance and
    their ratio, over all organ voxels and separately over organ-boundary and
    organ-interior voxels. A class enters with at least `min_vox` voxels."""
    out = {'var_total': float(x.var(0).mean()), 'n_voxels': int(x.shape[0])}

    def stats(mask, tag):
        xs, ls = x[mask], g[mask]
        cent, intra, n_cls = [], [], 0
        for k in range(nclass):
            m = ls == k
            if int(m.sum()) < min_vox:
                continue
            ck = F.normalize(xs[m].mean(0), dim=0)
            cent.append(ck)
            intra.append(1.0 - float((F.normalize(xs[m], dim=1) * ck).sum(1).mean()))
            n_cls += 1
        if n_cls < 2 or not intra:
            return dict(intra=float('nan'), inter=float('nan'), ratio=float('nan'), n_classes=n_cls,
                        n_voxels=int(mask.sum()))
        cent = torch.stack(cent)
        sim = cent @ cent.T
        inter = float((1 - sim)[~torch.eye(n_cls, dtype=bool, device=sim.device)].mean())
        ia = float(np.mean(intra))
        return dict(intra=ia, inter=inter, ratio=inter / ia if ia > 0 else float('nan'), n_classes=n_cls,
                    n_voxels=int(mask.sum()))

    for name, m in (('', (g > 0)), ('_bnd', bnd), ('_int', interior)):
        out.update({k + name: v for k, v in stats(m, name).items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--crops', type=int, default=8)
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--model', default='model_ema', choices=('model_ema', 'model'),
                    help='which weights of the final checkpoint (default: the EMA model, the one that is evaluated)')
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--fresh', action='store_true', help='drop the rows of earlier calls')
    a = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device.split(':')[-1]
    torch.backends.cudnn.benchmark = False
    cfg, args = P.ref_config()
    nclass = int(cfg['cfg']['nclass'])
    crops = labeled_crops(cfg, args, a.crops)
    os.makedirs(a.out, exist_ok=True)
    rows, rows_crop, t0 = [], [], time.time()
    for aid in filter(None, a.arms.split(',')):
        arm = A.arm_by_id(aid)
        path = os.path.join(A.run_dir(arm), 'latest.pth')
        if not os.path.exists(path):
            print(f'{aid}: no final checkpoint yet ({path})')
            continue
        summ_p = os.path.join(A.run_dir(arm), 'experiment_summary.json')
        summ = json.load(open(summ_p)) if os.path.exists(summ_p) else {}
        ck = torch.load(path, map_location='cpu', weights_only=False)
        model = kaiming_normal_init_weight(unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()).cuda()
        model.load_state_dict(ck[a.model])
        model.eval()
        pooled, dropped = [], 0
        with torch.no_grad():
            for i, (img, gt) in enumerate(crops):
                sp = sample_points(features(model, img[None].cuda()), gt[None].cuda())
                dropped += sp['n_dropped']
                gc = geometry(sp['x'], sp['g'], sp['bnd'], sp['interior'], nclass)
                rows_crop.append(dict(arm=aid, crop=i, **{k: v for k, v in sp.items() if k in ('n_sampled', 'n_dropped')}, **gc))
                pooled.append(sp)
        x = torch.cat([q['x'] for q in pooled])
        g = torch.cat([q['g'] for q in pooled])
        bnd = torch.cat([q['bnd'] for q in pooled])
        interior = torch.cat([q['interior'] for q in pooled])
        geo = geometry(x, g, bnd, interior, nclass)
        row = dict(arm=aid, epoch=int(ck.get('epoch', -1)), status=summ.get('status'), weights=a.model,
                   n_crops=len(crops), n_dropped=dropped,
                   n_crops_with_geometry=int(sum(1 for r in rows_crop if r['arm'] == aid and r['n_classes'] >= 2)))
        row.update(geo)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del model, ck
        torch.cuda.empty_cache()
    # the arms of this call replace their earlier rows; other arms stay (one call per finished arm)
    for df, name in ((pd.DataFrame(rows), 'representation.csv'), (pd.DataFrame(rows_crop), 'representation_crops.csv')):
        path = os.path.join(a.out, name)
        if not a.fresh and os.path.exists(path) and len(df):
            try:
                old = pd.read_csv(path)
                if len(old) and 'arm' in old.columns:
                    df = pd.concat([old[~old['arm'].isin(df['arm'].unique())], df], ignore_index=True)
            except (OSError, ValueError, KeyError) as e:
                print(f'{name}: earlier rows not kept ({e})', flush=True)
        df.to_csv(path, index=False)
    # real compute: every call is kept in the metadata; `seconds` is the sum over the calls
    meta_p = os.path.join(a.out, 'representation_meta.json')
    old = {}
    if not a.fresh and os.path.exists(meta_p):
        try:
            old = json.load(open(meta_p))
        except (OSError, ValueError):
            old = {}
    call = dict(when=time.strftime('%F %T'), arms=a.arms, seconds=time.time() - t0, gpu=a.device,
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    calls = old.get('calls') or ([dict(when=old.get('when'), arms='REF', seconds=old['seconds'])]
                                 if old.get('seconds') else [])
    calls = calls + [call]
    json.dump(dict(when=call['when'], arms_of_this_call=a.arms, crops=a.crops, weights=a.model,
                   seconds=float(sum(c['seconds'] for c in calls)), calls=calls,
                   gpu=a.device, peak_gb=call['peak_gb'],
                   note='bottleneck features of the EMA model in eval mode, trilinearly upsampled at the '
                        'sampled voxels, L2-normalised per voxel; cosine geometry over organ voxels '
                        '(all / boundary / interior), pooled over the fixed labelled crops; a class enters '
                        'with at least 50 sampled voxels; per-crop values in representation_crops.csv; '
                        'seconds = sum over all calls (calls)'),
              open(meta_p, 'w'), indent=1)
    print('wrote', os.path.join(a.out, 'representation.csv'))


if __name__ == '__main__':
    main()

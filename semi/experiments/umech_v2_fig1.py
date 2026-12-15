#!/usr/bin/env python
# umech_v2_fig1.py — figure 1 of Research Task V2: representative 3D slices of
# the original pseudo-labels, the U4-A target (structured shift) and the U4-B
# target (random permutation) on one real unlabelled training patch.
#
# The targets are produced by the training code itself (umech_v2.structured_
# corruption) from the EMA teacher of a reference checkpoint, with fixed seeds;
# nothing is drawn by hand. The patch is a fixed deterministic choice (the
# unlabelled training crop with the most selected foreground voxels among the
# first eight, under seed 2026).
#
#   python semi/experiments/umech_v2_fig1.py \
#       --device cuda:1 --checkpoint fork_ep34.pth
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments import umech_v2_probe as P  # noqa: E402
from semi.experiments.common import umech_v2 as V  # noqa: E402
from utils.classes import CLASSES  # noqa: E402
from utils.efficient import SemiOrgan  # noqa: E402

FIG_DIR = os.path.join(A.OUT_DIR, 'figures')
OFF_DIR = os.path.join(A.OUT_DIR, 'offline')
NAMES = {'early10': 'epoch 10', 'middle34': 'epoch 34', 'late52': 'epoch 52', 'final': 'epoch 74 (final)'}
TAU = 0.95


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--checkpoint', default='fork_ep34.pth')
    ap.add_argument('--mem-gb', type=float, default=3.0)
    ap.add_argument('--candidates', type=int, default=8)
    a = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device.split(':')[-1]
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(A.SEED)
    np.random.seed(A.SEED)
    cfg, args = P.ref_config()
    dcfg = cfg['cfg']
    nclass = int(dcfg['nclass'])
    organs = [CLASSES[dcfg['dataset']][c - 1] for c in range(1, nclass)]
    if a.mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(
            min(a.mem_gb * (1 << 30) / torch.cuda.get_device_properties(0).total_memory, 1.0))
    path = a.checkpoint if os.path.isabs(a.checkpoint) else os.path.join(A.REF_DIR, a.checkpoint)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    epoch = int(ck.get('epoch', (ck.get('research_meta') or {}).get('epoch', -1)))
    teacher = P.load_model(ck['model_ema'], nclass).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    ds = SemiOrgan('train_u', args, dcfg['crop_size'])
    dev = torch.device('cuda:0')

    def generator(seed):
        return torch.Generator(device=dev).manual_seed(seed)

    best, t0 = None, time.time()
    with torch.no_grad():
        for idx in range(min(a.candidates, len(ds))):
            img_w, _, ignore = ds[idx][:3]
            valid = (ignore != 255)
            probs = teacher(img_w[None].to(dev)).softmax(1)[0]       # img_w is [1, D, H, W]
            conf, pseudo = probs.max(0)
            sel = valid[None].to(dev) & (conf >= TAU)
            n_fg = int((sel & (pseudo > 0)[None]).sum())
            if best is None or n_fg > best['n_fg']:
                best = dict(idx=idx, name=ds.name_list[idx], n_fg=n_fg, img_w=img_w.clone(),
                            pseudo=pseudo.cpu(), conf=conf.cpu(), valid=valid)
            print(f'crop {idx} ({ds.name_list[idx]}): selected foreground voxels {n_fg}', flush=True)
    img_w, pseudo, valid = best['img_w'], best['pseudo'], best['valid']
    sel = valid[None] & (best['conf'][None] >= TAU)
    x = dict(pseudo=pseudo[None].to(dev), valid=valid[None].to(dev), selected=sel.to(dev))
    # U4-A and U4-B from the same generator seed: same region, same shift
    new_a, st_a = V.structured_corruption(x['pseudo'], x['valid'], x['selected'], generator(20261209),
                                          nclass, coverage=0.2, shift_frac=0.1, mode='shift')
    new_b, st_b = V.structured_corruption(x['pseudo'], x['valid'], x['selected'], generator(20261209),
                                          nclass, coverage=0.2, shift_frac=0.1, mode='permute')
    region = V.coarse_region_mask(x['pseudo'], x['valid'], x['selected'], generator(20261209), 0.2, V.DEFAULT_CELL)
    out = dict(img=img_w.numpy().astype(np.float32), pseudo=pseudo.numpy().astype(np.uint8),
               valid=valid.numpy(), selected=sel[0].cpu().numpy(), region=region[0].cpu().numpy(), new_a=new_a[0].cpu().numpy().astype(np.uint8),
               new_b=new_b[0].cpu().numpy().astype(np.uint8), changed_a=((new_a[0] != x['pseudo'][0]) & x['selected'][0]).cpu().numpy(),
               changed_b=((new_b[0] != x['pseudo'][0]) & x['selected'][0]).cpu().numpy())
    os.makedirs(OFF_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(OFF_DIR, 'fig1_data.npz'), **out)
    lab = os.path.basename(path).replace('.pth', '')
    meta = dict(when=time.strftime('%F %T'), checkpoint=path, epoch=epoch, crop_index=int(best['idx']),
                case=str(best['name']), patch_size=list(map(int, pseudo.shape)), tau=TAU,
                coverage_nominal=0.2, shift_frac=0.1, cell=list(V.DEFAULT_CELL), seed=20261209,
                selection_rule=f'unlabelled training crop with the most selected foreground voxels among the '
                               f'first {min(a.candidates, len(ds))} (torch / numpy seed {A.SEED})',
                u4a={k: (v if not isinstance(v, torch.Tensor) else None) for k, v in st_a.items() if k != 'conf_sel'},
                u4b={k: (v if not isinstance(v, torch.Tensor) else None) for k, v in st_b.items() if k != 'conf_sel'},
                classes=['background'] + organs, seconds=time.time() - t0,
                note='targets produced by umech_v2.structured_corruption (the training code) from the EMA '
                     'teacher on the weak view; U4-A and U4-B share the region because they share the seed')
    json.dump(meta, open(os.path.join(OFF_DIR, 'fig1_meta.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('classes',)}, default=str, indent=1))


if __name__ == '__main__':
    main()

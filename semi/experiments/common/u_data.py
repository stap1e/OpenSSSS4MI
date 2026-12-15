# Data-side levers for the U-gain study. All OFF by default: train_core keeps
# using utils.efficient.SemiOrgan('train_u') + mix_collate_fn untouched.
#
#   with_gt       ground truth of the "unlabeled" volumes rides along as a 5th
#                 element (DIAGNOSTIC ONLY, never seen by the loss unless an
#                 arm explicitly asks for --u_targets gt). Needs labels in h5.
#   names_from    which volumes form the "unlabeled" pool:
#                   train_u         the real unlabeled split (default)
#                   train_l         the labelled training cases
#                   train_l_hidden  labelled-list cases NOT used as labelled
#                                   (FLARE10: cases 11-20 -> in-domain volumes
#                                   with known GT, absent from val)
#                   val             validation cases (contaminates val Dice:
#                                   diagnostic split only)
#                   <path>          a text file of case names
#   pool_size     keep only the first k UNIQUE volumes, cycled so the split
#                 length (hence iterations / epoch, LR schedule) is unchanged
#   image_subdir  where the images live (default unlabeled_h5 for train_u,
#                 labeled_h5 otherwise)
import os

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate

from utils.efficient import SemiOrgan, _CACHE_BUDGET_BYTES
from utils.transform_3d import crop_3d

U_NAMES_FROM = ('train_u', 'train_l', 'train_l_hidden', 'val')


def read_split(base_dir, name):
    with open(os.path.join(base_dir, f'{name}.txt'), 'r') as f:
        return [line.strip() for line in f if line.strip()]


def _h5_has_label(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'U pool volume not found: {path}')
    with h5py.File(path, 'r') as f:
        return 'label' in f


class TrainUDataset(SemiOrgan):
    """train_u-style samples over an explicit, possibly repeated, name list.

    Sample layout is the parent's (img_w, img_s, ignore_mask, cutmix_box), plus
    the aligned GT crop as a 5th element when with_gt=True. The image stream is
    BIT-IDENTICAL to the parent for the same RNG state: the GT crop is obtained
    by pre-rolling crop_3d's three randint draws and restoring numpy's RNG
    state before the parent runs (tests/test_u_gain.py asserts this)."""

    _USE_RAW_CACHE = False      # caching is per UNIQUE volume here

    def __init__(self, args, size, *, names, image_subdir, with_gt=False):
        if not names:
            raise ValueError('TrainUDataset needs a non-empty name list')
        self._sub = image_subdir
        self._with_gt = bool(with_gt)
        self._gt_by_name = {}
        self._raw_by_name = {}
        self._cache_enabled = False
        super().__init__('train_u', args, size)
        self.name_list = list(names)
        self._prepare_cache()

    # -- raw I/O -----------------------------------------------------------
    def _path(self, name):
        return os.path.join(self.dir, self._sub, f'{name}.h5')

    def _read(self, name):
        with h5py.File(self._path(name), 'r') as f:
            img = f['image'][:]
            gt = f['label'][:] if self._with_gt else None
        return img, gt

    def _prepare_cache(self):
        uniq = sorted(set(self.name_list))
        if self._with_gt and not _h5_has_label(self._path(uniq[0])):
            raise ValueError(
                f'--u_gt_diagnostic: {self._path(uniq[0])} has no "label" dataset '
                f'(FLARE/AMOS unlabeled_h5 are label-free; use --u_names_from '
                f'train_l_hidden / val, or Synapse whose unlabeled h5 carry labels)')
        total = sum(os.path.getsize(self._path(n)) for n in uniq)
        if _CACHE_BUDGET_BYTES > 0 and total <= _CACHE_BUDGET_BYTES:
            for n in uniq:
                img, gt = self._read(n)
                self._raw_by_name[n] = (img, np.zeros(img.shape, dtype=np.uint8))
                if gt is not None:
                    self._gt_by_name[n] = gt
            self._cache_enabled = True
            print(f'[TrainUDataset] preloaded {len(uniq)} unique volumes '
                  f'({total >> 20} MB) from {self._sub} into RAM')
        else:
            print(f'[TrainUDataset] {len(uniq)} unique volumes ({total >> 20} MB) '
                  f'exceed the cache budget: lazy reads from {self._sub}')

    def _raw(self, name):
        """(img, gt_or_None). Served from the per-unique-volume cache when the
        pool fits the budget; lazy pools re-read and never accumulate."""
        if self._cache_enabled and name in self._raw_by_name:
            return self._raw_by_name[name][0], self._gt_by_name.get(name)
        img, gt = self._read(name)
        if self._cache_enabled:
            self._raw_by_name[name] = (img, np.zeros(img.shape, dtype=np.uint8))
            if gt is not None:
                self._gt_by_name[name] = gt
        return img, gt

    def _load_raw(self, idx):
        img, _ = self._raw(self.name_list[idx])
        return img, np.zeros(img.shape, dtype=np.uint8)

    # -- sample ------------------------------------------------------------
    def __getitem__(self, idx):
        if not self._with_gt:
            return SemiOrgan.__getitem__(self, idx)     # exact parent path
        name = self.name_list[idx]
        img, gt_full = self._raw(name)
        state = np.random.get_state()
        try:
            # Same three randint draws the parent is about to make -> same crop.
            _, gt_crop, _ = crop_3d(img, gt_full, self.size, 254, crop_m=True)
        finally:
            np.random.set_state(state)
        sample = SemiOrgan.__getitem__(self, idx)
        gt_crop = np.ascontiguousarray(gt_crop).astype(np.int16)
        gt_crop[gt_crop == 254] = 255                     # padding -> ignore
        return (*sample, torch.from_numpy(gt_crop).long())


def u_diag_collate_fn(batch):
    """mix_collate_fn for 2-tuple labelled samples and 5-tuple unlabelled ones
    (img_w, img_s, ignore, box, gt). Returns (labelled, (img_w, img_s, ignore,
    box, gt))."""
    labeled_batch, unlabeled_batch, gt_batch = [], [], []
    for sample in batch:
        if len(sample) == 2:
            labeled_batch.append(sample)
        elif len(sample) == 5:
            unlabeled_batch.append(sample[:4])
            gt_batch.append(sample[4])
        else:
            raise ValueError(f'Unknown sample length: {len(sample)} '
                             f'(expected 2, or 5 with --u_gt_diagnostic)')
    unlabeled = (*default_collate(unlabeled_batch), default_collate(gt_batch))
    return default_collate(labeled_batch), unlabeled


def pool_subset(names, pool_size, pool_sample='first', pool_seed=0):
    """The k unique volumes of a pool. 'first' (every arm before SGDyna): the
    first k of the list; the real train_u list is SORTED (Case_00001 ...), so a
    prefix may carry a source or order bias. 'random': a case-level sample
    without replacement drawn with numpy RandomState(pool_seed), fixed once."""
    k = min(int(pool_size), len(names))
    if pool_sample == 'random':
        pick = sorted(np.random.RandomState(int(pool_seed)).choice(len(names), k, replace=False))
        return [names[int(i)] for i in pick]
    if pool_sample != 'first':
        raise ValueError(f'unknown u_pool_sample {pool_sample!r}')
    return list(names[:k])


def resolve_u_pool(args, names_from='train_u', image_subdir=None, pool_size=0,
                   pool_sample='first', pool_seed=0):
    """-> (names or None, image_subdir). None means "the parent default"
    (train_u.txt[:num] from unlabeled_h5). Any other pool is cycled to the
    default split length so every arm has the same iterations per epoch."""
    base = args.base_dir
    default = read_split(base, 'train_u')
    n_default = len(default[:int(args.num)]) if args.num is not None else len(default)
    if names_from == 'train_u':
        names = default[:n_default]
        sub = 'unlabeled_h5'
    else:
        labelled = read_split(base, 'train_l')
        if names_from == 'train_l':
            if args.labelnum is None:
                raise ValueError('u_names_from=train_l needs --labelnum')
            src = labelled[:int(args.labelnum)]
        elif names_from == 'train_l_hidden':
            if args.labelnum is None:
                raise ValueError('u_names_from=train_l_hidden needs --labelnum')
            src = labelled[int(args.labelnum):]
        elif names_from == 'val':
            src = read_split(base, 'val')
        elif os.path.isfile(names_from):
            with open(names_from, 'r') as f:
                src = [line.strip() for line in f if line.strip()]
        else:
            raise ValueError(
                f'u_names_from={names_from!r}: expected one of {U_NAMES_FROM} '
                f'or a text file of case names')
        if not src:
            raise ValueError(f'u_names_from={names_from!r} yields no volumes '
                             f'(labelnum={args.labelnum})')
        names, sub = list(src), 'labeled_h5'
    if int(pool_size) > 0:
        names = pool_subset(names, pool_size, pool_sample, pool_seed)
    if names_from != 'train_u' or int(pool_size) > 0:
        names = [names[i % len(names)] for i in range(n_default)]
    return names, (image_subdir or sub)


def build_train_u(args, size, *, names_from='train_u', image_subdir=None,
                  pool_size=0, with_gt=False, pool_sample='first', pool_seed=0):
    """Factory used by train_core when any U-data knob is set."""
    names, sub = resolve_u_pool(args, names_from, image_subdir, pool_size, pool_sample,
                                pool_seed)
    return TrainUDataset(args, size, names=names, image_subdir=sub, with_gt=with_gt)


class _NoPreloadVal(SemiOrgan):
    _USE_RAW_CACHE = False


def build_train_eval_loader(args, size, max_cases):
    """Evaluation-style (full volume, sliding window) loader over the FIRST
    `max_cases` LABELLED TRAINING cases: same anatomy the model is supervised
    on, so (train Dice - val Dice) is the generalisation gap. Returns
    (loader, names)."""
    ds = _NoPreloadVal('val', args, size)
    names = read_split(args.base_dir, 'train_l')
    if args.labelnum is not None:
        names = names[:int(args.labelnum)]
    names = names[:int(max_cases)]
    if not names:
        raise ValueError('train-eval loader: no labelled training cases')
    ds.name_list = names
    ds._cache = None
    loader = DataLoader(ds, batch_size=1, pin_memory=True, num_workers=2,
                        drop_last=False)
    return loader, names

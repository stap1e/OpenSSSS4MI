import itertools, torch
import numpy as np
from torch.utils.data.sampler import Sampler
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.dataloader import default_collate
from torch.utils.data import Dataset
import h5py, os, math, random
from pathlib import Path
from copy import deepcopy
from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms

try:
    from datasets_ours.transform_3d import *
except ModuleNotFoundError:
    from utils.transform_3d import *
from utils.transform_3d import (
    BrightnessMultiplicativeTransformsVectorized,
    ContrastAugmentationTransformsVectorized,
    GammaTransformsVectorized,
)

class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices"""
    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch)
            in zip(grouper(primary_iter, self.primary_batch_size),
                   grouper(secondary_iter, self.secondary_batch_size))
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size

def iterate_once(iterable):
    return np.random.permutation(iterable)

def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())

def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    args = [iter(iterable)] * n
    return zip(*args)

# 用于解决 ConcatDataset 中 labeled(len=2) 和 unlabeled(len=3/4 或 dict) 返回结构不一样的问题
def mix_collate_fn(batch):
    labeled_batch = []
    unlabeled_batch = []
    
    for sample in batch:
        if isinstance(sample, dict):
            # SemiOrgan(gpu_augmentations=True) returns a dict for train_u so it
            # is unambiguously separated from 2-tuple labeled samples.
            unlabeled_batch.append(sample)
        elif len(sample) == 2:  # train_l 返回 (img, mask)
            labeled_batch.append(sample)
        elif len(sample) == 3:
            # FreeMatch omits the unused CutMix box. Other methods retain the
            # existing four-tensor unlabeled sample contract by default.
            unlabeled_batch.append(sample)
        elif len(sample) == 4: # train_u 返回 (img_w, img_s, ignore, box)
            unlabeled_batch.append(sample)
        else:
            raise ValueError(f"Unknown sample length: {len(sample)}")
            
    # 分别进行 collate
    return default_collate(labeled_batch), default_collate(unlabeled_batch)



class Flare_fixmatch_Dataset_effi(Dataset):
    """ Flare2022 Dataset with cutmix """
    def __init__(self, mode, args, size):
        self.dir = args.base_dir
        self.size = size
        self.mode = mode
        if mode == 'val_test':
            self.path = self.dir + f'/val.txt'
        else:
            self.path = self.dir + f'/{mode}.txt' 
        with open(self.path, 'r') as f:
            self.name_list = f.readlines()
        self.name_list = [item.replace('\n', '') for item in self.name_list]
        
        if mode == 'train_u' and args.num is not None:
            self.name_list = self.name_list[:args.num]
        
        if mode == 'train_l' and args.labelnum is not None:
            self.name_list = self.name_list[:args.labelnum]
        
        print(f"{mode} data number is: {len(self.name_list)}")

    def __getitem__(self, idx):
        id = self.name_list[idx]
        if self.mode.split('_')[0] == 'train':
            if self.mode == 'train_u':
                flag = 'unlabeled'
            elif self.mode == 'train_l':
                flag = 'labeled'
            else:
                raise ValueError(f"self.mode: {self.mode} is error, must among 'train_l', 'train_u' or 'val'")
            
            h5f = h5py.File(self.dir + f"/{flag}_h5/{id}.h5", 'r')
            img = h5f['image'][:]
            
            if self.mode == 'train_l':
                mask = h5f['label'][:]
            elif self.mode == 'train_u':
                mask = np.zeros((img.shape[0], img.shape[1], img.shape[2]), dtype=np.uint8)
            
            h5f.close()
            ignore_value = 254 if self.mode == 'train_u' else 255
            img, mask = crop_3d(img, mask, self.size, ignore_value)
            
            if self.mode == 'train_l':
                return normalize_3d_new(img, mask)             
             
            img_w, img_s = deepcopy(img), deepcopy(img)

            img_s = BrightnessMultiplicativeTransforms(img_s, 0.5, (0.5, 1.5))
            img_s = ContrastAugmentationTransforms(img_s, 0.5, (0.5, 1.5))
            img_s = GammaTransforms(img_s, 0.5, (0.5, 1.5), retain_stats=True, invert_image=False)
            
            cutmix_box = obtain_cutmix_box_3d(img_s)
            
            ignore_mask = np.zeros((mask.shape[0], mask.shape[1], mask.shape[2]), dtype=np.uint8)
            img_s, ignore_mask = normalize_3d_new(img_s, ignore_mask)
            
            mask = torch.from_numpy(np.array(mask)).long()
            ignore_mask[mask == 254] = 255
            
            return normalize_3d_new(img_w), img_s, ignore_mask, cutmix_box
    
        if self.mode == 'val':
            h5f = h5py.File(self.dir + f"/labeled_h5/{id}.h5", 'r')
            img, mask = h5f['image'][:], h5f['label'][:]
            img, mask = normalize_3d_new(img, mask)   
            return img, mask
        
        if self.mode == 'val_test':
            h5f = h5py.File(self.dir + f"/labeled_h5/{id}.h5", 'r')
            img, mask = h5f['image'][:], h5f['label'][:]
            ignore_value = 255
            img, mask = crop_3d(img, mask, self.size, ignore_value)
            img, mask = normalize_3d_new(img, mask)
            return img, mask
    
    def __len__(self):
        return len(self.name_list)

# Byte-budget for SemiOrgan RAM preloading (env-overridable, 0 disables).
_CACHE_BUDGET_BYTES = int(os.environ.get('SEMIORGAN_CACHE_GB', '16')) * (1 << 30)


def _plan_crop_3d(shape, size):
    """Compute random 3D crop coordinates matching ``crop_3d`` padding semantics.

    Returns ``(src_slices, dst_slices, has_pad_in_crop)`` so callers can read
    only the intersecting hyperslab from disk (HDF5) or slice directly from a
    cached array without padding the full 3D volume.
    """
    src_slices = []
    dst_slices = []
    has_pad_in_crop = False
    for orig_s, target_s in zip(shape, size):
        pad = ((target_s - orig_s) // 2 + 1) if orig_s <= target_s else 0
        padded_s = orig_s + 2 * pad
        start = np.random.randint(0, padded_s - target_s)
        src_start = max(0, start - pad)
        src_end = min(orig_s, start + target_s - pad)
        dst_start = max(0, pad - start)
        dst_end = dst_start + (src_end - src_start)
        if dst_start != 0 or dst_end != target_s:
            has_pad_in_crop = True
        src_slices.append(slice(src_start, src_end))
        dst_slices.append(slice(dst_start, dst_end))
    return tuple(src_slices), tuple(dst_slices), has_pad_in_crop


def _slice_with_pad(source, src_slices, dst_slices, size, has_pad, pad_value, out_dtype=None):
    """Extract ``src_slices`` from a NumPy array or HDF5 dataset into ``size``."""
    chunk = source[src_slices]
    if not has_pad:
        if out_dtype is not None and chunk.dtype != out_dtype:
            return np.asarray(chunk, dtype=out_dtype)
        return chunk
    dtype = out_dtype if out_dtype is not None else chunk.dtype
    out = np.full(size, pad_value, dtype=dtype)
    out[dst_slices] = chunk
    return out


class SemiOrgan(Dataset):
    """
    半监督器官分割数据集，通过预生成的 txt 文件固定划分。

    数据目录：
        base_dir/
        ├── labeled_h5/
        ├── unlabeled_h5/
        ├── train_l.txt
        ├── val.txt
        ├── test.txt
        └── train_u.txt

    支持 mode：train_l, train_u, val, test, val_test
    """

    MODES = {"train_l", "train_u", "val", "test", "val_test"}

    # Subclasses that bypass _load_raw/__getitem__ I/O should set this False
    # to skip the pointless preload done by __init__ below.
    _USE_RAW_CACHE = True

    def __init__(
        self,
        mode,
        args,
        size,
        return_cutmix_box=True,
        vectorized_augmentations=False,
        gpu_augmentations=False,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported mode={mode!r}; expected one of {sorted(self.MODES)}")

        self.mode = mode
        self.size = tuple(size)
        self.dir = args.base_dir
        self.return_cutmix_box = bool(return_cutmix_box)
        self.vectorized_augmentations = bool(vectorized_augmentations)
        self.gpu_augmentations = bool(gpu_augmentations)

        if mode in {"test", "val_test"}:
            txt_path = os.path.join(self.dir, "test.txt")
        else:
            txt_path = os.path.join(self.dir, f"{mode}.txt")

        with open(txt_path, "r") as f:
            self.name_list = [line.strip() for line in f if line.strip()]

        if mode == "train_u" and args.num is not None:
            self.name_list = self.name_list[:args.num]

        if mode == "train_l" and args.labelnum is not None:
            self.name_list = self.name_list[:args.labelnum]

        print(f"[SemiOrgan] mode={mode}, number={len(self.name_list)}")

        # Preload the whole split into RAM when its h5 files fit the budget
        # (built once here in the main process; DataLoader workers share the
        # arrays via copy-on-write fork). Oversized splits keep lazy hyperslab reads.
        self._cache = None
        sub = 'unlabeled_h5' if mode == 'train_u' else 'labeled_h5'
        paths = [os.path.join(self.dir, sub, f'{n}.h5') for n in self.name_list]
        if self._USE_RAW_CACHE and _CACHE_BUDGET_BYTES > 0 \
                and all(os.path.exists(p) for p in paths) \
                and sum(os.path.getsize(p) for p in paths) <= _CACHE_BUDGET_BYTES:
            self._cache = [self._load_raw(i) for i in range(len(self.name_list))]
            print(f"[SemiOrgan] mode={mode}: preloaded {len(paths)} volumes "
                  f"({sum(os.path.getsize(p) for p in paths) >> 20} MB) into RAM")

    def _h5_path(self, idx):
        case_id = self.name_list[idx]
        sub = 'unlabeled_h5' if self.mode == 'train_u' else 'labeled_h5'
        return os.path.join(self.dir, sub, f'{case_id}.h5')

    def _load_raw(self, idx):
        h5_path = self._h5_path(idx)
        with h5py.File(h5_path, 'r') as h5f:
            img = h5f['image'][:]
            mask = None if self.mode == 'train_u' else h5f['label'][:]
        return img, mask

    def _load_cropped_train_sample(self, idx, ignore_value):
        """Return cropped ``(img, mask_or_ignore_mask)`` using hyperslab I/O when uncached."""
        if self._cache is not None:
            raw_img, raw_mask = self._cache[idx]
            src_slices, dst_slices, has_pad = _plan_crop_3d(raw_img.shape, self.size)
            img = _slice_with_pad(raw_img, src_slices, dst_slices, self.size, has_pad, 0, out_dtype=np.float32)
            if self.mode == 'train_u':
                ignore_mask = self._build_ignore_mask(dst_slices, has_pad)
                return img, ignore_mask
            mask = _slice_with_pad(raw_mask, src_slices, dst_slices, self.size, has_pad, ignore_value)
            return img, mask

        h5_path = self._h5_path(idx)
        with h5py.File(h5_path, 'r') as h5f:
            img_ds = h5f['image']
            src_slices, dst_slices, has_pad = _plan_crop_3d(img_ds.shape, self.size)
            img = _slice_with_pad(img_ds, src_slices, dst_slices, self.size, has_pad, 0, out_dtype=np.float32)
            if self.mode == 'train_u':
                ignore_mask = self._build_ignore_mask(dst_slices, has_pad)
                return img, ignore_mask
            mask = _slice_with_pad(h5f['label'], src_slices, dst_slices, self.size, has_pad, ignore_value)
            return img, mask

    def _build_ignore_mask(self, dst_slices, has_pad):
        if not has_pad:
            return np.zeros(self.size, dtype=np.uint8)
        ignore_mask = np.full(self.size, 255, dtype=np.uint8)
        ignore_mask[dst_slices] = 0
        return ignore_mask

    def __getitem__(self, idx):
        if self.mode == 'train_l':
            img, mask = self._load_cropped_train_sample(idx, ignore_value=255)
            return normalize_3d_new(img, mask)

        if self.mode == 'train_u':
            img, ignore_mask_np = self._load_cropped_train_sample(idx, ignore_value=254)
            img_w_tensor = normalize_3d_new(img)

            if self.gpu_augmentations:
                ignore_mask_tensor = torch.from_numpy(np.ascontiguousarray(ignore_mask_np))
                sample = {
                    'img_w': img_w_tensor,
                    'ignore_mask': ignore_mask_tensor,
                }
                if self.return_cutmix_box:
                    sample['cutmix_box'] = obtain_cutmix_box_3d(img)
                return sample

            # CPU strong-augmentation path (vectorized by default).
            # Both brightness implementations start by copying their input, so
            # passing ``img`` directly avoids an otherwise redundant full-volume copy.
            if self.vectorized_augmentations:
                img_s = BrightnessMultiplicativeTransformsVectorized(
                    img, 0.5, (0.5, 1.5)
                )
                img_s = ContrastAugmentationTransformsVectorized(
                    img_s, 0.5, (0.5, 1.5)
                )
                img_s = GammaTransformsVectorized(
                    img_s,
                    0.5,
                    (0.5, 1.5),
                    retain_stats=True,
                    invert_image=False,
                )
            else:
                img_s = BrightnessMultiplicativeTransforms(
                    img, 0.5, (0.5, 1.5)
                )
                img_s = ContrastAugmentationTransforms(
                    img_s, 0.5, (0.5, 1.5)
                )
                img_s = GammaTransforms(
                    img_s,
                    0.5,
                    (0.5, 1.5),
                    retain_stats=True,
                    invert_image=False,
                )
            img_s = BCSICoarseDropout3D(img_s, max_holes=15, min_holes=5, p=0.7)

            cutmix_box = None
            if self.return_cutmix_box:
                cutmix_box = obtain_cutmix_box_3d(img_s)

            img_s_tensor, ignore_mask_tensor = normalize_3d_new(img_s, ignore_mask_np)
            sample = (img_w_tensor, img_s_tensor, ignore_mask_tensor)
            if self.return_cutmix_box:
                return (*sample, cutmix_box)
            return sample

        if self.mode == 'val':
            img, mask = self._cache[idx] if self._cache is not None else self._load_raw(idx)
            return normalize_3d_new(img, mask)

        # test / val_test
        img, mask = self._load_cropped_train_sample(idx, ignore_value=255)
        return normalize_3d_new(img, mask)

    def __len__(self):
        return len(self.name_list)


class BCSI_dataset(SemiOrgan):
    """SemiOrgan data layout with the augmentation contract used by BCSI.

    Training samples from both streams have the same nested dictionary shape so
    PyTorch's default collate function can merge them into one BCSI batch.  The
    weak and strong views share one geometric transform; only the strong view
    receives the BCSI intensity augmentations.
    """

    _USE_RAW_CACHE = False

    def __init__(self, mode, args, size):
        super().__init__(mode, args, size)
        self._use_rot_flip = getattr(args, "dataset", None) != "/Pancreas"

    @staticmethod
    def _random_rot_flip(image, label):
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        label = np.rot90(label, k)

        axis = np.random.randint(0, 2)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis).copy()
        return image, label

    def _random_crop(self, image, label):
        output_size = self.size
        if any(label.shape[i] <= output_size[i] for i in range(3)):
            padding = [
                max((output_size[i] - label.shape[i]) // 2 + 3, 0)
                for i in range(3)
            ]
            pad_width = [(pad, pad) for pad in padding]
            image = np.pad(
                image, pad_width, mode="constant", constant_values=0
            )
            label = np.pad(
                label, pad_width, mode="constant", constant_values=0
            )

        starts = [
            np.random.randint(0, image.shape[i] - output_size[i])
            for i in range(3)
        ]
        crop = tuple(
            slice(start, start + output_size[i])
            for i, start in enumerate(starts)
        )
        return image[crop], label[crop]

    @staticmethod
    def _random_brightness_contrast(image):
        image = np.nan_to_num(
            image.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        alpha = 1.0 + np.random.uniform(-0.5, 0.5)
        beta = np.random.uniform(-0.5, 0.5)

        if np.random.uniform() < 0.8:
            img_min, img_max = image.min(), image.max()
            value_range = img_max - img_min
            if not np.isfinite(value_range) or value_range < 1e-6:
                return image.astype(np.float32)

            image_norm = (image - img_min) / (value_range + 1e-6)
            image_norm = image_norm * alpha + beta * image_norm.mean()
            image_norm = np.clip(image_norm, 0.0, 1.0)
            image = image_norm * value_range + img_min

        return np.nan_to_num(
            image, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)

    @staticmethod
    def _random_gaussian_noise(image):
        image = np.nan_to_num(
            image.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        sigma = np.random.uniform(0.1, 1.0)

        if np.random.uniform() < 0.2:
            noise = sigma * np.random.randn(*image.shape)
            image = image + np.clip(noise, -2 * sigma, 2 * sigma)

        return np.nan_to_num(
            image, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)

    @staticmethod
    def _to_image_tensor(image):
        image = np.asarray(image, dtype=np.float32)
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(image[None]).float()

    def __getitem__(self, idx):
        if self.mode not in {"train_l", "train_u"}:
            return super().__getitem__(idx)

        case_id = self.name_list[idx]
        data_dir = "labeled_h5" if self.mode == "train_l" else "unlabeled_h5"
        h5_path = os.path.join(self.dir, data_dir, f"{case_id}.h5")
        with h5py.File(h5_path, "r") as h5_file:
            image = h5_file["image"][:]
            if self.mode == "train_l":
                label = h5_file["label"][:]
            else:
                label = np.zeros_like(image, dtype=np.uint8)

        if self._use_rot_flip:
            image, label = self._random_rot_flip(image, label)
        image_weak, label = self._random_crop(image, label)

        image_strong = self._random_brightness_contrast(image_weak.copy())
        image_strong = self._random_gaussian_noise(image_strong)

        label_tensor = torch.from_numpy(
            np.asarray(label, dtype=np.uint8)
        ).long()
        sample_weak = {
            "image": self._to_image_tensor(image_weak),
            "label": label_tensor,
        }
        sample_strong = {
            "image": self._to_image_tensor(image_strong),
            "label": label_tensor,
        }
        return {"weak_aug": sample_weak, "strong_aug": sample_strong}


class SemiDataset(Dataset):
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name = name
        self.root = root
        self.mode = mode
        self.size = size

        if mode == 'train_l' or mode == 'train_u':
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()
            if mode == 'train_l' and nsample is not None:
                self.ids *= math.ceil(nsample / len(self.ids))
                self.ids = self.ids[:nsample]
        else:
            with open(os.path.join(root, '..', 'splits', name, 'val.txt'), 'r') as f:
                self.ids = f.read().splitlines()

    def __getitem__(self, item):
        id = self.ids[item].strip()

        if self.mode == 'train_l':
            img = Image.open(os.path.join(self.root, 'labeled', id + '.jpg')).convert('RGB')
            mask = Image.fromarray(np.array(Image.open(os.path.join(self.root, 'SegmentationClass', id + '.png'))))
        elif self.mode == 'train_u':
            img = Image.open(os.path.join(self.root, 'unlabeled', id + '.jpg')).convert('RGB')
            mask_path = os.path.join(self.root, 'SegmentationClass', id + '.png')
            if os.path.exists(mask_path):
                mask = Image.fromarray(np.array(Image.open(mask_path)))
            else:
                mask = Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))
        else:
            img = Image.open(os.path.join(self.root, 'val', id + '.jpg')).convert('RGB')
            mask = Image.fromarray(np.array(Image.open(os.path.join(self.root, 'SegmentationClass', id + '.png'))))

        if self.mode == 'val':
            img, mask = _normalize_2d(img, mask)
            return img, mask, id

        img, mask = _resize_2d(img, mask, (0.5, 2.0))
        ignore_value = 254 if self.mode == 'train_u' else 255
        img, mask = _crop_2d(img, mask, self.size, ignore_value)
        img, mask = _hflip_2d(img, mask, p=0.5)

        if self.mode == 'train_l':
            return _normalize_2d(img, mask)

        img_w, img_s1, img_s2 = deepcopy(img), deepcopy(img), deepcopy(img)

        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = _blur_2d(img_s1, p=0.5)
        cutmix_box1 = _obtain_cutmix_box_2d(img_s1.size[0], p=0.5)

        if random.random() < 0.8:
            img_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s2)
        img_s2 = transforms.RandomGrayscale(p=0.2)(img_s2)
        img_s2 = _blur_2d(img_s2, p=0.5)
        cutmix_box2 = _obtain_cutmix_box_2d(img_s2.size[0], p=0.5)

        ignore_mask = Image.fromarray(np.zeros((mask.size[1], mask.size[0])))

        img_s1, ignore_mask = _normalize_2d(img_s1, ignore_mask)
        img_s2 = _normalize_2d(img_s2)

        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 254] = 255

        return _normalize_2d(img_w), img_s1, img_s2, ignore_mask, cutmix_box1, cutmix_box2

    def __len__(self):
        return len(self.ids)


class SemiOrgan_test(Dataset):
    """
    FLARE22 半监督器官分割数据集。

    数据目录保持不变：
        base_dir/
        ├── labeled_h5/
        │   ├── FLARE22_Tr_0001_0000.h5
        │   └── ...
        ├── unlabeled_h5/
        │   └── ...
        ├── test_labels/
        │   ├── FLARE22_Tr_0001.nii.gz
        │   └── ...
        └── train_u.txt              # 可选；若存在则优先使用

    划分规则：
        1. 扫描 labeled_h5 中的全部病例。
        2. 根据 test_labels 中的文件名固定测试集，默认检查测试集为 20 例。
        3. 从测试集以外的病例中，用固定 split_seed 随机选择 labelnum 例作为 train_l。
        4. 剩余病例全部作为 val。
           例如总计 100 例、固定 test=20、labelnum=5：
               train_l=5, val=75, test=20。
        5. train_u 继续读取原有 unlabeled_h5，不改变无标签数据路径。

    支持 mode：
        train_l : 少量有标签训练数据
        train_u : 原有无标签训练数据
        val     : 非测试、且未被选为 train_l 的有标签数据
        test    : test_labels 指定的固定测试数据
        val_test: test 的兼容别名，保持旧训练代码可用
    """

    MODES = {"train_l", "train_u", "val", "test", "val_test"}

    def __init__(self, mode, args, size):
        super().__init__()

        if mode not in self.MODES:
            raise ValueError(
                f"Unsupported mode={mode!r}; expected one of {sorted(self.MODES)}"
            )

        self.mode = mode
        self.size = size
        self.dir = Path(args.base_dir)

        self.labeled_h5_dir = self.dir / "labeled_h5"
        self.unlabeled_h5_dir = self.dir / "unlabeled_h5"
        self.test_label_dir = self.dir / "test_labels"

        # 数据划分种子独立于训练随机种子，避免不同实验 seed 改变数据划分。
        self.split_seed = int(getattr(args, "seed", 2026))
        self.labelnum = int(getattr(args, "labelnum", 5))
        self.expected_test_num = int(getattr(args, "test_num", 20))
        self.num_unlabeled = getattr(args, "num", None)

        split = self._build_labeled_split()
        self.train_l_ids = split["train_l"]
        self.val_ids = split["val"]
        self.test_ids = split["test"]

        if self.mode == "train_l":
            self.name_list = self.train_l_ids
            self.data_dir = self.labeled_h5_dir
        elif self.mode == "val":
            self.name_list = self.val_ids
            self.data_dir = self.labeled_h5_dir
        elif self.mode in {"test", "val_test"}:
            self.name_list = self.test_ids
            self.data_dir = self.labeled_h5_dir
        else:
            self.name_list = self._load_unlabeled_ids()
            self.data_dir = self.unlabeled_h5_dir

        print(
            f"[SemiOrgan] mode={self.mode}, number={len(self.name_list)}, "
            f"split_seed={self.split_seed}, labelnum={self.labelnum}"
        )

        if self.mode != "train_u":
            print(
                "[SemiOrgan split] "
                f"train_l={len(self.train_l_ids)}, "
                f"val={len(self.val_ids)}, "
                f"test={len(self.test_ids)}"
            )

    @staticmethod
    def _case_key(filename):
        """
        将以下文件统一映射为同一个病例键：
            FLARE22_Tr_0001_0000.h5 -> FLARE22_Tr_0001
            FLARE22_Tr_0001.nii.gz  -> FLARE22_Tr_0001
        """
        name = Path(filename).name

        for suffix in (".nii.gz", ".nii", ".h5"):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break

        if name.endswith("_0000"):
            name = name[:-5]

        return name

    @staticmethod
    def _strip_h5_suffix(name):
        name = Path(name.strip()).name
        return name[:-3] if name.endswith(".h5") else name

    def _build_labeled_split(self):
        if not self.labeled_h5_dir.is_dir():
            raise FileNotFoundError(
                f"labeled_h5 directory does not exist: {self.labeled_h5_dir}"
            )
        if not self.test_label_dir.is_dir():
            raise FileNotFoundError(
                f"test_labels directory does not exist: {self.test_label_dir}"
            )

        all_h5_ids = sorted(path.stem for path in self.labeled_h5_dir.glob("*.h5"))
        if not all_h5_ids:
            raise RuntimeError(f"No .h5 files found in {self.labeled_h5_dir}")

        test_label_files = sorted(
            path
            for path in self.test_label_dir.iterdir()
            if path.is_file()
            and (path.name.endswith(".nii.gz") or path.name.endswith(".nii"))
        )
        if not test_label_files:
            raise RuntimeError(
                f"No .nii/.nii.gz test labels found in {self.test_label_dir}"
            )

        test_keys = {self._case_key(path.name) for path in test_label_files}
        h5_key_to_id = {self._case_key(h5_id): h5_id for h5_id in all_h5_ids}

        missing_test_h5 = sorted(test_keys - set(h5_key_to_id))
        if missing_test_h5:
            raise RuntimeError(
                "The following test cases exist in test_labels but have no "
                f"matching H5 file in labeled_h5: {missing_test_h5}"
            )

        test_ids = sorted(h5_key_to_id[key] for key in test_keys)

        if self.expected_test_num > 0 and len(test_ids) != self.expected_test_num:
            raise RuntimeError(
                f"Expected {self.expected_test_num} test cases, "
                f"but matched {len(test_ids)} from {self.test_label_dir}. "
                "Set args.test_num to the actual number if this is intentional."
            )

        test_id_set = set(test_ids)
        non_test_ids = sorted(h5_id for h5_id in all_h5_ids if h5_id not in test_id_set)

        if not 0 < self.labelnum < len(non_test_ids):
            raise ValueError(
                f"labelnum must satisfy 0 < labelnum < {len(non_test_ids)}, "
                f"but got {self.labelnum}"
            )

        # 先排序，再用 NumPy Generator 做固定种子置换；
        # 因此只要数据文件集合不变，每次划分完全一致。
        rng = np.random.default_rng(self.split_seed)
        permutation = rng.permutation(len(non_test_ids))

        train_indices = permutation[: self.labelnum]
        val_indices = permutation[self.labelnum :]

        train_l_ids = sorted(non_test_ids[index] for index in train_indices)
        val_ids = sorted(non_test_ids[index] for index in val_indices)

        # 防止测试泄漏和重复划分。
        assert set(train_l_ids).isdisjoint(val_ids)
        assert set(train_l_ids).isdisjoint(test_ids)
        assert set(val_ids).isdisjoint(test_ids)
        assert len(train_l_ids) + len(val_ids) + len(test_ids) == len(all_h5_ids)

        return {
            "train_l": train_l_ids,
            "val": val_ids,
            "test": test_ids,
        }

    def _load_unlabeled_ids(self):
        """
        优先沿用 train_u.txt；若文件不存在，则直接扫描 unlabeled_h5。
        """
        train_u_txt = self.dir / "train_u.txt"

        if train_u_txt.is_file():
            with train_u_txt.open("r", encoding="utf-8") as file:
                unlabeled_ids = [
                    self._strip_h5_suffix(line)
                    for line in file
                    if line.strip()
                ]
        else:
            if not self.unlabeled_h5_dir.is_dir():
                raise FileNotFoundError(
                    "Neither train_u.txt nor unlabeled_h5 directory is available: "
                    f"{train_u_txt}, {self.unlabeled_h5_dir}"
                )
            unlabeled_ids = sorted(
                path.stem for path in self.unlabeled_h5_dir.glob("*.h5")
            )

        if not unlabeled_ids:
            raise RuntimeError("No unlabeled cases were found.")

        missing_files = [
            case_id
            for case_id in unlabeled_ids
            if not (self.unlabeled_h5_dir / f"{case_id}.h5").is_file()
        ]
        if missing_files:
            preview = missing_files[:10]
            raise FileNotFoundError(
                f"{len(missing_files)} IDs in train_u.txt have no matching H5 file. "
                f"First missing IDs: {preview}"
            )

        # 保持原类行为：args.num 仅截取前 num 个无标签样本。
        if self.num_unlabeled is not None:
            num_unlabeled = int(self.num_unlabeled)
            if num_unlabeled <= 0:
                raise ValueError(
                    f"args.num must be positive or None, got {num_unlabeled}"
                )
            unlabeled_ids = unlabeled_ids[:num_unlabeled]

        return unlabeled_ids

    @staticmethod
    def _read_h5(h5_path, with_label):
        with h5py.File(h5_path, "r") as h5_file:
            image = h5_file["image"][:]
            label = h5_file["label"][:] if with_label else None
        return image, label

    def __getitem__(self, idx):
        case_id = self.name_list[idx]
        h5_path = self.data_dir / f"{case_id}.h5"

        if self.mode == "train_l":
            img, mask = self._read_h5(h5_path, with_label=True)
            img, mask = crop_3d(img, mask, self.size, ignore_value=255)
            return normalize_3d_new(img, mask)

        if self.mode == "train_u":
            img, _ = self._read_h5(h5_path, with_label=False)

            # 与原 Flare_fixmatch_Dataset_effi 保持一致。
            mask = np.zeros(img.shape, dtype=np.uint8)
            img, mask = crop_3d(img, mask, self.size, ignore_value=254)

            img_w = deepcopy(img)
            img_s = deepcopy(img)

            img_s = BrightnessMultiplicativeTransforms(
                img_s, 0.5, (0.5, 1.5)
            )
            img_s = ContrastAugmentationTransforms(
                img_s, 0.5, (0.5, 1.5)
            )
            img_s = GammaTransforms(
                img_s,
                0.5,
                (0.5, 1.5),
                retain_stats=True,
                invert_image=False,
            )

            cutmix_box = obtain_cutmix_box_3d(img_s)

            ignore_mask = np.zeros(mask.shape, dtype=np.uint8)
            img_s, ignore_mask = normalize_3d_new(img_s, ignore_mask)

            mask_tensor = torch.from_numpy(np.asarray(mask)).long()
            ignore_mask[mask_tensor == 254] = 255

            return (
                normalize_3d_new(img_w),
                img_s,
                ignore_mask,
                cutmix_box,
            )

        if self.mode == "val":
            img, mask = self._read_h5(h5_path, with_label=True)
            return normalize_3d_new(img, mask)

        # test 和 val_test 保持旧类 val_test 的裁剪评估逻辑。
        img, mask = self._read_h5(h5_path, with_label=True)
        img, mask = crop_3d(img, mask, self.size, ignore_value=255)
        return normalize_3d_new(img, mask)

    def __len__(self):
        return len(self.name_list)

    def get_split_ids(self):
        """
        返回当前固定划分，便于写日志或保存到实验目录。
        """
        return {
            "train_l": list(self.train_l_ids),
            "val": list(self.val_ids),
            "test": list(self.test_ids),
        }


import numpy as np
import random
import torch
try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
from PIL import Image
from scipy.ndimage import gaussian_filter, rotate, zoom
try:
    from torchvision import transforms
except ModuleNotFoundError:
    transforms = None
from typing import Tuple, Union, Callable


def flip_3d(img, mask):
    """img, mask : 3d numpy array or tensor
    """
    p = np.random.randint(3)
    if p == 0:
        img_f, mask_f = img[::-1, :, :], mask[::-1, :, :]
    elif p == 1:
        img_f, mask_f = img[:, ::-1, :], mask[:, ::-1, :]
    elif p == 2:
        img_f, mask_f = img[:, :, ::-1], mask[:, :, ::-1]
    
    return img_f, mask_f

def extract_minority_mask_crop(label_crop, num_classes_list, crop_size):
    minority_mask = np.isin(label_crop, num_classes_list)
    coords = np.where(minority_mask)
    if coords[0].size == 0:
        # 如果没有少数类，则在整个图像范围内进行随机裁切作为回退策略
        d, h, w = label_crop.shape
        min_crop1 = np.random.randint(0, d - crop_size[0] + 1)
        min_crop2 = np.random.randint(0, h - crop_size[1] + 1)
        min_crop3 = np.random.randint(0, w - crop_size[2] + 1)
        
        max_crop1 = min_crop1 + crop_size[0]
        max_crop2 = min_crop2 + crop_size[1]
        max_crop3 = min_crop3 + crop_size[2]
        
        return (slice(min_crop1, max_crop1), slice(min_crop2, max_crop2), slice(min_crop3, max_crop3))
    
    min_bottom1, max_bottom1 = label_crop.shape[0], 0
    min_bottom2, max_bottom2 = label_crop.shape[1], 0
    min_bottom3, max_bottom3 = label_crop.shape[2], 0
    for cls in num_classes_list:
        if cls not in np.unique(label_crop).tolist():
            continue
        # 这里可以添加提取少数类掩码的逻辑
        cls_mask1 = np.unique(np.where(label_crop==cls)[0])
        cls_mask2 = np.unique(np.where(label_crop==cls)[1])
        cls_mask3 = np.unique(np.where(label_crop==cls)[2])
        min_bottom1, max_bottom1 = min(cls_mask1.min(), min_bottom1), max(cls_mask1.max(), max_bottom1)
        min_bottom2, max_bottom2 = min(cls_mask2.min(), min_bottom2), max(cls_mask2.max(), max_bottom2)
        min_bottom3, max_bottom3 = min(cls_mask3.min(), min_bottom3), max(cls_mask3.max(), max_bottom3)
    if (max_bottom1 - min_bottom1) >= crop_size[0]:
        min_b1 = max_bottom1 - crop_size[0]
        min_crop1 = np.random.randint(min_bottom1, min_b1 + 1)
        if min_crop1 < 0:
            min_crop1 = 0
        max_crop1 = min_crop1 + crop_size[0]
    else:
        min_crop1 = np.random.randint(max(0, min_bottom1 - int(crop_size[0] / 2)), min_bottom1 + 1)
        max_crop1 = min_crop1 + crop_size[0]

    if (max_bottom2 - min_bottom2) >= crop_size[1]:
        min_b2 = max_bottom2 - crop_size[1]
        min_crop2 = np.random.randint(min_bottom2, min_b2 + 1)
        if min_crop2 < 0:
            min_crop2 = 0
        max_crop2 = min_crop2 + crop_size[1]
    else:
        min_crop2 = np.random.randint(max(0, min_bottom2 - int(crop_size[1] / 2)), min_bottom2 + 1)
        max_crop2 = min_crop2 + crop_size[1]

    if (max_bottom3 - min_bottom3) >= crop_size[2]:
        min_b3 = max_bottom3 - crop_size[2]
        min_crop3 = np.random.randint(min_bottom3, min_b3 + 1)
        if min_crop3 < 0:
            min_crop3 = 0
        max_crop3 = min_crop3 + crop_size[2]
    else:
        min_crop3 = np.random.randint(max(0, min_bottom3 - int(crop_size[2] / 2)), min_bottom3 + 1)
        max_crop3 = min_crop3 + crop_size[2]
    mask_crop = (slice(min_crop1, max_crop1, None), slice(min_crop2, max_crop2, None), slice(min_crop3, max_crop3, None))
    
    return  mask_crop

def extract_minority_mask_crop_new(label_crop, num_classes_list, crop_size):
    minority_mask = np.isin(label_crop, num_classes_list)
    coords = np.where(minority_mask)
    if coords[0].size == 0:
        # 如果没有少数类，则在整个图像范围内进行随机裁切作为回退策略
        d, h, w = label_crop.shape
        min_crop1 = np.random.randint(0, d - crop_size[0] + 1)
        min_crop2 = np.random.randint(0, h - crop_size[1] + 1)
        min_crop3 = np.random.randint(0, w - crop_size[2] + 1)
        max_crop1 = min_crop1 + crop_size[0]
        max_crop2 = min_crop2 + crop_size[1]
        max_crop3 = min_crop3 + crop_size[2]
        return (slice(min_crop1, max_crop1), slice(min_crop2, max_crop2), slice(min_crop3, max_crop3))
    
    min_bounds = np.array([ax.min() for ax in coords])
    max_bounds = np.array([ax.max() for ax in coords])
    crop_starts = []
    for i in range(3):
        min_b, max_b = min_bounds[i], max_bounds[i]
        span = max_b - min_b
        
        if span >= crop_size[i]: # 边界框大于等于裁切尺寸，在有效范围内随机选择起点
            start_range_min = min_b
            start_range_max = max_b - crop_size[i]
            start_point = np.random.randint(start_range_min, start_range_max + 1)
        else: # 边界框小于裁切尺寸，在以边界框为中心的一定范围内选择起点 # 确保起点不会导致裁切超出图像范围
            start_range_min = max(0, min_b - int((crop_size[i] - span) / 2))
            start_range_max = min_b
            # 防止 起点+crop_size 超出图像边界
            if start_range_min + crop_size[i] > label_crop.shape[i]:
                start_range_min = label_crop.shape[i] - crop_size[i]
            if start_range_max + crop_size[i] > label_crop.shape[i]:
                start_range_max = label_crop.shape[i] - crop_size[i]
            start_point = np.random.randint(start_range_min, start_range_max + 1)
        crop_starts.append(start_point)
    crop_starts = np.array(crop_starts)
    crop_ends = crop_starts + np.array(crop_size)
    mask_crop = tuple(slice(start, end) for start, end in zip(crop_starts, crop_ends))
    return  mask_crop

def crop_3d(img, mask, size, ignore_value=255, crop_m=False, mgnet=False, gnet=False, minority=None, mask_crop=None):
    """对三维图像进行随机裁剪image, mask (numpy.ndarray), ignore_value (int): 填充区域的掩码值.
    """
    if mask_crop is None:
        h, l, w= img.shape
        # u_size = (100, 330, 330)
        # l_size = (119, 270, 316)
        # if mode == 'train_l':
        #     size = (119, 270, 316)
        # elif mode == 'train_u':
        #     size = (100, 330, 330)
        while mask.shape[0] <= size[0] or mask.shape[1] <= size[1] or mask.shape[2] <= size[2]:
            ph = int(max((size[0] - h) // 2 + 1, 0))
            pl = int(max((size[1] - l) // 2 + 1, 0))
            pw = int(max((size[2] - w) // 2 + 1, 0))
            img = np.pad(img, [(ph, ph), (pl,pl), (pw, pw)],
                        mode='constant', constant_values=0)
            mask = np.pad(mask, [(ph, ph), (pl,pl), (pw, pw)],
                        mode='constant', constant_values=ignore_value)

        h, l, w = img.shape
        h1 = np.random.randint(0, h - size[0])
        l1 = np.random.randint(0, l - size[1])
        w1 = np.random.randint(0, w - size[2])
        
        # 处理溢出值, 处理为size大小
        mask_crop = np.s_[h1:h1 + size[0], l1:l1 + size[1], w1:w1 + size[2]]
        label = mask[mask_crop]
        img = img[mask_crop]
        if crop_m:
            return img, label, mask_crop
        return img, label
    else:
        img = img[mask_crop]
        label = mask[mask_crop]
        return img, label, mask_crop
        
        
def resize_3d(img, mask, ratio_range, n_class):
    ratio = random.uniform(ratio_range[0], ratio_range[1])
    img = zoom(img, (ratio , ratio , ratio), mode='nearest')
    mask = zoom(mask, (ratio , ratio , ratio), mode='nearest')
    mask = mask.clip(0, n_class - 1)
    return img, mask


# scipy.ndimage.gaussian_filter
def blur_3d(img):
    sigma = np.random.randint(2, 10)
    if sigma % 2 == 0:
        sigma += 1
    if cv2 is not None:
        img = cv2.GaussianBlur(img, (sigma, sigma), 0, 0)
    else:
        img = gaussian_filter(img, sigma=sigma / 3.0)
    return img


def random_rotate_3d(img, ax_range):
    # angle = np.random.uniform(0, 360.0)
    angle = np.random.uniform(0, 90.0)
    img_rotate = rotate(img, angle, axes=ax_range, reshape=True, order=3, mode='grid-constant', cval=0)
    return img_rotate


def gamma_transform_3d(img, gamma):
    out = np.array(np.power((img/255), gamma)*255, dtype=np.uint8)
    adjusted = np.clip(out, 0, 255)
    return adjusted


# 对于医学图像来说可有可无
def normalize_3d(img, mask=None):
    # mean_val, std_val = 0.03775, 0.25098
    img = np.array(img, dtype=np.float32)
    # img = (img - mean_val) / std_val
    img = img.reshape((1, img.shape[0], img.shape[1], img.shape[2]))
    img = torch.from_numpy(np.array(img)).float()

    if mask is not None:
        mask = torch.from_numpy(np.array(mask)).long()
        return img, mask
    return img

def normalize_3d_new(img, mask=None):
    img = np.ascontiguousarray(img, dtype=np.float32)
    img = torch.from_numpy(img).unsqueeze(0)

    if mask is not None:
        mask = np.ascontiguousarray(mask)
        mask = torch.from_numpy(mask).long()
        return img, mask
    return img

# 颜色增强， img: numpy array
def ColorJitter3d(image, brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5):
    if transforms is None:
        return image
    max = image.shape[0]
    # img_3d = np.zeros((1, image.shape[1], image.shape[2]), dtype=np.uint8)
    img_3d_list = []
    color_jitter = transforms.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)
    
    # 从l维度开始施加colorjitter
    for i in range(max):
        img = image[i]
        if np.max(img) - np.min(img) != 0:
            img = (img - np.min(img)) / (np.max(img) - np.min(img))
            img = Image.fromarray(np.uint8(255*img))
        else:
            img = (img - np.min(img))
            img = Image.fromarray(np.uint8(255*img))
        img = color_jitter(img)
        img = np.array(img)
        img = np.reshape(img, (img.shape[0], img.shape[1]))
        
        # if len(np.unique(img_3d[0])) == 1 and int(np.unique(img_3d[0])) == 0:
        #     img_3d = img
        # else:
        #     img_3d = np.concatenate((img_3d, img), axis=0)
        img_3d_list.append(img)  
        
    img_3d = np.stack(img_3d_list, axis=0)
    img_3d = img_3d.clip(0, 255)
            
    return img_3d

# cutmix_3d
def obtain_cutmix_box_3d(img, size_min=0.01, size_max=0.5,ratio_min = 0.5):
    l, w, h = img.shape
    mask = torch.zeros(l, w, h)
    ratio_max = 1 / ratio_min
    size = np.random.uniform(size_min, size_max) * min(l, w, h) * max(l, w, h)
    
    while True:
        ratio = np.random.uniform(ratio_min, ratio_max)
        cutmix_w = int(np.sqrt(size / ratio))
        cutmix_h = int(np.sqrt(size * ratio))
        cutmix_l = np.random.randint(0, l)
        cutmix_l = np.random.randint(cutmix_l, l)
        x = np.random.randint(0, cutmix_w)
        y = np.random.randint(0, cutmix_h)
        # z = np.random.randint(0, cutmix_l)
        if cutmix_l > 0:
            z = np.random.randint(0, cutmix_l)
            z = np.random.randint(z, cutmix_l)
        else:
            z = 0
        x = np.random.randint(x, cutmix_w)
        y = np.random.randint(y, cutmix_h)
        # z = np.random.randint(z, cutmix_l)

        if z + cutmix_l <= l and x + cutmix_w <= w and y + cutmix_h <= h:
            break
    mask[z:z + cutmix_l, x:x + cutmix_w, y:y + cutmix_h] = 1
    
    return mask

# Copyright 2021 Division of Medical Image Computing, German Cancer Research Center (DKFZ)
# and Applied Computer Vision Lab, Helmholtz Imaging Platform
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
def _copy_intensity_data(data_ori: np.ndarray) -> np.ndarray:
    """Copy an intensity volume, promoting integer inputs for augmentation."""
    data = np.asarray(data_ori)
    if np.issubdtype(data.dtype, np.floating):
        return data.copy()
    return data.astype(np.float32, copy=True)


def BrightnessMultiplicativeTransforms(data_ori: np.ndarray, p_per_sample=0.5, multiplier_range=(0.7, 1.3)) -> np.ndarray:
    """_summary_

    Args:
        data (np.ndarray): (D, H, W), don't has channel and batch dim.
        multiplier_range (tuple, optional): _description_. Defaults to (0.7, 1.3).
        p_per_sample (float, optional): _description_. Defaults to 0.3.
    """
    data = data_ori.copy()
    d, h, w = data.shape
    for b in range(0, d):
        if np.random.uniform() < p_per_sample:
            for c in range(0, h):
                multiplier = np.random.uniform(multiplier_range[0], multiplier_range[1])
                data[b][c] *= multiplier
    return data


def BrightnessMultiplicativeTransformsVectorized(data_ori: np.ndarray, p_per_sample=0.5, multiplier_range=(0.7, 1.3)) -> np.ndarray:
    """_summary_

    Args:
        data (np.ndarray): (D, H, W), don't has channel and batch dim.
        multiplier_range (tuple, optional): _description_. Defaults to (0.7, 1.3).
        p_per_sample (float, optional): _description_. Defaults to 0.3.
    """
    data = _copy_intensity_data(data_ori)
    d, h, _ = data.shape
    selected_slices = np.flatnonzero(
        np.random.uniform(size=d) < p_per_sample
    )
    if selected_slices.size:
        multipliers = np.random.uniform(
            multiplier_range[0],
            multiplier_range[1],
            size=(selected_slices.size, h, 1),
        ).astype(data.dtype, copy=False)
        data[selected_slices] *= multipliers
    return data

def ContrastAugmentationTransforms(data_ori: np.ndarray, p_per_sample: float = 0.5,
                                       contrast_range: Union[Tuple[float, float], Callable[[], float]] = (0.75, 1.25),) -> np.ndarray:
    data = data_ori.copy()
    d, h, w = data.shape
    for b in range(0, d):
        for c in range(0, h):
            if np.random.uniform() < p_per_sample:
                if callable(contrast_range):
                    factor = contrast_range()
                elif np.random.random() < 0.5 and contrast_range[0] < 1:
                    factor = np.random.uniform(contrast_range[0], 1)
                else:
                    factor = np.random.uniform(max(contrast_range[0], 1), contrast_range[1])
                mn = data[b][c].mean()
                minm = data[b][c].min()
                maxm = data[b][c].max()

                data[b][c] = (data[b][c] - mn) * factor + mn
                data[b][c][data[b][c] < minm] = minm
                data[b][c][data[b][c] > maxm] = maxm
    return data


def ContrastAugmentationTransformsVectorized(
    data_ori: np.ndarray,
    p_per_sample: float = 0.5,
    contrast_range: Union[Tuple[float, float], Callable[[], float]] = (0.75, 1.25),
) -> np.ndarray:
    data = _copy_intensity_data(data_ori)
    d, h, w = data.shape
    rows = data.reshape(d * h, w)
    selected = np.flatnonzero(
        np.random.uniform(size=rows.shape[0]) < p_per_sample
    )
    if not selected.size:
        return data

    if callable(contrast_range):
        factors = np.fromiter(
            (contrast_range() for _ in range(selected.size)),
            dtype=np.float64,
            count=selected.size,
        )
    else:
        lower, upper = contrast_range
        choose_lower = (
            (np.random.random(size=selected.size) < 0.5) & (lower < 1)
        )
        factors = np.empty(selected.size, dtype=np.float64)
        lower_count = int(choose_lower.sum())
        if lower_count:
            factors[choose_lower] = np.random.uniform(
                lower, 1, size=lower_count
            )
        upper_count = selected.size - lower_count
        if upper_count:
            factors[~choose_lower] = np.random.uniform(
                max(lower, 1), upper, size=upper_count
            )

    selected_rows = rows[selected]
    factors = factors.astype(data.dtype, copy=False)[:, None]
    means = selected_rows.mean(axis=1, keepdims=True)
    minimums = selected_rows.min(axis=1, keepdims=True)
    maximums = selected_rows.max(axis=1, keepdims=True)
    adjusted = (selected_rows - means) * factors + means
    np.clip(adjusted, minimums, maximums, out=adjusted)
    rows[selected] = adjusted
    return data

def GammaTransforms(data_ori: np.ndarray, p_per_sample: float = 0.5,
                        gamma_range=(0.5, 2),
                        retain_stats: Union[bool, Callable[[], bool]] = False, epsilon=1e-15, invert_image=False
                        ) -> np.ndarray:
    data = data_ori.copy()
    if invert_image:
        data = - data

    d, h, w = data.shape
    for b in range(0, d):
        for c in range(0, h):
            if np.random.uniform() < p_per_sample:
                retain_stats_here = retain_stats() if callable(retain_stats) else retain_stats
                if retain_stats_here:
                    mn = data[b][c].mean()
                    sd = data[b][c].std()
                if np.random.random() < 0.5 and gamma_range[0] < 1:
                    gamma = np.random.uniform(gamma_range[0], 1)
                else:
                    gamma = np.random.uniform(max(gamma_range[0], 1), gamma_range[1])
                minm = data[b][c].min()
                rnge = data[b][c].max() - minm
                data[b][c] = np.power(((data[b][c] - minm) / float(rnge + epsilon)), gamma) * float(rnge + epsilon) + minm
                if retain_stats_here:
                    data[b][c] = data[b][c] - data[b][c].mean()
                    data[b][c] = data[b][c] / (data[b][c].std() + 1e-8) * sd
                    data[b][c] = data[b][c] + mn

    if invert_image:
        data = - data
    return data


def GammaTransformsVectorized(data_ori: np.ndarray, p_per_sample: float = 0.5,
                        gamma_range=(0.5, 2),
                        retain_stats: Union[bool, Callable[[], bool]] = False, epsilon=1e-15, invert_image=False
                        ) -> np.ndarray:
    data = _copy_intensity_data(data_ori)
    if invert_image:
        data = - data

    d, h, w = data.shape
    rows = data.reshape(d * h, w)
    selected = np.flatnonzero(
        np.random.uniform(size=rows.shape[0]) < p_per_sample
    )
    if selected.size:
        lower, upper = gamma_range
        choose_lower = (
            (np.random.random(size=selected.size) < 0.5) & (lower < 1)
        )
        gammas = np.empty(selected.size, dtype=np.float64)
        lower_count = int(choose_lower.sum())
        if lower_count:
            gammas[choose_lower] = np.random.uniform(
                lower, 1, size=lower_count
            )
        upper_count = selected.size - lower_count
        if upper_count:
            gammas[~choose_lower] = np.random.uniform(
                max(lower, 1), upper, size=upper_count
            )

        if callable(retain_stats):
            retain_mask = np.fromiter(
                (bool(retain_stats()) for _ in range(selected.size)),
                dtype=np.bool_,
                count=selected.size,
            )
        else:
            retain_mask = np.full(selected.size, bool(retain_stats), dtype=np.bool_)

        selected_rows = rows[selected]
        original_means = selected_rows.mean(axis=1, keepdims=True)
        original_stds = selected_rows.std(axis=1, keepdims=True)
        minimums = selected_rows.min(axis=1, keepdims=True)
        ranges = selected_rows.max(axis=1, keepdims=True) - minimums
        denominators = ranges + epsilon
        normalized = (selected_rows - minimums) / denominators
        transformed = (
            np.power(normalized, gammas.astype(data.dtype, copy=False)[:, None])
            * denominators
            + minimums
        )

        if retain_mask.any():
            retained = transformed[retain_mask]
            retained -= retained.mean(axis=1, keepdims=True)
            retained /= retained.std(axis=1, keepdims=True) + 1e-8
            retained *= original_stds[retain_mask]
            retained += original_means[retain_mask]
            transformed[retain_mask] = retained

        rows[selected] = transformed.astype(data.dtype, copy=False)
    
    if invert_image:
        data = - data
    return data


# BCSI-style weak/strong 3D augmentations.
# These are 3D counterparts of methods/BCSI/dataloader/transforms.py and are
# intentionally implemented as small functions so datasets can compose only the
# operations they need.
def BCSIHorizontalFlip3D(img: np.ndarray, mask: np.ndarray = None, p: float = 0.5):
    """Flip the width axis, matching Albumentations HorizontalFlip semantics."""
    if np.random.uniform() >= p:
        return (img, mask) if mask is not None else img
    img = np.flip(img, axis=2).copy()
    if mask is None:
        return img
    mask = np.flip(mask, axis=2).copy()
    return img, mask


def BCSIVerticalFlip3D(img: np.ndarray, mask: np.ndarray = None, p: float = 0.5):
    """Flip the height axis, matching Albumentations VerticalFlip semantics."""
    if np.random.uniform() >= p:
        return (img, mask) if mask is not None else img
    img = np.flip(img, axis=1).copy()
    if mask is None:
        return img
    mask = np.flip(mask, axis=1).copy()
    return img, mask


def BCSIRandomBrightnessContrast3D(
    img: np.ndarray,
    p: float = 0.2,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
) -> np.ndarray:
    """3D image-only brightness/contrast jitter similar to A.RandomBrightnessContrast."""
    data = img.astype(np.float32).copy()
    if np.random.uniform() >= p:
        return data

    img_min, img_max = data.min(), data.max()
    if img_max - img_min < 1e-8:
        return data

    alpha = 1.0 + np.random.uniform(-contrast_limit, contrast_limit)
    beta = np.random.uniform(-brightness_limit, brightness_limit)
    norm = (data - img_min) / (img_max - img_min)
    norm = norm * alpha + beta
    norm = np.clip(norm, 0.0, 1.0)
    return norm * (img_max - img_min) + img_min


def _center_crop_or_pad_3d(img: np.ndarray, out_shape, pad_value=0):
    """Center crop/pad a 3D array back to out_shape."""
    out_shape = tuple(out_shape)
    result = img
    pads = []
    for dim, target in zip(result.shape, out_shape):
        before = max((target - dim) // 2, 0)
        after = max(target - dim - before, 0)
        pads.append((before, after))
    if any(before or after for before, after in pads):
        result = np.pad(result, pads, mode='constant', constant_values=pad_value)

    slices = []
    for dim, target in zip(result.shape, out_shape):
        start = max((dim - target) // 2, 0)
        slices.append(slice(start, start + target))
    return result[tuple(slices)]


def BCSIShiftScaleRotate3D(
    img: np.ndarray,
    mask: np.ndarray = None,
    shift_limit: float = 0.0625,
    scale_limit: float = 0.05,
    rotate_limit: float = 10,
    p: float = 0.5,
):
    """Approximate BCSI ShiftScaleRotate for 3D volumes.

    Rotation is applied in the H-W plane with scipy.ndimage.rotate, then isotropic
    scaling is applied with zoom, and the result is center-cropped/padded back to
    the original shape. Mask uses nearest-neighbor interpolation.
    """
    if np.random.uniform() >= p:
        return (img, mask) if mask is not None else img

    original_shape = img.shape
    angle = np.random.uniform(-rotate_limit, rotate_limit)
    scale = 1.0 + np.random.uniform(-scale_limit, scale_limit)
    shifts = [np.random.uniform(-shift_limit, shift_limit) * s for s in original_shape]

    img_aug = rotate(img, angle, axes=(1, 2), reshape=False, order=3, mode='constant', cval=0)
    img_aug = zoom(img_aug, (scale, scale, scale), order=3)
    img_aug = _center_crop_or_pad_3d(img_aug, original_shape, pad_value=0)
    from scipy.ndimage import shift as ndi_shift
    img_aug = ndi_shift(img_aug, shifts, order=3, mode='constant', cval=0)

    if mask is None:
        return img_aug.astype(np.float32)

    mask_aug = rotate(mask, angle, axes=(1, 2), reshape=False, order=0, mode='constant', cval=0)
    mask_aug = zoom(mask_aug, (scale, scale, scale), order=0)
    mask_aug = _center_crop_or_pad_3d(mask_aug, original_shape, pad_value=0)
    mask_aug = ndi_shift(mask_aug, shifts, order=0, mode='constant', cval=0)
    return img_aug.astype(np.float32), mask_aug.astype(mask.dtype)


def BCSICoarseDropout3D(
    img: np.ndarray,
    mask: np.ndarray = None,
    max_holes: int = 8,
    max_size=None,
    min_holes: int = 5,
    fill_value: float = 0,
    mask_fill_value: int = 0,
    p: float = 0.5,
):
    """3D CoarseDropout/CutOut counterpart for image and optional mask."""
    if np.random.uniform() >= p:
        return (img, mask) if mask is not None else img

    data = img.copy()
    target = mask.copy() if mask is not None else None
    d, h, w = data.shape
    if max_size is None:
        max_size = (max(1, d // 20), max(1, h // 20), max(1, w // 20))
    elif isinstance(max_size, int):
        max_size = (max_size, max_size, max_size)

    n_holes = np.random.randint(min_holes, max_holes + 1)
    for _ in range(n_holes):
        hole_d = np.random.randint(1, max_size[0] + 1)
        hole_h = np.random.randint(1, max_size[1] + 1)
        hole_w = np.random.randint(1, max_size[2] + 1)
        z1 = np.random.randint(0, max(d - hole_d + 1, 1))
        y1 = np.random.randint(0, max(h - hole_h + 1, 1))
        x1 = np.random.randint(0, max(w - hole_w + 1, 1))
        data[z1:z1 + hole_d, y1:y1 + hole_h, x1:x1 + hole_w] = fill_value
        if target is not None:
            target[z1:z1 + hole_d, y1:y1 + hole_h, x1:x1 + hole_w] = mask_fill_value

    if target is None:
        return data
    return data, target


def BCSIWeakAugment3D(img: np.ndarray, mask: np.ndarray):
    """Weak branch matching BCSI train_weak probabilities in 3D form."""
    img, mask = BCSIHorizontalFlip3D(img, mask, p=0.5)
    img, mask = BCSIVerticalFlip3D(img, mask, p=0.5)
    img = BCSIRandomBrightnessContrast3D(img, p=0.2)
    img, mask = BCSIShiftScaleRotate3D(img, mask, shift_limit=0.0625, scale_limit=0.05, rotate_limit=10, p=0.5)
    img, mask = BCSICoarseDropout3D(img, mask, max_holes=8, min_holes=5, p=0.5)
    return img, mask


def BCSIStrongAugment3D(img: np.ndarray, mask: np.ndarray = None):
    """Strong branch matching BCSI train_strong probabilities in 3D form."""
    if mask is None:
        img = BCSIHorizontalFlip3D(img, p=0.5)
        img = BCSIVerticalFlip3D(img, p=0.5)
        img = BCSIRandomBrightnessContrast3D(img, p=0.6)
        img = BCSIShiftScaleRotate3D(img, p=0.5)
        img = BCSICoarseDropout3D(img, max_holes=20, min_holes=10, p=0.7)
        return img

    img, mask = BCSIHorizontalFlip3D(img, mask, p=0.5)
    img, mask = BCSIVerticalFlip3D(img, mask, p=0.5)
    img = BCSIRandomBrightnessContrast3D(img, p=0.6)
    img, mask = BCSIShiftScaleRotate3D(img, mask, shift_limit=0.0625, scale_limit=0.05, rotate_limit=10, p=0.5)
    img, mask = BCSICoarseDropout3D(img, mask, max_holes=20, min_holes=10, p=0.7)
    return img, mask


def _crop_2d(img, mask, size, ignore_value=255):
    w, h = img.size
    padw = size - w if w < size else 0
    padh = size - h if h < size else 0
    img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
    mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=ignore_value)

    w, h = img.size
    x = random.randint(0, w - size)
    y = random.randint(0, h - size)
    img = img.crop((x, y, x + size, y + size))
    mask = mask.crop((x, y, x + size, y + size))
    return img, mask


def _hflip_2d(img, mask, p=0.5):
    if random.random() < p:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
    return img, mask


def _normalize_2d(img, mask=None):
    img = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(img)
    if mask is not None:
        mask = torch.from_numpy(np.array(mask)).long()
        return img, mask
    return img


def _resize_2d(img, mask, ratio_range):
    w, h = img.size
    long_side = random.randint(int(max(h, w) * ratio_range[0]), int(max(h, w) * ratio_range[1]))
    if h > w:
        oh = long_side
        ow = int(1.0 * w * long_side / h + 0.5)
    else:
        ow = long_side
        oh = int(1.0 * h * long_side / w + 0.5)
    img = img.resize((ow, oh), Image.BILINEAR)
    mask = mask.resize((ow, oh), Image.NEAREST)
    return img, mask


def _blur_2d(img, p=0.5):
    if random.random() < p:
        sigma = np.random.uniform(0.1, 2.0)
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    return img


def _obtain_cutmix_box_2d(img_size, p=0.5, size_min=0.02, size_max=0.4, ratio_1=0.3, ratio_2=1/0.3):
    mask = torch.zeros(img_size, img_size)
    if random.random() > p:
        return mask

    size = np.random.uniform(size_min, size_max) * img_size * img_size
    while True:
        ratio = np.random.uniform(ratio_1, ratio_2)
        cutmix_w = int(np.sqrt(size / ratio))
        cutmix_h = int(np.sqrt(size * ratio))
        x = np.random.randint(0, img_size)
        y = np.random.randint(0, img_size)
        if x + cutmix_w <= img_size and y + cutmix_h <= img_size:
            break

    mask[y:y + cutmix_h, x:x + cutmix_w] = 1
    return mask


@torch.no_grad()
def strong_augment_3d_gpu(
    img: torch.Tensor,
    brightness_p: float = 0.5,
    brightness_range: Tuple[float, float] = (0.5, 1.5),
    contrast_p: float = 0.5,
    contrast_range: Tuple[float, float] = (0.5, 1.5),
    gamma_p: float = 0.5,
    gamma_range: Tuple[float, float] = (0.5, 1.5),
    gamma_retain_stats: bool = True,
    gamma_epsilon: float = 1e-15,
    gamma_invert: bool = False,
    dropout_p: float = 0.7,
    dropout_min_holes: int = 5,
    dropout_max_holes: int = 15,
    dropout_fill_value: float = 0.0,
) -> torch.Tensor:
    """Batched 3D strong augmentation on GPU (or CPU) tensors.

    Replicates the exact SemiOrgan strong-branch pipeline:
    BrightnessMultiplicative -> ContrastAugmentation -> Gamma(retain_stats) ->
    BCSICoarseDropout3D on a ``(B, C, D, H, W)`` float tensor without CPU loops.
    """
    if img.ndim != 5:
        raise ValueError(f"Expected 5D tensor (B, C, D, H, W), got shape {tuple(img.shape)}")

    x = img.to(dtype=torch.float32).clone()
    b, c, d, h, w = x.shape
    device = x.device
    dtype = x.dtype

    # 1. BrightnessMultiplicativeTransforms: per-slice selection, per-row multiplier
    if brightness_p > 0.0:
        b_lo, b_hi = brightness_range
        slice_mask = torch.rand((b, c, d, 1, 1), device=device) < brightness_p
        mult = torch.empty((b, c, d, h, 1), device=device, dtype=dtype).uniform_(b_lo, b_hi)
        mult = torch.where(slice_mask, mult, torch.ones((), device=device, dtype=dtype))
        x.mul_(mult)

    # 2. ContrastAugmentationTransforms: per-row selection & factor
    if contrast_p > 0.0:
        c_lo, c_hi = contrast_range
        row_mask = torch.rand((b, c, d, h, 1), device=device) < contrast_p
        u = torch.rand((b, c, d, h, 1), device=device, dtype=dtype)
        upper_lo = max(c_lo, 1.0)
        upper_f = upper_lo + u * (c_hi - upper_lo)
        if c_lo < 1.0:
            choose_lower = torch.rand((b, c, d, h, 1), device=device) < 0.5
            lower_f = c_lo + u * (1.0 - c_lo)
            factors = torch.where(choose_lower, lower_f, upper_f)
        else:
            factors = upper_f
        means = x.mean(dim=-1, keepdim=True)
        mins = x.amin(dim=-1, keepdim=True)
        maxs = x.amax(dim=-1, keepdim=True)
        adjusted = ((x - means) * factors + means).clamp(mins, maxs)
        x = torch.where(row_mask, adjusted, x)

    # 3. GammaTransforms: per-row selection & gamma, optional retain_stats
    if gamma_p > 0.0:
        if gamma_invert:
            x.neg_()
        g_lo, g_hi = gamma_range
        row_mask = torch.rand((b, c, d, h, 1), device=device) < gamma_p
        u = torch.rand((b, c, d, h, 1), device=device, dtype=dtype)
        upper_lo = max(g_lo, 1.0)
        upper_g = upper_lo + u * (g_hi - upper_lo)
        if g_lo < 1.0:
            choose_lower = torch.rand((b, c, d, h, 1), device=device) < 0.5
            lower_g = g_lo + u * (1.0 - g_lo)
            gammas = torch.where(choose_lower, lower_g, upper_g)
        else:
            gammas = upper_g

        if gamma_retain_stats:
            orig_means = x.mean(dim=-1, keepdim=True)
            orig_stds = x.std(dim=-1, correction=0, keepdim=True)
        mins = x.amin(dim=-1, keepdim=True)
        maxs = x.amax(dim=-1, keepdim=True)
        denom = (maxs - mins) + gamma_epsilon
        norm = ((x - mins) / denom).clamp(0.0, 1.0)
        transformed = norm.pow(gammas) * denom + mins
        if gamma_retain_stats:
            t_mean = transformed.mean(dim=-1, keepdim=True)
            t_std = transformed.std(dim=-1, correction=0, keepdim=True)
            transformed = (transformed - t_mean) / (t_std + 1e-8) * orig_stds + orig_means
        x = torch.where(row_mask, transformed, x)
        if gamma_invert:
            x.neg_()

    # 4. BCSICoarseDropout3D: per-sample random 3D box cutouts
    if dropout_p > 0.0 and dropout_max_holes > 0:
        max_d = max(1, d // 20)
        max_h = max(1, h // 20)
        max_w = max(1, w // 20)
        for idx in range(b):
            if random.random() >= dropout_p:
                continue
            n_holes = random.randint(dropout_min_holes, dropout_max_holes)
            for _ in range(n_holes):
                hole_d = random.randint(1, max_d)
                hole_h = random.randint(1, max_h)
                hole_w = random.randint(1, max_w)
                z1 = random.randint(0, max(d - hole_d, 0))
                y1 = random.randint(0, max(h - hole_h, 0))
                x1 = random.randint(0, max(w - hole_w, 0))
                x[idx, :, z1:z1 + hole_d, y1:y1 + hole_h, x1:x1 + hole_w] = dropout_fill_value

    return x



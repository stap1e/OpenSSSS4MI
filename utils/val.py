import math
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import torch.distributed as dist
from scipy import ndimage

DICE_MEM_THRESHOLD = 256 * 1024 * 1024


def _binary_surface(mask_bool):
    eroded = ndimage.binary_erosion(mask_bool)
    return mask_bool & ~eroded


def _surface_distances(mask_a, mask_b, spacing):
    sa = _binary_surface(mask_a)
    sb = _binary_surface(mask_b)
    if sa.size == 0 and sb.size == 0:
        return np.array([0.0], dtype=np.float64)
    # Crop to the bounding box of (sa | sb) so the EDT runs on a small
    # sub-volume instead of the full 3D scan (result is identical since all
    # surface voxels of interest lie inside this box).
    union = sa | sb
    coords = np.argwhere(union)
    if coords.size == 0:
        return np.array([0.0], dtype=np.float64)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    margin = 2
    mins = np.maximum(mins - margin, 0)
    maxs = np.minimum(maxs + margin + 1, np.array(mask_a.shape))
    sl = tuple(slice(mn, mx) for mn, mx in zip(mins, maxs))
    sa_c = sa[sl]
    sb_c = sb[sl]
    dt_b = ndimage.distance_transform_edt(~sb_c, sampling=spacing)
    dt_a = ndimage.distance_transform_edt(~sa_c, sampling=spacing)
    sd_a = dt_b[sa_c]
    sd_b = dt_a[sb_c]
    return np.concatenate([sd_a, sd_b]).astype(np.float64)


def _compute_hd95(mask, pred_mask, nclass, spacing=None):
    num_classes = nclass - 1
    if spacing is None:
        spacing = (1.0, 1.0, 1.0)
    hd95_class = np.zeros(num_classes, dtype=np.float64)
    mask_np = mask.detach().cpu().numpy().astype(np.int32)
    pred_np = pred_mask.detach().cpu().numpy().astype(np.int32)
    for i in range(num_classes):
        cls_id = i + 1
        gt = mask_np == cls_id
        pd = pred_np == cls_id
        if gt.sum() == 0 and pd.sum() == 0:
            hd95_class[i] = np.nan
        elif gt.sum() == 0 or pd.sum() == 0:
            hd95_class[i] = np.inf
        else:
            sd = _surface_distances(gt, pd, spacing)
            hd95_class[i] = np.percentile(sd, 95)
    return hd95_class


def _hd95_surface_per_class(mask_np, pred_np, nclass, spacing=None):
    """Per-class surface distances (both directions) for pooled HD95.

    Returns a list (length ``nclass - 1``) of 1D float arrays. An entry is empty
    when the class is absent in either ``mask_np`` or ``pred_np`` for this sample,
    so only samples where the class is present on BOTH sides contribute.
    """
    if spacing is None:
        spacing = (1.0, 1.0, 1.0)
    num_classes = nclass - 1
    surfaces = [np.empty(0, dtype=np.float64) for _ in range(num_classes)]
    for i in range(num_classes):
        cls_id = i + 1
        gt = mask_np == cls_id
        pd = pred_np == cls_id
        if gt.sum() == 0 or pd.sum() == 0:
            continue
        surfaces[i] = _surface_distances(gt, pd, spacing)
    return surfaces


def _compute_dice_chunked(mask, pred_mask, nclass):
    num_classes = nclass - 1
    dice_class = torch.zeros(num_classes, device=mask.device)
    mask_flat = mask.view(-1)
    pred_flat = pred_mask.view(-1)
    for i in range(num_classes):
        cls_id = i + 1
        m = (mask_flat == cls_id)
        p = (pred_flat == cls_id)
        intersection = (m & p).sum()
        union = m.sum() + p.sum()
        dice_class[i] = (2. * intersection) / (union + 1e-7)
        del m, p, intersection, union
    return dice_class


def _compute_dice_vectorized(mask, pred_mask, nclass):
    num_classes = nclass - 1
    classes = torch.arange(1, nclass, device=mask.device)
    mask_exp = mask.unsqueeze(0) == classes.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    pred_exp = pred_mask.unsqueeze(0) == classes.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    mask_exp, pred_exp = mask_exp.view(num_classes, -1), pred_exp.view(num_classes, -1)
    intersection = (mask_exp * pred_exp).sum(dim=1)
    union = mask_exp.sum(dim=1) + pred_exp.sum(dim=1)
    del mask_exp, pred_exp
    dice_class = (2. * intersection) / (union + 1e-7)
    del intersection, union
    return dice_class


def _compute_dice(mask, pred_mask, nclass):
    numel = (nclass - 1) * mask.numel()
    if numel > DICE_MEM_THRESHOLD:
        return _compute_dice_chunked(mask, pred_mask, nclass)
    return _compute_dice_vectorized(mask, pred_mask, nclass)


def _seg_forward(batch, model, ifdycon, gnet, mgnet,
                decouple_classifier, majority_map, minority_map, lab7):
    """Forward a batched patch tensor [B,1,pd,ph,pw] -> logits [B,nclass,pd,ph,pw].

    Replicates every branch of the original per-patch evaluation exactly, but
    operates on a batch so patches can be inferred together.
    """
    if ifdycon:
        _, pred_patch_logits, _ = model(batch)
    elif gnet:
        pred_patch_logits = model(batch)["pred"]
    elif mgnet:
        pred_patch_logits = model(batch)[0]
    elif decouple_classifier:
        pred_majority, pred_minority = model(batch)
        B, _, H, W, D = pred_majority.shape
        pred_patch_logits = torch.full((B, 14, H, W, D), -1e9, device=pred_majority.device)
        for orig_id, new_id in majority_map.items():
            pred_patch_logits[:, orig_id, :, :] = pred_majority[:, new_id, :, :]
        for orig_id, new_id in minority_map.items():
            pred_patch_logits[:, orig_id, :, :] = pred_minority[:, new_id, :, :]
    elif lab7:
        pred_origin = model(batch)
        debiased_input = torch.full_like(batch, batch.max())
        pred_most = model(debiased_input)
        pred_patch_logits = pred_origin - pred_most
        pred_patch_logits_background = pred_origin.argmax(dim=1) == 0
        pred_patch_logits_unbiased_foreground = pred_patch_logits.argmax(dim=1) != 0
        pred_patch_logits_background[pred_patch_logits_unbiased_foreground == True] = False
        pred_patch_logits = pred_patch_logits.permute(0, 2, 3, 4, 1)
        pred_patch_logits[pred_patch_logits_background, :] = \
            pred_origin.permute(0, 2, 3, 4, 1)[pred_patch_logits_background, :]
        pred_patch_logits = pred_patch_logits.permute(0, 4, 1, 2, 3)
    else:
        pred_patch_logits = model(batch)
    return pred_patch_logits


def _sliding_window_infer(forward_fn, img, d_starts, h_starts, w_starts,
                          patch_size, nout, device, softmax=True, chunk_hint=16,
                          amp_enabled=False, amp_dtype=torch.bfloat16):
    """Chunked sliding-window inference with adaptive OOM recovery.

    Patches are grouped into chunks of size ``chunk`` and forwarded as a batch;
    their (softmax) outputs are scatter-added into ``score_map`` and divided by
    ``count_map`` (identical aggregation to the per-patch loop). Only the active
    chunk is materialized on GPU, so peak memory is bounded by model + one chunk.

    On CUDA OOM the chunk size is halved and retried; a single warning is logged
    (no other debug output). Returns ``(score_map, count_map, used_chunk)``.
    """
    pd, ph, pw = patch_size
    d, h, w = img.shape[2:]
    score_map = torch.zeros((nout, d, h, w), device=device, dtype=torch.float32)
    count_map = torch.zeros((d, h, w), device=device, dtype=torch.float32)
    coords = [(a, b, c) for a in d_starts for b in h_starts for c in w_starts]
    N = len(coords)
    chunk = min(N, max(1, chunk_hint))
    warned = False
    used = chunk
    use_amp = bool(amp_enabled) and img.is_cuda
    with torch.inference_mode():
        s = 0
        while s < N:
            e = min(s + chunk, N)
            batch = torch.cat([img[:, :, a:a + pd, b:b + ph, c:c + pw]
                               for (a, b, c) in coords[s:e]], 0)
            out = None
            try:
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    out = forward_fn(batch)
                out = out.float()
                if softmax:
                    out = torch.softmax(out, 1)
            except RuntimeError as ex:
                if 'out of memory' in str(ex) and chunk > 1:
                    del batch
                    if out is not None:
                        del out
                    torch.cuda.empty_cache()
                    if not warned:
                        print(f'[evaluate_3d] CUDA OOM with chunk={chunk}; '
                              f'halving batch size and retrying.', flush=True)
                        warned = True
                    chunk = max(1, chunk // 2)
                    continue
                raise
            for i, (a, b, c) in enumerate(coords[s:e]):
                score_map[:, a:a + pd, b:b + ph, c:c + pw] += out[i]
                count_map[a:a + pd, b:b + ph, c:c + pw] += 1
            del batch, out
            used = chunk
            s = e
    return score_map, count_map, used


def evaluate_3d(loader, model, cfg, ifdist=None, val_mode=None, ifdycon=False, gnet=False, mgnet=False, decouple_classifier=False, majority_map=None, minority_map=None, lab7=False, compute_hd95=False, spacing=None, amp_enabled=False, amp_dtype=torch.bfloat16):
    print(f"{val_mode} Validation begin")
    model.eval()
    total_samples = 0
    hd95_surfaces = [[] for _ in range(cfg['nclass'] - 1)] if compute_hd95 else None
    # Force a conservative starting chunk on EVERY call. evaluate_3d._chunk
    # is a function attribute that persists across calls in the same process,
    # so without this the model->ema validations would inherit the large chunk
    # left by the previous call and OOM immediately on the first volume. Start
    # small; the loop still adapts per volume via the OOM-halving path.
    evaluate_3d._chunk = 4 if amp_enabled else 2

    with torch.inference_mode():
        all_mDice_organ = 0
        for img, mask in tqdm(loader, ncols=100):
            img = img.cuda(non_blocking=True)
            mask = mask.squeeze(0).cuda(non_blocking=True)
            add_pad = False
            if total_samples == 0:
                dice_class_all = torch.zeros((cfg['nclass'] - 1,), device=img.device)
            total_samples += 1
            dice_class = torch.zeros((cfg['nclass'] - 1,), device=img.device)  # dismiss background
            b, c, d, h, w = img.shape
            patch_d, patch_h, patch_w = cfg['val_patch_size']
            d_pad = max(0, patch_d - d)
            h_pad = max(0, patch_h - h)
            w_pad = max(0, patch_w - w)
            if d_pad > 0 or h_pad > 0 or w_pad > 0:
                add_pad = True
            wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
            hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
            dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
            padding_tuple = (wl_pad, wr_pad, hl_pad, hr_pad, dl_pad, dr_pad)
            if any(padding_tuple):
                img = F.pad(img, padding_tuple, mode='constant', value=0)
                mask = F.pad(mask, padding_tuple, mode='constant', value=0)
            d, h, w = img.shape[2:]

            num_h = math.ceil(h / patch_h)
            overlap_h = (patch_h * num_h - h) // (num_h - 1) if num_h > 1 else 0
            stride_h = patch_h - overlap_h
            num_w = math.ceil(w / patch_w)
            overlap_w = (patch_w * num_w - w) // (num_w - 1) if num_w > 1 else 0
            stride_w = patch_w - overlap_w
            num_d = math.ceil(d / patch_d)
            overlap_d = (patch_d * num_d - d) // (num_d - 1) if num_d > 1 else 0
            stride_d = patch_d - overlap_d
            d_starts = [min(i * stride_d, d - patch_d) for i in range(num_d)]
            h_starts = [min(i * stride_h, h - patch_h) for i in range(num_h)]
            w_starts = [min(i * stride_w, w - patch_w) for i in range(num_w)]

            def _fwd(batch):
                return _seg_forward(batch, model, ifdycon, gnet, mgnet,
                                    decouple_classifier, majority_map, minority_map, lab7)

            score_map, count_map, used = _sliding_window_infer(
                _fwd, img, d_starts, h_starts, w_starts,
                (patch_d, patch_h, patch_w), cfg['nclass'], img.device,
                softmax=True, chunk_hint=getattr(evaluate_3d, "_chunk", 8),
                amp_enabled=amp_enabled, amp_dtype=amp_dtype)
            evaluate_3d._chunk = used

            if add_pad:
                score_map = score_map[:, wl_pad:wl_pad + w, hl_pad:hl_pad + h, dl_pad:dl_pad + d]
                count_map = count_map[wl_pad:wl_pad + w, hl_pad:hl_pad + h, dl_pad:dl_pad + d]
            score_map /= count_map
            pred_mask = score_map.argmax(dim=0)
            del score_map, count_map

            dice_class += _compute_dice(mask, pred_mask, cfg['nclass'])
            mDice_organ = dice_class.mean()
            all_mDice_organ += mDice_organ
            dice_class_all += dice_class
            if compute_hd95:
                mask_np = mask.detach().cpu().numpy().astype(np.int32)
                pred_np = pred_mask.detach().cpu().numpy().astype(np.int32)
                per_cls = _hd95_surface_per_class(mask_np, pred_np, cfg['nclass'], spacing)
                for i in range(len(per_cls)):
                    if per_cls[i].size > 0:
                        hd95_surfaces[i].append(per_cls[i])
            del pred_mask
        total_samples_tensor = torch.tensor(total_samples).cuda()
    if ifdist:
        dist.all_reduce(all_mDice_organ)
        dist.all_reduce(dice_class_all)
        dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
        all_mDice_organ = all_mDice_organ / total_samples_tensor
        dice_class_all = dice_class_all / total_samples_tensor
    else:
        all_mDice_organ = all_mDice_organ / total_samples_tensor
        dice_class_all = dice_class_all / total_samples_tensor

    print(f"{val_mode} Validation end")
    if compute_hd95:
        hd95_class_all = np.full((cfg['nclass'] - 1,), np.nan, dtype=np.float64)
        for i in range(len(hd95_surfaces)):
            if hd95_surfaces[i]:
                hd95_class_all[i] = np.percentile(np.concatenate(hd95_surfaces[i]), 95)
        hd95_class_all = torch.from_numpy(hd95_class_all).to(img.device)
        valid = torch.isfinite(hd95_class_all)
        mHD95 = hd95_class_all[valid].mean() if valid.any() else torch.tensor(float('nan'), device=hd95_class_all.device)
        print(f"{val_mode} mHD95: {mHD95.item():.4f}, HD95 per class: {hd95_class_all.cpu().numpy()}")
        return all_mDice_organ, dice_class_all, hd95_class_all, mHD95
    return all_mDice_organ, dice_class_all


def evaluate_3d_diffmatch_v2(loader, model, cfg, color_table, tau=0.01, val_t=1.0, ifdist=None, val_mode=None, compute_hd95=False, spacing=None):
    print(f"{val_mode} DiffMatchV2 Validation begin")
    from methods.DiffMatch.utils import cmap2mask

    model.eval()
    color_table = color_table.cuda()
    total_samples = 0
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with torch.inference_mode():
            all_mDice_organ = 0
            for img, mask in tqdm(loader, ncols=100):
                img, mask, add_pad = img.cuda(), mask.squeeze(0).cuda(), False
                if total_samples == 0:
                    dice_class_all = torch.zeros((cfg['nclass'] - 1,), device=img.device)
                    hd95_class_all = torch.zeros((cfg['nclass'] - 1,), device=img.device)
                total_samples += 1
                dice_class = torch.zeros((cfg['nclass'] - 1,), device=img.device)
                if compute_hd95:
                    hd95_class = torch.zeros((cfg['nclass'] - 1,), device=img.device)
                b, c, d, h, w = img.shape
                orig_d, orig_h, orig_w = d, h, w
                patch_d, patch_h, patch_w = cfg['val_patch_size']
                d_pad = max(0, patch_d - d)
                h_pad = max(0, patch_h - h)
                w_pad = max(0, patch_w - w)
                if d_pad > 0 or h_pad > 0 or w_pad > 0:
                    add_pad = True
                wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
                hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
                dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
                padding_tuple = (wl_pad, wr_pad, hl_pad, hr_pad, dl_pad, dr_pad)
                if any(padding_tuple):
                    img = F.pad(img, padding_tuple, mode='constant', value=0)
                    mask = F.pad(mask, padding_tuple, mode='constant', value=0)
                d, h, w = img.shape[2:]
                num_h = math.ceil(h / patch_h)
                overlap_h = (patch_h * num_h - h) // (num_h - 1) if num_h > 1 else 0
                stride_h = patch_h - overlap_h
                num_w = math.ceil(w / patch_w)
                overlap_w = (patch_w * num_w - w) // (num_w - 1) if num_w > 1 else 0
                stride_w = patch_w - overlap_w
                num_d = math.ceil(d / patch_d)
                overlap_d = (patch_d * num_d - d) // (num_d - 1) if num_d > 1 else 0
                stride_d = patch_d - overlap_d
                d_starts = [min(i * stride_d, d - patch_d) for i in range(num_d)]
                h_starts = [min(i * stride_h, h - patch_h) for i in range(num_h)]
                w_starts = [min(i * stride_w, w - patch_w) for i in range(num_w)]

                def _fwd(batch):
                    feature = model.feature_get(batch)
                    noisy_cmap = torch.zeros(
                        batch.shape[0], color_table.shape[1],
                        batch.shape[2], batch.shape[3], batch.shape[4],
                        device=batch.device, dtype=color_table.dtype,
                    )
                    t = torch.full((batch.shape[0],), float(val_t), device=batch.device)
                    pred_cmap = model.forward_denoise(noisy_cmap, feature, t)
                    _, logits = cmap2mask(pred_cmap, color_table, tau=tau, return_logits=True)
                    return logits

                score_map, count_map, _used = _sliding_window_infer(
                    _fwd, img, d_starts, h_starts, w_starts,
                    (patch_d, patch_h, patch_w), cfg['nclass'], img.device,
                    softmax=True, chunk_hint=getattr(evaluate_3d, "_chunk", 8))
                evaluate_3d._chunk = _used

                if add_pad:
                    score_map = score_map[:, dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
                    count_map = count_map[dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
                    mask = mask[dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
                score_map /= count_map.clamp_min(1e-6)
                pred_mask = score_map.argmax(dim=0)
                del score_map, count_map

            dice_class += _compute_dice(mask, pred_mask, cfg['nclass'])
            mDice_organ = dice_class.mean()
            all_mDice_organ += mDice_organ
            dice_class_all += dice_class
            if compute_hd95:
                hd95_class += torch.from_numpy(
                    _compute_hd95(mask, pred_mask, cfg['nclass'], spacing)
                ).to(img.device)
            del pred_mask
            total_samples_tensor = torch.tensor(total_samples).cuda()
    if ifdist:
        dist.all_reduce(all_mDice_organ)
        dist.all_reduce(dice_class_all)
        dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
        all_mDice_organ = all_mDice_organ / total_samples_tensor
        dice_class_all = dice_class_all / total_samples_tensor
        if compute_hd95:
            dist.all_reduce(hd95_class_all)
            hd95_class_all = hd95_class_all / total_samples_tensor
    else:
        all_mDice_organ = all_mDice_organ / total_samples_tensor
        dice_class_all = dice_class_all / total_samples_tensor
        if compute_hd95:
            hd95_class_all = hd95_class_all / total_samples_tensor

    print(f"{val_mode} DiffMatchV2 Validation end")
    if compute_hd95:
        valid = torch.isfinite(hd95_class_all)
        mHD95 = hd95_class_all[valid].mean() if valid.any() else torch.tensor(float('nan'), device=hd95_class_all.device)
        print(f"{val_mode} mHD95: {mHD95.item():.4f}, HD95 per class: {hd95_class_all.cpu().numpy()}")
        return all_mDice_organ, dice_class_all, hd95_class_all, mHD95
    return all_mDice_organ, dice_class_all


def evaluate_3d_diffusion_onehot(loader, model, cfg, val_mode='model', compute_hd95=False, spacing=None):
    print(f"{val_mode} DiffMatchV2 OneHot Validation begin")
    model.eval()
    total_samples = 0
    with torch.inference_mode():
        all_mDice_organ = 0
        for img, mask in tqdm(loader, ncols=100):
            img, mask, add_pad = img.cuda(), mask.squeeze(0).cuda(), False
            if total_samples == 0:
                dice_class_all = torch.zeros((cfg['nclass'] - 1,), device=img.device)
                hd95_class_all = torch.zeros((cfg['nclass'] - 1,), device=img.device)
            total_samples += 1
            dice_class = torch.zeros((cfg['nclass'] - 1,), device=img.device)
            if compute_hd95:
                hd95_class = torch.zeros((cfg['nclass'] - 1,), device=img.device)
            b, c, d, h, w = img.shape
            orig_d, orig_h, orig_w = d, h, w
            patch_d, patch_h, patch_w = cfg['val_patch_size']
            d_pad = max(0, patch_d - d)
            h_pad = max(0, patch_h - h)
            w_pad = max(0, patch_w - w)
            if d_pad > 0 or h_pad > 0 or w_pad > 0:
                add_pad = True
            wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
            hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
            dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
            padding_tuple = (wl_pad, wr_pad, hl_pad, hr_pad, dl_pad, dr_pad)
            if any(padding_tuple):
                img = F.pad(img, padding_tuple, mode='constant', value=0)
                mask = F.pad(mask, padding_tuple, mode='constant', value=0)
            d, h, w = img.shape[2:]
            num_h = math.ceil(h / patch_h)
            overlap_h = (patch_h * num_h - h) // (num_h - 1) if num_h > 1 else 0
            stride_h = patch_h - overlap_h
            num_w = math.ceil(w / patch_w)
            overlap_w = (patch_w * num_w - w) // (num_w - 1) if num_w > 1 else 0
            stride_w = patch_w - overlap_w
            num_d = math.ceil(d / patch_d)
            overlap_d = (patch_d * num_d - d) // (num_d - 1) if num_d > 1 else 0
            stride_d = patch_d - overlap_d
            d_starts = [min(i * stride_d, d - patch_d) for i in range(num_d)]
            h_starts = [min(i * stride_h, h - patch_h) for i in range(num_h)]
            w_starts = [min(i * stride_w, w - patch_w) for i in range(num_w)]

            def _fwd(batch):
                feature = model.feature_get(batch)
                logits = model.sample_reverse(
                    feature_cond=feature,
                    shape=(batch.shape[0], cfg['nclass'], batch.shape[2], batch.shape[3], batch.shape[4]),
                    num_steps=int(cfg.get('diffmatch_sample_steps', 3)),
                    init=None,
                    self_condition=bool(cfg.get('diffmatch_use_self_condition', True)),
                )
                return logits

            score_map, count_map, _used = _sliding_window_infer(
                _fwd, img, d_starts, h_starts, w_starts,
                (patch_d, patch_h, patch_w), cfg['nclass'], img.device,
                softmax=True, chunk_hint=getattr(evaluate_3d, "_chunk", 8))
            evaluate_3d._chunk = _used

            if add_pad:
                score_map = score_map[:, dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
                count_map = count_map[dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
                mask = mask[dl_pad:dl_pad + orig_d, hl_pad:hl_pad + orig_h, wl_pad:wl_pad + orig_w]
            score_map /= count_map.clamp_min(1e-6)
            pred_mask = score_map.argmax(dim=0)
            del score_map, count_map

            dice_class += _compute_dice(mask, pred_mask, cfg['nclass'])
            mDice_organ = dice_class.mean()
            all_mDice_organ += mDice_organ
            dice_class_all += dice_class
            if compute_hd95:
                hd95_class += torch.from_numpy(
                    _compute_hd95(mask, pred_mask, cfg['nclass'], spacing)
                ).to(img.device)
            del pred_mask
        total_samples_tensor = torch.tensor(total_samples).cuda()
    all_mDice_organ = all_mDice_organ / total_samples_tensor
    dice_class_all = dice_class_all / total_samples_tensor
    if compute_hd95:
        hd95_class_all = hd95_class_all / total_samples_tensor

    print(f"{val_mode} DiffMatchV2 OneHot Validation end")
    if compute_hd95:
        valid = torch.isfinite(hd95_class_all)
        mHD95 = hd95_class_all[valid].mean() if valid.any() else torch.tensor(float('nan'), device=hd95_class_all.device)
        print(f"{val_mode} mHD95: {mHD95.item():.4f}, HD95 per class: {hd95_class_all.cpu().numpy()}")
        return all_mDice_organ, dice_class_all, hd95_class_all, mHD95
    return all_mDice_organ, dice_class_all


def evaluate_3d_denoising(loader, model, cfg, ifdist=None, val_mode=None):
    """
    用于 3D 图像去噪/修复的验证函数
    """
    print(f"{val_mode} Denoising Validation begin")
    model.eval()
    total_samples = 0
    
    # 初始化指标累加器
    total_mse_bg = 0.0  # 背景区域的均方误差
    total_mae_bg = 0.0  # 背景区域的平均绝对误差
    total_voxels_bg = 0 # 背景区域的总像素数

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with torch.inference_mode():
            for img, mask in tqdm(loader):
                # img: [1, C, D, H, W], mask: [1, 1, D, H, W]
                input_img, mask = img.cuda(), mask.cuda()
                img_mask = img.squeeze(0).cuda().clone()
                img_mask[mask.expand_as(img_mask)>0] = img.min() # 前景作为噪声, 应该去除
                
                b, c, d, h, w = img.shape
                patch_d, patch_h, patch_w = cfg['val_patch_size']
                
                # --- Padding 逻辑 (保持不变) ---
                d_pad = max(0, patch_d - d)
                h_pad = max(0, patch_h - h)
                w_pad = max(0, patch_w - w)
                add_pad = False
                if d_pad > 0 or h_pad > 0 or w_pad > 0:
                    add_pad = True
                wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
                hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
                dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
                padding_tuple = (wl_pad, wr_pad, hl_pad, hr_pad, dl_pad, dr_pad)
                
                if any(padding_tuple):
                    input_img = F.pad(input_img, padding_tuple, mode='constant', value=0)
                    # 原始 img 和 mask 不需要 pad 进网络，但为了后续取出对应的 crop，这里也 pad 一下方便处理
                    # 或者我们只 pad input，输出后再 crop 回来。为了逻辑简单，这里同步 pad。
                    img_padded = F.pad(img, padding_tuple, mode='constant', value=0)
                    mask_padded = F.pad(mask, padding_tuple, mode='constant', value=0)
                else:
                    img_padded = img
                    mask_padded = mask

                # --- 准备滑动窗口容器 ---
                # score_map 存储的是重建的像素值，维度是 [in_chns, D, H, W]
                in_chns = img.shape[1]
                pad_d, pad_h, pad_w = img_padded.shape[2:]

                # --- 滑动窗口索引生成 ---
                num_h = math.ceil(pad_h / patch_h)
                overlap_h = (patch_h * num_h - pad_h) // (num_h - 1) if num_h > 1 else 0
                stride_h = patch_h - overlap_h

                num_w = math.ceil(pad_w / patch_w)
                overlap_w = (patch_w * num_w - pad_w) // (num_w - 1) if num_w > 1 else 0
                stride_w = patch_w - overlap_w

                num_d = math.ceil(pad_d / patch_d)
                overlap_d = (patch_d * num_d - pad_d) // (num_d - 1) if num_d > 1 else 0
                stride_d = patch_d - overlap_d

                d_starts = [min(i * stride_d, pad_d - patch_d) for i in range(num_d)]
                h_starts = [min(i * stride_h, pad_h - patch_h) for i in range(num_h)]
                w_starts = [min(i * stride_w, pad_w - patch_w) for i in range(num_w)]

                # --- 滑动推理（分块批量 + OOM 自适应） ---
                def _fwd(batch):
                    out = model(batch)
                    if isinstance(out, (tuple, list)):
                        return out[1]
                    return out

                recon_map, count_map, _used = _sliding_window_infer(
                    _fwd, input_img, d_starts, h_starts, w_starts,
                    (patch_d, patch_h, patch_w), in_chns, input_img.device,
                    softmax=False, chunk_hint=getattr(evaluate_3d, "_chunk", 8))
                evaluate_3d._chunk = _used

                # --- 结果聚合 ---
                recon_map /= count_map

                # 去除 Padding，还原回原始尺寸
                if add_pad:
                    recon_map = recon_map[:, dl_pad:dl_pad + d, hl_pad:hl_pad + h, wl_pad:wl_pad + w]
               
                # 计算 MSE 和 MAE
                mse = F.mse_loss(recon_map, img_mask, reduction='sum')
                mae = F.l1_loss(recon_map, img_mask, reduction='sum')
                
                total_mse_bg += mse.item()
                total_mae_bg += mae.item()
                total_voxels_bg += recon_map.numel()
                total_samples += 1

    # --- 分布式聚合 (Distributed Reduce) ---
    total_metrics = torch.tensor([total_mse_bg, total_mae_bg, total_voxels_bg], device=input_img.device)
    
    if ifdist:
        dist.all_reduce(total_metrics, op=dist.ReduceOp.SUM)
    
    final_mse = total_metrics[0] / total_metrics[2]
    final_mae = total_metrics[1] / total_metrics[2]

    # PSNR 计算 (基于 MSE，假设数据大致在 0-1 之间或已归一化，仅供参考)
    # 如果数据是 Z-score 归一化的，PSNR 的物理意义会减弱，但 MSE 越小越好是肯定的。
    final_psnr = 10 * torch.log10(1.0 / final_mse) if final_mse > 0 else 100
    # print(f"{val_mode} Results - MSE(BG): {final_mse:.4f}, MAE(BG): {final_mae:.4f}, PSNR(BG): {final_psnr:.2f}")
    print(f"{val_mode} Validation end")
    return final_mse, final_psnr

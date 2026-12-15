"""Pure FixMatch U objective with per-patch fits, entirely detached from autograd.

M1 fits an exponential scale via the empirical 90th percentile of boundary JS.
M2 estimates a robust log-normal upper cutoff on admitted boundary residuals.
M3 smoothly maps the per-patch distribution of weighted residual mass to
a bounded far-background attenuation. All reductions use valid voxel count.
"""
from dataclasses import asdict, dataclass
import math
import torch
import torch.nn.functional as F

DISAGREE_MODES = ('none', 'ts', 'tt_shift')
BND_MODES = ('none', 'soft', 'grad_clip', 'soft_clip')
FAR_BG_MODES = ('none', 'fixed', 'adaptive')

# 8 diagonal 1-voxel 3D micro-shifts (dz, dy, dx): preserve anatomical L/R/A/P/S/I
# handedness (crucial for symmetric organs like L/R kidney & L/R adrenal gland).
SHIFT_DIRS_3D = (
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
    (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
)

MAX_QUANTILE_SAMPLES = 16384


@dataclass(frozen=True)
class VoxelDetoxSpec:
    # M1: wide linear soft gate + JS disagreement suppression
    wide_gate: bool = False
    tau_lo: float = 0.75
    tau_hi: float = 0.95
    disagree_mode: str = 'none'       # 'none' | 'ts' | 'tt_shift'
    adaptive_js: bool = True          # fit per-patch regularized exponential beta_b
    js_beta: float = 4.0              # used when adaptive_js=False
    js_kappa: float = 0.85            # strength multiplier on fitted Exp rate
    js_beta_min: float = 0.0
    js_beta_max: float = 500.0
    shift_step: int = 1

    # M2: morphological boundary band soft CE + per-voxel logit-grad clipping
    bnd_mode: str = 'none'            # 'none' | 'soft' | 'grad_clip' | 'soft_clip'
    bnd_radius: int = 1               # 1 or 2 voxels
    bnd_temp: float = 1.5
    adaptive_clip: bool = True        # fit per-patch Log-Normal gamma_b on B_r
    grad_clip_gamma: float = 0.35     # used when adaptive_clip=False
    clip_z: float = 1.0               # z-score in log-normal fit (mu + z * sigma)
    clip_gamma_min: float = 0.05
    clip_gamma_max: float = 0.80
    clip_all_voxels: bool = False

    # M3: far-field high-confidence pure-background attenuation
    far_bg_mode: str = 'none'         # 'none' | 'fixed' | 'adaptive'
    far_bg_weight: float = 0.35       # used when far_bg_mode='fixed'
    far_bg_radius: int = 4            # dilation protection halo around foreground
    far_bg_target_flux: float = 0.20  # transition share eta in total patch flux
    far_bg_prior: float = 0.375       # midpoint of [0.25, 0.50] for empty patches
    far_bg_prior_vol: float = 0.05    # sparse foreground regularizer pi_0
    far_bg_min: float = 0.25          # lower bound of adaptive alpha_bg^{(b)}
    far_bg_max: float = 0.50          # upper bound of adaptive alpha_bg^{(b)}

    def validate(self):
        if self.disagree_mode not in DISAGREE_MODES:
            raise ValueError(f'disagree_mode={self.disagree_mode!r} not in {DISAGREE_MODES}')
        if self.bnd_mode not in BND_MODES:
            raise ValueError(f'bnd_mode={self.bnd_mode!r} not in {BND_MODES}')
        if self.far_bg_mode not in FAR_BG_MODES:
            raise ValueError(f'far_bg_mode={self.far_bg_mode!r} not in {FAR_BG_MODES}')
        if not (0.0 <= self.tau_lo < self.tau_hi <= 1.0):
            raise ValueError(f'need 0 <= tau_lo < tau_hi <= 1, got {self.tau_lo}, {self.tau_hi}')
        if self.js_beta < 0.0 or self.js_kappa < 0.0:
            raise ValueError('js_beta and js_kappa must be >= 0')
        if self.shift_step <= 0 or self.far_bg_radius < 0:
            raise ValueError("invalid shift or foreground halo radius")
        if not (0 <= self.js_beta_min <= self.js_beta_max and 0 < self.clip_gamma_min <= self.clip_gamma_max):
            raise ValueError("invalid coefficient bounds")
        if not (self.far_bg_min <= self.far_bg_prior <= self.far_bg_max and self.far_bg_prior_vol > 0):
            raise ValueError("invalid sparse patch prior")
        if self.bnd_radius < 1:
            raise ValueError(f'bnd_radius must be >= 1, got {self.bnd_radius}')
        if self.bnd_temp <= 0.0:
            raise ValueError(f'bnd_temp must be > 0, got {self.bnd_temp}')
        if self.grad_clip_gamma <= 0.0:
            raise ValueError(f'grad_clip_gamma must be > 0, got {self.grad_clip_gamma}')
        if not (0.0 < self.far_bg_weight <= 1.0):
            raise ValueError(f'far_bg_weight must be in (0, 1], got {self.far_bg_weight}')
        if not (0.0 < self.far_bg_target_flux < 1.0):
            raise ValueError(f'far_bg_target_flux must be in (0, 1), got {self.far_bg_target_flux}')
        if not (0.0 < self.far_bg_min <= self.far_bg_max <= 1.0):
            raise ValueError('need 0 < far_bg_min <= far_bg_max <= 1')
        return self

    @property
    def is_identity(self):
        return (not self.wide_gate
                and self.disagree_mode == 'none'
                and self.bnd_mode == 'none'
                and self.far_bg_mode == 'none')

    def to_dict(self):
        return asdict(self)


def wide_linear_gate(conf, tau_lo=0.75, tau_hi=0.95):
    """clip((p_max - tau_lo) / (tau_hi - tau_lo), 0, 1)."""
    denom = max(float(tau_hi) - float(tau_lo), 1e-8)
    return ((conf - float(tau_lo)) / denom).clamp(0.0, 1.0)


def js_divergence(p, q, dim=1, eps=1e-7):
    """Pointwise Jensen-Shannon divergence in nats in [0, ln 2]."""
    p = p.detach().float().clamp_min(eps)
    p = p / p.sum(dim=dim, keepdim=True)
    q = q.detach().float().clamp_min(eps)
    q = q / q.sum(dim=dim, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=dim)
    kl_qm = (q * (q.log() - m.log())).sum(dim=dim)
    return (0.5 * (kl_pm + kl_qm)).clamp(0.0, math.log(2.0) + 1e-6)


def morphological_boundary_band(labels, valid, radius=1):
    """Standalone 3D morphological transition band of radius `r` voxels.

    A valid voxel belongs to B_r iff within its (2r+1)^3 neighborhood there
    exists at least one valid voxel with a different class label.
    Explicitly pads with -1e6 (not zero-padding) so crop borders never create
    spurious boundary flags when foreground touches the patch edge.
    """
    r = int(radius)
    k = 2 * r + 1
    pad3d = (r, r, r, r, r, r)
    v = valid.bool()
    lab = labels.long()
    pos_inf = torch.full_like(lab, 1_000_000)
    neg_inf = torch.full_like(lab, -1_000_000)
    for_max = F.pad(torch.where(v, lab, neg_inf).unsqueeze(1).float(),
                    pad3d, mode='constant', value=-1_000_000.0)
    neg_for_min = F.pad((-torch.where(v, lab, pos_inf)).unsqueeze(1).float(),
                        pad3d, mode='constant', value=-1_000_000.0)
    local_max = F.max_pool3d(for_max, kernel_size=k, stride=1, padding=0).squeeze(1)
    local_min = -F.max_pool3d(neg_for_min, kernel_size=k, stride=1, padding=0).squeeze(1)
    return v & (local_max > local_min + 0.5)


def active_foreground_halo(pseudo, valid, radius=4):
    """Pseudo-foreground (pseudo > 0 & valid) dilated by `radius` voxels in 3D."""
    r = int(radius)
    k = 2 * r + 1
    fg = ((pseudo > 0) & valid.bool()).unsqueeze(1).float()
    halo = F.max_pool3d(fg, kernel_size=k, stride=1, padding=r).squeeze(1) > 0.5
    return halo & valid.bool()


def far_background_mask(pseudo, conf, valid, radius=4, tau_hi=0.95):
    """Confident background voxels strictly outside the `radius`-voxel halo of foreground."""
    near_fg = active_foreground_halo(pseudo, valid, radius=radius)
    return valid.bool() & (pseudo == 0) & (~near_fg) & (conf >= float(tau_hi))


def shift_volume_3d(x, shift_zyx):
    """Translate 5D [B, C, D, H, W] or 4D [B, D, H, W] by (dz, dy, dx) with
    replicate padding and return (shifted, single_shift_valid_mask)."""
    dz, dy, dx = (int(s) for s in shift_zyx)
    is_4d = (x.dim() == 4)
    if is_4d:
        x = x.unsqueeze(1)
    _, _, d, h, w = x.shape
    pad = (abs(dx), abs(dx), abs(dy), abs(dy), abs(dz), abs(dz))
    px, py, pz = pad[0], pad[2], pad[4]
    padded = F.pad(x, pad, mode='replicate')
    z0, y0, x0 = pz - dz, py - dy, px - dx
    out = padded[:, :, z0:z0 + d, y0:y0 + h, x0:x0 + w]
    valid = torch.ones((x.shape[0], d, h, w), dtype=torch.bool, device=x.device)
    if dz > 0:
        valid[:, :dz, :, :] = False
    elif dz < 0:
        valid[:, d + dz:, :, :] = False
    if dy > 0:
        valid[:, :, :dy, :] = False
    elif dy < 0:
        valid[:, :, h + dy:, :] = False
    if dx > 0:
        valid[:, :, :, :dx] = False
    elif dx < 0:
        valid[:, :, :, w + dx:] = False
    if is_4d:
        out = out.squeeze(1)
    return out, valid


@torch.no_grad()
def teacher_shifted_probs(model_ema, img_w, shift_zyx):
    """Second weak geometric view of the EMA teacher, aligned back to exact
    original voxel coordinates together with the exact round-trip interior mask."""
    was_training = model_ema.training
    model_ema.eval()
    try:
        inp = img_w.unsqueeze(1) if img_w.dim() == 4 else img_w
        shifted_inp, _ = shift_volume_3d(inp, shift_zyx)
        if img_w.dim() == 4:
            shifted_inp = shifted_inp.squeeze(1)
        logits_s = model_ema(shifted_inp)
        probs_s = logits_s.float().softmax(dim=1)
        inv_shift = (-int(shift_zyx[0]), -int(shift_zyx[1]), -int(shift_zyx[2]))
        aligned_probs, back_interior = shift_volume_3d(probs_s, inv_shift)
        return aligned_probs, back_interior
    finally:
        if was_training:
            model_ema.train()


def pick_shift_dir(seed, step_idx, step_size=1):
    """Deterministic 3D diagonal micro-shift without touching global RNG."""
    idx = (int(seed) * 1000003 + int(step_idx) * 37) % len(SHIFT_DIRS_3D)
    dz, dy, dx = SHIFT_DIRS_3D[idx]
    s = int(step_size)
    return (dz * s, dy * s, dx * s)


def _subsample_1d(vals_1d, max_n=MAX_QUANTILE_SAMPLES):
    """Deterministic strided subsample of a 1D tensor for <0.15ms quantiles."""
    n = int(vals_1d.numel())
    if n <= max_n:
        return vals_1d
    idx = torch.arange(max_n, device=vals_1d.device) * n // max_n
    return vals_1d[idx]


@torch.no_grad()
# 局部裁剪中可能缺少边界或候选体素。检查回退掩码和参数上限命中率，
# 避免将大量相同的截断值误解为稳定的自适应估计。
def fit_patch_js_beta(d_js, cand_mask, fallback_mask, spec: VoxelDetoxSpec):
    """Q90 of Exp(rate) is log(10)/rate. Regularize small JS in nats.

    Fit on the boundary first. For sparse patches use all admitted locations.
    Do not amplify numerical noise or penalize invalid shifted locations.
    """
    betas = d_js.new_zeros(d_js.size(0), dtype=torch.float32)
    for b in range(d_js.size(0)):
        vals = d_js[b][cand_mask[b]]
        if vals.numel() < 64:
            vals = d_js[b][fallback_mask[b]]
        if vals.numel() >= 16:
            q90 = torch.quantile(_subsample_1d(vals.float()), .90)
            rate = math.log(10) / (q90 + 0.005)
            betas[b] = (spec.js_kappa * rate).clamp(spec.js_beta_min, spec.js_beta_max)
    return betas.view(-1, 1, 1, 1)


@torch.no_grad()
def fit_patch_grad_clip_gamma(g_logit_norm, bnd_mask, valid_mask, spec: VoxelDetoxSpec):
    """Fit per-patch Log-Normal distribution ln(g + eps) ~ N(mu_b, sigma_b^2)
    on boundary voxels B_r^{(b)} via robust median & IQR/1.349."""
    bsz = int(g_logit_norm.shape[0])
    dev = g_logit_norm.device
    q_probs = torch.tensor([0.25, 0.50, 0.75], device=dev, dtype=torch.float32)
    gammas = torch.empty(bsz, device=dev, dtype=torch.float32)

    for b in range(bsz):
        region = valid_mask[b] if spec.clip_all_voxels else (bnd_mask[b] & valid_mask[b])
        vals = g_logit_norm[b][region]
        if vals.numel() < 32:
            gammas[b] = float(spec.grad_clip_gamma)
            continue
        log_v = _subsample_1d(vals.float().clamp_min(1e-6).log())
        q25, q50, q75 = torch.quantile(log_v, q_probs)
        sigma = ((q75 - q25) / 1.3489795).clamp_min(0.0)
        g_cap = torch.exp(q50 + float(spec.clip_z) * sigma)
        gammas[b] = g_cap.clamp(float(spec.clip_gamma_min), float(spec.clip_gamma_max))

    return gammas.view(bsz, 1, 1, 1)


@torch.no_grad()
def fit_patch_far_bg_weights(g_weighted, far_bg, act_halo, valid, spec: VoxelDetoxSpec):
    """Fit from two empirical first moments of weighted logit residuals.

    q = far mass / (far + halo mass). Map q smoothly through odds, with
    attenuation half-way between bounds at q=eta. Sparse foreground or
    missing mass pulls the estimate toward a neutral prior.
    """
    bsz = valid.shape[0]
    far = far_bg & valid
    active = act_halo & valid
    n_far = far.flatten(1).sum(1).float()
    n_act = active.flatten(1).sum(1).float()
    n_val = valid.flatten(1).sum(1).float().clamp_min(1)
    m_far = (g_weighted * far).flatten(1).sum(1)
    m_act = (g_weighted * active).flatten(1).sum(1)
    mu = m_far / n_far.clamp_min(1)
    second = (g_weighted.square() * far).flatten(1).sum(1) / n_far.clamp_min(1)
    cv_far = (second - mu.square()).clamp_min(0).sqrt() / (mu + 1e-8)
    a = spec.far_bg_target_flux * m_act
    b = (1 - spec.far_bg_target_flux) * m_far
    estimate = spec.far_bg_min + (spec.far_bg_max - spec.far_bg_min) * a / (a+b).clamp_min(1e-12)
    cred = n_act / (n_act + spec.far_bg_prior_vol * n_val)
    cred = torch.where((n_far > 0) & (a+b > 1e-10), cred, torch.zeros_like(cred))
    alpha = torch.lerp(torch.full_like(estimate, spec.far_bg_prior), estimate, cred)
    alpha = alpha.clamp(spec.far_bg_min, spec.far_bg_max)

    stats = {
        'alpha_bg_mean': float(alpha.mean().item()),
        'alpha_bg_std': float(alpha.std(unbiased=False).item()) if bsz > 1 else 0.0,
        'alpha_bg_min': float(alpha.min().item()),
        'alpha_bg_max': float(alpha.max().item()),
        'far_bg_cv_mean': float(cv_far.mean().item()),
        'far_bg_flux_share_pre': float((m_far / (m_act + m_far + 1e-8)).mean().item()),
    }
    return alpha.view(bsz, 1, 1, 1), stats


def compute_detox_u_loss(student_logits, teacher_logits, valid_u, spec: VoxelDetoxSpec,
                         teacher_probs_alt=None, alt_interior_mask=None, *, patch_rows=None, return_map=False):
    """Compute pure-FixMatch detoxified unsupervised loss with fixed or
    per-patch distribution-fitted adaptive parameters."""
    spec.validate()
    valid = valid_u.bool()
    valid_f = valid.float()
    # 分母是全部有效体素数。若改为入选数，覆盖率降低时剩余体素会被自动放大，
    # 这会改变与原始 FixMatch 的对照条件。空掩码通过下限 1 避免除零。
    den = valid_f.sum().clamp_min(1.0)
    bsz, nclass = int(student_logits.shape[0]), int(student_logits.shape[1])

    if spec.is_identity:
        with torch.no_grad():
            t_probs = teacher_logits.detach().float().softmax(dim=1)
            conf, pseudo = t_probs.max(dim=1)
            sel = (conf >= float(spec.tau_hi)) & valid
        ce_map = F.cross_entropy(student_logits, pseudo.long(), reduction='none')
        loss_u = (ce_map * sel.float()).sum() / den
        m = float(sel.float().sum().item()) / float(den.item())
        diag = {
            'detox_eff_mass': m, 'detox_raw_w_mean': m,
            'detox_bnd_frac': 0.0, 'detox_bnd_w_mean': 0.0,
            'detox_js_mean': 0.0, 'detox_js_bnd_mean': 0.0,
            'detox_beta_mean': 0.0, 'detox_beta_std': 0.0,
            'detox_gamma_mean': 0.0, 'detox_gamma_std': 0.0,
            'detox_farbg_frac': 0.0, 'detox_clipped_frac': 0.0,
            'detox_clipped_bnd_frac': 0.0,
            'alpha_bg_mean': 1.0, 'alpha_bg_std': 0.0,
            'alpha_bg_min': 1.0, 'alpha_bg_max': 1.0,
            'far_bg_cv_mean': 0.0, 'far_bg_flux_share_pre': 0.0,
        }
        if return_map:
            return loss_u, diag, ce_map * sel.float()
        return loss_u, diag

    with torch.no_grad():
        t_logits = teacher_logits.detach().float()
        t_probs = t_logits.softmax(dim=1)
        conf, pseudo = t_probs.max(dim=1)
        s_probs_det = student_logits.detach().float().softmax(dim=1)

        bnd = morphological_boundary_band(pseudo, valid, radius=spec.bnd_radius)
        act_halo = active_foreground_halo(pseudo, valid, radius=spec.far_bg_radius)

        if spec.wide_gate:
            w = wide_linear_gate(conf, spec.tau_lo, spec.tau_hi)
        else:
            w = (conf >= float(spec.tau_hi)).float()

        beta_b = conf.new_zeros((bsz, 1, 1, 1))
        gamma_b = torch.zeros_like(beta_b)
        alpha_b = torch.ones_like(beta_b)
        d_js = torch.zeros_like(conf)
        beta_mean = beta_std = 0.0
        if spec.disagree_mode != 'none':
            if spec.disagree_mode == 'tt_shift':
                if teacher_probs_alt is None:
                    raise ValueError('disagree_mode="tt_shift" requires teacher_probs_alt')
                d_js = js_divergence(t_probs, teacher_probs_alt, dim=1)
                if alt_interior_mask is not None:
                    d_js = torch.where(alt_interior_mask.bool(), d_js, torch.zeros_like(d_js))
            elif spec.disagree_mode == 'ts':
                d_js = js_divergence(t_probs, s_probs_det, dim=1)

            if spec.adaptive_js:
                gate_pos = valid & (w > 0.0)
                cand_mask = bnd & gate_pos
                if spec.disagree_mode == 'tt_shift' and alt_interior_mask is not None:
                    cand_mask = cand_mask & alt_interior_mask.bool()
                    gate_pos = gate_pos & alt_interior_mask.bool()
                beta_b = fit_patch_js_beta(d_js, cand_mask, gate_pos, spec)
                w = w * torch.exp(-beta_b * d_js)
                beta_mean = float(beta_b.mean().item())
                beta_std = float(beta_b.std(unbiased=False).item()) if bsz > 1 else 0.0
            else:
                if spec.js_beta > 0.0:
                    w = w * torch.exp(-float(spec.js_beta) * d_js)
                beta_mean = float(spec.js_beta)
                beta_b.fill_(beta_mean)

        w = w * valid_f

        use_soft_bnd = spec.bnd_mode in ('soft', 'soft_clip')
        use_clip = spec.bnd_mode in ('grad_clip', 'soft_clip')
        onehot_pseudo = F.one_hot(pseudo.clamp(0, nclass - 1), nclass).permute(0, 4, 1, 2, 3).float()
        if use_soft_bnd:
            t_soft = (t_logits / float(spec.bnd_temp)).softmax(dim=1)
            y_tgt = torch.where(bnd.unsqueeze(1), t_soft, onehot_pseudo)
        else:
            y_tgt = onehot_pseudo

        g_logit_norm = (s_probs_det - y_tgt).norm(p=2, dim=1)

        clip_scale = torch.ones_like(conf)
        clipped_mask = torch.zeros_like(valid)
        gamma_mean = gamma_std = 0.0
        if use_clip:
            if spec.adaptive_clip:
                gamma_b = fit_patch_grad_clip_gamma(g_logit_norm, bnd, valid & (w > 0), spec)
                gamma_mean = float(gamma_b.mean().item())
                gamma_std = float(gamma_b.std(unbiased=False).item()) if bsz > 1 else 0.0
            else:
                gamma_b = torch.full((bsz, 1, 1, 1), float(spec.grad_clip_gamma),
                                     device=conf.device, dtype=conf.dtype)
                gamma_mean = float(spec.grad_clip_gamma)
            raw_scale = (gamma_b / g_logit_norm.clamp_min(1e-8)).clamp_max(1.0)
            active_clip_region = (valid if spec.clip_all_voxels else (bnd & valid)) & (w > 0)
            clip_scale = torch.where(active_clip_region, raw_scale, torch.ones_like(raw_scale))
            clipped_mask = active_clip_region & (raw_scale < 0.9999)

        w_pre_bg = w * clip_scale

        far_bg = valid & (pseudo == 0) & (~act_halo) & (conf >= float(spec.tau_hi))
        bg_stats = {
            'alpha_bg_mean': 1.0, 'alpha_bg_std': 0.0,
            'alpha_bg_min': 1.0, 'alpha_bg_max': 1.0,
            'far_bg_cv_mean': 0.0, 'far_bg_flux_share_pre': 0.0,
        }
        if spec.far_bg_mode == 'fixed':
            alpha_val = float(spec.far_bg_weight)
            alpha_b.fill_(alpha_val)
            eff_w = torch.where(far_bg, w_pre_bg * alpha_val, w_pre_bg)
            bg_stats.update(alpha_bg_mean=alpha_val, alpha_bg_min=alpha_val, alpha_bg_max=alpha_val)
        elif spec.far_bg_mode == 'adaptive':
            g_weighted = w_pre_bg * g_logit_norm
            alpha_b, bg_stats = fit_patch_far_bg_weights(
                g_weighted, far_bg, act_halo, valid, spec)
            eff_w = torch.where(far_bg, w_pre_bg * alpha_b, w_pre_bg)
        else:
            eff_w = w_pre_bg

    if use_soft_bnd:
        log_ps = F.log_softmax(student_logits, dim=1)
        ce_map = -(y_tgt * log_ps).sum(dim=1)
    else:
        ce_map = F.cross_entropy(student_logits, pseudo.long(), reduction='none')

    # 检查有效权重总量与边界权重。损失降低既可能来自预测改善，也可能仅是
    # 权重整体缩小，分析时应与相同覆盖率的对照一起报告。
    loss_u = (ce_map * eff_w).sum() / den

    with torch.no_grad():
        if patch_rows is not None:
            n = valid_f.flatten(1).sum(1).clamp_min(1)
            batch = torch.stack([beta_b.flatten(), gamma_b.flatten(), alpha_b.flatten(),
                                 eff_w.flatten(1).sum(1) / n, far_bg.flatten(1).sum(1) / n,
                                 clipped_mask.flatten(1).sum(1) / n], 1)
            patch_rows.extend(batch.cpu().tolist())
        nv = float(den.item())
        nb = float((bnd & valid).float().sum().item())
        diag = {
            'detox_eff_mass': float(eff_w.sum().item()) / nv,
            'detox_raw_w_mean': float(w.sum().item()) / nv,
            'detox_bnd_frac': nb / nv,
            'detox_bnd_w_mean': float((eff_w * bnd.float()).sum().item()) / max(nb, 1.0),
            'detox_js_mean': float((d_js * valid_f).sum().item()) / nv,
            'detox_js_bnd_mean': float((d_js * (bnd & valid).float()).sum().item()) / max(nb, 1.0),
            'detox_beta_mean': beta_mean,
            'detox_beta_std': beta_std,
            'detox_gamma_mean': gamma_mean,
            'detox_gamma_std': gamma_std,
            'detox_farbg_frac': float(far_bg.float().sum().item()) / nv,
            'detox_clipped_frac': float(clipped_mask.float().sum().item()) / nv,
            'detox_clipped_bnd_frac': float((clipped_mask & bnd).float().sum().item()) / max(nb, 1.0),
            **bg_stats,
        }
    if return_map:
        return loss_u, diag, ce_map * eff_w
    return loss_u, diag

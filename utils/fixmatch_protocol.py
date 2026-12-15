"""Shared EMA training conventions. Iterations start at zero."""
import torch

DEFAULT_U_WEIGHT = 1.0


def configure_determinism(enabled):
    """CUDA NLL may still reduce non-deterministically, so compare its scalar separately."""
    import os
    if isinstance(enabled, str):
        enabled = enabled.lower() in ("true", "1", "yes", "on", "y")
    enabled = bool(enabled)
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled
    return enabled


def next_lr(base_lr, step, total_steps):
    """Applied after optimizer.step(), so steps 0 and 1 both use base_lr."""
    return base_lr * (1 - step / total_steps) ** 0.9


def teacher_decay(step):
    return min(1 - 1 / (step + 1), 0.996)


def reference_optimizer(params, lr):
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.001)


def protocol_record(args, cfg):
    """Keep the effective training choices with the weights for resume checks."""
    return dict(deterministic=args.deterministic, mode=args.protocol, seed=args.seed, dataset=args.dataset,
                labelnum=args.labelnum, num=args.num, batch_size=cfg["batch_size"],
                crop=list(cfg["crop_size"]), epochs=cfg["epochs"], lr=cfg["lr"],
                threshold=cfg["conf_thresh"], weight=args.loss_u_weight,
                asU=args.asU, asU_time=args.asU_time, amp=args.amp,
                amp_dtype=args.amp_dtype, gpu_aug=args.gpu_aug, paradigm=args.paradigm)

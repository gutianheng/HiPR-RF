"""Train only the approved modules, with per-stage learning rates and EMA."""
import math

import torch


EPOCHS = {"1A": 30, "1B": 10, "2": 15, "3": 85, "4": 20, "5": 30}
BATCH = {"1A": 128, "1B": 128, "2": 32, "3": 32, "4": 64, "5": 32}
EMA_STAGES = ("2", "3")


def configure(net, stage):
    net.eval().requires_grad_(False)
    net.zero_grad(set_to_none=True)
    groups = []

    def enable(module, rate):
        module.train().requires_grad_(True)
        decayed, exempt = [], []
        for name, p in module.named_parameters():
            (exempt if p.ndim <= 1 or name.endswith("bias") else decayed).append(p)
        for params, wd in ((decayed, 1e-4), (exempt, 0.0)):
            if params:
                groups.append(dict(params=params, weight_decay=wd, lr=rate, base_rate=rate))

    if stage == "1A":
        enable(net.backbone, 1e-3)
        enable(net.contrast, 1e-3)
    if stage in ("1B", "5"):
        enable(net.backbone, 1e-4 if stage == "1B" else 1e-5)
        for name in ("coarse", "coarse_head", "fine", "fine_head"):
            if hasattr(net, name):
                enable(getattr(net, name), 1e-3 if stage == "1B" else 5e-5)
    if stage in EMA_STAGES and hasattr(net, "jepa"):
        student, predictor = {"2": (1e-4, 3e-4), "3": (5e-5, 1e-4)}[stage]
        enable(net.jepa.student, student)
        enable(net.jepa.predictor, predictor)
        net.jepa.teacher.train().requires_grad_(False)
    if stage in ("4", "5"):
        enable(net.head, 1e-3)
        if hasattr(net, "sre"):
            enable(net.sre, 1e-3 if stage == "4" else 5e-5)
    if not groups:
        raise ValueError(f"Stage {stage} has no active modules for {net.variant}")
    optimizer = torch.optim.Adam if stage in ("1A", "1B") else torch.optim.AdamW
    return optimizer(groups, betas=(.9, .999), eps=1e-8)


def lr_for_step(optimizer, stage, update, steps_per_epoch):
    total = steps_per_epoch * EPOCHS[stage]
    if not 0 <= update < total:
        raise ValueError("Learning-rate step is outside the stage budget")
    warmup = 3*steps_per_epoch if stage == "5" else 0
    if update < warmup:
        factor = (update+1)/warmup
    elif stage == "4":
        factor = 1.0
    else:
        fraction = (update-warmup)/max(1, total-warmup-1)
        factor = .5*(1+math.cos(math.pi*fraction))
    for group in optimizer.param_groups:
        group["lr"] = group["base_rate"]*factor


def ema_momentum(update, total):
    if not 0 <= update < total or total < 2:
        raise ValueError("EMA update is outside the stage 2/3 budget")
    return 1-.002*(1+math.cos(math.pi*update/(total-1)))


def mismatch_weight(stage, stage_epoch):
    if stage == "3":
        return .2*min(1., max(0., (stage_epoch-1)/9))
    return 0.

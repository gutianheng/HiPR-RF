"""Known-only stage diagnostics, with paired donor windows and fixed masks."""
import json
from pathlib import Path

import numpy as np
import torch

from calibration import margin_diagnostics
from context_diagnostic import paired_indices, paired_errors, summarize
from jepa import token_mask
from window_dataset import loader


def save_json(path, result):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def collect_residuals(model, windows, inputs, workers):
    model.eval()
    errors, classes, records = [], [], []
    device = inputs.dc.device
    for raw, labels, files, _ in loader(windows, 32, False, workers):
        wave = inputs.iq(raw.to(device, non_blocking=True))
        mask = token_mask(len(raw), device, False)
        candidates = torch.arange(20, device=device).expand(len(raw), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            error = model.jepa(wave, mask, candidates)
        errors.append(error.cpu().numpy())
        classes.append(labels.numpy())
        records.append(windows.names[files.numpy()])
    return tuple(np.concatenate(parts) for parts in (errors, classes, records))


@torch.inference_mode()
def diagnose(model, validation, inputs, manifest, destination, workers, calibrate):
    model.eval()
    device = inputs.dc.device
    directions = {}
    file_indices = {str(validation.names[f]): np.flatnonzero(validation.file_ids==f)
                    for f in np.unique(validation.file_ids)}
    for name, donor in manifest["context_donor"].items():
        targets = file_indices[name]
        sources = file_indices[donor]
        partner = sources[paired_indices(len(targets), len(sources))]
        changes = []
        for i in range(0, len(targets), 32):
            block = [validation[j] for j in targets[i:i+32]]
            target = inputs.iq(torch.stack([item[0] for item in block]).to(device))
            other = inputs.iq(torch.stack([validation[j][0] for j in partner[i:i+32]]).to(device))
            labels = torch.tensor([item[1] for item in block], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                original, shuffled = paired_errors(model.jepa, target, other, labels)
            changes.append((shuffled-original).cpu().numpy())
        directions[name] = np.concatenate(changes)
    report = summarize(directions, manifest)
    np.savez_compressed(destination/"paired-window-deltas.npz", **directions)
    if calibrate:
        errors, classes, records = collect_residuals(model, validation, inputs, workers)
        report["margin"] = margin_diagnostics(errors, classes, records, model.family.cpu().numpy())
    save_json(destination/"context.json", report)
    return report


@torch.no_grad()
def fit_residuals(model, train, inputs, destination, workers):
    model.eval()
    device = inputs.dc.device
    total = torch.zeros((20, 256), dtype=torch.float64, device=device)
    squares = torch.zeros_like(total)
    scalar = torch.zeros(20, dtype=torch.float64, device=device)
    scalar_squares = torch.zeros_like(scalar)
    windows = 0
    for raw, *_ in loader(train, 32, False, workers):
        wave = inputs.iq(raw.to(device, non_blocking=True))
        mask = token_mask(len(raw), device, False)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for start, residual in model.jepa.residual_blocks(wave, mask):
                ix = slice(start, start + residual.size(1))
                values = residual.double()
                total[ix] += values.sum((0, 2))
                squares[ix] += values.square().sum((0, 2))
                mse = residual.square().mean((2, 3)).double()
                scalar[ix] += mse.sum(0)
                scalar_squares[ix] += mse.square().sum(0)
        windows += len(raw)
    if windows != len(train) or windows == 0:
        raise ValueError("Residual statistics require every Known Train window")
    mean = total / (windows * 150)
    sd = (squares / (windows * 150) - mean.square()).clamp_min(0).sqrt()
    scalar_mean = scalar / windows
    scalar_sd = (scalar_squares / windows - scalar_mean.square()).clamp_min(0).sqrt()
    stats = dict(mean=mean, sd=sd, scalar_mean=scalar_mean, scalar_sd=scalar_sd)
    for name, value in stats.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite Known Train residual statistics: {name}")
        getattr(model.sre, name).copy_(value)
    model.sre.calibrated.fill_(True)
    save_json(destination/"residual-moments.json",
              dict(windows=windows, inputs_per_candidate=windows*150, std_floor=1e-6,
                   below_floor=int((sd < 1e-6).sum()), **{k: v.tolist() for k, v in stats.items()}))

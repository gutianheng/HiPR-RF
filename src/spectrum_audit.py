"""Full Known Train spectrum audit and fixed standardization for each recording split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from preprocessing import raw_spectrum, continuous_view, SPECTRUM_EPS
from checkpoint import file_hash
from window_dataset import Windows, loader, fit_spectrum_stats


def describe(total):
    n, low, high, sm, sq, clip, windows, spans, max_span = total
    mean = sm/n
    return dict(windows=int(windows), pixels=int(n), raw_mean=mean,
                raw_std=float(np.sqrt(max(0, sq/n-mean**2))),
                fraction_z_lt_zero=low/n, fraction_z_gt_one=high/n, clip_mse=clip/n,
                mean_noise_sd=.005*spans/windows, max_noise_sd=.005*max_span)


def pool(rows):
    total = np.stack(rows).sum(0)
    total[-1] = max(row[-1] for row in rows)
    return total


@torch.inference_mode()
def audit(root, seed, workers, device):
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        train = Windows(table, ["train"])
    batches = loader(train, 16, False, workers)
    moments = fit_spectrum_stats(batches, device)
    rows = {}
    bounds = {}
    for iq, _, files, _ in batches:
        s = raw_spectrum(iq.to(device, non_blocking=True))
        z = continuous_view(s,moments["mean"],moments["std"])
        axes = (1, 2, 3)
        mini, maxi = s.amin(axes), s.amax(axes)
        span = maxi-mini
        n = torch.ones_like(span)*s[0].numel()
        stats = torch.stack([n, (z<0).sum(axes), (z>1).sum(axes),
                             s.sum(axes, dtype=torch.float64), s.square().sum(axes, dtype=torch.float64),
                             (z-z.clamp(0,1)).square().sum(axes, dtype=torch.float64),
                             torch.ones_like(span), span, span, mini, maxi], dim=1).cpu().numpy()
        for fid, row in zip(files.tolist(), stats, strict=True):
            name = str(train.names[fid])
            if name not in rows:
                rows[name] = row[:9].copy()
                bounds[name] = [row[9], row[10]]
            else:
                rows[name][:8] += row[:8]
                rows[name][8] = max(rows[name][8], row[8])
                bounds[name][0] = min(bounds[name][0], row[9])
                bounds[name][1] = max(bounds[name][1], row[10])
    labels = sorted({name.split("_")[0] for name in rows})
    def summary(names):
        stats = describe(pool([rows[n] for n in names]))
        return dict(stats, raw_min=min(bounds[n][0] for n in names),
                    raw_max=max(bounds[n][1] for n in names),
                    mean_normalized_noise_sd=stats["mean_noise_sd"]/(moments["std"]+SPECTRUM_EPS))
    manifest = root/"manifests"/f"seed-{seed}.json"
    roles = json.loads(manifest.read_bytes())["roles"]
    if set(rows) != {name for name, role in roles.items() if role == "train"}:
        raise ValueError("Audited recordings differ from the frozen training manifest")
    result = dict(seed=seed, manifest_sha256=file_hash(manifest),
                  source="Known Train, all eligible unaugmented windows", moments=moments,
                  all=summary(list(rows)), by_record={n:summary([n]) for n in rows},
                  by_label={label:summary([n for n in rows if n.split("_")[0]==label]) for label in labels})
    path = root/f"spectrum-audit-seed-{seed}.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    tmp.replace(path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = audit(Path.cwd(), args.seed, args.workers, "cuda")
    print(json.dumps(result["all"]), flush=True)

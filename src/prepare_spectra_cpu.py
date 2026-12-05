"""Compute all five full-resolution Known Train audits on a disk-backed CPU instance."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from checkpoint import file_hash
from deflate_reader import DeflateReader
from preprocessing import WINDOW, SPECTRUM_EPS, continuous_view, raw_spectrum
from spectrum_audit import describe, pool


def save(path, obj):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(obj, allow_nan=False))
    partial.replace(path)


def inventory(root):
    records = {}
    for seed in range(5):
        with np.load(root / f"windows-seed-{seed}.npz") as table:
            names, roles, paths = table["names"], table["roles"], table["paths"]
            file_id, starts, channels = table["file_id"], table["starts"], table["selected"]
            for fid in np.flatnonzero(roles == "train"):
                name = str(names[fid])
                select = file_id == fid
                offsets = starts[select]
                path, expected, folds = records.setdefault(name, (str(paths[fid]), offsets, {}))
                if path != paths[fid] or not np.array_equal(expected, offsets):
                    raise ValueError(f"Window indexing differs for {name}")
                folds[seed] = channels[select]
    return records


def scan(record, moments):
    path, offsets, folds = record
    rows = {seed: np.zeros(11, dtype=np.float64) for seed in folds}
    for row in rows.values():
        row[9] = np.inf
        row[10] = -np.inf
    with h5py.File(path, "r") as handle, DeflateReader() as read:
        streams = [[handle[f"RF{ch}_{q}"] for q in "IQ"] for ch in range(2)]
        for i, start in enumerate(offsets):
            by_channel = {}
            for seed, selections in folds.items():
                by_channel.setdefault(int(selections[i]), []).append(seed)
            for channel, seeds in by_channel.items():
                iq = np.stack([read(d, start, start + WINDOW) for d in streams[channel]]).astype(np.float32)
                spectrum = raw_spectrum(torch.from_numpy(iq)[None])
                if moments is None:
                    low, high = torch.aminmax(spectrum)
                    span = (high - low).item()
                    raw = (spectrum.sum(dtype=torch.float64).item(),
                           spectrum.square().sum(dtype=torch.float64).item())
                    for seed in seeds:
                        row = rows[seed]
                        row[0] += spectrum.numel()
                        row[3:5] += raw
                        row[6:8] += (1, span)
                        row[8] = max(row[8], span)
                        row[9] = min(row[9], low.item())
                        row[10] = max(row[10], high.item())
                else:
                    for seed in seeds:
                        stats = moments[seed]
                        z = continuous_view(spectrum, stats["mean"], stats["std"])
                        row = rows[seed]
                        row[1] += (z < 0).sum().item()
                        row[2] += (z > 1).sum().item()
                        row[5] += (z - z.clamp(0, 1)).square().sum(dtype=torch.float64).item()
    return {seed: (row.tolist() if moments is None else row[[1, 2, 5]].tolist())
            for seed, row in rows.items()}


@torch.inference_mode()
def run(root):
    manifests = [file_hash(root / "manifests" / f"seed-{s}.json") for s in range(5)]
    sources = [Path(__file__), root / "preprocessing.py", root / "deflate_reader.py", root / "spectrum_audit.py"]
    identity = manifests + [file_hash(p) for p in sources]
    identity += [file_hash(root / f"windows-seed-{s}.npz") for s in range(5)]
    cache = root / "spectrum-audit-progress" / hashlib.sha256("".join(identity).encode()).hexdigest()
    cache.mkdir(exist_ok=True, parents=True)
    records = inventory(root)
    rows = [{} for _ in manifests]
    moments = None
    for phase in ("moments", "distribution"):
        for idx, (name, record) in enumerate(sorted(records.items()), 1):
            path = cache / f"{name}.{phase}.json"
            if not path.exists():
                save(path, scan(record, moments))
                print(f"{phase} {idx}/{len(records)} {name}", flush=True)
            for seed, values in json.loads(path.read_bytes()).items():
                if moments is None:
                    rows[int(seed)][name] = np.array(values)
                else:
                    rows[int(seed)][name][[1, 2, 5]] = values
        if moments is None:
            moments = []
            for group in rows:
                stats = describe(pool([row[:9] for row in group.values()]))
                moments.append(dict(mean=stats["raw_mean"], std=stats["raw_std"], pixels=stats["pixels"]))
    for seed, group in enumerate(rows):
        def summary(names):
            selected = [group[n] for n in names]
            stats = describe(pool([row[:9] for row in selected]))
            return dict(stats, raw_min=min(row[9] for row in selected), raw_max=max(row[10] for row in selected),
                        mean_normalized_noise_sd=stats["mean_noise_sd"] / (moments[seed]["std"] + SPECTRUM_EPS))
        roles = json.loads((root / "manifests" / f"seed-{seed}.json").read_bytes())["roles"]
        if set(group) != {name for name, role in roles.items() if role == "train"}:
            raise ValueError("Incomplete Known Train coverage")
        result = dict(seed=seed, manifest_sha256=manifests[seed], moments=moments[seed],
                      source="Known Train, all eligible unaugmented windows",
                      all=summary(group), by_record={n: summary([n]) for n in group},
                      by_label={label: summary(n for n in group if n.split("_")[0] == label)
                                for label in sorted({n.split("_")[0] for n in group})})
        budget = json.loads((root / f"budget-seed-{seed}.json").read_bytes())
        if result["all"]["windows"] != budget["role_windows"]["train"]:
            raise ValueError("Incomplete Known Train window coverage")
        save(root / f"spectrum-audit-seed-{seed}.json", result)
        print(f"complete seed={seed} windows={result['all']['windows']}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path.cwd())

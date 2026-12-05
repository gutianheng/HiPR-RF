"""Publish train-only scaling as soon as the first CPU spectrum pass is complete."""
import hashlib
import json
from pathlib import Path

import numpy as np

from checkpoint import file_hash


def load_scaling(root, seed):
    path = root / f"spectrum-scaling-seed-{seed}.json"
    if not path.exists():
        path = root / f"spectrum-audit-seed-{seed}.json"
    data = json.loads(path.read_bytes())
    manifest = root / "manifests" / f"seed-{seed}.json"
    if data["seed"] != seed or data["manifest_sha256"] != file_hash(manifest):
        raise ValueError("Spectrum scaling does not match the training manifest")
    return data


def publish(root):
    from prepare_spectra_cpu import inventory, save
    from spectrum_audit import describe, pool

    manifests = [file_hash(root / "manifests" / f"seed-{s}.json") for s in range(5)]
    source = ("prepare_spectra_cpu.py", "preprocessing.py", "deflate_reader.py", "spectrum_audit.py")
    identity = manifests + [file_hash(root / n) for n in source]
    identity += [file_hash(root / f"windows-seed-{s}.npz") for s in range(5)]
    cache = root / "spectrum-audit-progress" / hashlib.sha256("".join(identity).encode()).hexdigest()
    records = inventory(root)
    rows = [[] for _ in manifests]
    for name, (_, offsets, folds) in sorted(records.items()):
        saved = json.loads((cache / f"{name}.moments.json").read_bytes())
        if set(map(int, saved)) != set(folds):
            raise ValueError(f"Unexpected folds for {name}")
        for key, value in saved.items():
            row = np.array(value)
            if (row.shape != (11,) or not np.isfinite(row).all() or row[6] != len(offsets)
                    or row[0] != len(offsets) * 775**2 or row[9] > row[10]):
                raise ValueError(f"Incomplete spectrum moments for {name}")
            rows[int(key)].append(row)
    for seed, group in enumerate(rows):
        summary = describe(pool([row[:9] for row in group]))
        expected = json.loads((root / f"budget-seed-{seed}.json").read_bytes())["role_windows"]["train"]
        if summary["windows"] != expected or summary["raw_std"] <= 0:
            raise ValueError(f"Invalid full training moments for seed {seed}")
        moments = dict(mean=summary["raw_mean"], std=summary["raw_std"], pixels=summary["pixels"])
        result = dict(seed=seed, manifest_sha256=manifests[seed], moments=moments,
                      source="Known Train, all eligible unaugmented windows",
                      all=dict(windows=expected, raw_min=min(row[9] for row in group),
                               raw_max=max(row[10] for row in group)))
        save(root / f"spectrum-scaling-seed-{seed}.json", result)
        print(seed, expected, moments, flush=True)


if __name__ == "__main__":
    publish(Path.cwd())

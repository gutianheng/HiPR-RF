"""Verify recording identity, continuous windows and split-local training budgets."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from optimization import BATCH, EPOCHS, EMA_STAGES
from preprocessing import window_offsets


def verify(root):
    readiness = json.loads((root / "download-ready.json").read_bytes())
    if (readiness["verified_count"], readiness["expected_count"]) != (342, 342):
        raise ValueError("Full SHA-256 readback has not verified the 342 approved recordings")
    ledger = {entry["name"]: entry for entry in map(
        json.loads, (root / "record-sha256.jsonl").read_text().splitlines())}
    def expected_positions(entry):
        with h5py.File(entry["path"], "r") as recording:
            dtype = np.dtype("float64")
            datasets = [recording[f"RF{rx}_{q}"] for rx in (0, 1) for q in "IQ"]
            shapes = {part.shape for part in datasets}
            if len(shapes) != 1 or any(part.dtype != dtype for part in datasets):
                raise ValueError(f"Unexpected source layout for {entry['name']}")
            shape, = shapes
            if len(shape) != 2 or shape[0] != 1:
                raise ValueError(f"Unexpected source dimensions for {entry['name']}")
        return np.fromiter(window_offsets(shape[1]), dtype=np.int64)

    expected = {name: expected_positions(entry) for name, entry in ledger.items()}
    digests = json.loads((root / "manifests/sha256.json").read_bytes())
    results = []
    for seed in range(5):
        folder = root / "manifests"
        source = (folder / f"seed-{seed}.json").read_bytes()
        if hashlib.sha256(source).hexdigest() != digests[str(seed)]:
            raise ValueError(f"Seed {seed}: frozen manifest checksum differs")
        manifest = json.loads(source)
        roles = manifest["roles"]
        original_source = (folder / f"original-seed-{seed}.json").read_bytes()
        if hashlib.sha256(original_source).hexdigest() != manifest["original_sha256"]:
            raise ValueError(f"Seed {seed}: original manifest checksum differs")
        original = json.loads(original_source)
        test_roles = {"known_test", "unknown_test"}
        if {n:r for n,r in roles.items() if r in test_roles} != {n:r for n,r in original.items() if r in test_roles}:
            raise ValueError(f"Seed {seed}: locked test membership changed")
        if Counter(roles.values()) != Counter(train=169, validation=40, known_test=69, unknown_test=64):
            raise ValueError(f"Seed {seed}: unexpected recording counts")
        donors = manifest["context_donor"]
        if set(donors) != {name for name, role in roles.items() if role == "validation"}:
            raise ValueError(f"Seed {seed}: validation pair coverage differs")
        for name, donor in donors.items():
            if donor == name or donors.get(donor) != name or name.split("_")[0] != donor.split("_")[0]:
                raise ValueError(f"Seed {seed}: invalid context pairing for {name}")
        budget = json.loads((root / f"budget-seed-{seed}.json").read_bytes())
        with np.load(root / f"windows-seed-{seed}.npz") as table:
            names = table["names"]
            if dict(zip(names, table["roles"], strict=True)) != roles or set(names) != set(ledger):
                raise ValueError(f"Seed {seed}: window index differs from approved recordings")
            for name, digest, path in zip(names, table["hashes"], table["paths"], strict=True):
                entry = ledger[name]
                if digest != entry["sha256"] or path != entry["path"] or Path(path).stat().st_size != entry["size"]:
                    raise ValueError(f"Seed {seed}: recording provenance differs for {name}")
            position = table["starts"]
            file_id = table["file_id"]
            channel = table["selected"]
            if not (len(position) == len(file_id) == len(channel)):
                raise ValueError(f"Seed {seed}: incomplete window metadata")
            if ((file_id < 0).any() or (file_id >= len(names)).any() or
                    not np.array_equal(np.unique(file_id), np.arange(len(names)))):
                raise ValueError(f"Seed {seed}: invalid or missing recording in window index")
            if ((position < 0).any() or (position % 10_000_000 % 300_000 != 0).any()
                    or (position // 10_000_000 != (position + 299_999) // 10_000_000).any()
                    or not np.isin(channel, (0, 1)).all()):
                raise ValueError(f"Seed {seed}: invalid window boundary or channel")
            same_file = file_id[1:] == file_id[:-1]
            if (np.diff(file_id) < 0).any() or (np.diff(position)[same_file] < 300_000).any():
                raise ValueError(f"Seed {seed}: recording order or window overlap")
            boundaries = np.r_[0, np.flatnonzero(~same_file) + 1, len(file_id)]
            for fid, (first, last) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
                if not np.array_equal(position[first:last], expected[names[fid]]):
                    raise ValueError(f"Seed {seed}: complete-window coverage differs for {names[fid]}")
            if not np.isfinite(table["dc"]).all() or not np.isfinite(table["scale"]) or table["scale"] <= 0:
                raise ValueError(f"Seed {seed}: invalid I/Q normalization")
            window_counts = Counter(table["roles"][file_id].tolist())
            steps = {stage: window_counts["train"] // batch for stage, batch in BATCH.items()}
            ema_steps = sum(steps[stage] * EPOCHS[stage] for stage in EMA_STAGES)
            if (window_counts != budget["role_windows"] or steps != budget["successful_steps_planned_per_epoch"]
                    or ema_steps != budget["ema_steps"]):
                raise ValueError(f"Seed {seed}: update budget differs from window index")
            result = dict(seed=seed, manifest_sha256=digests[str(seed)], windows=budget["role_windows"],
                          validation_directions=len(donors),
                          channel_counts=np.bincount(channel, minlength=2).tolist(),
                          low_activity_windows=int(table["low_activity"].sum()),
                          steps_per_epoch=budget["successful_steps_planned_per_epoch"],
                          ema_steps=budget["ema_steps"])
        results.append(result)
    return results


if __name__ == "__main__":
    root = Path.cwd()
    result = verify(root)
    path = root / "data-preflight.json"
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    for split in result:
        print(json.dumps(split), flush=True)

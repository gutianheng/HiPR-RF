"""Index all verified MATs once, then fit the channel decision on each training split."""
import json
import os
import time
from pathlib import Path

import numpy as np

from preprocessing import inspect_record, fit_channel_rules, select_channels, fit_iq_moments
from storage_inventory import inventory
from optimization import BATCH, EPOCHS, EMA_STAGES


def save_arrays(path, **arrays):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as out:
        np.savez(out, **arrays)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def index_records(root, expected):
    index = root/"record-sha256.jsonl"
    folder = root/"window-metadata"
    folder.mkdir(exist_ok=True)
    indexed = {}
    while len(indexed) < expected:
        if index.exists():
            for line in index.read_text().splitlines():
                record = json.loads(line)
                name = record["name"]
                if name in indexed:
                    continue
                out = folder/(record["sha256"] + ".npz")
                if not out.exists():
                    if os.environ.get("RF_FAST_DEFLATE") == "1":
                        from deflate_reader import DeflateReader

                        with DeflateReader() as read:
                            starts, powers, means = inspect_record(record["path"], read)
                    else:
                        starts, powers, means = inspect_record(record["path"])
                    save_arrays(out, starts=starts, powers=powers, means=means)
                indexed[name] = dict(record, metadata=str(out))
                print(f"indexed {len(indexed)}/{expected} {name}", flush=True)
        if len(indexed) < expected:
            time.sleep(20)
    return indexed


def fit_split(root, indexed, seed):
    manifest = json.loads((root/"manifests"/f"seed-{seed}.json").read_bytes())
    names = sorted(manifest["roles"])
    if set(names) != set(indexed):
        raise ValueError("Observed and frozen record memberships differ")
    starts, powers, means, file_ids = [], [], [], []
    train, background = [], []
    for i, name in enumerate(names):
        with np.load(indexed[name]["metadata"]) as data:
            starts.append(data["starts"])
            powers.append(data["powers"])
            means.append(data["means"])
        count = len(starts[-1])
        file_ids.append(np.full(count, i, dtype=np.int16))
        train.append(np.full(count, manifest["roles"][name]=="train"))
        background.append(np.full(count, name.startswith("T0000_")))
    starts, powers, means, file_ids, train, background = map(np.concatenate, (starts, powers, means, file_ids, train, background))
    reference, thresholds = fit_channel_rules(powers[train], background[train])
    selected, scores, weak = select_channels(powers, reference, thresholds)
    loc = np.arange(len(selected))
    scalar_power = powers[loc, selected].mean(-1)
    dc, scale = fit_iq_moments(scalar_power[train], means[loc, selected][train])
    save_arrays(root/f"windows-seed-{seed}.npz", starts=starts, file_id=file_ids,
                names=np.array(names), hashes=np.array([indexed[n]["sha256"] for n in names]),
                paths=np.array([indexed[n]["path"] for n in names]), roles=np.array([manifest["roles"][n] for n in names]),
                selected=selected.astype(np.uint8), activity=scores, low_activity=weak,
                reference=reference, thresholds=thresholds, rms=np.sqrt(scalar_power), dc=dc, scale=scale)
    roles = np.array([manifest["roles"][name] for name in names])[file_ids]
    role_counts = {role: int((roles==role).sum()) for role in np.unique(roles)}
    batch, epochs = BATCH, EPOCHS
    per_epoch = {stage: role_counts["train"]//b for stage, b in batch.items()}
    budget = dict(seed=seed, role_windows=role_counts, successful_steps_planned_per_epoch=per_epoch,
                  windows_omitted_per_epoch={stage:role_counts["train"]%b for stage,b in batch.items()},
                  epochs=epochs, ema_steps=sum(epochs[s]*per_epoch[s] for s in EMA_STAGES))
    summary = root/f"budget-seed-{seed}.json"
    temp = summary.with_suffix(".partial")
    temp.write_text(json.dumps(budget, indent=2))
    temp.replace(summary)
    print(f"seed={seed} train_windows={train.sum()} all_windows={len(train)}", flush=True)


if __name__ == "__main__":
    root = Path.cwd()
    count = inventory(root/"archive-index.jsonl")["selected_mat"]
    indexed = index_records(root, count)
    for seed in range(5):
        fit_split(root, indexed, seed)

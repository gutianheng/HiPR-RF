"""Verify the requested baseline results and stop this AutoDL instance."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import torch

from calibration import known_threshold
from checkpoint import file_hash
from diagnose import save_json
from final_eval import metrics


def verify(root, s3r_epochs=252):
    runs = root / "runs"
    digest = file_hash(root / "manifests/seed-0.json")
    reference = json.loads((runs / "baseline-comparison.json").read_bytes())
    assert reference["manifest_hash"] == digest and reference["seed"] == 0
    selected = {}
    with np.load(root / "windows-seed-0.npz") as table:
        names, roles = table["names"], table["roles"]
        window_files = table["file_id"]
    for method in ("s3r", "arpl", "mls"):
        folder = runs / "seed-0" / method
        report = json.loads((folder / "metrics.json").read_bytes())
        threshold = json.loads((folder / "threshold.json").read_bytes())
        assert (report["variant"], report["seed"]) == (method, 0)
        assert threshold["manifest_hash"] == report["manifest_hash"] == digest
        checkpoint = folder / "latest.pt"
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        if method == "s3r":
            assert len(state["history"]) == threshold["epoch"] == s3r_epochs
        else:
            assert state["progress"]["epoch"] == {"arpl": 100, "mls": 599}[method]
            assert threshold["weights_sha256"] == file_hash(checkpoint)
        del state
        with np.load(folder / "validation-scores.npz") as val, np.load(folder / "test-scores.npz") as test:
            val_files, test_files = val["file_id"], test["file_id"]
            assert np.array_equal(val_files, window_files[roles[window_files] == "validation"])
            assert np.array_equal(test_files, window_files[np.isin(roles[window_files], ("known_test", "unknown_test"))])
            assert np.isfinite(val["score"]).all() and np.isfinite(test["score"]).all()
            tau = known_threshold(val["score"], val_files)
            assert tau == report["tau"] == threshold["tau"]
            assert np.array_equal(test["accepted"], test["score"] >= tau)
            assert all(report[k] == value for k, value in metrics(test, names, tau).items())
        row = reference["metrics"][method]
        assert all(report[k] == value for k, value in row.items())
        selected[method] = row
    return dict(instance=socket.gethostname(), seed=0, manifest_hash=digest, metrics=selected,
                verified_at=time.strftime("%F %T %z"))


def main(expected_host):
    if socket.gethostname() != expected_host:
        raise RuntimeError("Shutdown is authorized for a different instance")
    root = Path.cwd()
    exit_path = root / "remaining-baselines.exit"
    while not exit_path.is_file() or not exit_path.read_text().strip():
        time.sleep(5)
    if exit_path.read_text().strip() != "0":
        raise RuntimeError("Baseline training or reporting failed")
    report = verify(root)
    runs = root / "runs"
    save_json(runs / "baseline-shutdown-verification.json", report)
    print(json.dumps(report), flush=True)
    os.sync()
    for _ in range(120):
        if (runs / "baseline-results-saved-locally").exists():
            break
        time.sleep(1)
    print("Invoking AutoDL shutdown", time.strftime("%F %T %z"), flush=True)
    os.sync()
    subprocess.run(["/usr/bin/shutdown"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-host", required=True)
    main(parser.parse_args().expected_host)

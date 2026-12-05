"""Evaluate both IG-OpenMax variants at the native and common operating points."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from native_data import NativeSpectra
from open_rfnet.metrics import open_set_metrics
from open_rfnet.openmax import calibrate_openmax, fit_openmax
from open_rfnet.training import load_checkpoint, make_loader

from calibration import known_threshold
from checkpoint import file_hash
from continuous_gan import RealClassifierSpectra, SpectralRange
from diagnose import save_json
from final_eval import metrics
from window_dataset import Windows


@torch.inference_mode()
def activation_vectors(model, batches, device):
    logits, labels = [], []
    model.eval()
    for images, targets, _ in batches:
        logits.append(model(images.to(device, non_blocking=True)).float().cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def score_activations(logits, labels, file_ids, fitted):
    probabilities = calibrate_openmax(torch.from_numpy(logits), fitted, alpha=3).numpy()
    known = probabilities[:, :20]
    best = known.max(axis=1)
    return dict(score=best - probabilities[:, 20], pred=known.argmax(axis=1),
                known_label=np.where(labels == 20, -1, labels), file_id=file_ids,
                probabilities=probabilities, native_prediction=probabilities.argmax(axis=1))


def evaluate(root, seed, variant, native_manifest, workers):
    native = variant == "openrfnet-native"
    if native != (native_manifest is not None):
        raise ValueError("Supply a recording-grouped cache manifest only for Open-RFNet-Native")
    manifest = root/"manifests"/f"seed-{seed}.json"
    roles = json.loads(manifest.read_bytes())["roles"]
    names = np.array(sorted(roles))
    file_ids = {name: i for i, name in enumerate(names)}
    out = root/"runs"/f"seed-{seed}"/variant
    cfg = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())
    training = dict(cfg["training"], num_workers=workers)
    device = torch.device("cuda")
    checkpoint = out/"open.pt"
    model = load_checkpoint(checkpoint, device)
    if not native:
        transform = SpectralRange.from_audit(root/f"spectrum-audit-seed-{seed}.json", seed)

    def data(role):
        accepted_roles = {"train": ["train"], "val": ["validation"], "test": ["known_test","unknown_test"]}[role]
        if native:
            ds = NativeSpectra(native_manifest, role)
            if any(roles[r["source"]] not in accepted_roles for r in ds.records):
                raise ValueError("A native sample does not belong to this recording partition")
            ids = np.array([file_ids[r["source"]] for r in ds.records], dtype=np.int32)
            positions = dict(offsets=np.array([r["offsets"] for r in ds.records]),
                             channels=np.array([r["channel"] for r in ds.records]))
        else:
            with np.load(root/f"windows-seed-{seed}.npz") as table:
                windows = Windows(table, accepted_roles)
            if not np.array_equal(windows.names, names):
                raise ValueError("Unexpected recording order in window table")
            ds = RealClassifierSpectra(windows, transform)
            ids = windows.file_ids
            positions = dict(starts=windows.starts, channels=windows.channels)
        return make_loader(ds, training, shuffle=False), ids, positions

    # Only training logits enter Weibull estimation. Validation fixes the operating point.
    batches, _, _ = data("train")
    logits, labels = activation_vectors(model, batches, device)
    fitted = fit_openmax(logits, labels, logits.argmax(axis=1), 20, tail_size=20)
    fitted["alpha"] = 3
    save_json(out/"openmax-evaluated.json", fitted)
    provenance = dict(manifest_hash=file_hash(manifest), weights_sha256=file_hash(checkpoint),
                      seed=seed, variant=variant, score_definition="max(P_known) - P_unknown")
    for role in ("val", "test"):
        batches, ids, positions = data(role)
        logits, labels = activation_vectors(model, batches, device)
        result = score_activations(logits, labels, ids, fitted)
        if role == "val":
            if (result["known_label"] < 0).any():
                raise ValueError("Unknown validation sample in threshold calibration")
            tau = known_threshold(result["score"], ids)
            save_json(out/"threshold.json", dict(provenance, tau=tau))
            stem = "validation"
        else:
            stem = "test"
        np.savez_compressed(out/f"{stem}-scores.npz", **result, **positions, names=names,
                            accepted=result["score"] >= tau)
    report = metrics(result, names, tau)
    report["native"] = open_set_metrics(np.where(labels < 0, 20, labels), result["native_prediction"], 20)
    save_json(out/"metrics.json", dict(report, **provenance, tau=tau))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(5), required=True)
    parser.add_argument("--variant", choices=["openrfnet-native", "openrfnet-continuous"], required=True)
    parser.add_argument("--native-manifest", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    evaluate(Path.cwd(),args.seed,args.variant,args.native_manifest,args.workers)

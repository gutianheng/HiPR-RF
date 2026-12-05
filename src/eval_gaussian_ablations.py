"""Inference-time ablations of the frozen Seed 0 Gaussian Ours checkpoint."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from calibration import known_threshold
from checkpoint import file_hash
from diagnose import save_json
from final_eval import metrics, weights
from gaussian_ours import GaussianOurs
from stages import Inputs
from training_spectrum import load_scaling
from window_dataset import Windows, loader


VARIANTS = ("w/o Hierarchical", "w/o JEPA", "w/o ARPL")
NO_LEFT_BRANCH = "w/o Hierarchical + Open-RFNet"


@torch.inference_mode()
def score(model, inputs, dataset, role, workers, batch_size, remove_left_branch=False):
    variants = (NO_LEFT_BRANCH,) if remove_left_branch else VARIANTS
    rows = {name: [] for name in variants}
    seen = 0
    started = time.monotonic()
    for batch_index, (raw, labels, files, _) in enumerate(loader(dataset, batch_size, False, workers), 1):
        raw = raw.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if remove_left_branch:
                zero_fine = torch.zeros((len(raw), model.fine_head.in_features), device=raw.device,
                                         dtype=torch.bfloat16)
                batch_logits = (model(raw, inputs, "4", cached=zero_fine)[0],)
            else:
                fine = model.fine(model.backbone_features(raw, inputs))
                without_coarse = model(raw, inputs, "4", cached=fine)[0]
                if batch_index == 1:
                    torch.testing.assert_close(without_coarse, model(raw, inputs, "5")[0], rtol=0, atol=0)
                no_jepa_input = torch.cat((fine, fine.new_zeros((len(fine), 20 * 32))), dim=1)
                without_jepa = model.head(model.joint_projector(no_jepa_input))[0]
                without_arpl = model.fine_head(fine).float()
                batch_logits = (without_coarse, without_jepa, without_arpl)
        for name, logits in zip(variants, batch_logits, strict=True):
            if not torch.isfinite(logits).all():
                raise ValueError(f"Nonfinite {name} logits")
            best, pred = logits.max(1)
            rows[name].append(dict(score=best.cpu().numpy(), pred=pred.cpu().numpy(),
                                   logits=logits.cpu().numpy(), known_label=labels.numpy(),
                                   file_id=files.numpy()))
        seen += len(raw)
        if batch_index % 100 == 0 or seen == len(dataset):
            elapsed = time.monotonic() - started
            print(json.dumps(dict(event="progress", role=role, windows=seen, total=len(dataset),
                                  seconds=round(elapsed, 2))), flush=True)
    result = {
        name: {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
        for name, chunks in rows.items()
    }
    for item in result.values():
        if not np.array_equal(item["file_id"], dataset.file_ids):
            raise ValueError("Unexpected window order")
    return result


def check_reference(new, original, windows, test):
    for key in ("file_id", "known_label"):
        np.testing.assert_array_equal(new[key], original[key])
    if test:
        for key, expected in (("starts", windows.starts), ("channels", windows.channels), ("names", windows.names)):
            np.testing.assert_array_equal(original[key], expected)
    return dict(windows=len(new["score"]), predictions_identical=int((new["pred"] == original["pred"]).sum()),
                logits_bitwise_equal=bool(np.array_equal(new["logits"], original["logits"])),
                maximum_logit_difference=float(np.max(np.abs(new["logits"] - original["logits"]))))


def run(root, workers, remove_left_branch=False):
    base = root / "runs/seed-0/ours-gaussian"
    output = base / ("inference-no-left-step32400" if remove_left_branch else "inference-ablations-step32400")
    output.mkdir(exist_ok=True)
    guard = (output / "run.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = root / "manifests/seed-0.json"
    table = root / "windows-seed-0.npz"
    checkpoint = base / "stage-5/best.pt"
    threshold = json.loads((base / "threshold.json").read_bytes())
    audit = json.loads((base / "weight-audit.json").read_bytes())
    original_report = json.loads((base / "metrics.json").read_bytes())
    checkpoint_hash = file_hash(checkpoint)
    manifest_hash = file_hash(manifest)
    if (checkpoint_hash != threshold["weights_sha256"] or manifest_hash != audit["manifest_hash"]
            or file_hash(table) != audit["window_table_sha256"]):
        raise ValueError("Checkpoint or dataset identity mismatch")
    for file, expected in audit["training_code_sha256"].items():
        if file_hash(root / file) != expected:
            raise ValueError(f"Training model source mismatch: {file}")
    split_roles = json.loads(manifest.read_bytes())["roles"]
    config = yaml.safe_load((root / "Open-RFNet/configs/paper.yaml").read_bytes())["model"]
    model = GaussianOurs(config)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    progress = state["progress"]
    if (progress["stage"], progress["step"], progress["identity"]) != ("5", 32400, audit):
        raise ValueError("Expected the frozen Stage 5 step 32400 checkpoint")
    model.load_state_dict(state["model"], strict=True)
    del state
    if remove_left_branch:
        # Keep the cached-feature interface, and make accidental left-side execution fail.
        from torch import nn
        for name in ("backbone", "fine", "coarse", "coarse_head"):
            setattr(model, name, nn.Module())
    model.requires_grad_(False).cuda().eval()

    scaling = load_scaling(root, 0)
    with np.load(table) as window_table:
        if dict(zip(window_table["names"], window_table["roles"], strict=True)) != split_roles:
            raise ValueError("Recording assignments differ from the audited manifest")
        inputs = Inputs(window_table["dc"], window_table["scale"], scaling["moments"], "cuda")
        valid = Windows(window_table, ["validation"])
        test = Windows(window_table, ["known_test", "unknown_test"])
    if (len(valid), len(np.unique(valid.file_ids)), len(test), len(np.unique(test.file_ids))) != (20163, 40, 68145, 133):
        raise ValueError("Unexpected validation or test coverage")

    batch = json.loads((base / "gpu-preflight.json").read_bytes())["physical_sizes"]["5"]
    print(json.dumps(dict(event="start", gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                          checkpoint_step=32400, batch=batch, remove_left_branch=remove_left_branch)), flush=True)
    val_rows = score(model, inputs, valid, "validation", workers, batch, remove_left_branch)
    thresholds = {name: known_threshold(row["score"], row["file_id"]) for name, row in val_rows.items()}
    save_json(output / "thresholds.json", thresholds)
    test_rows = score(model, inputs, test, "test", workers, batch, remove_left_branch)
    evaluated = next(iter(val_rows))
    with np.load(base / "validation-scores.npz") as ref:
        val_comparison = check_reference(val_rows[evaluated], ref, valid, False)
    with np.load(base / "test-scores.npz") as ref:
        comparison = check_reference(test_rows[evaluated], ref, test, True)
        new_accept = test_rows[evaluated]["score"] >= thresholds[evaluated]
        comparison["accept_decisions_identical"] = int((new_accept == ref["accepted"]).sum())

    compact = lambda report: {k: v for k, v in report.items() if isinstance(v, (int, float))}
    summaries = {"Full Ours": compact(original_report)}
    for index, name in enumerate(val_rows, 1):
        tau = thresholds[name]
        row = test_rows[name]
        validation = val_rows[name]
        np.savez_compressed(output / f"validation-{index}.npz", **validation)
        np.savez_compressed(output / f"test-{index}.npz", **row, names=test.names, starts=test.starts,
                            channels=test.channels, accepted=row["score"] >= tau)
        report = metrics(row, test.names, tau)
        vweights = weights(validation["file_id"])
        report["validation_known_accept"] = float(np.average(validation["score"] >= tau, weights=vweights))
        report["validation_accuracy"] = float(np.average(validation["pred"] == validation["known_label"],
                                                         weights=vweights))
        if any(not math.isfinite(v) for v in compact(report).values()):
            raise ValueError(f"Nonfinite metric for {name}")
        summaries[name] = dict(compact(report), tau=tau)
        save_json(output / f"metrics-{index}.json", dict(report, variant=name, tau=tau))
    interventions = {
        VARIANTS[0]: "Skip Coarse MLP and Coarse classifier at inference",
        VARIANTS[1]: "Skip JEPA and residual projector. Zero the 640 candidate feature slots",
        VARIANTS[2]: "Use the saved Stage 1B Fine classifier on the frozen Stage 5 Fine features",
        NO_LEFT_BRANCH: "Remove Open-RFNet and coarse/fine MLPs. Zero the 128 Fine feature slots",
    }
    result = dict(checkpoint_step=32400, checkpoint_sha256=checkpoint_hash, manifest_hash=manifest_hash,
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  validation_windows=len(valid), validation_recordings=40, test_windows=len(test),
                  test_recordings=133, optimizer_updates=0,
                  interventions={name: interventions[name] for name in val_rows},
                  hierarchy_check=dict(validation=val_comparison, test=comparison), metrics=summaries)
    save_json(output / "summary.json", result)
    print(json.dumps(dict(event="complete", hierarchy_check=result["hierarchy_check"],
                          metrics=summaries)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--remove-left-branch", action="store_true")
    options = parser.parse_args()
    run(Path.cwd(), options.workers, options.remove_left_branch)

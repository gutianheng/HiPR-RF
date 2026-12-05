"""Exercise the complete Ours inference graph on real Known Train data before renting a GPU."""
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from checkpoint import file_hash
from diagnose import save_json
from jepa import token_mask
from ours import Ours, PROTOCOL
from stages import Inputs
from training_spectrum import load_scaling
from window_dataset import Windows


def check(root):
    seed = 0
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    audit = load_scaling(root, seed)
    digest = file_hash(root / "manifests/seed-0.json")
    if audit["manifest_sha256"] != digest:
        raise ValueError("Unexpected split for spectrum calibration")
    with np.load(root / "windows-seed-0.npz") as table:
        data = Windows(table, ["train"])
        inputs = Inputs(table["dc"], table["scale"], audit["moments"], "cpu")
    raw, label, fid, _ = data[len(data) // 2]
    config = yaml.safe_load((root / "Open-RFNet/configs/paper.yaml").read_bytes())["model"]
    model = Ours(config).eval()
    # Only the Stage 3 checkpoint can supply trained SRE moments. Use its initial
    # identity buffers for this shape, inference and gradient-flow check.
    with torch.no_grad():
        spectrum = inputs.spectrum(raw[None])
        outputs = model(spectrum, inputs.iq(raw[None]), token_mask(1, "cpu", False))
    logits, distances, mse, fine, coarse, features = outputs
    expected = [(1, 20), (1, 20), (1, 20), (1, 128), (1, 128), (1, 384)]
    for value, shape in zip(outputs, expected, strict=True):
        if tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid Ours output, expected {shape}")
    scores, distances = model.logits(features.detach())
    loss = model.head.loss(scores, distances, torch.tensor([label]))
    loss.backward()
    if not torch.isfinite(loss) or not all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters()
    ):
        raise ValueError("Invalid reciprocal-head gradient")
    save_json(root / "cpu-full-preflight.json", dict(
        protocol=PROTOCOL, manifest_sha256=digest, model_params=sum(p.numel() for p in model.parameters()),
        recording=str(data.names[fid]), input_iq=list(raw[None].shape), spectrum=list(spectrum.shape),
        features=list(features.shape), scores=list(logits.shape), candidate_mse=list(mse.shape),
        coarse=list(coarse.shape), fine=list(fine.shape), loss=float(loss.detach()),
        sre_calibration="identity only for pre-training graph check", head_backward=True,
        torch_version=str(torch.__version__)))


if __name__ == "__main__":
    check(Path.cwd())

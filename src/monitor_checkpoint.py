"""Read completed Ours checkpoints on CPU and record optimization and validation diagnostics."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from open_rfnet.losses import SupervisedContrastiveLoss

from diagnose import save_json
from optimization import configure
from ours import Ours
from stages import Inputs
from training_spectrum import load_scaling
from window_dataset import Windows


def parameter_activity(model, saved, stage):
    optimizer = configure(model, stage)
    names = {id(p): n for n, p in model.named_parameters()}
    groups = {}
    expected = saved["progress"]["successful_updates"] * saved["progress"]["epoch"]
    for group, stored in zip(optimizer.param_groups, saved["optimizer"]["param_groups"], strict=True):
        for param, key in zip(group["params"], stored["params"], strict=True):
            name = names[id(param)]
            module = ".".join(name.split(".")[:2]) if name.startswith(("backbone.", "jepa.")) else name.split(".")[0]
            data = groups.setdefault(module, {"tensors": 0, "nonzero": 0, "exempt_nonzero": 0})
            m = saved["optimizer"]["state"][key]
            lo, hi = torch.aminmax(m["exp_avg_sq"])
            if not (math.isfinite(float(lo)) and math.isfinite(float(hi)) and lo >= 0 and int(m["step"]) == expected):
                raise ValueError(f"Invalid second moment or step count in {name}")
            data["tensors"] += 1
            data["nonzero"] += int(hi > 0)
            data["exempt_nonzero"] += int(hi > 0 and group["weight_decay"] == 0)
    return groups


@torch.inference_mode()
def mixed_validation(root, seed, model):
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        ds = Windows(table, ["validation"])
        inp = Inputs(table["dc"], table["scale"], load_scaling(root, seed)["moments"], "cpu")
    rng = np.random.default_rng(1073 + seed)
    ids = []
    for k in range(20):
        files = np.unique(ds.file_ids[ds.labels[ds.file_ids] == k])
        if len(files) != 2:
            raise ValueError("Expected two independent Known Validation recordings per class")
        for side, fid in enumerate(files):
            take = 3 + int(k < 8 and side == k % 2)
            ids.extend(rng.choice(np.flatnonzero(ds.file_ids == fid), take, replace=False))
    ids = rng.permutation(ids)
    files = torch.from_numpy(ds.file_ids[ids].astype(np.int64))
    y = torch.from_numpy(ds.labels[ds.file_ids[ids]])
    projected = []
    for batch in np.array_split(ids, 32):
        raw = torch.stack([ds[i][0] for i in batch])
        projected.append(model.supervised_contrast(inp.spectrum(raw)))
    z = torch.cat(projected)
    # Evaluation has two identical unaugmented views, matching the regular validation loss.
    loss = SupervisedContrastiveLoss(.07)(torch.stack([z, z], dim=1), y)
    similarities = (z @ z.T).masked_fill(files[:, None] == files[None], -torch.inf)
    return {"mixed_supcon": float(loss), "cross_record_nn": float((y[similarities.argmax(1)] == y).float().mean()),
            "classes": len(y.unique()), "windows": len(ids), "recordings": len(files.unique()),
            "index_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()}


def inspect(root, path, cfg):
    stat = path.stat()
    out = path.parent/"monitor"
    out.mkdir(exist_ok=True)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    progress = saved["progress"]
    stage, epoch = progress["stage"], progress["epoch"]
    with torch.device("cpu" if stage == "1A" else "meta"):
        skeleton = Ours(cfg, path.parent.name)
    seed = int(path.parent.parent.name.split("-")[1])
    report = dict(stage=stage, epoch=epoch, seed=seed, manifest_hash=progress["manifest_hash"],
                  train_loss=progress["train_loss"], validation_loss=progress["validation_loss"],
                  optimizer=parameter_activity(skeleton, saved, stage))
    if not all(math.isfinite(report[k]) for k in ("train_loss", "validation_loss")):
        raise ValueError("Nonfinite epoch loss")
    if stage == "1A":
        skeleton.load_state_dict(saved["model"], assign=True)
        skeleton.eval()
        report.update(mixed_validation(root, seed, skeleton))
    save_json(out/f"{stage}-{epoch:03d}.json", report)
    print(json.dumps(report), flush=True)
    return stat.st_ino, stat.st_mtime_ns


if __name__ == "__main__":
    root = Path.cwd()
    cfg = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())["model"]
    torch.set_num_threads(2)
    seen = {}
    while True:
        for path in (root/"runs").glob("seed-*/*/latest.pt"):
            if path.parent.name not in ("full", "no_hierarchy", "no_jepa", "no_arpl", "scalar_residual", "teacher_only"):
                continue
            st = path.stat()
            if seen.get(path) != (st.st_ino, st.st_mtime_ns):
                seen[path] = inspect(root, path, cfg)
        time.sleep(15)

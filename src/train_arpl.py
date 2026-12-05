"""Run the authors' plain ARPL on the shared DroneRFa continuous windows."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from baseline_spectra import cache_train, spectrum_view

from calibration import known_threshold
from checkpoint import file_hash, restore, save
from diagnose import save_json
from final_eval import metrics
from window_dataset import Windows, loader


def build(root):
    sys.path.insert(0, str(root / "ARPL"))
    from models.models import classifier32
    from loss.ARPLoss import ARPLoss
    from models.models import weights_init

    net = classifier32(num_classes=20)
    # The authors' adaptive pooling supports 128x128 as supplied by this benchmark.
    net.conv1 = nn.Conv2d(1, 64, 3, padding=1, bias=False, device="cuda")
    weights_init(net.conv1)
    loss = ARPLoss(use_gpu=True, weight_pl=.1, temp=1., num_classes=20, feat_dim=128)
    return nn.ModuleDict({"encoder": net, "arpl": loss.cuda()})


def augment(spectrum):
    height, width = spectrum.shape[-2:]
    pad = 4
    images = F.pad(spectrum, (pad,) * 4)
    samples = []
    for image in images:
        y, x = torch.randint(0, 2 * pad + 1, (2,)).tolist()
        crop = image[:, y:y + height, x:x + width]
        samples.append(crop.flip(-1) if random.random() < .5 else crop)
    return torch.stack(samples)


@torch.inference_mode()
def score(model, windows, bounds, workers):
    model.eval()
    rows = []
    for raw, labels, files, indices in loader(windows, 64, False, workers):
        features, y = model["encoder"](spectrum_view(raw.cuda(non_blocking=True), bounds), True)
        logits, _ = model["arpl"](features, y)
        best, pred = logits.max(1)
        rows.append(dict(score=best.cpu().numpy(), pred=pred.cpu().numpy(), known_label=labels.numpy(),
                         file_id=files.numpy(), index=indices.numpy(), logits=logits.cpu().numpy()))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def run(root, seed, workers):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    output = root / "runs" / f"seed-{seed}" / "arpl"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / "metrics.json").is_file():
        return
    manifest = root / "manifests" / f"seed-{seed}.json"
    digest = file_hash(manifest)
    audit_path = root / f"spectrum-audit-seed-{seed}.json"
    audit = json.loads(audit_path.read_bytes())
    if (audit["seed"], audit["manifest_sha256"]) != (seed, digest):
        raise ValueError("ARPL spectrum statistics must come from the matching Known Train split")
    bounds = (audit["all"]["raw_min"], audit["all"]["raw_max"])
    if not np.isfinite(bounds).all() or bounds[1] <= bounds[0]:
        raise ValueError("Invalid Known Train log-spectrum range")
    with np.load(root / f"windows-seed-{seed}.npz") as table:
        if dict(zip(table["names"], table["roles"], strict=True)) != json.loads(manifest.read_bytes())["roles"]:
            raise ValueError("Spectrum window assignments differ from the frozen manifest")
        train = Windows(table, ["train"])
        val = Windows(table, ["validation"])
    settings = dict(epochs=100, batch=64, momentum=.9, weight_decay=1e-4, lr=.1,
                    lr_milestones=[30, 60, 90], lr_gamma=.1, arpl_weight=.1, temperature=1.,
                    input_size=128, windows=len(train), log_spectrum_minmax=list(bounds),
                    source_sha256={path: file_hash(root / "ARPL" / path)
                                   for path in ("models/models.py", "loss/ARPLoss.py", "loss/Dist.py")},
                    manifest_sha256=digest)
    save_json(output / "settings.json", settings)
    model = build(root)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    latest = output / "latest.pt"
    first = 1
    if latest.is_file():
        first = restore(latest, model, optimizer, generator, digest)["epoch"] + 1
    if first <= 100:
        with TemporaryDirectory(prefix="train-spectra-", dir=output) as tmp:
            cached = cache_train(Path(tmp) / "spectra.npy", train, bounds, workers)
            batches = loader(cached, 64, True, workers, generator)
            for epoch in range(first, 101):
                model.train()
                lr = .1 * .1 ** sum(epoch > m for m in (30, 60, 90))
                optimizer.param_groups[0]["lr"] = lr
                running = torch.zeros((), device="cuda")
                for spectrum, labels in batches:
                    images = augment(spectrum.cuda(non_blocking=True))
                    optimizer.zero_grad(set_to_none=True)
                    features, logits = model["encoder"](images, True)
                    _, loss = model["arpl"](features, logits, labels.cuda(non_blocking=True))
                    loss.backward()
                    optimizer.step()
                    running += loss.detach() * len(spectrum)
                state = dict(epoch=epoch, loss=float(running / len(train)), lr=lr, manifest_hash=digest)
                if not math.isfinite(state["loss"]):
                    raise ValueError(f"Nonfinite ARPL loss in epoch {epoch}")
                save(latest, model, optimizer, generator, **state)
                print(json.dumps(state), flush=True)
            del batches, cached
    known = score(model, val, bounds, workers)
    tau = known_threshold(known["score"], known["file_id"])
    save_json(output / "threshold.json", dict(tau=tau, manifest_hash=digest, weights_sha256=file_hash(latest)))
    np.savez_compressed(output / "validation-scores.npz", **known)
    with np.load(root / f"windows-seed-{seed}.npz") as table:
        test = Windows(table, ["known_test", "unknown_test"])
        results = score(model, test, bounds, workers)
        np.savez_compressed(output / "test-scores.npz", **results, starts=test.starts, channels=test.channels,
                            names=table["names"], hashes=table["hashes"], accepted=results["score"] >= tau)
    save_json(output / "metrics.json", dict(metrics(results, test.names, tau), seed=seed,
              variant="arpl", manifest_hash=digest, tau=tau))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(Path.cwd(), args.seed, args.workers)

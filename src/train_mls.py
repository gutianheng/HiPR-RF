"""Train the DroneRFa adaptation of MLS with Known Validation tuning."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import random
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
from open_rfnet.model import SmallResNet18
from window_dataset import Windows, loader


EPOCHS = 600
BATCH = 128
TUNING_EPOCHS = 30
# Each tuple is N, M, label smoothing and initial learning rate.
CANDIDATES = (
    (1, 6, 0., .03), (2, 6, 0., .03), (1, 12, 0., .03), (1, 6, .1, .03),
    (1, 6, 0., .01), (1, 6, 0., .1), (2, 12, .1, .03),
)


def build(seed, device):
    torch.manual_seed(seed)
    encoder = SmallResNet18(base_width=16)
    return nn.Sequential(encoder, nn.Linear(encoder.output_dim, 20)).to(device)


def lr_at(epoch, base):
    if epoch < 20:
        return base * epoch / 20
    restart = (epoch // 200) * 200
    start = 20 if restart == 0 else restart
    fraction = (epoch - start) / (restart + 200 - start)
    return base * .5 * (1 + math.cos(math.pi * fraction))


def shift(images, offsets, axis):
    size = images.shape[axis]
    offsets = offsets.view(-1, 1, 1, 1)
    shape = [1] * images.ndim
    shape[axis] = size
    positions = torch.arange(size, device=images.device).view(shape) - offsets
    valid = (positions >= 0) & (positions < size)
    ix = positions.clamp(0, size - 1).expand_as(images)
    return images.gather(axis, ix).masked_fill(~valid, 0)


def augment(images, operations, magnitude):
    """Draw from gain, time translation and frequency translation independently per example."""
    shape = (len(images), 1, 1, 1)
    for _ in range(operations):
        operation = torch.randint(3, shape, device=images.device)
        sign = 2 * torch.randint(2, shape, device=images.device) - 1
        gain = images * (1 + sign * (.30 * magnitude / 30))
        time = shift(images, sign * round(16 * magnitude / 30), 3)
        frequency = shift(images, sign * round(8 * magnitude / 30), 2)
        images = torch.where(operation == 0, gain, torch.where(operation == 1, time, frequency))
    return images


def train_epoch(model, optimizer, batches, epoch, config):
    n, m, smoothing, base = config
    lr = lr_at(epoch, base)
    optimizer.param_groups[0]["lr"] = lr
    model.train()
    total = torch.zeros((), device="cuda")
    for images, labels in batches:
        images = augment(images.cuda(non_blocking=True), n, m)
        labels = labels.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
        log_probs = logits.float().log_softmax(1)
        correct = log_probs.gather(1, labels[:, None]).flatten()
        loss = -(1 - smoothing) * correct - smoothing * (log_probs.sum(1) - correct) / 19
        loss = loss.mean()
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(images)
    return float(total / len(batches.dataset)), lr


@torch.inference_mode()
def validation_accuracy(model, batches, validation):
    model.eval()
    hits = []
    for images, labels in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(images.cuda(non_blocking=True)).argmax(1)
        hits.append((prediction.cpu() == labels).numpy())
    hits = np.concatenate(hits)
    records, assignment = np.unique(validation.file_ids, return_inverse=True)
    by_record = np.bincount(assignment, weights=hits) / np.bincount(assignment)
    labels = validation.labels[records]
    return float(np.mean([by_record[labels == y].mean() for y in np.unique(labels)]))


def tune(output, seeds, train, val, validation, workers, digest):
    report_path = output / "tuning.json"
    trials = []
    if report_path.is_file():
        previous = json.loads(report_path.read_bytes())
        if previous["manifest_hash"] != digest or previous["candidates"] != [list(c) for c in CANDIDATES]:
            raise ValueError("MLS tuning artifact belongs to a different split or candidate grid")
        trials = previous["trials"]
    evaluation = loader(val, BATCH, False, workers)
    for config in CANDIDATES[len(trials):]:
        model = build(seeds, "cuda")
        optimizer = torch.optim.SGD(model.parameters(), lr=config[-1], momentum=.9, weight_decay=1e-4)
        batches = loader(train, BATCH, True, workers, torch.Generator().manual_seed(seeds))
        for epoch in range(TUNING_EPOCHS):
            loss, _ = train_epoch(model, optimizer, batches, epoch, config)
            if not math.isfinite(loss):
                raise ValueError(f"Nonfinite MLS tuning loss in epoch {epoch + 1} for {config}")
        accuracy = validation_accuracy(model, evaluation, validation)
        trials.append(dict(config=config, accuracy=accuracy))
        save_json(report_path, dict(manifest_hash=digest, candidates=CANDIDATES, trials=trials))
        print(json.dumps(trials[-1]), flush=True)
        del model, optimizer, batches
    return max(trials, key=lambda trial: trial["accuracy"])["config"]


@torch.inference_mode()
def score(model, windows, bounds, workers):
    model.eval()
    rows = []
    for raw, labels, files, indices in loader(windows, BATCH, False, workers):
        images = spectrum_view(raw.cuda(non_blocking=True), bounds)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images).float()
        best, pred = logits.max(1)
        rows.append(dict(score=best.cpu().numpy(), pred=pred.cpu().numpy(), known_label=labels.numpy(),
                         file_id=files.numpy(), index=indices.numpy(), logits=logits.cpu().numpy()))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def run(root, seed, workers):
    random.seed(seed)
    np.random.seed(seed)
    output = root / "runs" / f"seed-{seed}" / "mls"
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
        raise ValueError("MLS spectrum statistics must come from the matching Known Train split")
    bounds = (audit["all"]["raw_min"], audit["all"]["raw_max"])
    if not np.isfinite(bounds).all() or bounds[1] <= bounds[0]:
        raise ValueError("Invalid Known Train log-spectrum range")
    with np.load(root / f"windows-seed-{seed}.npz") as table:
        if dict(zip(table["names"], table["roles"], strict=True)) != json.loads(manifest.read_bytes())["roles"]:
            raise ValueError("Spectrum window assignments differ from the frozen manifest")
        train = Windows(table, ["train"])
        val = Windows(table, ["validation"])
    model = None
    latest = output / "latest.pt"
    with TemporaryDirectory(prefix="train-spectra-", dir=output) as tmp:
        cache = Path(tmp)
        training = cache_train(cache / "train.npy", train, bounds, workers)
        evaluation = cache_train(cache / "val.npy", val, bounds, workers)
        config = tune(output, seed, training, evaluation, val, workers, digest)
        model = build(seed, "cuda")
        optimizer = torch.optim.SGD(model.parameters(), lr=config[-1], momentum=.9, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(seed)
        settings = dict(method="MLS (ICLR 2022), DroneRFa adaptation", base_width=16, epochs=EPOCHS,
                        batch=BATCH, warmup_epochs=20, restarts=[200, 400], tuning_epochs=TUNING_EPOCHS,
                        selected=list(config), augmentations=["gain", "time translation", "frequency translation"],
                        manifest_hash=digest, audit_sha256=file_hash(audit_path), input_size=128)
        path = output / "settings.json"
        if path.is_file() and json.loads(path.read_bytes()) != settings:
            raise ValueError("MLS run settings changed after training began")
        save_json(path, settings)
        first = 0
        if latest.is_file():
            first = restore(latest, model, optimizer, generator, digest)["epoch"] + 1
        batches = loader(training, BATCH, True, workers, generator)
        for epoch in range(first, EPOCHS):
            loss, lr = train_epoch(model, optimizer, batches, epoch, config)
            if not math.isfinite(loss):
                raise ValueError(f"Nonfinite MLS loss in epoch {epoch + 1}")
            state = dict(epoch=epoch, loss=loss, lr=lr, manifest_hash=digest)
            save(latest, model, optimizer, generator, **state)
            print(json.dumps(state), flush=True)
        del batches, evaluation, training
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
              variant="mls", manifest_hash=digest, tau=tau))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(Path.cwd(), args.seed, args.workers)

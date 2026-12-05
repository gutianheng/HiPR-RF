"""Retrain the Gaussian Ours on the approved seed-0 recording split."""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset
import yaml

from calibration import known_threshold
from checkpoint import file_hash, restore, save
from diagnose import save_json
from final_eval import metrics
from gaussian_ours import GaussianOurs
from jepa import token_mask
from open_rfnet.constants import KNOWN_INDEX, KNOWN_LABELS
from ours import PROTOCOL as OLD_PROTOCOL
from stages import Inputs
from training_spectrum import load_scaling
from window_dataset import Windows, loader


PROTOCOL = "gaussian-compatibility-seed0-v1"
NATIVE_REVISION = "2520b8413626bbea1118e359b750a4784a58b507"
STAGES = {"1B": (128, 940, 100), "4": (64, 20, None), "5": (32, 30, None)}


def audit_weights(root, model, config, digest, roles):
    original = root / "runs/seed-0"
    native = original / "openrfnet-native"
    contrastive = native / "contrastive.pt"
    upstream = original / "full/stage-3/shared-upstream.pt"
    native_manifest = native / "native-manifest.json"
    revision = subprocess.check_output(["git", "-C", str(root/"Open-RFNet"), "rev-parse", "HEAD"],
                                       text=True).strip()
    prepared = json.loads(native_manifest.read_bytes())
    if revision != NATIVE_REVISION or prepared["manifest_hash"] != digest or prepared["seed"] != 0:
        raise ValueError("Native revision or split mismatch")
    native_train = [r for r in prepared["records"] if r["split"] == "train"]
    if ({r["label"] for r in native_train} != set(KNOWN_LABELS)
        or any(roles[r["source"]] != "train" or r["target"] != KNOWN_INDEX[r["label"]]
               or r["source"].split("_")[0] != r["label"] for r in native_train)):
        raise ValueError("Native training recording or label mismatch")
    source = torch.load(contrastive, map_location="cpu", mmap=True, weights_only=False)
    if (source["stage"], source["model_config"], source["num_classes"]) != ("contrastive", config, 20):
        raise ValueError("Unexpected Native checkpoint")
    def subtree(weights, prefix):
        return {key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)}
    model.backbone.load_state_dict(subtree(source["model"], "encoder."), strict=True)
    del source
    jepa = torch.load(upstream, map_location="cpu", mmap=True, weights_only=False)
    if (jepa["stage"], jepa["manifest_hash"], jepa["protocol"], jepa["variant"]) != (
            "3", digest, OLD_PROTOCOL, "full"):
        raise ValueError("Unexpected JEPA checkpoint")
    torch.testing.assert_close(jepa["weights"]["family"], model.family)
    model.jepa.load_state_dict(subtree(jepa["weights"], "jepa."), strict=True)
    return dict(protocol=PROTOCOL, manifest_hash=digest, native_sha256=file_hash(contrastive),
                native_manifest_sha256=file_hash(native_manifest), native_revision=revision,
                native_train_recordings=len({r["source"] for r in native_train}),
                jepa_sha256=file_hash(upstream), known_labels=list(KNOWN_LABELS),
                family=model.family.tolist())


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


@torch.no_grad()
def cache_left(model, inputs, data, workers, fine=False):
    values = []
    for raw, *_ in loader(data, 16, False, workers):
        with amp():
            shared = model.backbone_features(raw.cuda(), inputs)
            values.append((model.fine(shared) if fine else shared).cpu())
    return torch.cat(values)


@torch.inference_mode()
def absolute_bits(model, inputs, train, workers):
    seen = 0
    for raw, labels, *_ in loader(train, 32, False, workers):
        wave = inputs.iq(raw.cuda())
        mask = token_mask(len(wave), wave.device, False)
        with amp():
            context = model.jepa.student(wave, mask)
            target = model.jepa.teacher(wave)
            delta = model.jepa.predictor(context, mask, labels.cuda()[:, None], target, return_residual=True)
        if delta.shape != (len(raw), 1, 150, 256) or not torch.isfinite(delta).all():
            raise ValueError("Invalid calibration residuals")
        seen += len(raw)
        yield delta.abs().contiguous().cpu().numpy().view(np.uint32).ravel()
    if seen != len(train):
        raise ValueError("Incomplete Known Train temperature calibration")


def median_absolute(blocks):
    # Nonnegative IEEE float32 bit patterns have the same order as their values.
    high = np.zeros(65536, dtype=np.int64)
    for bits in blocks():
        high += np.bincount(bits >> 16, minlength=65536)
    total = int(high.sum())
    if not total:
        raise ValueError("Empty residual calibration")
    ranks = np.array([(total - 1)//2, total//2])
    cumulative = high.cumsum()
    buckets = cumulative.searchsorted(ranks, side="right")
    low = {bucket: np.zeros(65536, dtype=np.int64) for bucket in buckets}
    for bits in blocks():
        upper = bits >> 16
        for bucket in low:
            low[bucket] += np.bincount(bits[upper == bucket] & 65535, minlength=65536)
    if any(int(counts.sum()) != high[bucket] for bucket, counts in low.items()):
        raise ValueError("Residual calibration passes disagree")
    middles = []
    for rank, bucket in zip(ranks, buckets, strict=True):
        lower_rank = rank - (cumulative[bucket-1] if bucket else 0)
        tail = low[bucket].cumsum().searchsorted(lower_rank, side="right")
        middles.append((int(bucket) << 16) | int(tail))
    return float(np.array(middles, dtype=np.uint32).view(np.float32).mean(dtype=np.float64)), total


def diagnostics(outputs, labels, model):
    logits, coarse, _, errors = outputs
    values = dict(correct=logits.argmax(1).eq(labels).float())
    if coarse is not None:
        values["coarse_correct"] = coarse.argmax(1).eq(model.family[labels]).float()
    if errors is not None:
        correct = errors.gather(1, labels[:, None])
        candidates = torch.arange(20, device=labels.device)[None]
        siblings = (model.family[candidates] == model.family[labels, None]) & (candidates != labels[:, None])
        count = siblings.sum(1)
        sibling_gap = ((errors - correct) * siblings).sum(1) / count.clamp_min(1)
        values["jepa_true_mse"] = correct[:, 0]
        values["jepa_same_series_gap"] = sibling_gap.masked_fill(count == 0, float("nan"))
    return values


@torch.inference_mode()
def evaluate(model, inputs, data, workers, stage, physical, cached=None, return_scores=False):
    modes = {module: module.training for module in model.modules()}
    model.eval()
    parts, rows = {}, []
    if stage == "1B":
        batches = loader(TensorDataset(cached, torch.from_numpy(data.labels[data.file_ids])),
                         physical, False, 0)
    else:
        batches = loader(data, physical, False, workers)
    for batch in batches:
        if stage == "1B":
            left, labels = batch
            raw = None
        else:
            raw, labels, files, indices = batch
            left = None if cached is None else cached[indices]
            raw = raw.cuda()
        with amp():
            y = labels.cuda()
            output = model(raw, inputs, stage, None if left is None else left.cuda())
            values = {} if return_scores else model.losses(output, y) | diagnostics(output, y, model)
        if not torch.isfinite(output[0]).all():
            raise ValueError("Nonfinite validation logits")
        for name, val in values.items():
            parts.setdefault(name, []).append(val.cpu().numpy())
        if return_scores:
            score, pred = output[0].max(1)
            rows.append(dict(score=score.cpu().numpy(), pred=pred.cpu().numpy(),
                             known_label=labels.numpy(), file_id=files.numpy(), logits=output[0].cpu().numpy(),
                             candidate_mse=output[3].cpu().numpy()))
    for module, mode in modes.items():
        module.training = mode
    if return_scores:
        return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    record_ids, membership = np.unique(data.file_ids, return_inverse=True)
    by_class = data.labels[record_ids]
    report = dict(windows=len(data), recordings=len(record_ids))
    for name, values in parts.items():
        vector = np.concatenate(values)
        valid = np.isfinite(vector)
        if name != "jepa_same_series_gap" and not valid.all():
            raise ValueError(f"Nonfinite validation metric {name}")
        if not valid.any():
            continue
        counts = np.bincount(membership[valid], minlength=len(record_ids))
        totals = np.bincount(membership[valid], weights=vector[valid], minlength=len(record_ids))
        means = totals[counts > 0] / counts[counts > 0]
        labels = by_class[counts > 0]
        report[name] = float(np.mean([means[labels == y].mean() for y in np.unique(labels)]))
        report[f"{name}_recording_equal"] = float(means.mean())
    return report


def backward(model, inputs, stage, raw, labels, cached=None, scale=1):
    with amp():
        y = labels.cuda()
        out = model(raw.cuda(), inputs, stage, None if cached is None else cached.cuda())
        losses = {name: value.mean() for name, value in model.losses(out, y).items()}
        total = sum(losses.values())
    if not torch.isfinite(total):
        raise FloatingPointError(f"Nonfinite stage {stage} loss")
    (total / scale).backward()
    return torch.stack(tuple(losses.values())).detach(), tuple(losses)


def preflight(model, inputs, train, workers, destination):
    sample = next(iter(loader(Subset(train, range(64)), 64, False, workers)))
    raw, labels = sample[:2]
    physical_sizes = {}
    model.temperature.fill_(1.)
    for stage, (effective, _, _) in STAGES.items():
        optimizer, active = model.configure(stage)
        initial = {name: {k: v.cpu().clone() for k, v in getattr(model, name).state_dict().items()}
                   for name in active}
        backbone_buffers = {k: v.cpu().clone() for k, v in model.backbone.named_buffers()}
        frozen = [model.jepa] + ([model.backbone] if stage != "5" else [])
        copies = [{k: v.cpu().clone() for k, v in m.state_dict().items()} for m in frozen]
        physical = 16 if stage == "1B" else effective
        while True:
            torch.cuda.reset_peak_memory_stats()
            failed = False
            try:
                backward(model, inputs, stage, raw[:physical], labels[:physical])
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            except torch.cuda.OutOfMemoryError:
                failed = True
            if not failed:
                break
            for name in active:
                getattr(model, name).load_state_dict(initial[name])
            del optimizer
            optimizer, _ = model.configure(stage)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            physical //= 2
            if not physical:
                raise RuntimeError(f"Stage {stage} does not fit even a single window")
        for module, before in zip(frozen, copies, strict=True):
            if module.training or any(p.grad is not None for p in module.parameters()):
                raise RuntimeError(f"Unexpected gradient in frozen stage {stage} module")
            for k, value in module.state_dict().items():
                torch.testing.assert_close(value.cpu(), before[k], rtol=0, atol=0)
        for name in active:
            grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.count_nonzero() for g in grads):
                raise RuntimeError(f"No finite nonzero gradient in stage {stage} {name}")
            getattr(model, name).load_state_dict(initial[name])
        for k, value in model.backbone.named_buffers():
            torch.testing.assert_close(value.cpu(), backbone_buffers[k], rtol=0, atol=0)
        physical_sizes[stage] = physical
        print(json.dumps(dict(event="preflight", stage=stage, physical_batch=physical,
                              peak_bytes=torch.cuda.max_memory_allocated())), flush=True)
        model.zero_grad(set_to_none=True)
        del optimizer, initial, copies
        torch.cuda.empty_cache()
    if physical_sizes["1B"] < 16:
        raise RuntimeError("Frozen left feature cache preflight needs a smaller extraction batch")
    save_json(destination, dict(physical_sizes=physical_sizes, device=torch.cuda.get_device_name(),
                                torch_version=torch.__version__))
    return physical_sizes


def train_stage(model, inputs, train, val, workers, stage, physical, out, identity, previous=None):
    effective, limit, interval = STAGES[stage]
    epoch_steps = len(train)//effective
    maximum = limit if stage == "1B" else epoch_steps * limit
    interval = interval or epoch_steps
    best_path, latest = out/"best.pt", out/"latest.pt"
    complete = out/"complete.json"
    out.mkdir(exist_ok=True)
    default = previous if stage == "5" else None
    if complete.exists():
        summary = json.loads(complete.read_bytes())
        if summary["identity"] != identity:
            raise ValueError(f"Completed stage {stage} source identity mismatch")
        selected = best_path if summary["selected_stage"] == stage else default
        model.load_state_dict(torch.load(selected, map_location="cpu", mmap=True, weights_only=False)["model"])
        return selected
    start, stale, best = 0, 0, math.inf
    metric = "fine_ce" if stage == "1B" else "arpl_ce"
    if stage == "5":
        best = torch.load(previous, map_location="cpu", mmap=True, weights_only=False)["progress"]["validation"][metric]
    model.eval()
    train_cache = cache_left(model, inputs, train, workers, fine=stage == "4") if stage != "5" else None
    val_cache = cache_left(model, inputs, val, workers, fine=stage == "4") if stage != "5" else None
    train_data = (TensorDataset(train_cache, torch.from_numpy(train.labels[train.file_ids]))
                  if stage == "1B" else train)
    optimizer, active = model.configure(stage)
    generator = torch.Generator().manual_seed(0)
    if latest.exists():
        state = torch.load(latest, map_location="cpu", mmap=True, weights_only=False)["progress"]
        if state["identity"] != identity or state["stage"] != stage or state["physical"] != physical:
            raise ValueError("Resume identity or physical batch mismatch")
        state = restore(latest, model, optimizer, generator, identity["manifest_hash"])
        start, stale, best = state["step"], state["stale"], state["best"]
    if stage == "1B" and start == 0:
        # Run the untrained heads for a validation reference, but select among trained heads.
        initial = evaluate(model, inputs, val, workers, stage, effective, val_cache)
        save_json(out/"validation-000000.json", initial)
    stop = stage == "1B" and stale >= 3
    accumulation = effective//physical
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start//epoch_steps, math.ceil(maximum/epoch_steps)):
        if stop:
            break
        start_index = max(0, start - epoch*epoch_steps)
        length = min(epoch_steps, maximum - epoch*epoch_steps)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(31 + epoch))
        chosen = order[start_index*effective:length*effective].tolist()
        batches = loader(Subset(train_data, chosen), physical, False, 0 if stage == "1B" else workers)
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        accum = None
        for index, batch in enumerate(batches):
            step = epoch*epoch_steps + start_index + index//accumulation + 1
            if stage == "5":
                warmup = min(3*epoch_steps, maximum)
                factor = step/warmup if step <= warmup else .5*(1+math.cos(
                    math.pi * (step-warmup)/max(1, maximum-warmup)))
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * factor
            if stage == "1B":
                cached, y = batch
                raw = y
            else:
                raw, y, _, indices = batch
                cached = train_cache[indices] if train_cache is not None else None
            values, names = backward(model, inputs, stage, raw, y, cached, accumulation)
            accum = values if accum is None else accum + values
            if (index + 1) % accumulation:
                continue
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if stage == "1B" or step % 100 == 0 or step in (50, maximum):
                entry = dict(zip(names, (accum/accumulation).tolist(), strict=True))
                print(json.dumps(dict(stage=stage, step=step, grad_norm=float(grad),
                                      learning_rates=sorted({g["lr"] for g in optimizer.param_groups}),
                                      seconds=time.monotonic()-tick,
                                      peak_bytes=torch.cuda.max_memory_allocated(), **entry)), flush=True)
            accum = None
            if step % interval and step != maximum and (stage != "5" or step != 50):
                continue
            validation = evaluate(model, inputs, val, workers, stage, physical, val_cache)
            improve = validation[metric] < best
            best, stale = (validation[metric], 0) if improve else (best, stale + 1)
            state = dict(identity=identity, stage=stage, step=step, physical=physical, stale=stale,
                         best=best, manifest_hash=identity["manifest_hash"], validation=validation)
            save_json(out/f"validation-{step:06}.json", validation)
            if improve:
                save(best_path, model, optimizer, generator, **state)
            save(latest, model, optimizer, generator, **state)
            print(json.dumps(dict(stage=stage, step=step, validation=validation, best=best)), flush=True)
            stop = stage == "1B" and stale >= 3
            if stop:
                break
    selected = best_path if best_path.exists() else default
    selected_state = torch.load(selected, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(selected_state["model"])
    save_json(complete, dict(identity=identity, selected_stage=selected_state["progress"]["stage"],
                             selected_step=selected_state["progress"]["step"], best=best))
    return selected


def run(root, workers):
    import fcntl

    out = root/"runs/seed-0/ours-gaussian"
    out.mkdir(parents=True, exist_ok=True)
    guard = (out/"run.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    manifest = root/"manifests/seed-0.json"
    digest = file_hash(manifest)
    roles = json.loads(manifest.read_bytes())["roles"]
    scale = load_scaling(root, 0)
    if digest != json.loads((manifest.parent/"sha256.json").read_bytes())["0"] or scale["manifest_sha256"] != digest:
        raise ValueError("Frozen manifest or normalization mismatch")
    config = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())["model"]
    model = GaussianOurs(config)
    identity = audit_weights(root, model, config, digest, roles)
    identity["training_code_sha256"] = {name: file_hash(root/name) for name in (
        "train_gaussian_ours.py", "gaussian_ours.py", "jepa.py", "ours.py", "stages.py", "window_dataset.py")}
    identity["window_table_sha256"] = file_hash(root/"windows-seed-0.npz")
    audit_path = out/"weight-audit.json"
    if audit_path.exists() and json.loads(audit_path.read_bytes()) != identity:
        raise ValueError("Source weights changed after the first run")
    save_json(audit_path, identity)
    print(json.dumps(dict(event="weight-audit", **identity)), flush=True)
    model.cuda()
    table_path = root/"windows-seed-0.npz"
    with np.load(table_path) as table:
        if dict(zip(table["names"], table["roles"], strict=True)) != roles:
            raise ValueError("Frozen window table mismatch")
        inputs = Inputs(table["dc"], table["scale"], scale["moments"], "cuda")
        train, val = Windows(table, ["train"]), Windows(table, ["validation"])
    if len(train) != 86427 or len(val) != 20163:
        raise ValueError("Unexpected Known Train or Known Validation window count")
    preflight_path = out/"gpu-preflight.json"
    physical = (json.loads(preflight_path.read_bytes())["physical_sizes"] if preflight_path.exists()
                else preflight(model, inputs, train, workers, preflight_path))
    # Stage 1B trains on the small cached backbone features at batch 128.
    train_stage(model, inputs, train, val, workers, "1B", 128, out/"stage-1B", identity)
    temp_path = out/"temperature.json"
    if temp_path.exists():
        calibration = json.loads(temp_path.read_bytes())
        if calibration["identity"] != identity:
            raise ValueError("Gaussian temperature source identity mismatch")
    else:
        model.eval()
        print(json.dumps(dict(event="temperature-calibration", windows=len(train))), flush=True)
        temperature, elements = median_absolute(lambda: absolute_bits(model, inputs, train, workers))
        if elements != len(train)*150*256 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid Known Train Gaussian temperature")
        calibration = dict(identity=identity, temperature=temperature, windows=len(train), elements=elements)
        save_json(temp_path, calibration)
        print(json.dumps(dict(event="temperature-calibrated", temperature=temperature, elements=elements)), flush=True)
    model.temperature.fill_(calibration["temperature"])
    left = train_stage(model, inputs, train, val, workers, "4", physical["4"], out/"stage-4", identity)
    best = train_stage(model, inputs, train, val, workers, "5", physical["5"], out/"stage-5", identity, left)
    if (out/"metrics.json").exists():
        return
    model.eval()
    validation = evaluate(model, inputs, val, workers, "5", physical["5"], return_scores=True)
    tau = known_threshold(validation["score"], validation["file_id"])
    np.savez_compressed(out/"validation-scores.npz", **validation)
    save_json(out/"threshold.json", dict(tau=tau, weights_sha256=file_hash(best), **identity))
    with np.load(table_path) as table:
        test = Windows(table, ["known_test", "unknown_test"])
        scores = evaluate(model, inputs, test, workers, "5", physical["5"], return_scores=True)
        np.savez_compressed(out/"test-scores.npz", **scores, names=test.names, starts=test.starts,
                            channels=test.channels, accepted=scores["score"] >= tau)
    report = dict(metrics(scores, test.names, tau), seed=0, variant="ours-gaussian", tau=tau,
                  selected_checkpoint=str(best.relative_to(out)), **identity)
    save_json(out/"metrics.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_record", "by_type")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    run(Path.cwd(), parser.parse_args().workers)

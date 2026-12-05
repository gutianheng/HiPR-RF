"""Run an approved DroneRFa split through the six training blocks in order."""
import argparse
import fcntl
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from checkpoint import file_hash, restore, save
from diagnose import diagnose, fit_residuals, save_json
from optimization import BATCH, EMA_STAGES, EPOCHS, configure, ema_momentum, lr_for_step
from ours import CONTROLS, PROTOCOL, VARIANTS, Ours
from stages import Inputs, objective
from training_spectrum import load_scaling
from window_dataset import Windows, loader


def train_epoch(model, opt, batches, inputs, stage, epoch, margin, ema_step, ema_total):
    start = time.perf_counter()
    running = torch.zeros((), device="cuda")
    norm_sum = torch.zeros_like(running)
    norm_max = torch.zeros_like(running)
    torch.cuda.reset_peak_memory_stats()
    telemetry = FeatureTelemetry(model, running.device) if stage in ("4", "5") else None
    for step, (raw, labels, *metadata) in enumerate(batches):
        raw = raw.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        cached = metadata[2].cuda(non_blocking=True) if len(metadata) == 3 else None
        lr_for_step(opt, stage, (epoch-1)*len(batches)+step, len(batches))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if stage == "4" and raw.ndim == 2:
                loss = model.geometry_loss(raw, labels, telemetry)
            else:
                loss = objective(model, inputs, stage, epoch, raw, labels, margin, True, telemetry, cached)
        loss.backward()
        if telemetry is not None and step + 1 == len(batches):
            telemetry.collect_gradients()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        norm_sum += grad_norm.detach()
        norm_max = torch.maximum(norm_max, grad_norm.detach())
        opt.step()
        if hasattr(model, "jepa") and stage in EMA_STAGES:
            model.jepa.update_teacher(ema_momentum(ema_step, ema_total))
            ema_step += 1
        running += loss.detach().float()
    mean = float(running/len(batches))
    stats = dict(train_loss=mean, train_seconds=time.perf_counter()-start,
                 mean_preclip_grad_norm=float(norm_sum/len(batches)), max_preclip_grad_norm=float(norm_max),
                 successful_updates=len(batches), peak_bytes=torch.cuda.max_memory_allocated())
    if telemetry is not None:
        stats.update(telemetry.report())
    return ema_step, stats


class FeatureTelemetry:
    def __init__(self, model, device):
        self.model = model
        self.sizes = model.feature_sizes
        self.squares = torch.zeros(len(self.sizes), device=device)
        self.contributions = torch.zeros_like(self.squares)
        self.windows = 0
        self.gradients = {}

    @torch.no_grad()
    def observe(self, scores, features):
        features = features.detach().float()
        sizes = tuple(self.sizes.values())
        self.squares += torch.stack([x.square().mean(dim=1).sum() for x in features.split(sizes, dim=1)])
        if hasattr(self.model.head, "points"):
            point = self.model.head.points[scores.detach().argmax(1)]
            terms = (features - point).square() / features.size(1) - features * point
            self.contributions += torch.stack([x.sum() for x in terms.split(sizes, dim=1)])
        self.windows += len(features)

    @torch.no_grad()
    def collect_gradients(self):
        for name in self.sizes:
            module = getattr(self.model, "sre" if name == "residual" else name)
            terms = [p.grad.float().norm() for p in module.parameters() if p.grad is not None]
            self.gradients[name] = torch.stack(terms).norm() if terms else self.squares.new_zeros(())

    @torch.no_grad()
    def report(self):
        values = dict(branch_rms=dict(zip(self.sizes, (self.squares / self.windows).sqrt().tolist())),
                      branch_grad_norm_last_batch={k: float(v) for k, v in self.gradients.items()})
        if hasattr(self.model, "sre"):
            values["sre_parameter_norm"] = float(torch.stack([p.norm() for p in self.model.sre.parameters()]).norm())
        if hasattr(self.model.head, "points"):
            values["reciprocal_points_norm"] = float(self.model.head.points.norm())
            values["win_score_contribution_mean"] = dict(zip(self.sizes, (self.contributions / self.windows).tolist()))
        return values


@torch.inference_mode()
def validate(model, batches, inputs, stage, epoch, margin):
    modes = [(mod, mod.training) for mod in model.modules()]
    model.eval()
    total, count = torch.zeros((),device="cuda"), 0
    # Keep validation independent of the next epoch's sampler, dropout, masks and negatives.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        for raw, labels, *metadata in batches:
            if len(raw)==1 and stage=="1A":
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = raw.cuda(non_blocking=True)
                labels = labels.cuda(non_blocking=True)
                cached = metadata[2].cuda(non_blocking=True) if len(metadata) == 3 else None
                value = (model.geometry_loss(raw, labels) if stage == "4" and raw.ndim == 2
                         else objective(model, inputs, stage, epoch, raw, labels, margin, False, left_features=cached))
            total += value.float()*len(raw)
            count += len(raw)
    for mod, mode in modes:
        mod.training = mode
    return dict(validation_loss=float(total/count), validation_windows=count)


class WindowsWithLeftFeatures(torch.utils.data.Dataset):
    def __init__(self, windows, features):
        self.windows = windows
        self.features = features

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return (*self.windows[index], self.features[index])


@torch.no_grad()
def geometry_dataset(model, inputs, windows, workers):
    if model.backbone.training:
        raise ValueError("Cache only the frozen Stage 4 left features")
    features, labels = [], []
    for raw, label, *_ in loader(windows, BATCH["4"], False, workers):
        raw = raw.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fine, coarse = model.semantic(inputs.spectrum(raw))
            left = fine if coarse is None else torch.cat((coarse, fine), dim=1)
        features.append(left.cpu())
        labels.append(label)
    cached = torch.cat(features)
    if model.variant == "no_jepa":
        return torch.utils.data.TensorDataset(cached, torch.cat(labels))
    return WindowsWithLeftFeatures(windows, cached)


def run(root, seed, variant, workers):
    output = root/"runs"/f"seed-{seed}"/variant
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    manifest_path = root/"manifests"/f"seed-{seed}.json"
    digest = file_hash(manifest_path)
    expected = json.loads((manifest_path.parent/"sha256.json").read_bytes())[str(seed)]
    if digest != expected:
        raise ValueError("Frozen manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    budget = json.loads((root/f"budget-seed-{seed}.json").read_bytes())
    audit = load_scaling(root, seed)
    if audit["manifest_sha256"] != digest or audit["seed"] != seed:
        raise ValueError("Training spectrum calibration must match the current manifest")
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        if dict(zip(table["names"], table["roles"], strict=True)) != manifest["roles"]:
            raise ValueError("Window table and frozen recording split disagree")
        train = Windows(table, ["train"])
        val = Windows(table, ["validation"])
        inputs = Inputs(table["dc"], table["scale"], audit["moments"], "cuda")
    if audit["all"]["windows"] != len(train):
        raise ValueError("The Known Train spectrum audit has incomplete coverage")
    model_config = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())["model"]
    model = Ours(model_config, variant)
    upstream_hash = None
    if variant in CONTROLS:
        upstream = output.parent/"full"/"stage-3"/"shared-upstream.pt"
        upstream_hash = file_hash(upstream)
        shared = torch.load(upstream, map_location="cpu", weights_only=False)
        if (shared["stage"], shared["manifest_hash"], shared["protocol"]) != ("3", digest, PROTOCOL):
            raise ValueError("Control requires the shared, same-split SRE upstream checkpoint")
        weights = {key: value for key, value in shared["weights"].items() if key not in {"sre.linear.weight", "sre.linear.bias"}}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if set(missing) != {"sre.linear.weight", "sre.linear.bias"} or unexpected:
            raise ValueError("Control upstream weights do not match")
        del shared, weights
    elif variant != "full":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            common = Ours(model_config).state_dict()
            own = model.state_dict()
            compatible = {key:value for key,value in common.items() if key in own and value.shape==own[key].shape}
            model.load_state_dict(compatible,strict=False)
            del common, own, compatible
    model = model.cuda()
    stages = (("4", "5") if variant in CONTROLS
              else ("1A", "1B", "4", "5") if variant == "no_jepa" else tuple(EPOCHS))
    identity = dict(manifest_hash=digest, protocol=PROTOCOL, variant=variant, upstream_sha256=upstream_hash)
    margin, ema_step = 0., 0
    latest = output/"latest.pt"
    for stage_index, stage in enumerate(stages):
        folder = output/f"stage-{stage}"
        folder.mkdir(exist_ok=True)
        complete = folder/"complete.json"
        if complete.exists():
            done = json.loads(complete.read_bytes())
            if any(done.get(key) != value for key, value in identity.items()):
                raise ValueError("Completed stage has a different run identity")
            ema_step, margin = done["ema_step"], done["margin"]
            continue
        if stage_index:
            previous = output/"stage-state.pt"
            state = torch.load(previous, map_location="cpu", weights_only=False)
            if state["stage"] not in (stage, stages[stage_index-1]) or any(state.get(k) != v for k, v in identity.items()):
                raise ValueError("Invalid stage handoff")
            model.load_state_dict(state["weights"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["gpu_rng"])
            del state
        optimizer = configure(model, stage)
        stage_seed = seed*100 + list(EPOCHS).index(stage)
        torch.manual_seed(stage_seed)
        generator = torch.Generator().manual_seed(stage_seed)
        first = 1
        if latest.is_file():
            state = torch.load(latest, map_location="cpu", weights_only=False)
            last_stage = state["progress"]["stage"]
            if any(state["progress"].get(k) != v for k, v in identity.items()):
                raise ValueError("Resume checkpoint has a different run identity")
            del state
            if stage == last_stage:
                progress = restore(latest,model,optimizer,generator,digest)
                first, ema_step, margin = progress["epoch"]+1, progress["ema_step"], progress["margin"]
        stage_train, stage_val, stage_workers = train, val, workers
        if stage in ("4", "5") and hasattr(model, "sre") and not model.sre.calibrated.item():
            raise ValueError("SRE requires frozen Known Train residual statistics")
        if stage == "4" and first <= EPOCHS[stage]:
            stage_train = geometry_dataset(model, inputs, train, workers)
            stage_val = geometry_dataset(model, inputs, val, workers)
            stage_workers = 0 if variant == "no_jepa" else workers
        train_workers, prefetch = stage_workers, 1
        if stage in ("2", "3") and "RF_JEPA_TRAIN_WORKERS" in os.environ:
            train_workers = int(os.environ["RF_JEPA_TRAIN_WORKERS"])
            prefetch = 2
        training = loader(stage_train, BATCH[stage], True, train_workers, generator, True, prefetch=prefetch)
        validation = loader(stage_val,BATCH[stage],False,stage_workers)
        if len(training) != budget["successful_steps_planned_per_epoch"][stage] or not len(training):
            raise ValueError("Actual update count differs from the frozen input budget")
        for epoch in range(first,EPOCHS[stage]+1):
            ema_step, stats = train_epoch(model,optimizer,training,inputs,stage,epoch,margin,
                                          ema_step,budget["ema_steps"])
            stats.update(validate(model,validation,inputs,stage,epoch,margin))
            stats.update(stage=stage, epoch=epoch, ema_step=ema_step, margin=margin,
                         loader_workers=training.num_workers, prefetch_factor=training.prefetch_factor, **identity)
            save_json(folder/f"epoch-{epoch:03d}.json",stats)
            save(latest,model,optimizer,generator,**stats)
            print(json.dumps(stats), flush=True)
        del training, validation, stage_train, stage_val, optimizer
        if stage in EMA_STAGES and hasattr(model,"jepa"):
            result = diagnose(model,val,inputs,manifest,folder,workers,calibrate=(stage=="2"))
            if stage=="2":
                if result["median_recording_delta"] <= 0 or not result["margin"]["eligible"]:
                    raise RuntimeError("Inspect the saved epoch-15 cross-recording and margin diagnostics")
                margin = result["margin"]["margin"]
            if stage=="3":
                fit_residuals(model,train,inputs,folder,workers)
        state_path = output/"stage-state.pt"
        temp = state_path.with_suffix(".partial")
        torch.save(dict(weights=model.state_dict(), stage=stage, cpu_rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state(), **identity), temp)
        temp.replace(state_path)
        if stage == "3" and variant == "full":
            snapshot = folder/"shared-upstream.pt"
            if not snapshot.exists():
                os.link(state_path, snapshot)
        save_json(complete,dict(stage=stage,ema_step=ema_step,margin=margin,**identity))
    return output


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed",required=True,type=int,choices=range(5))
    args.add_argument("--variant",default="full",choices=VARIANTS)
    args.add_argument("--workers",default=8,type=int)
    options = args.parse_args()
    run(Path.cwd(), options.seed, options.variant, options.workers)

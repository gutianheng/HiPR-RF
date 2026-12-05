"""Train the continuous-window Open-RFNet control with the published reproduction's settings."""
import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import yaml
from open_rfnet.losses import SupervisedContrastiveLoss
from open_rfnet.model import build_model
from open_rfnet.training import seed_everything

from checkpoint import file_hash
from continuous_gan import SpectralRange, train_continuous_open_head
from diagnose import save_json
from openrf_evaluation import evaluate
from preprocessing import continuous_view, raw_spectrum
from window_dataset import Windows, loader


def train_closed(root, seed, cfg, workers, device):
    out = Path(cfg["run_dir"])
    out.mkdir(parents=True, exist_ok=True)
    audit = root/f"spectrum-audit-seed-{seed}.json"
    scaling = SpectralRange.from_audit(audit, seed)
    train = cfg["training"]
    seed_everything(seed)
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        windows = Windows(table, ["train"])
        validation = Windows(table, ["validation"])
    rng = torch.Generator().manual_seed(seed)
    batches = loader(windows, train["batch_size"], True, workers, rng, drop_last=True)
    val_batches = loader(validation, train["batch_size"], False, workers)
    model = build_model(cfg["model"], 20).to(device)
    supcon = SupervisedContrastiveLoss(train["temperature"])
    provenance = dict(seed=seed, manifest_sha256=file_hash(root/"manifests"/f"seed-{seed}.json"),
                      audit_sha256=file_hash(audit), config=cfg)
    config_path = out/"closed-config.json"
    if config_path.exists() and json.loads(config_path.read_bytes()) != provenance:
        raise ValueError("Closed-model training provenance changed")
    save_json(config_path, provenance)
    if not train["freeze_encoder_for_classifier"]:
        raise ValueError("Frozen-encoder closed-head training is required for this baseline")
    for phase, total in (("contrastive", train["supcon_epochs"]), ("closed", train["classifier_epochs"])):
        final_path = out/f"{phase}.pt"
        if final_path.exists():
            model.load_state_dict(torch.load(final_path, map_location="cpu", weights_only=False)["model"])
            continue
        pretraining = phase == "contrastive"
        model.encoder.requires_grad_(pretraining)
        model.projection.requires_grad_(pretraining)
        model.classifier.requires_grad_(not pretraining)
        parameters = (chain(model.encoder.parameters(), model.projection.parameters()) if pretraining
                      else model.classifier.parameters())
        lr = train["learning_rate"] if pretraining else train["classifier_learning_rate"]
        opt = torch.optim.Adam(parameters, lr=lr, weight_decay=train["weight_decay"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
        scaler = torch.amp.GradScaler("cuda", enabled=train["amp"])
        hist = []
        progress = out/f"{phase}-progress.pt"
        if progress.exists():
            state = torch.load(progress, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            scaler.load_state_dict(state["scaler"])
            rng.set_state(state["sampler"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["gpu_rng"])
            hist = state["history"]
            del state
        for epoch in range(len(hist), total):
            model.train()
            if not pretraining:
                model.encoder.eval()
            loss_sum = torch.zeros((),device=device)
            for wave, label, _, _ in batches:
                raw = raw_spectrum(wave.to(device, non_blocking=True))
                label = label.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                if pretraining:
                    views = [continuous_view(raw, scaling.mean, scaling.std, augment=True) for _ in range(2)]
                    joined = torch.cat(views)
                    del views
                else:
                    joined = continuous_view(raw, scaling.mean, scaling.std)
                with torch.autocast("cuda", dtype=torch.float16, enabled=train["amp"]):
                    if pretraining:
                        z = model.project(model.encode(joined))
                        loss = supcon(torch.stack(z.chunk(2), dim=1), label)
                    else:
                        loss = torch.nn.functional.cross_entropy(model(joined), label)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum += loss.detach()
            schedule.step()
            record = dict(epoch=epoch+1, loss=(loss_sum/len(batches)).item())
            if not pretraining:
                model.eval()
                correct = 0
                with torch.inference_mode():
                    for wave, target, _, _ in val_batches:
                        spec = continuous_view(raw_spectrum(wave.to(device)), scaling.mean, scaling.std)
                        correct += (model(spec).argmax(1).cpu() == target).sum().item()
                record["val_accuracy"] = correct/len(validation)
            hist.append(record)
            save_json(out/f"{phase}-history.json",hist)
            print(phase, record, flush=True)
            temp = progress.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),schedule=schedule.state_dict(),
                            scaler=scaler.state_dict(),history=hist,sampler=rng.get_state(),
                            cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),temp)
            temp.replace(progress)
        temp = final_path.with_suffix(".partial")
        torch.save(dict(stage=phase, model_config=cfg["model"], num_classes=20, model=model.state_dict()),temp)
        temp.replace(final_path)
        progress.unlink()
    return out/"closed.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=range(5))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    root = Path.cwd()
    cfg = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())
    out = root/"runs"/f"seed-{args.seed}"/"openrfnet-continuous"
    cfg.update(seed=args.seed, run_dir=str(out))
    device = torch.device("cuda")
    closed = train_closed(root,args.seed,cfg,args.workers,device)
    if not (out/"open.pt").exists():
        seed_everything(args.seed)
        train_continuous_open_head(root,args.seed,closed,cfg,args.workers,device)
    evaluate(root,args.seed,"openrfnet-continuous",None,args.workers)

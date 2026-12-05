"""Connect the upstream IG-OpenMax GAN to the continuous-window classifier."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from open_rfnet.gan import select_synthetic_unknown, train_wgan
from preprocessing import raw_spectrum, continuous_view
from checkpoint import file_hash


@dataclass(frozen=True)
class SpectralRange:
    low: float
    high: float
    mean: float
    std: float
    delta: float = .01

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.low,self.high,self.mean,self.std)):
            raise ValueError("Nonfinite training-spectrum statistics")
        if self.high<=self.low or self.std<=0 or self.delta!=.01:
            raise ValueError("Invalid training-spectrum range or standard deviation")

    def gan_input(self, raw_log):
        return self.delta+(1-2*self.delta)*(raw_log-self.low)/(self.high-self.low)

    def raw_log(self, generated):
        return self.low+(generated-self.delta)*(self.high-self.low)/(1-2*self.delta)

    def classifier_input(self, generated):
        return continuous_view(self.raw_log(generated),self.mean,self.std)

    @classmethod
    def from_audit(cls, path, seed):
        path = Path(path)
        payload=json.loads(path.read_bytes())
        if payload["seed"]!=seed or payload["source"]!="Known Train, all eligible unaugmented windows":
            raise ValueError("The GAN adapter requires this split's unaugmented Known Train audit")
        manifest = path.parent/"manifests"/f"seed-{seed}.json"
        if payload["manifest_sha256"] != file_hash(manifest):
            raise ValueError("The spectrum audit and training manifest do not match")
        return cls(payload["all"]["raw_min"],payload["all"]["raw_max"],
                   payload["moments"]["mean"],payload["moments"]["std"])


class GANBatches:
    def __init__(self, raw_loader, transform, device):
        self.loader,self.transform,self.device=raw_loader,transform,device

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for raw,labels,files,_ in self.loader:
            s=raw_spectrum(raw.to(self.device,non_blocking=True))
            yield self.transform.gan_input(s),labels,files


class ClassifierSpaceGenerator(nn.Module):
    """The screening routine both classifies and caches the standardized representation."""
    def __init__(self, generator, transform):
        super().__init__()
        self.generator=generator
        self.image_size=generator.image_size
        self.latent_dim=generator.latent_dim
        self.transform=transform
        self.register_buffer("counts",torch.zeros(3,dtype=torch.int64),persistent=False)

    def forward(self, noise, labels):
        generated=self.generator(noise,labels).float()
        self.counts[0]+=generated.numel()
        self.counts[1]+=(generated<self.transform.delta).sum()
        self.counts[2]+=(generated>1-self.transform.delta).sum()
        return self.transform.classifier_input(generated)


class StandardizedSynthetic(Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index].float(), 20, -1


@torch.inference_mode()
def generation_diagnostic(generator, classifier, transform, seed, device):
    """Measure fresh conditional draws without advancing the selection RNG."""
    generator.eval()
    classifier.eval()
    rng = torch.Generator(device=device).manual_seed(7000 + seed)
    by_class = {}
    for k in range(20):
        labels = torch.full((16,), k, device=device, dtype=torch.long)
        noise = torch.randn((len(labels), generator.latent_dim), generator=rng, device=device)
        unit = generator(noise, labels).float()
        z = transform.classifier_input(unit)
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite generated spectrum after inverse mapping")
        probabilities = classifier(z).softmax(1)
        score, prediction = probabilities.max(1)
        by_class[str(k)] = dict(draws=len(labels), z_mean=z.mean().item(),
                                z_std=z.std(correction=0).item(),
                                below=(unit < transform.delta).float().mean().item(),
                                above=(unit > 1-transform.delta).float().mean().item(),
                                conditioning_match=(prediction == labels).float().mean().item(),
                                mean_closed_confidence=score.mean().item())
    return dict(seed=7000+seed, draws_per_class=16, by_class=by_class,
                reference="Unaugmented real Known Train global standardized mean 0 and SD approximately 1")


def make_synthetic_unknowns(raw_train,closed_model,root,seed,config,device,closed_sha256):
    root=Path(root)
    dest=root/"runs"/f"seed-{seed}"/"openrfnet-continuous"
    dest.mkdir(parents=True,exist_ok=True)
    audit=root/f"spectrum-audit-seed-{seed}.json"
    transform=SpectralRange.from_audit(audit,seed)
    provenance=dict(seed=seed,transform=asdict(transform),audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
                    manifest_sha256=file_hash(root/"manifests"/f"seed-{seed}.json"),
                    closed_sha256=closed_sha256, gan_config=config,
                    representation="standardized continuous classifier input")
    marker=dest/"gan-range.json"
    if marker.exists() and json.loads(marker.read_bytes())!=provenance:
        raise ValueError("Cached GAN calibration differs from the current training split")
    marker.write_text(json.dumps(provenance,indent=2))
    path=dest/"synthetic_unknown_continuous.pt"
    diagnostics = dest/"generation-diagnostic.json"
    if not diagnostics.exists() or not path.exists():
        generator = train_wgan(GANBatches(raw_train,transform,device),775,20,config,device,dest/"generator.pt")
        if not diagnostics.exists():
            quality = generation_diagnostic(generator, closed_model, transform, seed, device)
            temp = diagnostics.with_suffix(".partial")
            temp.write_text(json.dumps(quality, indent=2))
            temp.replace(diagnostics)
    if path.exists():
        selected = torch.load(path,map_location="cpu",weights_only=False)
        images, source_labels = selected["images"], selected["source_labels"]
    else:
        mapped=ClassifierSpaceGenerator(generator,transform).to(device)
        images,source_labels=select_synthetic_unknown(mapped,closed_model.eval(),20,config,device,path)
        n,lo,hi=mapped.counts.cpu().tolist()
        (dest/"generated-range-check.json").write_text(json.dumps(dict(
            generated_pixels_this_invocation=n,below_training_min=lo,above_training_max=hi,
            fraction_below=lo/n if n else None,fraction_above=hi/n if n else None,
            selected_samples=len(images)),indent=2))
    retained = torch.bincount(source_labels.long(), minlength=20).tolist()
    (dest/"synthetic-coverage.json").write_text(json.dumps(dict(
        candidate_count=20*int(config["candidates_per_class"]),
        retained=len(images), retained_by_condition=retained),indent=2))
    return StandardizedSynthetic(images)


class RealClassifierSpectra(Dataset):
    def __init__(self, windows, transform):
        self.windows = windows
        self.transform = transform

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        wave, label, fid, _ = self.windows[index]
        raw = raw_spectrum(wave.unsqueeze(0))[0]
        return continuous_view(raw, self.transform.mean, self.transform.std), label, fid


def train_continuous_open_head(root, seed, closed_path, config, workers, device):
    """Run the original 21-way CE head on real and selected standardized spectra."""
    import numpy as np
    from open_rfnet.model import build_model
    from window_dataset import Windows, loader
    root = Path(root)
    with np.load(root/f"windows-seed-{seed}.npz") as table:
        windows = Windows(table, ["train"])
    closed_state = torch.load(closed_path, map_location="cpu", weights_only=False)
    model = build_model(config["model"], 20)
    model.load_state_dict(closed_state["model"])
    model.to(device)
    del closed_state
    gan = config["gan"]
    training = config["training"]
    raw_train = loader(windows, int(gan["batch_size"]), True, workers,
                       torch.Generator().manual_seed(seed))
    synthetic = make_synthetic_unknowns(raw_train, model, root, seed, gan, device, file_hash(closed_path))
    del raw_train
    transform = SpectralRange.from_audit(root/f"spectrum-audit-seed-{seed}.json", seed)
    union = ConcatDataset([RealClassifierSpectra(windows, transform), synthetic])
    sampler = torch.Generator().manual_seed(seed)
    batches = DataLoader(union, batch_size=int(training["batch_size"]), shuffle=True,
                         num_workers=workers, pin_memory=True, generator=sampler)
    model.expand_for_unknown()
    model.encoder.requires_grad_(False).eval()
    model.projection.requires_grad_(False).eval()
    model.classifier.train()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=training["classifier_learning_rate"],
                                 weight_decay=training["weight_decay"])
    epochs = int(gan["open_classifier_epochs"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    scaler = torch.amp.GradScaler("cuda")
    dest = root/"runs"/f"seed-{seed}"/"openrfnet-continuous"
    latest = dest/"open-head-progress.pt"
    first = 0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.classifier.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        sampler.set_state(state["sampler"])
        first = state["epochs"]
    for epoch in range(first, epochs):
        for image, label, _ in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(model(image.to(device)), label.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        schedule.step()
        tmp = latest.with_suffix(".partial")
        torch.save(dict(head=model.classifier.state_dict(),optimizer=optimizer.state_dict(),
                        scheduler=schedule.state_dict(),scaler=scaler.state_dict(),
                        epochs=epoch+1,sampler=sampler.get_state()),tmp)
        tmp.replace(latest)
    path = dest/"open.pt"
    tmp = path.with_suffix(".partial")
    torch.save(dict(stage="open", model_config=config["model"],num_classes=21,model=model.state_dict()),tmp)
    tmp.replace(path)
    return path


if __name__ == "__main__":
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description="Train the split-specific Continuous IG-OpenMax GAN and head")
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--closed", required=True, type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    root = Path.cwd()
    cfg = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_text())
    train_continuous_open_head(root,args.seed,args.closed,cfg,args.workers,torch.device("cuda"))

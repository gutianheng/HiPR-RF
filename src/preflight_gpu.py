"""Measure all Ours training paths on real Known Train batches without saving weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from diagnose import save_json
from optimization import BATCH, EMA_STAGES, configure
from ours import Ours, PROTOCOL
from stages import Inputs
from train_ours import geometry_dataset, train_epoch
from training_spectrum import load_scaling
from window_dataset import Windows, loader


def measure(root, workers):
    seed = 0
    torch.manual_seed(seed)
    spectrum = load_scaling(root, seed)
    config = yaml.safe_load((root / "Open-RFNet/configs/paper.yaml").read_bytes())["model"]
    with np.load(root / f"windows-seed-{seed}.npz") as table:
        dataset = Windows(table, ["train"])
        inputs = Inputs(table["dc"], table["scale"], spectrum["moments"], "cuda")
    model = Ours(config).cuda()
    # Fusion paths need placeholder normalization; the formal run re-fits it after stage 3.
    model.sre.calibrated.fill_(True)
    blocks = {}
    count = 3
    for stage, batch in BATCH.items():
        generator = torch.Generator().manual_seed(seed)
        sample = torch.utils.data.Subset(dataset, torch.randperm(len(dataset), generator=generator)[:count*batch].tolist())
        optimizer = configure(model, stage)
        stage_data = geometry_dataset(model, inputs, sample, workers) if stage == "4" else sample
        training = loader(stage_data, batch, False, workers, drop_last=True)
        frozen_jepa = ({k: v.detach().cpu().clone() for k, v in model.jepa.state_dict().items()}
                       if stage in ("4", "5") else None)
        ema, stats = train_epoch(model, optimizer, training, inputs, stage, 1, .1, 0, 100)
        if stats["successful_updates"] != count or not np.isfinite(stats["train_loss"]):
            raise ValueError(f"Stage {stage}: GPU preflight failed")
        if ema != (count if stage in EMA_STAGES else 0):
            raise ValueError(f"Stage {stage}: unexpected EMA update count")
        if frozen_jepa is not None:
            for name, expected in frozen_jepa.items():
                torch.testing.assert_close(model.jepa.state_dict()[name].cpu(), expected, atol=0, rtol=0)
        blocks[stage] = dict(stats, physical_batch=batch, peak_reserved_bytes=torch.cuda.max_memory_reserved())
        print(json.dumps(dict(stage=stage, **blocks[stage])), flush=True)
        del optimizer, training, stage_data
        torch.cuda.empty_cache()
    status = dict(protocol=PROTOCOL, device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  cuda_version=torch.version.cuda, workers=workers,
                  manifest_sha256=spectrum["manifest_sha256"], stages=blocks)
    save_json(root / "gpu-preflight.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    measure(Path.cwd(), parser.parse_args().workers)

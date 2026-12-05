"""Run the pinned Native reproduction using isolated recording-level quotas."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import yaml
from open_rfnet import training

from checkpoint import file_hash
from native_data import prepare
from native_train_cache import TrainingSpectra
from openrf_evaluation import evaluate


def run(root,seed,workers):
    cfg = yaml.safe_load((root/"Open-RFNet/configs/paper.yaml").read_bytes())
    out = root/"runs"/f"seed-{seed}"/"openrfnet-native"
    cfg.update(seed=seed,run_dir=str(out))
    cfg["training"]["num_workers"] = workers
    manifest = out/"native-manifest.json"
    if not manifest.exists():
        prepare(root,seed,cfg["data"])
    data = json.loads(manifest.read_bytes())
    if data["manifest_hash"] != file_hash(root/"manifests"/f"seed-{seed}.json") or data["config"] != cfg["data"]:
        raise ValueError("Native selection provenance does not match current settings")
    # The upstream functions construct their Dataset by this module binding.
    with patch.object(training,"SpectrogramDataset",TrainingSpectra):
        closed = out/"closed.pt"
        if not closed.exists():
            training.train_closed(cfg,manifest)
        if not (out/"openmax.json").exists():
            gen = training.train_gan_stage(cfg,manifest,closed)
            training.train_open_stage(cfg,manifest,closed,gen)
    evaluate(root,seed,"openrfnet-native",manifest,workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True,choices=range(5))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    run(Path.cwd(),args.seed,args.workers)

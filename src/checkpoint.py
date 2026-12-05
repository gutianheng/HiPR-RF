"""Atomic stage checkpoints including the RNG state needed at epoch boundaries."""
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def save(path, model, optimizer, sampler, **progress):
    temp = path.with_suffix(".partial")
    state = dict(progress=progress, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                 cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(),
                 sampler_rng=sampler.get_state())
    with temp.open("wb") as out:
        torch.save(state, out)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def restore(path, model, optimizer, sampler, manifest_hash):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    progress = saved["progress"]
    if progress["manifest_hash"] != manifest_hash:
        raise ValueError("The checkpoint and current split reference different manifests")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["gpu_rng"])
    sampler.set_state(saved["sampler_rng"])
    return progress

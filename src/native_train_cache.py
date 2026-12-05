"""Reuse the deterministic Native train spectra before the online augmentation."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from open_rfnet import data

from checkpoint import file_hash
from native_data import NativeSpectra


def cache_path(manifest):
    sources = (manifest, Path(data.__file__), Path(__file__).with_name("native_data.py"))
    identity = "|".join([*(file_hash(p) for p in sources), torch.__version__, np.__version__])
    key = hashlib.sha256(identity.encode()).hexdigest()
    return Path.home() / ".cache" / "dronerfa-native" / f"train-{key}.npy"


class TrainingSpectra(NativeSpectra):
    def __init__(self, manifest_path, split):
        super().__init__(manifest_path, split)
        self.images = None
        if split == "train":
            path = cache_path(manifest_path)
            if path.is_file():
                images = np.load(path, mmap_mode="r", allow_pickle=False)
                size = self.transform.output_size
                if images.dtype != np.float16 or images.shape != (len(self), size, size):
                    raise ValueError(f"Invalid Native training spectra in {path}")
                self.images = images

    def __getitem__(self, index):
        if self.images is None:
            return super().__getitem__(index)
        record = self.records[index]
        image = torch.from_numpy(self.images[index].astype(np.float32))[None]
        return image, record["target"], record["all_class_index"]


def build(manifest):
    ds = NativeSpectra(manifest, "train")
    path = cache_path(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    size = ds.transform.output_size
    expected = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "train.npy"
        images = np.lib.format.open_memmap(staged, mode="w+", dtype=np.float16,
                                           shape=(len(ds), size, size))
        for index in range(len(ds)):
            original = ds[index][0][0].numpy()
            row = original.astype(np.float16)
            if not np.array_equal(row, original):
                raise ValueError(f"Loss of precision in Native training spectrum {index}")
            expected.update(row.tobytes())
            images[index] = row
            if (index + 1) % 1000 == 0:
                print(f"{index + 1}/{len(ds)}", flush=True)
        images.flush()
        del images
        stored = np.load(staged, mmap_mode="r", allow_pickle=False)
        actual = hashlib.sha256()
        for start in range(0, len(ds), 16):
            actual.update(stored[start:start + 16].tobytes())
        if actual.digest() != expected.digest():
            raise IOError("Stored Native spectra differ from the computed spectra")
        del stored
        staged.chmod(0o400)
        os.replace(staged, path)
    print(f"Verified {len(ds)} training spectra in {path}, pixel SHA256 {actual.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    build(parser.parse_args().manifest)

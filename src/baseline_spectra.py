"""Cache fixed 128 × 128 spectra from the shared source windows."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from preprocessing import raw_spectrum
from window_dataset import loader


def spectrum_view(raw, bounds):
    spectrum = F.interpolate(raw_spectrum(raw), (128, 128), mode="bilinear", align_corners=False)
    low, high = bounds
    return (spectrum - low) / (high - low)


class Spectra(Dataset):
    """Read one cached FP32 spectrogram without reopening the source MAT in each epoch."""
    def __init__(self, path, windows):
        self.data = np.load(path, mmap_mode="r")
        self.labels = windows.labels[windows.file_ids]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.from_numpy(self.data[index].copy()), self.labels[index]


@torch.inference_mode()
def cache_train(path, train, bounds, workers):
    data = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                     shape=(len(train), 1, 128, 128))
    for raw, _, _, indices in loader(train, 32, False, workers):
        data[indices.numpy()] = spectrum_view(raw.cuda(non_blocking=True), bounds).cpu().numpy()
    data.flush()
    del data
    return Spectra(path, train)



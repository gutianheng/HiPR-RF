"""Read approved windows directly from the verified original MAT recordings."""
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from open_rfnet.constants import KNOWN_INDEX
from preprocessing import raw_spectrum, read_iq


class Windows(Dataset):
    def __init__(self, table, roles):
        self.paths = table["paths"]
        self.names = table["names"]
        selected = np.isin(table["roles"][table["file_id"]], roles)
        self.file_ids = table["file_id"][selected]
        self.channels = table["selected"][selected]
        self.starts = table["starts"][selected]
        self.labels = np.array([KNOWN_INDEX.get(n.split("_")[0], -1) for n in self.names], dtype=np.int64)
        self._handles = OrderedDict()

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        fid = int(self.file_ids[index])
        if fid not in self._handles:
            if len(self._handles) >= 8:
                _, old = self._handles.popitem(last=False)
                old.close()
            self._handles[fid] = h5py.File(self.paths[fid], "r", rdcc_nbytes=1 << 20)
        self._handles.move_to_end(fid)
        iq = read_iq(self._handles[fid], self.channels[index], self.starts[index])
        return torch.from_numpy(iq), self.labels[fid], fid, index


def loader(dataset, batch, shuffle, workers, generator=None, drop_last=False, *, prefetch=1):
    opts = dict(batch_size=batch, drop_last=drop_last, num_workers=workers,
                persistent_workers=workers > 0, pin_memory=True, generator=torch.Generator().manual_seed(127))
    if shuffle:
        opts["sampler"] = RandomSampler(dataset, generator=generator)
    if workers:
        opts["prefetch_factor"] = prefetch
    return DataLoader(dataset, **opts)


@torch.inference_mode()
def fit_spectrum_stats(batches, device):
    # Merge pixel-count-weighted moments to keep the whole training spectrum in scope.
    count, mean, sum_squares = 0, 0.0, 0.0
    for iq, *_ in batches:
        s = raw_spectrum(iq.to(device, non_blocking=True))
        variance, batch_mean = torch.var_mean(s, correction=0)
        n = s.numel()
        delta = batch_mean.item() - mean
        sum_squares += variance.item()*n + delta**2 * count*n / (count+n)
        mean += delta*n/(count+n)
        count += n
    if count == 0 or sum_squares <= 0:
        raise ValueError("Training spectrograms have no measurable variance")
    return dict(mean=mean, std=(sum_squares/count)**.5, pixels=count)

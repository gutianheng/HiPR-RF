"""Continuous-window I/Q and spectrogram transforms, with split-local statistics."""
import h5py
import numpy as np
import torch
from torch.nn import functional as F


WINDOW = 300000
SEGMENT = 10000000
FRAME = 10000
SPECTRUM_EPS = 1e-8


def window_offsets(length):
    for block in range(0, length, SEGMENT):
        limit = min(block + SEGMENT, length)
        yield from range(block, limit - WINDOW + 1, WINDOW)


def inspect_record(path, read=None):
    """Measure original-channel frame powers and moments, one contiguous window at a time."""
    with h5py.File(path, "r", rdcc_nbytes=2 << 20) as h:
        datasets = [[h[f"RF{ch}_{q}"] for q in "IQ"] for ch in (0, 1)]
        shapes = {part.shape for channel in datasets for part in channel}
        if len(shapes) != 1:
            raise ValueError(f"Channels differ in length in {path}")
        shape, = shapes
        if len(shape) != 2 or shape[0] != 1:
            raise ValueError(f"Unexpected MAT layout {shape} in {path}")
        starts = np.fromiter(window_offsets(shape[1]), dtype=np.int64)
        powers = np.empty((len(starts), 2, WINDOW//FRAME), dtype=np.float64)
        means = np.empty((len(starts), 2, 2), dtype=np.float64)
        for i, start in enumerate(starts):
            for ch, (first, second) in enumerate(datasets):
                if read is None:
                    a = first[0, start:start+WINDOW]
                    b = second[0, start:start+WINDOW]
                else:
                    a = read(first, start, start+WINDOW)
                    b = read(second, start, start+WINDOW)
                powers[i, ch] = (a*a + b*b).reshape(-1, FRAME).mean(1)
                means[i, ch] = a.mean(), b.mean()
        if not np.isfinite(means).all() or not np.isfinite(powers).all():
            raise ValueError(f"Nonfinite samples in {path}")
        return starts, powers, means


def activity(powers, reference):
    relative = np.maximum(powers, 1e-12) / np.maximum(reference[:, None], 1e-12)
    return np.quantile(10*np.log10(relative), 0.9, axis=-1)


def fit_channel_rules(train_powers, train_background):
    # No acquisition-side tuning metadata accompanies these MATs; use physical RF index.
    bg = train_powers[train_background]
    if not len(bg):
        raise ValueError("There are no Known Train background windows for the background q95 thresholds")
    reference = np.median(bg, axis=(0, 2))
    threshold = np.quantile(activity(bg, reference), .95, axis=0)
    return reference, threshold


def select_channels(powers, reference, threshold):
    scores = activity(powers, reference)
    active = scores > threshold
    both_weak = ~active.any(axis=1)
    select = np.where(active.sum(axis=1) == 1, active.argmax(axis=1), scores.argmax(axis=1))
    return select, scores, both_weak


def fit_iq_moments(selected_powers, selected_means):
    mean = selected_means.mean(0)
    scale = np.sqrt(max(selected_powers.mean() - mean.dot(mean), 1e-12))
    return mean, scale


def read_iq(handle, channel, start):
    end = start + WINDOW
    parts = [handle[f"RF{channel}_{q}"][0, start:end] for q in "IQ"]
    return np.stack(parts).astype(np.float32)


def raw_spectrum(iq):
    # Input is raw, before split-level right-branch normalization.
    device = iq.device
    with torch.autocast(device.type, enabled=False):
        wave = torch.complex(iq[:, 0].float(), iq[:, 1].float())
        hann = torch.hann_window(1024, device=device, dtype=torch.float32)
        s = torch.stft(wave, 1024, 384, window=hann, center=False, onesided=False, return_complex=True)
        if s.shape[1:] != (1024, 779):
            raise ValueError(f"Unexpected STFT layout {s.shape}")
        s = torch.log1p(torch.fft.fftshift(s, dim=1).abs()).unsqueeze(1)
        return F.interpolate(s, (775, 775), mode="bilinear", align_corners=False)


def continuous_view(spectrum, mean, std, augment=False, generator=None):
    """Apply optional left-branch augmentation in the pre-standardization log-spectrum domain."""
    if std <= 0:
        raise ValueError("Known Train spectrum standard deviation must be positive")
    if augment:
        shape = (len(spectrum), 1, 1, 1)
        gain = torch.empty(shape, device=spectrum.device).uniform_(.95, 1.05, generator=generator)
        span = spectrum.amax(dim=(2, 3), keepdim=True) - spectrum.amin(dim=(2, 3), keepdim=True)
        noise = torch.randn(spectrum.shape, dtype=spectrum.dtype, device=spectrum.device, generator=generator)
        spectrum = gain*spectrum + .005*span*noise
    return (spectrum-mean)/(std+SPECTRUM_EPS)

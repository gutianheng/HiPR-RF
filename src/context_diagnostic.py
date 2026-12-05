"""Measure fixed-mask context substitution between paired validation recordings."""
import numpy as np
import torch

from jepa import token_mask


def paired_indices(target_count, donor_count):
    """Pair relative positions deterministically, retaining every target window."""
    if min(target_count, donor_count) < 1:
        raise ValueError("Each validation recording must have eligible windows")
    return (np.arange(target_count, dtype=np.int64)*2 + 1)*donor_count//(2*target_count)


@torch.inference_mode()
def paired_errors(jepa, target_iq, donor_iq, labels):
    if jepa.training:
        raise ValueError("Run the context diagnostic with frozen evaluation statistics")
    mask = token_mask(len(target_iq), target_iq.device, False)
    truth = jepa.teacher(target_iq)
    original = jepa.student(target_iq, mask)
    replacement = jepa.student(donor_iq, mask)
    candidates = labels[:, None]
    original_error = jepa.predictor(original, mask, candidates, truth).flatten()
    replacement_error = jepa.predictor(replacement, mask, candidates, truth).flatten()
    return original_error, replacement_error


def summarize(directions, manifest):
    """Each input direction holds the per-window shuffled-minus-original errors."""
    donors = manifest["context_donor"]
    if directions.keys() != donors.keys():
        raise ValueError("Every validation recording must contribute a direction")
    recordings, pairs = {}, {}
    for name, values in directions.items():
        values = np.asarray(values)
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"Invalid paired diagnostic values for {name}")
        recordings[name] = dict(donor=donors[name], windows=int(values.size),
                                median_delta=float(np.median(values)))
    for a, b in donors.items():
        if donors[b] != a or a == b or a.split("_")[0] != b.split("_")[0]:
            raise ValueError(f"Invalid validation pair {a} {b}")
        if a < b:
            pairs[a.split("_")[0]] = (recordings[a]["median_delta"] + recordings[b]["median_delta"])/2
    if len(pairs) != 20 or len(recordings) != 40:
        raise ValueError("Expected 20 unordered pairs and 40 directional medians")
    return dict(recordings=recordings, pair_by_label=pairs,
                median_recording_delta=float(np.median([r["median_delta"] for r in recordings.values()])),
                median_class_delta=float(np.median(list(pairs.values()))))

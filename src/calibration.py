"""Recording-weighted statistics for candidate residuals and known acceptance."""
import numpy as np


def _groups(record_ids):
    ids = np.asarray(record_ids)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("Expected a nonempty vector of recording IDs")
    records, assignment = np.unique(ids, return_inverse=True)
    order = np.argsort(assignment, kind="stable")
    slices = np.split(order, np.flatnonzero(np.diff(assignment[order])) + 1)
    return zip(records, slices, strict=True)


def residual_moments(residuals, record_ids):
    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.shape != (len(record_ids), 20) or not np.isfinite(residuals).all():
        raise ValueError("Expected 20 finite residual coordinates per known training window")
    moments = [(residuals[ix].mean(0), residuals[ix].var(0)) for _, ix in _groups(record_ids)]
    means, variances = map(np.stack, zip(*moments))
    global_mean = means.mean(0)
    global_var = (variances + np.square(means - global_mean)).mean(0)
    return global_mean, np.sqrt(global_var)


def margin_diagnostics(residuals, labels, record_ids, family):
    """Known Validation only, enumerate all available same/cross-family candidates."""
    residuals = np.asarray(residuals, dtype=np.float64)
    labels = np.asarray(labels)
    family = np.asarray(family)
    if residuals.shape != (len(labels), 20) or not np.isfinite(residuals).all():
        raise ValueError("Expected finite residuals on known validation")
    summary = []
    candidates = np.arange(20)
    for record, ix in _groups(record_ids):
        unique = np.unique(labels[ix])
        if len(unique) != 1 or unique[0] not in candidates:
            raise ValueError(f"Recording {record} needs one known label")
        y = unique[0]
        gaps = residuals[ix] - residuals[ix, y, None]
        sibling = (family == family[y]) & (candidates != y)
        cross = family != family[y]
        group = {"record": str(record), "cross": float(np.median(gaps[:, cross]))}
        medians = [group["cross"]]
        if sibling.any():
            group["same"] = float(np.median(gaps[:, sibling]))
            medians.append(group["same"])
        group["gap"] = float(np.mean(medians))
        summary.append(group)
    positive = [row["gap"] for row in summary if row["gap"] > 0]
    eligible = len(positive) >= max(2, (len(summary) + 1)//2)
    fractions = {key: float(np.mean([row[key] > 0 for row in summary if key in row]))
                 for key in ("gap", "same", "cross") if any(key in row for row in summary)}
    return dict(records=summary, fraction_positive=fractions, eligible=eligible,
                margin=float(np.median(positive)) if eligible else None)


def known_threshold(scores, record_ids):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(record_ids),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite known score per validation window")
    weights = np.empty_like(scores)
    for _, ix in _groups(record_ids):
        weights[ix] = 1.0 / len(ix)
    order = np.argsort(scores, kind="stable")
    position = np.searchsorted(np.cumsum(weights[order]), .05*weights.sum(), side="left")
    return float(scores[order[position]])

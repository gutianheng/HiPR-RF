"""Data paths for Ours pretraining, conditional prediction, geometry and joint tuning."""
import torch
from torch.nn import functional as F

from jepa import token_mask
from open_rfnet.losses import SupervisedContrastiveLoss
from optimization import mismatch_weight
from ours import negative_candidates
from preprocessing import raw_spectrum, continuous_view


class Inputs:
    def __init__(self, dc, scale, spectrum_stats, device):
        self.dc = torch.as_tensor(dc, dtype=torch.float32, device=device)[None, :, None]
        self.scale = float(scale)
        self.mean = float(spectrum_stats["mean"])
        self.std = float(spectrum_stats["std"])

    def iq(self, raw):
        return (raw-self.dc)/self.scale

    def spectrum(self, raw):
        return continuous_view(raw_spectrum(raw), self.mean, self.std)

    def contrast_views(self, raw, training):
        s = raw_spectrum(raw)
        return [continuous_view(s, self.mean, self.std, augment=training) for _ in range(2)]


def objective(net, inputs, stage, epoch, raw, label, margin, training, telemetry=None, left_features=None):
    if stage == "1A":
        views = inputs.contrast_views(raw, training)
        projection = torch.stack([net.supervised_contrast(v) for v in views], dim=1)
        with torch.autocast(raw.device.type, enabled=False):
            return SupervisedContrastiveLoss(.07)(projection.float(), label)
    if stage == "1B":
        fine, coarse = net.semantic(inputs.spectrum(raw))
        return net.hierarchical_loss(fine, coarse, label)
    mask = token_mask(len(label), raw.device, training and stage in ("2", "3"))
    wave = inputs.iq(raw)
    if stage == "2":
        return net.jepa(wave, mask, label[:, None]).mean()
    if stage == "3":
        if not training:
            errors = net.jepa(wave, mask, torch.arange(20, device=raw.device).expand(len(label), -1))
            correct = errors.gather(1, label[:, None])
            cross = net.family[None] != net.family[label, None]
            same = (~cross) & (torch.arange(20, device=raw.device)[None] != label[:, None])
            hinge = F.relu(margin + correct - errors)
            cross_mean = (hinge*cross).sum(1)/cross.sum(1)
            same_mean = (hinge*same).sum(1)/same.sum(1).clamp_min(1)
            wrong = torch.where(same.any(1), (same_mean+cross_mean)/2, cross_mean)
            return correct.mean()+mismatch_weight(stage, epoch)*wrong.mean()
        wrong = negative_candidates(label, net.family)
        errors = net.jepa(wave, mask, torch.cat((label[:, None], wrong), 1))
        correct, negative = errors[:, :1], errors[:, 1:]
        return correct.mean()+mismatch_weight(stage, epoch)*F.relu(margin+correct-negative).mean()
    if left_features is not None:
        if stage != "4":
            raise ValueError("Cached left features are only valid in Stage 4")
        if "coarse" in net.feature_sizes:
            coarse, fine = left_features.split(128, dim=1)
        else:
            fine, coarse = left_features, None
        fused, *_ = net.fusion(fine, coarse, wave, mask)
        return net.geometry_loss(fused, label, telemetry)
    out = net(inputs.spectrum(raw), wave, mask)
    if telemetry is not None:
        telemetry.observe(out[0], out[-1])
    if stage == "4":
        logits, distances = out[:2]
        return (F.cross_entropy(logits, label) if distances is None
                else net.head.loss(logits, distances, label))
    if stage == "5":
        return net.joint_loss(out, label)
    raise ValueError(stage)

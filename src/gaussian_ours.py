"""Gaussian compatibility model for the Native-initialized DroneRFa run."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from jepa import JEPA, token_mask
from open_rfnet.model import MultiDomainEncoder
from ours import FAMILY, ReciprocalHead, semantic_encoder


class GaussianOurs(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = MultiDomainEncoder(config)
        self.backbone_grad = False
        self.coarse = semantic_encoder(128)
        self.fine = semantic_encoder(128)
        self.coarse_head = nn.Linear(128, 13)
        self.fine_head = nn.Linear(128, 20)
        self.jepa = JEPA().requires_grad_(False).eval()
        self.residual_projector = nn.Sequential(nn.Linear(38400, 128), nn.GELU(), nn.Linear(128, 32))
        self.joint_projector = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, 512))
        self.head = ReciprocalHead(512)
        self.register_buffer("family", torch.tensor(FAMILY))
        self.register_buffer("temperature", torch.tensor(float("nan")))

    def backbone_features(self, raw, inputs):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.backbone_grad):
            return self.backbone(inputs.spectrum(raw))

    def forward(self, raw, inputs, stage, cached=None):
        if stage == "4":
            fine = cached if cached is not None else self.fine(self.backbone_features(raw, inputs))
            coarse_logits = None
        else:
            shared = cached if cached is not None else self.backbone_features(raw, inputs)
            coarse_logits = self.coarse_head(self.coarse(shared)).float()
            fine = self.fine(shared)
            if stage == "1B":
                return self.fine_head(fine).float(), coarse_logits, None, None
        wave = inputs.iq(raw)
        mask = token_mask(len(wave), wave.device, False)
        projected, errors = [], []
        for _, residual in self.jepa.residual_blocks(wave, mask):
            with torch.no_grad():
                errors.append(residual.square().mean((2, 3)))
                compatibility = torch.exp(-0.5 * (residual / self.temperature).square())
            projected.append(self.residual_projector(compatibility.flatten(2)))
        all_candidates = torch.cat(projected, dim=1).flatten(1) / math.sqrt(20)
        joint = self.joint_projector(torch.cat((fine, all_candidates), dim=1))
        logits, distances = self.head(joint)
        return logits, coarse_logits, distances, torch.cat(errors, dim=1)

    def configure(self, stage):
        self.eval().requires_grad_(False)
        self.zero_grad(set_to_none=True)
        self.backbone_grad = stage == "5"
        if stage == "1B":
            rates = dict(coarse=1e-3, fine=1e-3, coarse_head=1e-3, fine_head=1e-3)
        elif stage == "4":
            rates = dict(residual_projector=1e-3, joint_projector=1e-3, head=1e-3)
        elif stage == "5":
            rates = dict(backbone=1e-5, coarse=5e-5, fine=5e-5, coarse_head=5e-5,
                         residual_projector=5e-5, joint_projector=5e-5, head=1e-4)
        else:
            raise ValueError(f"Unexpected stage {stage}")
        groups = []
        for name, rate in rates.items():
            module = getattr(self, name).requires_grad_(True)
            # Evaluation mode keeps pretrained BN statistics fixed during native transfer.
            if name != "backbone":
                module.train()
            for decay in (True, False):
                params = [p for p in module.parameters() if (p.ndim > 1) == decay]
                if params:
                    groups.append(dict(params=params, lr=rate, base_lr=rate,
                                       weight_decay=1e-4 if decay else 0.))
        optimizer = torch.optim.Adam if stage == "1B" else torch.optim.AdamW
        return optimizer(groups), tuple(rates)

    def losses(self, outputs, labels):
        logits, coarse_logits, distances, _ = outputs
        parts = {"fine_ce" if distances is None else "arpl_ce":
                 F.cross_entropy(logits, labels, reduction="none")}
        if coarse_logits is not None:
            parts["coarse_ce"] = F.cross_entropy(coarse_logits, self.family[labels], reduction="none")
        if distances is not None:
            true_distance = distances.gather(1, labels[:, None]).squeeze(1)
            parts["amc"] = 0.1 * F.relu(1 + true_distance - self.head.radius)
        return parts

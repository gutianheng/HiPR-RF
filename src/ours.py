"""Ours branches, differentiable fusion and losses for the DroneRFa benchmark."""
import torch
from torch import nn
from torch.nn import functional as F

from jepa import JEPA
from open_rfnet.model import MultiDomainEncoder
from sre import ResidualEmbedding


FAMILY = (0, 1, 2, 2, 3, 4, 5, 6, 4, 6, 2, 1, 2, 7, 8, 2, 9, 10, 11, 12)
CONTROLS = {"scalar_residual": "scalar", "teacher_only": "teacher"}
VARIANTS = ("full", "no_hierarchy", "no_jepa", "no_arpl", *CONTROLS)
PROTOCOL = "sre-v1.2"


def semantic_encoder(output):
    return nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
                         nn.Dropout(0.1), nn.Linear(256, output))


class ReciprocalHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.points = nn.Parameter(0.1 * torch.randn(20, dimension))
        self.radius = nn.Parameter(torch.zeros(()))

    def forward(self, u):
        with torch.autocast(u.device.type, enabled=False):
            x = u.float()
            distances = (x[:, None] - self.points[None]).square().mean(-1)
            logits = distances - x @ self.points.T
            return logits, distances

    def loss(self, scores, distances, labels):
        active = distances.gather(1, labels[:, None]).flatten()
        return F.cross_entropy(scores, labels) + 0.1 * F.relu(1 + active - self.radius).mean()


def negative_candidates(labels, family, generator=None):
    all_indices = torch.arange(20, device=labels.device)
    match = family[None] == family[labels, None]
    sibling = match & (all_indices[None] != labels[:, None])
    random = torch.rand((len(labels), 20), device=labels.device, generator=generator)
    different = random.masked_fill(match, -1).topk(2, dim=1).indices
    same = random.masked_fill(~sibling, -1).argmax(1)
    return torch.stack((torch.where(sibling.any(1), same, different[:, 1]), different[:, 0]), 1)


class Ours(nn.Module):
    def __init__(self, config, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.backbone = MultiDomainEncoder(config)
        self.contrast = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 128))
        if variant != "no_hierarchy":
            self.coarse = semantic_encoder(128)
            self.coarse_head = nn.Linear(128, 13)
        fine_dim = 256 if variant == "no_hierarchy" else 128
        self.fine = semantic_encoder(fine_dim)
        self.fine_head = nn.Linear(fine_dim, 20)
        self.register_buffer("family", torch.tensor(FAMILY))
        if variant != "no_jepa":
            self.jepa = JEPA()
            self.sre = ResidualEmbedding(CONTROLS.get(variant, "structured"))
        dimension = 256 if variant == "no_jepa" else 384
        self.head = nn.Linear(dimension, 20) if variant == "no_arpl" else ReciprocalHead(dimension)

    @property
    def feature_sizes(self):
        sizes = {"fine": 256} if self.variant == "no_hierarchy" else {"coarse": 128, "fine": 128}
        if hasattr(self, "sre"):
            sizes["residual"] = 128
        return sizes

    def supervised_contrast(self, x):
        return F.normalize(self.contrast(self.backbone(x)).float(), dim=1)

    def semantic(self, spectrum):
        features = self.backbone(spectrum)
        fine = self.fine(features)
        coarse = self.coarse(features) if self.variant != "no_hierarchy" else None
        return fine, coarse

    def hierarchical_loss(self, fine, coarse, labels):
        loss = F.cross_entropy(self.fine_head(fine).float(), labels)
        if coarse is not None:
            loss = loss + F.cross_entropy(self.coarse_head(coarse).float(), self.family[labels])
        return loss

    def features(self, spectrum, iq, mask):
        fine, coarse = self.semantic(spectrum)
        return self.fusion(fine, coarse, iq, mask)

    def fusion(self, fine, coarse, iq, mask):
        parts = [fine] if coarse is None else [coarse, fine]
        errors = None
        if self.variant != "no_jepa":
            embedded, errors = self.sre(self.jepa, iq, mask)
            parts.append(embedded)
        return torch.cat(parts, 1).float(), errors, fine, coarse

    def forward(self, spectrum, iq, mask):
        u, errors, fine, coarse = self.features(spectrum, iq, mask)
        logits, distances = self.logits(u)
        return logits, distances, errors, fine, coarse, u

    def logits(self, u):
        if self.variant == "no_arpl":
            return self.head(u).float(), None
        return self.head(u)

    def geometry_loss(self, features, labels, telemetry=None):
        logits, distances = self.logits(features)
        if telemetry is not None:
            telemetry.observe(logits, features)
        return F.cross_entropy(logits, labels) if distances is None else self.head.loss(logits, distances, labels)

    def joint_loss(self, outputs, labels):
        logits, distances, _, fine, coarse, _ = outputs
        geometry = (F.cross_entropy(logits, labels) if distances is None
                    else self.head.loss(logits, distances, labels))
        return geometry + self.hierarchical_loss(fine, coarse, labels)

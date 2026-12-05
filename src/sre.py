"""The SRE embedding and its two same-dimension controls."""
import torch
from torch import nn
from torch.nn import functional as F

from jepa import masked_targets


class ResidualEmbedding(nn.Module):
    def __init__(self, mode="structured"):
        super().__init__()
        self.mode = mode
        width = {"structured": 20 * 256, "scalar": 20, "teacher": 256}[mode]
        self.linear = nn.Linear(width, 128)
        self.dropout = nn.Dropout(.1)
        self.register_buffer("mean", torch.zeros(20, 256))
        self.register_buffer("sd", torch.ones(20, 256))
        self.register_buffer("scalar_mean", torch.zeros(20))
        self.register_buffer("scalar_sd", torch.ones(20))
        self.register_buffer("calibrated", torch.tensor(False))

    def forward(self, jepa, iq, mask):
        if self.mode == "teacher":
            with torch.no_grad():
                target = masked_targets(jepa.teacher(iq), mask).mean(1)
            return self.dropout(F.gelu(self.linear(target))), None
        errors, projected = [], None
        for start, residual in jepa.residual_blocks(iq, mask):
            stop = start + residual.size(1)
            errors.append(residual.square().mean((2, 3)))
            if self.mode == "structured":
                standard = (residual - self.mean[None, start:stop, None, :]) / self.sd[None, start:stop, None, :].clamp_min(1e-6)
                features = standard.transpose(1, 2).flatten(2)
                columns = self.linear.weight[:, start * 256:stop * 256]
                with torch.autocast(iq.device.type, enabled=False):
                    block = F.linear(features.float(), columns)
                projected = block if projected is None else projected + block
        mse = torch.cat(errors, dim=1)
        if self.mode == "scalar":
            projected = self.linear((mse - self.scalar_mean) / self.scalar_sd.clamp_min(1e-6))
            return self.dropout(F.gelu(projected)), mse
        embedded = self.dropout(F.gelu(projected + self.linear.bias))
        return embedded.mean(1), mse

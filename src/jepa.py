"""Class-conditioned raw I/Q prediction for the approved DroneRFa protocol."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def masked_positions(mask):
    return mask.nonzero(as_tuple=True)[1].reshape(len(mask), 150)


def masked_targets(target, mask):
    positions = masked_positions(mask)
    selected = target.gather(2, positions[:, None].expand(-1, target.size(1), -1))
    return F.layer_norm(selected.transpose(1, 2).float(), (target.size(1),))


def token_mask(batch_size, device, training, generator=None):
    starts = torch.arange(15, device=device) * 50
    if training:
        starts = starts + torch.randint(9, 32, (batch_size, 15), device=device, generator=generator)
    else:
        starts = (starts + 20).expand(batch_size, -1)
    positions = starts[:, :, None] + torch.arange(10, device=device)
    mask = torch.zeros(batch_size, 750, device=device, dtype=torch.bool)
    return mask.scatter_(1, positions.flatten(1), True)


class VisibleBN(nn.BatchNorm1d):
    def forward(self, x, visible=None):
        if visible is None:
            return super().forward(x)
        if not self.training:
            return super().forward(x) * visible
        # Statistics and running buffers share PyTorch BatchNorm's variance conventions.
        with torch.autocast(x.device.type, enabled=False):
            work = x.float()
            count = visible.sum()
            mean = (work * visible).sum((0, 2)) / count
            centered = work - mean[None, :, None]
            var = (centered.square() * visible).sum((0, 2)) / count
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                self.running_mean.lerp_(mean.detach(), self.momentum)
                self.running_var.lerp_((var * count / (count - 1)).detach(), self.momentum)
            normalized = centered * torch.rsqrt(var + self.eps)[None, :, None]
            return ((normalized * self.weight[None, :, None] + self.bias[None, :, None]) * visible).to(x.dtype)


class ConvNorm(nn.Module):
    def __init__(self, input_ch, output_ch, kernel=1, stride=1, depthwise=False, relu=True):
        super().__init__()
        self.conv = nn.Conv1d(input_ch, output_ch, kernel, stride, kernel // 2,
                              groups=input_ch if depthwise else 1, bias=False)
        self.bn = VisibleBN(output_ch)
        self.relu = relu

    def forward(self, x, visible):
        x = self.bn(self.conv(x), visible)
        return F.relu(x) if self.relu else x


class ShuffleBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        ch = cout // 2
        self.stride = stride
        if stride == 2:
            self.short_dw = ConvNorm(cin, cin, 7, 2, depthwise=True, relu=False)
            self.short_pw = ConvNorm(cin, ch)
        self.expand = ConvNorm(cin if stride == 2 else ch, ch)
        self.dw = ConvNorm(ch, ch, 7, stride, depthwise=True, relu=False)
        self.project = ConvNorm(ch, ch)

    def forward(self, x, visible):
        out_visible = visible[:, :, ::self.stride] if visible is not None else None
        if self.stride == 2:
            left = self.short_pw(self.short_dw(x, out_visible), out_visible)
            right = x
        else:
            left, right = x.chunk(2, dim=1)
        right = self.expand(right, visible)
        right = self.project(self.dw(right, out_visible), out_visible)
        joined = torch.cat((left, right), dim=1)
        b, c, t = joined.shape
        return joined.reshape(b, 2, c//2, t).transpose(1, 2).reshape(b, c, t), out_visible


class IQEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvNorm(2, 24, 15, 10)
        blocks = []
        cin = 24
        for cout, repeat in ((48, 4), (96, 8), (192, 4)):
            blocks.append(ShuffleBlock(cin, cout, 2))
            blocks.extend(ShuffleBlock(cout, cout, 1) for _ in range(repeat-1))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.conv5 = ConvNorm(192, 1024)
        self.latent = ConvNorm(1024, 256, relu=False)

    def forward(self, iq, mask=None):
        if iq.shape[1:] != (2, 300000):
            raise ValueError("Expected two I/Q channels and 300000 contiguous samples")
        visible = None
        if mask is not None:
            visible = (~mask).unsqueeze(1).repeat_interleave(400, dim=2)
            iq = iq.masked_fill(~visible, 0)
            visible = visible[:, :, ::10]
        x = self.stem(iq, visible)
        x = F.max_pool1d(x, 5, 5, 2)
        if visible is not None:
            visible = visible[:, :, ::5]
            x = x * visible
        for block in self.blocks:
            x, visible = block(x, visible)
        return self.latent(self.conv5(x, visible), visible)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = ConvNorm(256, 128, relu=False)
        self.labels = nn.Embedding(20, 32)
        self.label_projection = nn.Linear(32, 128)
        self.position = nn.Parameter(torch.empty(1, 128, 750))
        self.mask_token = nn.Parameter(torch.zeros(1, 128, 1))
        nn.init.normal_(self.position, std=0.02)
        layers = []
        for _ in range(3):
            layers.extend([nn.Conv1d(128, 128, 7, padding=3, groups=128, bias=False),
                           nn.BatchNorm1d(128), nn.ReLU(),
                           nn.Conv1d(128, 128, 1, bias=False), nn.BatchNorm1d(128), nn.ReLU()])
        self.layers = nn.Sequential(*layers)
        self.output = nn.Conv1d(128, 256, 1)

    def forward(self, context, mask, candidates, target, return_residual=False):
        batch, count = candidates.shape
        context = self.context(context, (~mask).unsqueeze(1))
        base = torch.where(mask[:, None], self.mask_token.to(context.dtype), context)
        base = base + self.position.to(base.dtype)
        labels = self.label_projection(self.labels(candidates))
        hidden = (base[:, None] + labels[..., None]).flatten(0, 1)
        features = self.layers(hidden)
        # The final projection is pointwise, so only the 150 masked sites are needed.
        positions = masked_positions(mask)
        pos = positions[:, None].expand(-1, count, -1).reshape(batch*count, 1, 150)
        features = features.gather(2, pos.expand(-1, features.size(1), -1))
        prediction = self.output(features).reshape(batch, count, 256, 150).transpose(2, 3)
        residual = prediction.float() - masked_targets(target, mask)[:, None]
        if return_residual:
            return residual
        return residual.square().mean((2, 3))


class JEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.student = IQEncoder()
        self.teacher = deepcopy(self.student).requires_grad_(False)
        self.predictor = Predictor()

    def forward(self, iq, mask, candidates):
        context = self.student(iq, mask)
        with torch.no_grad():
            target = self.teacher(iq)
        return self.predictor(context, mask, candidates, target)

    def residual_blocks(self, iq, mask, chunk=4):
        if self.training or any(module.training for module in (self.student, self.teacher, self.predictor)):
            raise RuntimeError("Residual maps require a frozen JEPA in evaluation mode")
        with torch.no_grad():
            context = self.student(iq, mask)
            target = self.teacher(iq)
        for start in range(0, 20, chunk):
            stop = min(start + chunk, 20)
            candidates = torch.arange(start, stop, device=iq.device).expand(len(iq), -1)
            with torch.no_grad():
                residual = self.predictor(context, mask, candidates, target, return_residual=True)
            yield start, residual

    @torch.no_grad()
    def update_teacher(self, momentum):
        for teacher, student in zip(self.teacher.parameters(), self.student.parameters(), strict=True):
            teacher.lerp_(student, 1 - momentum)

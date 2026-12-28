"""Column scoring on paired attention maps with fixed token layouts."""

from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F


def aggregate(attention, *, log_channel=False):
    weights = attention.float()
    mean = weights.mean(1)
    if not log_channel:
        return mean[:, None]
    # The log mean retains small responses in the presence of a dominant head.
    return torch.stack((mean, weights.clamp_min(1e-8).log().mean(1)), 1)


class MapEncoder(nn.Module):
    def __init__(self, center, scale, keys, region, n_context=0):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.register_buffer("keys", keys)
        self.register_buffer("region", region)
        channels, size, _ = center.shape
        self.window = size <= 64
        if self.window:
            pixels = len(region) ** 2
        else:
            pixels = len(keys) * size
            channels *= 2
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.GELU(),
        )
        self.context = nn.Linear(n_context, 32) if n_context else None
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * pixels + (32 if n_context else 0), 96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.BatchNorm1d(64),
        )
        self.output = nn.Linear(64, size)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.fill_(-9)
            self.output.bias[keys] = 0

    @classmethod
    def fit(cls, maps, labels, n_context=0):
        clean, _ = maps.chunk(2)
        scale, center = torch.std_mean(clean, dim=0, correction=0)
        keys = torch.where(labels.any(0))[0]
        # Windowed attention has structural zeros outside each visible region.
        visible = center[0, keys].sum(0) + center[0, :, keys].sum(1)
        region = torch.where(visible > 0)[0]
        if len(region) < 2:
            region = torch.arange(center.size(-1))
        return cls(center, scale.clamp_min(1e-5 / center.size(-1)), keys, region, n_context)

    def inputs(self, maps):
        if self.window:

            def select(x):
                return x.index_select(-1, self.region).index_select(-2, self.region)
        else:
            # On large maps keep both directions incident to the labeled keys.
            def select(x):
                rows = x.index_select(-2, self.keys)
                columns = x.index_select(-1, self.keys).transpose(-1, -2)
                return torch.cat((rows, columns), dim=-3)

        return torch.asinh((select(maps) - select(self.center)) / select(self.scale))

    def forward(self, x, previous, context=None):
        local = self.cnn(x)
        if self.context is not None:
            extra = F.gelu(self.context(context))
            local = torch.cat((local.flatten(1), extra), dim=1)
        features = self.projection(local)
        if previous is not None:
            features = features + 0.65 * previous
        return 2 * self.output(features), features


class LayerDetector(nn.Module):
    """Encode each map and retain the context of preceding attention layers."""

    def __init__(self, layers, field=False, context_fields=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.margin = nn.Linear(64, 2) if field else None
        self.register_buffer("context_fields", context_fields)

    def context(self, rows):
        if self.context_fields is None:
            return None
        if rows is None or rows.ndim != 2:
            raise ValueError("Expected tabular inputs for the detector context")
        values = rows.index_select(1, self.context_fields).float()
        return F.layer_norm(values, (values.size(1),)) if values.size(1) > 1 else values

    def field_logits(self, features):
        bounds = self.margin(features)
        return -torch.logsumexp(-8 * bounds, dim=-1, keepdim=True), bounds

    @classmethod
    def restore(cls, state, count):
        layers = []
        fields = state.get("context_fields")
        for i in range(count):
            layers.append(
                MapEncoder(
                    *(state[f"layers.{i}.{k}"] for k in ("center", "scale", "keys", "region")),
                    n_context=0 if fields is None else len(fields),
                )
            )
        return cls(layers, "margin.weight" in state, fields)

    def forward(self, attention, layer, previous, context=None):
        block = self.layers[layer]
        x = aggregate(attention, log_channel=block.center.size(0) == 2)
        size = attention.size(-1)
        # A detector can be transferred between models with different token grids.
        if size != block.center.size(-1):
            x = F.interpolate(x, size=block.center.shape[-2:], mode="bilinear", align_corners=False)
        features, last = previous if previous is not None else (None, None)
        logits, features = block(block.inputs(x), features, context)
        if self.margin is not None:
            score, _ = self.field_logits(features)
            logits = logits.index_copy(1, block.keys, score)
        if logits.size(-1) != size:
            logits = F.interpolate(logits[:, None], size=size, mode="linear", align_corners=False)[
                :, 0
            ]
        p = logits.sigmoid()
        if block.center.size(0) == 2 and last is not None:
            if p.shape == last.shape:
                p = torch.maximum(p, last.square())
            elif last.size(1) == 4 * size and isqrt(size) ** 2 == size:
                # After a 2x2 patch merge, retain only strong local evidence.
                side = 2 * isqrt(size)
                merged = F.max_pool2d(last.reshape(-1, 1, side, side), 2)
                p = torch.maximum(p, merged.flatten(1).pow(8))
        return p, (features, p)


def fit_layers(
    maps,
    labels,
    device,
    *,
    epochs,
    batch_size,
    lr,
    contrast_weight,
    margins=None,
    context_fields=None,
    rows=None,
):
    from .detector import contrastive

    fields = (
        torch.as_tensor(context_fields, dtype=torch.long) if context_fields is not None else None
    )
    n_context = len(fields) if fields is not None else 0
    blocks = [MapEncoder.fit(m, y, n_context) for m, y in zip(maps, labels, strict=True)]
    detector = LayerDetector(blocks, margins is not None, fields).to(device)
    context = detector.context(rows.to(device)) if n_context else None
    inputs = []
    for maps_i, block in zip(maps, blocks, strict=True):
        inputs.append(torch.cat([block.inputs(x.to(device)) for x in maps_i.split(batch_size)]))
    mask = torch.cat(labels, 1).to(device)
    count = len(mask)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(count, device=device).split(batch_size):
            ids = torch.cat((idx, idx + count))
            previous = None
            logits, features = [], []
            for block, x in zip(blocks, inputs, strict=True):
                scores, previous = block(
                    x[ids], previous, context[ids] if context is not None else None
                )
                logits.append(scores)
                features.append(previous)
            target = torch.cat((torch.zeros_like(mask[idx]), mask[idx]))
            if margins is None:
                loss = F.binary_cross_entropy_with_logits(torch.cat(logits, 1), target.float())
            else:
                scores, bounds = detector.field_logits(torch.stack(features, 1))
                goals = margins[ids, None].expand_as(bounds)
                loss = F.binary_cross_entropy_with_logits(
                    scores, (ids[:, None, None] >= count).expand_as(scores).float()
                )
                loss = loss + 10 * F.smooth_l1_loss(bounds, goals, beta=0.1)
            if contrast_weight:
                # Co-occurring keys share the same map embedding and contrast label.
                affected = (ids[:, None] >= count).expand(-1, len(blocks))
                loss = loss + contrast_weight * contrastive(torch.stack(features, 1), affected)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return detector.eval()

"""Shared spatial encoder and per-key anomaly classifier."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.mlp = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1))

    def encode(self, maps: Tensor) -> tuple[Tensor, Tensor]:
        # Scale uniform attention to the same magnitude across sequence lengths.
        x = self.cnn((maps * maps.size(-1)).log1p().unsqueeze(1))
        columns = torch.cat((x.mean(2), x.amax(2)), dim=1).transpose(1, 2)
        return self.mlp(columns).squeeze(-1), columns

    def forward(self, attention: Tensor) -> Tensor:
        logits, _ = self.encode(attention.float().mean(1))
        return logits.sigmoid()


def contrastive(features: Tensor, labels: Tensor) -> Tensor:
    """Paired supervised contrast. Batch layout is [clean pairs, changed pairs].

    Use the matching column in the other view if its label agrees. For changed
    labels, use a different example of the same class at that position. Contrast
    against every opposite-class column of the pair, including its counterpart.
    """
    z = F.normalize(features, dim=-1)
    half = z.size(0) // 2
    same = labels == labels.roll(half, 0)
    neighbor = torch.arange(len(z), device=z.device).reshape(2, half).roll(1, 1).flatten()
    positives = torch.where(same[..., None], z.roll(half, 0), z[neighbor])
    valid = same | ((labels == labels[neighbor]) & (half > 1))
    pos = (z * positives).sum(-1, keepdim=True)
    paired = torch.cat((z, z.roll(half, 0)), dim=1)
    opposite = labels.unsqueeze(-1) != torch.cat((labels, labels.roll(half, 0)), 1).unsqueeze(1)
    neg = (z @ paired.transpose(1, 2)).masked_fill(~opposite, -torch.inf)
    # Negative log of the cosine softmax ratio, evaluated in log space.
    loss = torch.logsumexp(torch.cat((pos, neg), -1), -1) - pos.squeeze(-1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def train_detector(
    maps,
    labels,
    device,
    *,
    epochs=50,
    batch_size=32,
    lr=1e-4,
    contrast_weight=1.0,
    margins=None,
    context_fields=None,
    rows=None,
):
    if epochs < 1 or batch_size < 1 or lr <= 0 or contrast_weight < 0:
        raise ValueError("Invalid detector training settings")
    if all(y[0].any() and torch.equal(y, y[:1].expand_as(y)) for y in labels):
        from .localization import fit_layers

        maps = [m[:, None] if m.ndim == 3 else m for m in maps]
        return fit_layers(
            maps,
            labels,
            device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            contrast_weight=contrast_weight,
            margins=margins,
            context_fields=context_fields,
            rows=rows,
        )
    maps = [m[:, 0] if m.ndim == 4 else m for m in maps]
    detector = Detector().to(device)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=lr)
    for _ in range(epochs):
        for layer in torch.randperm(len(maps)).tolist():
            clean, changed = maps[layer].chunk(2)
            for idx in torch.randperm(len(clean)).split(batch_size):
                x = torch.cat((clean[idx], changed[idx])).to(device)
                flags = labels[layer][idx].to(device)
                y = torch.cat((torch.zeros_like(flags), flags))
                logits, features = detector.encode(x)
                loss = F.binary_cross_entropy_with_logits(logits, y.float())
                if contrast_weight:
                    loss = loss + contrast_weight * contrastive(features, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return detector.eval()

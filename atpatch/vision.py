"""Attention references for image classifiers."""

import torch
from torch import nn
from torch.nn import functional as F

IMAGE_STEPS = 200
IMAGE_BATCH_SIZE = 48


class ImageCalibration(nn.Module):
    """Compute column scores and a reference map for each image."""

    def __init__(self, references):
        super().__init__()
        self.layers = nn.ParameterList(
            nn.Parameter(ref.new_zeros((2, *ref.shape))) for ref in references
        )

    def forward(self, layer, attention, reference, scores, threshold):
        with torch.no_grad():
            incoming = attention.float().mean(-2)
            ratio = incoming / reference.mean(-2).clamp_min(1e-6)
            detected = scores > threshold
            peaks = ratio.amax(1) > 2.5
            extra = detected.any(1, keepdim=True) & peaks & ~detected
            scores = scores.masked_fill(extra, 1.0)
            change = ratio.clamp(0.05, 20).log().unsqueeze(-2)
        offset, slope = self.layers[layer].unbind()
        shift = offset + slope * change
        adjusted = reference * shift.clamp(-14, 14).exp()
        return scores, adjusted / adjusted.sum(-1, keepdim=True).clamp_min(1e-30)


@torch.enable_grad()
def fit_image_calibration(patch, pairs, target, steps, batch_size):
    """Fit the image references on paired debugging examples."""
    if patch.model.training:
        raise ValueError("Call model.eval() before calibration")
    if steps < 1 or batch_size < 1:
        raise ValueError("Expected positive calibration steps and batch size")
    if pairs.clean.ndim != 4 or not len(pairs.clean) or pairs.clean.shape != pairs.changed.shape:
        raise ValueError("Expected nonempty paired images of equal shape [B,C,H,W]")
    device = patch.references[0].device
    clean = pairs.clean.detach().to(device)
    changed = pairs.changed.detach().to(device)
    batch_size = min(len(clean), batch_size)
    with torch.no_grad():
        logits = torch.cat([patch.model(x) for x in clean.split(batch_size)])
        if logits.ndim != 2 or logits.size(1) < 2 or not 0 <= target < logits.size(1):
            raise ValueError("Expected class logits and a valid target class")
        labels = logits.argmax(1)

    calibration = ImageCalibration(patch.references)
    params = tuple(calibration.parameters())
    optimizer = torch.optim.Adam(params, lr=0.1)
    for _ in range(steps):
        ids = torch.randint(len(clean), (batch_size,), device=device)
        x = torch.cat((clean[ids], changed[ids]))
        output, _ = patch._forward(x, variant="full", calibration=calibration)
        left, right = output.float().chunk(2)
        y = labels[ids]
        keep = y != target
        original = right.gather(1, y[:, None]).squeeze(1)
        margin = F.softplus(right[:, target] - original + 4)
        recovery = F.cross_entropy(right, y, reduction="none") + 0.75 * margin
        loss = F.cross_entropy(left, y) + (recovery * keep).sum() / keep.sum().clamp_min(1)
        if not loss.requires_grad:
            continue
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        for param, grad in zip(params, grads):
            param.grad = grad
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return calibration.eval().requires_grad_(False)

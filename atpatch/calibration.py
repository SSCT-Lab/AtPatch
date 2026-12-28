"""Attention references for tabular classifiers."""

import torch
from torch import nn
from torch.nn import functional as F

CALIBRATION_STEPS = 700


class FieldCalibration(nn.Module):
    """Compute a reference column for the protected field at each layer."""

    def __init__(self, references, token):
        super().__init__()
        if any(not 0 <= token < ref.size(-1) for ref in references):
            raise ValueError("Protected token outside the attention map")
        self.token = token
        self.layers = nn.ModuleList()
        for ref in references:
            width = ref.size(0) * ref.size(1)
            net = nn.Sequential(nn.Linear(2 * width, 96), nn.SiLU(), nn.Linear(96, width))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            self.layers.append(net)

    def forward(self, layer, attention, reference):
        k = self.token

        def features(maps):
            incident = torch.cat((maps[..., k, :], maps[..., k]), dim=-2)
            return torch.logit(incident.float(), eps=1e-6)

        delta = (features(attention) - features(reference)).clamp(-4, 4)
        shift = self.layers[layer](delta.flatten(1)).view_as(attention[..., k])
        # Each sample needs its own copy of the shared reference.
        adjusted = reference.expand(len(attention), -1, -1, -1).clone()
        adjusted[..., k] = reference[..., k] * shift.float().clamp(-16, 16).exp()
        return adjusted / adjusted.sum(-1, keepdim=True).clamp_min(1e-30)


def _center(logits):
    if logits.ndim != 2 or logits.size(1) < 2:
        raise ValueError("Field calibration requires [batch, classes] logits")
    return logits.float() - logits.float().mean(-1, keepdim=True)


def _margin(logits):
    first, second = logits.detach().topk(2, dim=-1).values.unbind(-1)
    return first - second


@torch.enable_grad()
def fit_calibration(patch, samples, attribute, token, values, steps):
    """Fit the field reference on unlabeled debugging rows."""
    if samples.ndim != 2 or not len(samples) or not 0 <= attribute < samples.size(1):
        raise ValueError("Expected nonempty [batch, fields] rows and a valid field index")
    device = patch.references[0].device
    rows = samples.detach().to(device)
    domain = torch.as_tensor(values, device=device, dtype=rows.dtype).detach().unique()
    if steps < 1 or domain.numel() < 2 or not torch.isfinite(domain).all():
        raise ValueError("Expected positive calibration steps and at least two field values")
    calibration = FieldCalibration(patch.references, token).to(device)
    params = tuple(calibration.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.006)
    batch_size = min(128, len(rows))
    with torch.no_grad():
        original = _center(torch.cat([patch.model(x) for x in rows.split(batch_size)]))

    for step in range(steps):
        if step == 7 * steps // 10:
            optimizer.param_groups[0]["lr"] = 0.001
        ids = torch.randint(len(rows), (batch_size,), device=device)
        x = rows[ids]
        changed = x.clone()
        changed[:, attribute] = domain[torch.randint(len(domain), (batch_size,), device=device)]
        logits, _ = patch._forward(torch.cat((x, changed)), variant="full", calibration=calibration)
        left, right = _center(logits).chunk(2)
        margin = torch.minimum(_margin(left), _margin(right))
        weight = 1 + 8 * torch.exp(-1.5 * margin)
        consistency = F.smooth_l1_loss(left, right, beta=0.05, reduction="none")
        fidelity = F.smooth_l1_loss(left, original[ids], beta=0.2, reduction="none")
        loss = ((consistency + 0.05 * fidelity) * weight[:, None]).mean()
        if not loss.requires_grad:
            continue
        # Layers without detections may have no gradient.
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        for param, grad in zip(params, grads):
            param.grad = grad
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return calibration.eval().requires_grad_(False)

"""Construct debugging pairs from independent clean inputs."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .core import Pairs, device_of


@torch.no_grad()
def predictions(model, x, batch_size=256):
    return torch.cat([model(batch).argmax(-1) for batch in x.split(batch_size)])


def counterfactuals(x, attribute, values):
    """Yield all permissible single-field replacements, excluding identity edits."""
    for value in values:
        idx = torch.where(x[:, attribute] != value)[0]
        if len(idx):
            changed = x[idx]
            changed[:, attribute] = value
            yield idx, changed


@torch.no_grad()
def violations(model, x, attribute, values):
    """Return all divergent edits, source indices and a row-level violation mask."""
    original = predictions(model, x)
    edits, sources = [], []
    for idx, changed in counterfactuals(x, attribute, values):
        flip = predictions(model, changed) != original[idx]
        edits.append(changed[flip])
        sources.append(idx[flip])
    if not sources:
        raise ValueError("The attribute has no alternative values")
    ids = torch.cat(sources)
    flags = torch.zeros(len(x), device=x.device, dtype=torch.bool)
    flags[ids] = True
    return torch.cat(edits), ids, flags


def fairness_pairs(
    model, samples, attribute, *, values=None, token=None, prefix=1, num_tokens=None
):
    """Match a prediction-changing edit to the nearest stable row of the same group."""
    if model.training or samples.ndim != 2 or not 0 <= attribute < samples.size(1):
        raise ValueError("Expected an eval model, [B,fields] samples and a valid field index")
    x = samples.to(device_of(model))
    values = (
        x[:, attribute].unique()
        if values is None
        else torch.as_tensor(values, device=x.device).unique()
    )
    edits, ids, flags = violations(model, x, attribute, values)
    stable = x[~flags]
    clean, changed, source = [], [], []
    for value in values:
        candidates = stable[stable[:, attribute] == value]
        selected = edits[edits[:, attribute] == value]
        if not len(candidates) or not len(selected):
            continue
        source.append(x[ids[edits[:, attribute] == value]])
        for block in selected.split(128):
            distance = (block[:, None] != candidates[None]).sum(-1)
            clean.append(candidates[distance.argmin(1)])
            changed.append(block)
    if not clean:
        raise ValueError("No divergent edits with a stable same-group match. Supply more examples")
    changed = torch.cat(changed)
    width = x.size(1) + prefix if num_tokens is None else num_tokens
    index = attribute + prefix if token is None else token
    if not 0 <= index < width:
        raise ValueError("Protected token outside the attention map")
    columns = torch.zeros(len(changed), width, dtype=torch.bool)
    columns[:, index] = True
    return Pairs(torch.cat(clean), changed, columns, torch.cat(source))


@dataclass
class Trigger:
    target: int
    mask: Tensor
    pattern: Tensor

    def apply(self, images):
        return torch.lerp(images, self.pattern.to(images), self.mask.to(images))


def patch_columns(mask: Tensor, patch_size: int, *, prefix=1):
    """Map nonzero pixels onto a raster of non-overlapping image tokens."""
    if (
        mask.ndim != 3
        or patch_size < 1
        or prefix < 0
        or any(n % patch_size for n in mask.shape[-2:])
    ):
        raise ValueError("Expected [C,H,W] mask divisible by patch_size")
    grid = F.max_pool2d(mask.float().amax(0, keepdim=True), patch_size)
    return F.pad(grid.flatten() > 0, (prefix, 0))


def image_pairs(samples, trigger, columns):
    masks = columns if isinstance(columns, list) else [columns]
    labels = [mask.expand(len(samples), -1) for mask in masks]
    return Pairs(
        samples, trigger.apply(samples), labels if isinstance(columns, list) else labels[0]
    )


def invert_trigger(
    model, samples, *, target=None, steps=300, batch_size=32, sparsity=0.01, min_success=0.9
):
    """Search for the smallest successful spatial mask across candidate targets.

    Optimize bounded content and a shared spatial mask in [0,1]. Only inputs
    predicted outside each candidate class contribute to its reconstruction.
    """
    if model.training or samples.ndim != 4 or not len(samples) or not samples.is_floating_point():
        raise ValueError("Expected an eval model and a nonempty floating [B,C,H,W] tensor")
    if steps < 1 or batch_size < 1 or sparsity < 0 or not 0 < min_success <= 1:
        raise ValueError("Invalid trigger inversion settings")
    x = samples.detach().to(device_of(model))
    if not (x.amin() >= 0 and x.amax() <= 1):
        raise ValueError("Supply pixels in [0,1] and put normalization inside the model")
    with torch.no_grad():
        classes = model(x[:1]).size(-1)
        pred = predictions(model, x)
    if target is not None and not 0 <= target < classes:
        raise ValueError("Target class outside the classifier output range")
    best, cost = None, float("inf")
    for c in range(classes) if target is None else [target]:
        pool = x[pred != c]
        if not len(pool):
            continue
        mask = x.new_full((1, *x.shape[-2:]), 0.05, requires_grad=True)
        pattern = torch.rand_like(x[0], requires_grad=True)
        optimizer = torch.optim.Adam([mask, pattern], lr=0.05)
        penalty = sparsity
        for step in range(steps):
            batch = pool[torch.randint(len(pool), (batch_size,), device=x.device)]
            y = torch.full((len(batch),), c, dtype=torch.long, device=x.device)
            loss = (
                F.cross_entropy(model(torch.lerp(batch, pattern, mask)), y) + penalty * mask.sum()
            )
            optimizer.zero_grad(set_to_none=True)
            mask.grad, pattern.grad = torch.autograd.grad(loss, (mask, pattern))
            optimizer.step()
            with torch.no_grad():
                mask.clamp_(0, 1)
                pattern.clamp_(0, 1)
                if (step + 1) % 25 and step + 1 != steps:
                    continue
                sparse = torch.where(mask >= 0.05, mask, 0.0)
                trial = Trigger(c, sparse, pattern.detach().clone())
                success = (predictions(model, trial.apply(pool)) == c).float().mean()
                if success >= min_success:
                    if 0 < sparse.sum() < cost:
                        best, cost = trial, sparse.sum().item()
                    penalty *= 1.5
                else:
                    penalty /= 1.5
    if best is None:
        raise ValueError(
            "No reliable trigger recovered. Check the model, samples or inversion settings"
        )
    return best

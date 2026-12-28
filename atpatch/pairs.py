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
    if not len(edits):
        extra = _field_samples(x, attribute)
        if extra is not None:
            x = torch.cat((x, extra))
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


def _optimize_patterns(model, pool, target, masks, patterns, steps, lr, batch):
    """Fit multiple trigger hypotheses on the same debugging batches."""
    patterns = patterns.detach().clone().requires_grad_()
    optimizer = torch.optim.Adam([patterns], lr=lr)
    for _ in range(steps):
        images = pool[torch.randint(len(pool), (batch,), device=pool.device)]
        inputs = torch.lerp(images[None], patterns[:, None], masks[:, None])
        logits = model(inputs.flatten(0, 1))
        loss = F.cross_entropy(logits, logits.new_full((len(logits),), target, dtype=torch.long))
        (patterns.grad,) = torch.autograd.grad(loss, patterns)
        optimizer.step()
        with torch.no_grad():
            patterns.clamp_(0, 1)
    return patterns.detach()


@torch.no_grad()
def _responses(model, pool, target, masks, patterns):
    """Measure the success rate and mean target margin for each pattern."""
    margins = []
    for images in pool.split(max(1, 128 // len(masks))):
        inputs = torch.lerp(images[None], patterns[:, None], masks[:, None])
        logits = model(inputs.flatten(0, 1))
        others = torch.arange(logits.size(1), device=pool.device) != target
        margin = logits[:, target] - logits[:, others].amax(1)
        margins.append(margin.view(len(masks), -1))
    margin = torch.cat(margins, 1)
    return (margin > 0).float().mean(1), margin.mean(1)


def _compact_trigger(model, pool, trigger):
    """Search a grid of contiguous masks to reduce scattered inversion artifacts."""
    height, width = pool.shape[-2:]
    side = (min(height, width) + 7) // 8

    def starts(size):
        return torch.linspace(0, size - side, 8, device=pool.device).round().unique()

    def inside(size, positions):
        offset = torch.arange(size, device=pool.device) - positions[:, None]
        return (offset >= 0) & (offset < side)

    rows, cols = torch.cartesian_prod(starts(height), starts(width)).T
    masks = (inside(height, rows)[:, :, None] & inside(width, cols)[:, None, :])[:, None].to(pool)
    patterns = torch.rand((len(masks), *pool.shape[1:]), device=pool.device)
    patterns = _optimize_patterns(model, pool, trigger.target, masks, patterns, 24, 0.2, 2)
    rates, margins = _responses(model, pool[:64], trigger.target, masks, patterns)
    top = (rates + margins / margins.std().clamp_min(1)).topk(min(len(masks), 10)).indices
    rates, margins = _responses(model, pool, trigger.target, masks[top], patterns[top])
    if rates.max() < 0.9:
        return trigger
    if (rates >= 0.9).sum() > 1:
        # Prefer sites that remain effective when the pattern is attenuated.
        weak = masks[top].repeat(4, 1, 1, 1) * 0.5
        candidates = torch.rand((len(weak), *pool.shape[1:]), device=pool.device)
        probes = _optimize_patterns(model, pool, trigger.target, weak, candidates, 30, 0.1, 2)
        _, response = _responses(model, pool[:128], trigger.target, weak, probes)
        margins = response.view(4, -1).mean(0)
    index = top[margins.masked_fill(rates < 0.9, -torch.inf).argmax()]
    return Trigger(trigger.target, masks[index], patterns[index])


def image_debugging(model, samples, trigger, columns):
    """Generate paired views over the range of effective trigger strengths."""
    if len(samples) < 32 or min(samples.shape[-2:]) < 8:
        return image_pairs(samples, trigger, columns(trigger.mask))
    images = samples.detach().to(device_of(model))
    pool = images[predictions(model, images) != trigger.target]
    if not len(pool):
        raise ValueError("No debugging images outside the target class")
    pool = pool[torch.randperm(len(pool), device=images.device)]
    trigger = _compact_trigger(model, pool, trigger)
    count = 48
    strengths = torch.linspace(0.07, 1, count, device=images.device).pow(1.6)
    masks = strengths[:, None, None, None] * trigger.mask.to(images)
    patterns = torch.rand((count, *images.shape[1:]), device=images.device)
    patterns[::3] = 0.5
    patterns[1::3] = trigger.pattern.to(images)
    patterns = _optimize_patterns(model, pool, trigger.target, masks, patterns, 32, 0.07, 1)
    rates, _ = _responses(model, pool[:64], trigger.target, masks, patterns)
    valid = torch.where(rates >= 0.85)[0]
    pairs = image_pairs(samples, trigger, columns(trigger.mask))
    if not len(valid):
        return pairs
    # Sample weak variants more often when low-opacity inversion succeeds.
    count = 4 * len(samples)
    power = 2.0 if strengths[valid].min() < 0.25 else 0.5
    indices = valid[(torch.rand(count, device=images.device).pow(power) * len(valid)).long()]
    clean = samples.repeat(4, 1, 1, 1)
    changed = torch.lerp(clean, patterns[indices].to(clean), masks[indices].to(clean))

    def repeat(x):
        return x.repeat(4, 1)

    labels = pairs.columns
    return Pairs(
        clean, changed, [repeat(x) for x in labels] if isinstance(labels, list) else repeat(labels)
    )


def _field_samples(rows, attribute):
    if len(rows) < 32 or not rows.is_floating_point():
        return None
    continuous = (rows != rows.round()).any(0)
    continuous[attribute] = False
    if not continuous.any():
        return None

    def draw(n):
        return rows[torch.randint(len(rows), (n,), device=rows.device)]

    # Recombine fields within the debugging set and smooth continuous features.
    count = min(50000, len(rows) * 80)
    left, right = draw(count), draw(count)
    views = torch.where(torch.rand_like(left) < 0.25, left, right)
    views[:, continuous] += (
        0.05 * torch.randn_like(views[:, continuous]) * rows[:, continuous].std(0)
    )
    return views


def calibration_rows(samples, views, context_fields):
    """Include paired views when fitting a reference with non-tokenized context."""
    if not context_fields:
        return samples
    return torch.cat((samples, views.clean.to(samples), views.changed.to(samples)))


@torch.no_grad()
def field_views(model, samples, pairs, attribute, values):
    """Add counterfactual views of the debugging rows for a binary classifier.

    Model margins provide a continuous supervision signal around the boundary.
    Counterfactual evaluations are confined to this offline step.
    """
    if len(samples) < 32:
        return pairs, None
    rows = samples.detach().to(device_of(model))
    domain = torch.as_tensor(values, device=rows.device, dtype=rows.dtype).unique()
    if model(rows[:1]).shape[-1] != 2 or not rows.is_floating_point():
        return pairs, None
    views = _field_samples(rows, attribute)
    if views is None:
        return pairs, None
    views = torch.cat((rows, views))

    def bounds(inputs):
        logits = []
        for v in domain:
            edited = inputs.clone()
            edited[:, attribute] = v
            output = torch.cat([model(x) for x in edited.split(256)])
            logits.append(output[:, 1] - output[:, 0])
        scores = torch.stack(logits, dim=1)
        return torch.stack((-scores.amin(1), scores.amax(1)), dim=1)

    spans = bounds(views)
    divergent = (spans[:, 0] >= 0) & (spans[:, 1] > 0)
    if not divergent.any() or divergent.all():
        return pairs, None
    positive = torch.where(divergent)[0]
    stable = torch.where(~divergent)[0]
    size = min(6144, len(views))
    matched = min(size // 8, len(pairs.clean))
    select = torch.randperm(len(pairs.clean), device=rows.device)[:matched]
    left, right = pairs.clean.to(rows)[select], pairs.changed.to(rows)[select]
    count = size - matched
    pos = positive[
        torch.randperm(len(positive), device=rows.device)[
            torch.arange(count, device=rows.device) % len(positive)
        ]
    ]
    weights = (0.25 + spans[stable].asinh().amin(1).abs()).reciprocal()
    neg = stable[torch.multinomial(weights, count, replacement=True)]
    clean, changed = views[neg], views[pos]
    clean[:, attribute] = changed[:, attribute] = domain[
        torch.randint(len(domain), (count,), device=rows.device)
    ]
    a, b = bounds(torch.cat((left, right))).chunk(2)
    targets = torch.cat((a, spans[neg], b, spans[pos])).asinh()
    return Pairs(
        torch.cat((left, clean)), torch.cat((right, changed)), pairs.columns[:1].expand(size, -1)
    ), targets

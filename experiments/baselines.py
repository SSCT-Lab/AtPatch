"""Transformer adaptations of neuron isolation, causal repair, pruning and ADF."""

from copy import deepcopy
from functools import partial
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from atpatch.pairs import violations

from .data import Split
from .prepare import timed
from .training import train


def channels(model):
    # Each hidden FFN channel is shared across token positions.
    return model.projections()


@torch.no_grad()
def statistics(model, layers, clean):
    stats = {}

    def observe(layer, args):
        x = args[0].flatten(0, -2)
        total, magnitude, low, high = x.sum(0), x.abs().sum(0), x.amin(0), x.amax(0)
        count = len(x)
        if layer in stats:
            prev, prev_abs, prev_low, prev_high, n = stats[layer]
            total += prev
            magnitude += prev_abs
            low, high = torch.minimum(prev_low, low), torch.maximum(prev_high, high)
            count += n
        stats[layer] = total, magnitude, low, high, count

    hooks = [layer.register_forward_pre_hook(observe) for layer in layers]
    try:
        for batch in clean.split(128):
            model(batch)
    finally:
        for hook in hooks:
            hook.remove()
    return [(s / n, mag / n, low, high) for s, mag, low, high, n in (stats[m] for m in layers)]


@contextmanager
def intervene(layer, index, value):
    def replace(module, args):
        edited = args[0].clone()
        edited[..., index] = value
        return (edited,)

    hook = layer.register_forward_pre_hook(replace)
    try:
        yield
    finally:
        hook.remove()


def logits(model, inputs):
    return torch.cat([model(batch) for batch in inputs.split(128)])


def attribution(model, changed, source, target):
    """Measure target confidence or probability disparity under intervention."""
    p = logits(model, changed).softmax(-1)
    if target is not None:
        return p[:, target].mean().item()
    q = logits(model, source).softmax(-1)
    return (p[:, 1] - q[:, 1]).abs().mean().item()


def care_scores(model, changed, source, target, inputs, labels):
    """PSO uses hard decisions on debugging pairs and labeled unmodified rows."""
    prediction = logits(model, changed).argmax(-1)
    if target is None:
        failures = prediction != logits(model, source).argmax(-1)
    else:
        failures = prediction == target
    errors = logits(model, inputs).argmax(-1) != labels
    return failures.float().mean().item(), errors.float().mean().item()


def measure(model, clean, changed, source, target):
    """Property score and fidelity on debugging inputs only."""
    base = logits(model, clean).argmax(-1)

    def evaluate():
        defect = attribution(model, changed, source, target)
        drift = (logits(model, clean).argmax(-1) != base).float().mean()
        return defect, drift.item()

    return evaluate


@torch.no_grad()
def idnn(layers, stats, evaluate):
    """Rank single-neuron interventions, then search increasing frozen prefixes."""
    initial, _ = evaluate()
    if initial <= 0.03:
        return
    scores = []
    for layer, (mean, *_) in zip(layers, stats):
        for i in range(len(mean)):
            with intervene(layer, i, mean[i]):
                score, _ = evaluate()
            scores.append((initial - score, layer, i, mean[i]))
    scores.sort(key=lambda item: item[0], reverse=True)
    best, keep, edits = initial, 0, []
    for _, layer, index, value in scores[: int(0.8 * len(scores))]:
        # Folding a constant hidden output into the projection bias freezes it exactly.
        weight = layer.weight[:, index].clone()
        edits.append((layer, index, weight, layer.bias.clone()))
        layer.bias.add_(weight * value)
        layer.weight[:, index].zero_()
        defect, drift = evaluate()
        if defect <= 0.03 and drift <= 0.05:
            return
        if defect + drift < best:
            best, keep = defect + drift, len(edits)
    for layer, index, weight, bias in reversed(edits[keep:]):
        layer.weight[:, index].copy_(weight)
        layer.bias.copy_(bias)


@torch.no_grad()
def care(layers, stats, evaluate, causal_score, *, particles=20, iterations=100):
    """Localize by average causal effect and optimize outgoing weights with PSO."""
    effects = []
    for layer, (_, _, low, high) in zip(layers, stats):
        for i in range(len(low)):
            changes = []
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                with intervene(layer, i, torch.lerp(low[i], high[i], alpha)):
                    changes.append(causal_score())
            effects.append((sum(changes) / len(changes), layer, i))
    effects.sort(key=lambda item: item[0], reverse=True)
    selected = effects[: max(1, round(0.1 * len(effects)))]

    # Batch updates per projection instead of issuing one GPU operation per channel.
    updates = []
    for layer in layers:
        group = [(j, i) for j, (_, owner, i) in enumerate(selected) if layer is owner]
        if group:
            positions, indices = zip(*group)
            updates.append(
                (layer, list(positions), list(indices), layer.weight[:, list(indices)].clone())
            )

    def apply(delta):
        for layer, positions, indices, original in updates:
            layer.weight[:, indices] = original * (1 + delta[positions])

    x = torch.rand(particles, len(selected), device=layers[0].weight.device) * 2 - 1
    x[0].zero_()
    velocity = torch.zeros_like(x)
    personal = x.clone()
    costs = [float("inf")] * particles
    stale = 0
    for _ in range(iterations):
        previous = min(costs)
        for i, delta in enumerate(x):
            apply(delta)
            defect, error = evaluate()
            cost = 0.7 * defect + 0.3 * error
            if cost < costs[i]:
                costs[i] = cost
                personal[i].copy_(delta)
        global_best = personal[costs.index(min(costs))]
        stale = stale + 1 if min(costs) >= previous else 0
        if stale == 10 or min(costs) == 0:
            break
        velocity = (
            0.8 * velocity
            + 0.41 * torch.rand_like(x) * (personal - x)
            + 0.41 * torch.rand_like(x) * (global_best - x)
        )
        x = (x + velocity).clamp(-1, 1)
    apply(global_best)


def fine_prune(ctx, model, times):
    with timed(times, "pruning_s", ctx.device), torch.no_grad():
        layer = channels(model)[-1]
        clean = ctx.data.debug.x.to(ctx.device)
        magnitude = statistics(model, [layer], clean)[0][1]
        order = magnitude.argsort()
        original = layer.weight.clone()
        initial = (model(clean).argmax(-1) == ctx.data.debug.y.to(ctx.device)).float().mean()
        keep = torch.ones_like(magnitude)
        for indices in order.split(max(1, len(order) // 100)):
            layer.weight[:, indices] = 0.0
            acc = (model(clean).argmax(-1) == ctx.data.debug.y.to(ctx.device)).float().mean()
            if acc < initial - 0.04:
                layer.weight[:, indices] = original[:, indices]
                break
            keep[indices] = 0.0

    @torch.no_grad()
    def lock():
        layer.weight.mul_(keep)

    with timed(times, "finetuning_s", ctx.device):
        train(model, ctx.data.debug, ctx.device, 10, 1e-4, after_step=lock)


def discriminatory(ctx, model):
    """Clustered global search and gradient-guided local edits of nonprotected fields."""
    from sklearn.cluster import KMeans

    debug = ctx.data.debug
    k = min(10, len(debug))
    groups = KMeans(n_clusters=k, random_state=ctx.repair_seed, n_init=5).fit_predict(
        debug.x.numpy()
    )
    seeds = torch.cat([torch.where(torch.from_numpy(groups) == i)[0][:32] for i in range(k)])
    x = debug.x[seeds].to(ctx.device)
    field = ctx.attribute
    train_x = ctx.data.train.x.to(ctx.device)
    low, high = train_x.amin(0), train_x.amax(0)
    discrete = torch.tensor(ctx.data.sizes, device=ctx.device) > 0
    step = torch.where(discrete, 1.0, 0.1)
    found = []

    def gradient(rows):
        rows = rows.detach().requires_grad_()
        logits = model(rows)
        loss = F.cross_entropy(logits, logits.detach().argmax(-1))
        return torch.autograd.grad(loss, rows)[0]

    for _ in range(20):
        other = x.clone()
        probs = model(x).detach().softmax(-1)[:, 1]
        max_gap = torch.full_like(probs, -1.0)
        with torch.no_grad():
            for value in ctx.values:
                alternative = x.clone()
                alternative[:, field] = value
                gap = (model(alternative).softmax(-1)[:, 1] - probs).abs()
                update = (gap > max_gap) & (x[:, field] != value)
                other[update] = alternative[update]
                max_gap[update] = gap[update]
        g, h = gradient(x), gradient(other)
        edits, ids, flips = violations(model, x, field, ctx.values)
        if flips.any():
            found.extend((x[ids], edits))
        # Global search follows compatible gradient signs. Local search samples
        # a low-sensitivity nonprotected coordinate to retain the violation.
        direction = torch.where(g.sign() == h.sign(), g.sign(), 0.0)
        weights = 1 / (g.abs() + h.abs() + 1e-6)
        weights[:, field] = 0
        local = torch.multinomial(weights, 1)
        signs = torch.randint_like(local, 0, 2).float() * 2 - 1
        direction[flips] = torch.zeros_like(x).scatter_(1, local, signs)[flips]
        direction[:, field] = 0
        updated = (x + direction * step).clamp(low, high)
        updated[:, field] = x[:, field]
        x = updated
    if not found:
        raise ValueError("ADF found no discriminatory examples")
    augmented = torch.cat(found).unique(dim=0)
    # Transfer labels from nearest training rows without using the protected field.
    cols = torch.arange(x.size(1), device=x.device) != field
    nearest = [
        torch.cdist(block[:, cols], train_x[:, cols]).argmin(1).cpu()
        for block in augmented.split(128)
    ]
    return Split(
        torch.cat((ctx.data.train.x, augmented.cpu())),
        torch.cat((ctx.data.train.y, ctx.data.train.y[torch.cat(nearest)])),
    )


def repair(ctx, method):
    model = deepcopy(ctx.model)
    times = {}
    if method == "fine-pruning":
        fine_prune(ctx, model, times)
    elif method == "adf":
        with timed(times, "generation_s", ctx.device):
            split = discriminatory(ctx, model)
        with timed(times, "finetuning_s", ctx.device):
            train(model, split, ctx.device, 5, 1e-4)
    else:
        pairs, target, pair_times = ctx.debugging()
        times.update(pair_times)
        torch.manual_seed(ctx.repair_seed + 4)
        with timed(times, "isolation_s" if method == "idnn" else "causal_repair_s", ctx.device):
            with torch.no_grad():
                clean = pairs.clean.to(ctx.device)
                changed = pairs.changed.to(ctx.device)
                source = pairs.source.to(ctx.device) if pairs.source is not None else clean
                layers = channels(model)
                stats = statistics(model, layers, clean)
                if method == "idnn":
                    idnn(layers, stats, measure(model, clean, changed, source, target))
                elif method == "care":
                    args = (model, changed, source, target)
                    debug = ctx.data.debug
                    evaluate = partial(
                        care_scores, *args, debug.x.to(ctx.device), debug.y.to(ctx.device)
                    )
                    care(layers, stats, evaluate, partial(attribution, *args))
                else:
                    raise ValueError(method)
    return model.eval(), times

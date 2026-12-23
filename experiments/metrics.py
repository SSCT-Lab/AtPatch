"""Evaluation at the input and whole-attention-map levels."""

from time import perf_counter

import torch

from .fairness import survey
from .prepare import sync
from .training import attacked_test


@torch.no_grad()
def classify(ctx, predict, *, reference=None):
    test = ctx.data.test

    def labels(x):
        return torch.cat([predict(batch.to(ctx.device)).argmax(-1).cpu() for batch in x.split(128)])

    torch.manual_seed(ctx.repair_seed + 10)
    original = labels(test.x)
    correct = int((original == test.y).sum())
    result = dict(accuracy=correct / len(test), correct=correct, n_test=len(test))
    if ctx.trigger is not None:
        inputs = attacked_test(test, ctx.trigger, ctx.seed)
        successes = int((labels(inputs) == ctx.trigger.target).sum())
        result.update(
            asr=successes / len(inputs),
            successes=successes,
            n_attacked=len(inputs),
            target=ctx.trigger.target,
        )
    else:
        measured = (
            reference if reference is not None and predict is ctx.model else survey(ctx, predict)
        )
        result.update(measured.metrics())
    return result


def balanced_inputs(ctx, *, validation=False, reference=None):
    if ctx.trigger is not None:
        test = ctx.data.validation if validation else ctx.data.test
        if validation:
            positive = ctx.trigger.apply(test.x[test.y != ctx.trigger.target])
        else:
            positive = attacked_test(test, ctx.trigger, ctx.seed)
        masks = ctx.model.columns(ctx.trigger.mask)
        clean = test.x
    else:
        x = ctx.data.validation.x if validation else ctx.data.fairness
        if validation or reference is None:
            reference = survey(ctx, ctx.model, validation=validation)
        sources, controls = reference.matched(ctx.seed)
        if not len(sources):
            raise ValueError(f"Cannot form a balanced evaluation set for {ctx.name}")
        positive = x[sources]
        positive[:, ctx.attribute] = reference.edits[sources].to(x.dtype)
        token, width = ctx.model.layout(ctx.attribute)
        masks = torch.arange(width) == token
        return positive, x[controls], masks
    if not len(positive) or not len(clean):
        raise ValueError(f"Cannot form a balanced evaluation set for {ctx.name}")
    generator = torch.Generator().manual_seed(ctx.seed + 11)
    count = min(len(positive), len(clean))
    positives = torch.randperm(len(positive), generator=generator)[:count]
    negatives = torch.randperm(len(clean), generator=generator)[:count]
    return positive[positives], clean[negatives], masks


@torch.no_grad()
def intervals(ctx, patch, *, validation=False, reference=None):
    """A positive map is exact iff max(other scores) <= tau < min(true scores)."""
    positive, clean, masks = balanced_inputs(ctx, validation=validation, reference=reference)
    lower, upper, negatives = [], [], []
    for x, is_positive in ((positive, True), (clean, False)):
        for batch in x.split(64):
            _, scores = patch.run(batch.to(ctx.device), variant="observe")
            labels = [masks] * len(scores) if isinstance(masks, torch.Tensor) else masks
            for p, mask in zip(scores, labels, strict=True):
                p = p.cpu()
                if is_positive:
                    lower.append(
                        p[:, ~mask].amax(1) if not mask.all() else p.new_full((len(p),), -1.0)
                    )
                    upper.append(p[:, mask].amin(1))
                else:
                    negatives.append(p.amax(1))
    return torch.cat(lower), torch.cat(upper), torch.cat(negatives)


def strict_counts(lower, upper, negatives, threshold):
    tp = int(((lower <= threshold) & (threshold < upper)).sum())
    fp = int((negatives > threshold).sum())
    tn, fn = len(negatives) - fp, len(lower) - tp
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=tp / max(tp + fp, 1),
        recall=tp / (tp + fn),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        fpr=fp / (fp + tn),
        fnr=fn / (tp + fn),
    )


def precision_recall(lower, upper, negatives, threshold):
    # Exact-set recall can decrease as the threshold falls. Sweep endpoints
    # without converting a multi-key localization task to binary max scores.
    thresholds = torch.cat(
        (lower, upper, negatives, lower.new_tensor([0.0, threshold, 1.0]))
    ).unique()
    thresholds = thresholds[thresholds >= 0]
    possible = lower < upper

    def cumulative(x):
        return torch.searchsorted(x.sort().values, thresholds, right=True)

    tp = cumulative(lower[possible]) - cumulative(upper[possible])
    fp = len(negatives) - cumulative(negatives)
    recall = tp.double() / len(lower)
    precision = torch.where(tp + fp > 0, tp.double() / (tp + fp).clamp_min(1), 1.0)
    # Interpolated AP integrates the precision envelope over attainable recall.
    r, idx = recall.sort()
    envelope = precision[idx].flip(0).cummax(0).values.flip(0)
    ap = ((r - torch.nn.functional.pad(r[:-1], (1, 0))) * envelope).sum().item()
    return ap, dict(
        threshold=thresholds.tolist(), precision=precision.tolist(), recall=recall.tolist()
    )


def pr_auc(curve):
    """Trapezoidal area with tied recall ordered from high to low threshold."""
    recall = torch.tensor(curve["recall"], dtype=torch.float64).flip(0)
    precision = torch.tensor(curve["precision"], dtype=torch.float64).flip(0)
    # A strict match may be lost at a lower threshold. Sort only when necessary.
    if (recall.diff() < 0).any():
        order = recall.argsort(stable=True)
        recall, precision = recall[order], precision[order]
    return torch.trapezoid(precision, recall).item()


@torch.no_grad()
def latency(ctx, patch, limit=100, *, reference=None):
    """Time matched single-input forwards, grouping by observed detector decisions."""
    positive, clean, _ = balanced_inputs(ctx, reference=reference)
    samples = torch.stack((positive[:limit], clean[:limit]), 1).flatten(0, 1).to(ctx.device)
    for x in samples[:5].split(1):
        ctx.model(x)
        patch(x)
    original = []
    overhead = {"flagged": [], "unflagged": []}
    for x in samples.split(1):
        sync(ctx.device)
        start = perf_counter()
        ctx.model(x)
        sync(ctx.device)
        middle = perf_counter()
        _, scores = patch.run(x)
        sync(ctx.device)
        end = perf_counter()
        original.append((middle - start) * 1000)
        group = "flagged" if any((p > patch.threshold).any() for p in scores) else "unflagged"
        overhead[group].append((end - middle) * 1000 - original[-1])
    result = {"original_ms": sum(original) / len(original)}
    for group, times in overhead.items():
        result[f"{group}_n"] = len(times)
        if times:
            result[f"{group}_overhead_ms"] = sum(times) / len(times)
    return result

"""Input classification, column localization and attention map detection."""

from dataclasses import dataclass
from time import perf_counter

import torch

from .fairness import survey
from .models import T2TViT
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


@dataclass
class MapScores:
    lower: torch.Tensor
    upper: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor

    def localization(self, threshold):
        """A match requires max(other columns) <= threshold < min(affected columns)."""
        return strict_counts(self.lower, self.upper, self.negative, threshold)


@torch.no_grad()
def map_scores(ctx, patch, *, validation=False, reference=None):
    """Collect column-match bounds and peak scores for the backbone attention maps."""
    positive, clean, masks = balanced_inputs(ctx, validation=validation, reference=reference)
    first_layer = 0
    if isinstance(ctx.model, T2TViT):
        # Tokenizer maps precede the Transformer blocks in the forward pass.
        first_layer = len(masks) - len(ctx.model.network.transformer.layers)
        if first_layer < 0:
            raise ValueError("Missing column masks for T2T-ViT backbone layers")
    lower, upper, affected_scores, clean_scores = [], [], [], []
    for x, is_positive in ((positive, True), (clean, False)):
        peaks = affected_scores if is_positive else clean_scores
        for batch in x.split(64):
            _, scores = patch.run(batch.to(ctx.device), variant="observe")
            labels = [masks] * len(scores) if isinstance(masks, torch.Tensor) else masks
            for layer, (p, mask) in enumerate(zip(scores, labels, strict=True)):
                if layer < first_layer:
                    continue
                p = p.cpu()
                peaks.append(p.amax(1))
                if is_positive:
                    lower.append(
                        p[:, ~mask].amax(1) if not mask.all() else p.new_full((len(p),), -1.0)
                    )
                    upper.append(p[:, mask].amin(1))
    return MapScores(
        torch.cat(lower), torch.cat(upper), torch.cat(affected_scores), torch.cat(clean_scores)
    )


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


def precision_recall(positive, negative, threshold):
    """Binary detection at map level. A map is flagged when its peak exceeds the threshold."""
    scores = torch.cat((positive, negative))
    # Start below the smallest score so the sweep includes all maps, even tied zeros.
    start = torch.nextafter(scores.min(), scores.new_tensor(-torch.inf))
    tau = scores.new_tensor(threshold)
    thresholds = torch.cat((scores, torch.stack((start, tau)))).unique(sorted=True)

    def above(values):
        return len(values) - torch.searchsorted(values.sort().values, thresholds, right=True)

    tp, fp = above(positive), above(negative)
    recall = tp.double() / len(positive)
    precision = torch.where(tp + fp > 0, tp.double() / (tp + fp).clamp_min(1), 1.0)
    index = torch.searchsorted(thresholds, tau)
    widths = recall[:-1] - recall[1:]
    metrics = dict(
        detection_precision=precision[index].item(),
        detection_recall=recall[index].item(),
        ap=(widths * precision[:-1]).sum().item(),
        interpolated_ap=(widths * precision.cummax(0).values[:-1]).sum().item(),
        pr_auc=torch.trapezoid(precision.flip(0), recall.flip(0)).item(),
    )
    return metrics, dict(
        threshold=thresholds.tolist(), precision=precision.tolist(), recall=recall.tolist()
    )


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

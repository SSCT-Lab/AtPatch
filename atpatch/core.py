"""Offline fitting, portable patch state and scoped inference."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .attention import AttentionMode, redistribute
from .calibration import CALIBRATION_STEPS, FieldCalibration, fit_calibration
from .detector import Detector, train_detector
from .localization import LayerDetector, aggregate
from .vision import IMAGE_BATCH_SIZE, IMAGE_STEPS, ImageCalibration, fit_image_calibration


@dataclass
class Pairs:
    clean: Tensor
    changed: Tensor
    columns: Tensor | list[Tensor]  # boolean [B,N], or one such mask per layer
    source: Tensor | None = None  # original row before a counterfactual edit


def device_of(model):
    return next(model.parameters(), torch.empty(0)).device


@torch.no_grad()
def collect(model: nn.Module, pairs: Pairs, batch_size=32):
    """Collect head averages for training and running per-head sums for references."""
    if model.training:
        raise ValueError("Call model.eval() before collecting maps")
    size = len(pairs.clean)
    if not size or pairs.clean.shape != pairs.changed.shape:
        raise ValueError("Expected nonempty pairs of equal shape")
    device = device_of(model)
    traces, sums = [], []
    for clean, inputs in ((True, pairs.clean), (False, pairs.changed)):
        for batch in inputs.split(batch_size):
            layer = 0
            first_batch = not traces

            def visit(a, allowed):
                nonlocal layer
                if a.shape[0] != len(batch) or a.size(-1) != a.size(-2):
                    raise ValueError("Expected one square attention map per sample and head")
                if layer == len(traces):
                    if not first_batch:
                        raise ValueError("Attention layer count changed during collection")
                    traces.append([])
                    sums.append(torch.zeros_like(a[0], dtype=torch.float))
                if a.shape[1:] != sums[layer].shape:
                    raise ValueError("Attention geometry changed during collection")
                traces[layer].append(aggregate(a, log_channel=inputs.ndim == 4).cpu())
                if clean:
                    sums[layer].add_(a.float().sum(0))
                layer += 1
                return a

            with AttentionMode(visit):
                model(batch.to(device))
            if not layer or layer != len(traces):
                raise ValueError("Expected a fixed sequence of supported self-attention layers")
    labels = pairs.columns if isinstance(pairs.columns, list) else [pairs.columns] * len(traces)
    if len(labels) != len(traces):
        raise ValueError("Supply one column mask per attention layer")
    for mask, total in zip(labels, sums):
        if mask.dtype != torch.bool or mask.shape != (size, total.size(-1)):
            raise ValueError(f"Expected a boolean column mask of shape {(size, total.size(-1))}")
    if not any(mask.any() for mask in labels):
        raise ValueError("At least one changed column must be labeled")
    return [torch.cat(t) for t in traces], [y.cpu() for y in labels], [s / size for s in sums]


class AtPatch:
    """A fitted inference wrapper. The wrapped model stays in evaluation mode."""

    def __init__(self, model, detector, references, threshold=0.1):
        if model.training:
            raise ValueError("Call model.eval() before using AtPatch")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        self.model = model
        self.detector = detector.to(device_of(model)).eval()
        self.references = [q.to(device_of(model)) for q in references]
        self.threshold = threshold
        self.calibration = None

    @classmethod
    def fit(cls, model: nn.Module, pairs: Pairs, *, threshold=0.1, batch_size=32, **training):
        maps, labels, refs = collect(model, pairs, batch_size)
        detector = train_detector(maps, labels, device_of(model), batch_size=batch_size, **training)
        return cls(model, detector, refs, threshold)

    @classmethod
    def for_fairness(
        cls,
        model,
        samples,
        attribute,
        *,
        values=None,
        token=None,
        prefix=1,
        num_tokens=None,
        context_fields=None,
        refine=True,
        calibration_steps=None,
        **training,
    ):
        """Use context_fields for numeric features passed directly to the classifier head."""
        from .pairs import calibration_rows, fairness_pairs, field_views

        if context_fields is not None:
            context_fields = tuple(context_fields) or None
            if context_fields and (
                attribute in context_fields
                or min(context_fields) < 0
                or max(context_fields) >= samples.size(1)
            ):
                raise ValueError("Context fields must be valid non-protected columns")

        pairs = fairness_pairs(
            model,
            samples,
            attribute,
            values=values,
            token=token,
            prefix=prefix,
            num_tokens=num_tokens,
        )
        domain = samples[:, attribute].unique() if values is None else values
        views, margins = field_views(model, samples, pairs, attribute, domain)
        rows = torch.cat((views.clean, views.changed)) if context_fields else None
        patch = cls.fit(
            model, views, margins=margins, context_fields=context_fields, rows=rows, **training
        )
        if refine:
            key = attribute + prefix if token is None else token
            rows = calibration_rows(samples, views, context_fields)
            patch.calibrate_field(rows, attribute, key, domain, steps=calibration_steps)
        return patch

    @classmethod
    def for_images(
        cls,
        model,
        samples,
        patch_size,
        *,
        target=None,
        prefix=1,
        inversion=None,
        refine=True,
        calibration_steps=IMAGE_STEPS,
        calibration_batch_size=IMAGE_BATCH_SIZE,
        **training,
    ):
        from .pairs import image_debugging, invert_trigger, patch_columns

        trigger = invert_trigger(model, samples, target=target, **(inversion or {}))
        pairs = image_debugging(
            model, samples, trigger, lambda m: patch_columns(m, patch_size, prefix=prefix)
        )
        patch = cls.fit(model, pairs, **training)
        if refine:
            patch.calibrate_images(
                pairs, trigger.target, steps=calibration_steps, batch_size=calibration_batch_size
            )
        return patch

    def calibrate_field(self, samples, attribute, token, values, *, steps=None):
        """Fit the protected field's reference from unlabeled debugging rows."""
        if isinstance(self.calibration, ImageCalibration):
            raise ValueError("Cannot calibrate a field on an image patch")
        if steps is None:
            # Numeric context adds paired views to the reference fitting set.
            context = getattr(self.detector, "context_fields", None)
            steps = CALIBRATION_STEPS * (2 if context is not None else 1)
        self.calibration = fit_calibration(self, samples, attribute, token, values, steps)

    def calibrate_images(self, pairs, target, *, steps=IMAGE_STEPS, batch_size=IMAGE_BATCH_SIZE):
        """Fit image references from debugging pairs."""
        if isinstance(self.calibration, FieldCalibration):
            raise ValueError("Cannot calibrate images on a field patch")
        self.calibration = fit_image_calibration(self, pairs, target, steps, batch_size)

    @torch.no_grad()
    def run(self, *args, variant="full", **kwargs):
        """Return logits and per-layer column scores from one model call."""
        return self._forward(*args, variant=variant, **kwargs)

    def _forward(self, *args, variant, calibration=None, **kwargs):
        if self.model.training:
            raise ValueError("AtPatch is for inference only. Call model.eval()")
        if variant not in {"full", "observe", "random", "overwrite"}:
            raise ValueError(f"Unknown variant {variant}")
        if calibration is None:
            calibration = self.calibration
        scores = []
        previous = None
        context = None
        if isinstance(self.detector, LayerDetector):
            rows = args[0] if args else next(iter(kwargs.values()), None)
            context = self.detector.context(rows)

        def visit(a, allowed):
            nonlocal previous
            layer = len(scores)
            if layer >= len(self.references) or self.references[layer].shape != a.shape[1:]:
                raise ValueError(f"Incompatible attention geometry at layer {layer}")
            reference = self.references[layer]
            if variant == "random":
                b, n = a.size(0), a.size(-1)
                count = torch.randint(1, min(3, n) + 1, (b, 1), device=a.device)
                flags = torch.rand(b, n, device=a.device).argsort(1) < count
                scores.append(flags.float())
            else:
                with torch.no_grad():
                    if isinstance(self.detector, LayerDetector):
                        p, previous = self.detector(a, layer, previous, context)
                    else:
                        p = self.detector(a)
                if variant == "observe":
                    scores.append(p)
                    return a
                if isinstance(calibration, ImageCalibration):
                    p, reference = calibration(layer, a, reference, p, self.threshold)
                elif isinstance(calibration, FieldCalibration):
                    keys = torch.arange(a.size(-1), device=a.device)
                    p = p.masked_fill(keys != calibration.token, 0)
                    reference = calibration(layer, a, reference)
                scores.append(p)
                flags = p > self.threshold
            return redistribute(
                a, reference, flags, rescale=variant != "overwrite", allowed=allowed
            )

        with AttentionMode(visit):
            result = self.model(*args, **kwargs)
        if len(scores) != len(self.references):
            raise ValueError("Model does not match the fitted attention layer count")
        return result, scores

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)[0]

    def save(self, path):
        calibration = self.calibration
        saved = None
        version = 2
        if isinstance(calibration, FieldCalibration):
            version = 3
            saved = {"token": calibration.token, "weights": calibration.state_dict()}
        elif isinstance(calibration, ImageCalibration):
            version = 4
            saved = {"weights": calibration.state_dict()}
        torch.save(
            {
                "format": version,
                "calibration": saved,
                "detector": self.detector.state_dict(),
                "references": self.references,
                "threshold": self.threshold,
            },
            path,
        )

    @classmethod
    def load(cls, model: nn.Module, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["format"] not in (1, 2, 3, 4):
            raise ValueError("Unknown patch format")
        if state.get("refinement") is not None:
            helper = "for_images" if state["refinement"]["kind"] == "image" else "for_fairness"
            raise ValueError(f"This patch requires refitting with AtPatch.{helper}()")
        detector = (
            LayerDetector.restore(state["detector"], len(state["references"]))
            if "layers.0.center" in state["detector"]
            else Detector()
        )
        detector.load_state_dict(state["detector"])
        patch = cls(
            model,
            detector,
            state["references"],
            state["threshold"],
        )
        if state["format"] in (3, 4):
            saved = state["calibration"]
            if state["format"] == 3:
                calibration = FieldCalibration(patch.references, saved["token"])
            else:
                calibration = ImageCalibration(patch.references)
            calibration.load_state_dict(saved["weights"])
            patch.calibration = calibration.to(device_of(model)).eval().requires_grad_(False)
        return patch

"""Prepare classifiers, debugging pairs and fitted patches for each case."""

from contextlib import contextmanager
from dataclasses import dataclass, fields
from hashlib import sha256
from importlib.metadata import version as package_version
from pathlib import Path
import platform
from time import perf_counter

import torch
from filelock import FileLock

from atpatch import AtPatch, Pairs, fairness_pairs, invert_trigger
from atpatch.core import collect
from atpatch.detector import train_detector
from atpatch.pairs import Trigger, calibration_rows, field_views, image_debugging

from .data import Data, load_data
from .models import TabTransformer
from .protocol import DETECTOR, THRESHOLD
from .training import victim


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def timed(times, name, device):
    sync(device)
    start = perf_counter()
    yield
    sync(device)
    times[name] = perf_counter() - start


@dataclass
class Case:
    name: str
    seed: int
    data: Data
    model: torch.nn.Module
    trigger: Trigger | None
    folder: Path
    device: torch.device
    attribute: int | None = None
    values: torch.Tensor | None = None
    repair_seed: int | None = None

    def __post_init__(self):
        if self.repair_seed is None:
            self.repair_seed = self.seed

    @property
    def trial_folder(self):
        folder = self.folder / f"repair-{self.repair_seed}"
        folder.mkdir(exist_ok=True)
        return folder

    def build_pairs(self):
        samples = self.data.debug.x
        if self.trigger is not None:
            # Infer the trigger and its target from the classifier and clean debugging images.
            recovered = invert_trigger(self.model, samples)
            pairs = image_debugging(self.model, samples, recovered, self.model.columns)
            return pairs, recovered.target
        token, n = self.model.layout(self.attribute)
        pairs = fairness_pairs(
            self.model, samples, self.attribute, values=self.values, token=token, num_tokens=n
        )
        return pairs, None

    def debugging(self):
        with FileLock(str(self.folder / "debug.lock")):
            return self._debugging()

    def _debugging(self):
        path = self.folder / "debug.pt"
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            return Pairs(**state["pairs"]), state["target"], state["times"]
        torch.manual_seed(self.seed + 2)
        times = {}
        with timed(times, "pair_construction_s", self.device):
            pairs, target = self.build_pairs()
        torch.save(
            dict(
                pairs={f.name: getattr(pairs, f.name) for f in fields(pairs)},
                target=target,
                times=times,
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)
        return pairs, target, times

    def patch(self):
        path = self.trial_folder / "patch.pt"
        cost_path = self.trial_folder / "timing.pt"
        if path.exists() and cost_path.exists():
            return AtPatch.load(self.model, path), torch.load(cost_path, weights_only=True)
        pairs, target, times = self.debugging()
        torch.manual_seed(self.repair_seed + 3)
        with timed(times, "map_collection_s", self.device):
            margins = None
            views = pairs
            if self.trigger is None:
                views, margins = field_views(
                    self.model, self.data.debug.x, pairs, self.attribute, self.values
                )
            maps, labels, refs = collect(self.model, views, DETECTOR["batch_size"])
        with timed(times, "detector_training_s", self.device):
            # TabTransformer sends numeric columns directly to its classification head.
            fields = self.model.numeric if isinstance(self.model, TabTransformer) else None
            rows = torch.cat((views.clean, views.changed)) if fields else None
            detector = train_detector(
                maps,
                labels,
                self.device,
                margins=margins,
                context_fields=fields,
                rows=rows,
                **DETECTOR,
            )
        patch = AtPatch(self.model, detector, refs, THRESHOLD)
        if self.trigger is not None:
            torch.manual_seed(self.repair_seed + 4)
            with timed(times, "image_calibration_s", self.device):
                patch.calibrate_images(pairs, target)
        else:
            token, _ = self.model.layout(self.attribute)
            with timed(times, "field_calibration_s", self.device):
                rows = calibration_rows(self.data.debug.x, views, fields)
                patch.calibrate_field(rows, self.attribute, token, self.values)
        patch.save(path)
        torch.save(times, cost_path)
        return patch, times


def environment(device):
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    return dict(
        device=str(device),
        hardware=hardware,
        platform=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        dependencies={
            name: package_version(name)
            for name in (
                "torchvision",
                "numpy",
                "pandas",
                "scikit-learn",
                "matplotlib",
                "vit-pytorch",
                "einops",
                "tab-transformer-pytorch",
                "transformers",
            )
        },
    )


def implementation():
    root = Path(__file__).resolve().parent.parent
    h = sha256()
    for directory in ("atpatch", "experiments"):
        for source in sorted((root / directory).glob("*.py")):
            h.update(source.read_bytes())
    return h.hexdigest()[:16]


def version(data, device):
    """Keep victims fixed when only the repair or evaluation code changes."""
    h = sha256(repr(environment(device)).encode())
    for module in ("data.py", "models.py", "protocol.py", "training.py"):
        h.update(Path(__file__).with_name(module).read_bytes())
    for split in (data.train, data.calibration, data.validation, data.debug, data.test):
        if split is not None:
            for tensor in (split.x, split.y):
                h.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    if data.fairness is not None:
        h.update(memoryview(data.fairness.contiguous().numpy()).cast("B"))
        h.update(repr(data.partition).encode())
    return h.hexdigest()[:16]


def prepare(case, seed, args):
    name, task = case.split("-")
    data = load_data(name, args.data, seed)
    device = torch.device(args.device)
    parent = args.output / "cache" / version(data, device) / name / str(seed)
    folder = parent / f"{task}-{implementation()}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(parent / f"{task}.lock")):
        model, trigger = victim(case, data, device, parent, seed)
    ctx = Case(case, seed, data, model, trigger, folder, device)
    if trigger is None:
        ctx.attribute = data.names.index(task)
        ctx.values = data.train.x[:, ctx.attribute].unique()
    return ctx

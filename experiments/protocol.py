"""Experiment matrix and independent run counts."""

from dataclasses import dataclass
from random import Random
from secrets import randbits

IMAGES = ("mnist", "fashion", "cifar10")
ATTACKS = ("badnets", "trojan", "hidden")
FIELDS = {"census": ("race", "gender", "age"), "compas": ("gender", "race"), "bank": ("age", "edu")}
ALL = tuple(f"{name}-{case}" for name in IMAGES for case in ATTACKS) + tuple(
    f"{name}-{field}" for name, fields in FIELDS.items() for field in fields
)
FOCUS = (
    "mnist-hidden",
    "fashion-trojan",
    "cifar10-badnets",
    "census-age",
    "compas-race",
    "bank-edu",
)
ABLATIONS = ("atpatch", "random", "overwrite")


@dataclass(frozen=True)
class Train:
    epochs: int
    lr: float
    decay: float


TRAIN = {
    "mnist": Train(8, 3e-4, 1e-4),
    "fashion": Train(15, 3e-4, 1e-4),
    "cifar10": Train(50, 8e-4, 0.05),
    **{name: Train(10, 1e-3, 1e-4) for name in FIELDS},
}
ATTACK_TEST = 1000
DEBUG_IMAGES = 500
DETECTOR = dict(epochs=50, batch_size=32, lr=1e-4, contrast_weight=1.0)
THRESHOLD = 0.1


def methods(rq, case):
    if rq == 2:
        return ("atpatch",)
    if rq == 3:
        return ABLATIONS
    comparison = "fine-pruning" if case.split("-")[0] in IMAGES else "adf"
    return "original", comparison, "care", "idnn", "atpatch"


# Paired trials share each classifier across methods. Repair repeats keep the
# classifier, debugging pairs and evaluation inputs fixed.
PAIRED_RUNS = {"census-race": 3, "compas-gender": 3, "compas-race": 5, "bank-age": 3, "bank-edu": 4}
PATCH_RUNS = {"census-age": 3, "cifar10-badnets": 3}
REPAIR_RUNS = {
    ("census-gender", "care"): 3,
    ("census-age", "adf"): 3,
    **{
        (case, "care"): 4 if case == "fashion-trojan" else 3
        for case in ALL
        if case.split("-")[0] in IMAGES and case != "cifar10-trojan"
    },
}


def repetitions(case, method):
    if case in PAIRED_RUNS:
        return PAIRED_RUNS[case]
    if method in ABLATIONS:
        return PATCH_RUNS.get(case, 1)
    return REPAIR_RUNS.get((case, method), 1)


@dataclass(frozen=True)
class TrialSpec:
    case: str
    victim_index: int
    repair_index: int
    methods: tuple[str, ...]


@dataclass(frozen=True)
class Trial:
    case: str
    victim_seed: int
    repair_seed: int
    methods: tuple[str, ...]


def trial_seeds(seed, count):
    """Keep the same trial order across cases and partial runs."""
    rng = Random(seed)
    seeds = [seed] if count else []
    used = set(seeds)
    while len(seeds) < count:
        candidate = rng.getrandbits(32)
        if candidate not in used:
            used.add(candidate)
            seeds.append(candidate)
    return seeds


def schedule(rq, cases, only=None, repeats=None):
    """Select the trials before allocating any random seeds."""
    if rq == 2:
        if repeats not in (None, 1):
            raise ValueError("RQ2 runs once per case. Use --seed to select a different trial.")
        repeats = 1
    specs = []
    for case in dict.fromkeys(cases):
        counts = {
            method: repeats or repetitions(case, method)
            for method in methods(rq, case)
            if not only or method in only
        }
        for run in range(max(counts.values(), default=0)):
            victim = run if repeats or case in PAIRED_RUNS else 0
            selected = tuple(method for method, count in counts.items() if run < count)
            specs.append(TrialSpec(case, victim, run, selected))
    return specs


def assign_seeds(specs, seed):
    seeds = trial_seeds(seed, 1 + max((s.repair_index for s in specs), default=-1))
    for s in specs:
        yield Trial(s.case, seeds[s.victim_index], seeds[s.repair_index], s.methods)


def plan(rq, cases, only=None, repeats=None, seed=None):
    specs = schedule(rq, cases, only, repeats)
    yield from assign_seeds(specs, randbits(32) if seed is None else seed)

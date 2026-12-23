"""Experiment matrix and independent run counts."""

from dataclasses import dataclass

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
class Trial:
    case: str
    victim_seed: int
    repair_seed: int
    methods: tuple[str, ...]


def plan(rq, cases, only=None, repeats=None, seed=42):
    for case in dict.fromkeys(cases):
        counts = {
            method: repeats or repetitions(case, method)
            for method in methods(rq, case)
            if not only or method in only
        }
        for run in range(max(counts.values(), default=0)):
            victim_seed = seed + run if repeats or case in PAIRED_RUNS else seed
            selected = tuple(method for method, count in counts.items() if run < count)
            yield Trial(case, victim_seed, seed + run, selected)

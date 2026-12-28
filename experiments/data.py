"""Download on demand, reserve debugging inputs and fit preprocessing on training rows."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from random import Random
from urllib.request import urlopen
from zipfile import ZipFile

import torch
from torch import Tensor

from .protocol import DEBUG_IMAGES, FIELDS, IMAGES


@dataclass
class Split:
    x: Tensor
    y: Tensor

    def __len__(self):
        return len(self.x)

    def take(self, index):
        return Split(self.x[index], self.y[index])


@dataclass
class Data:
    train: Split
    debug: Split
    test: Split
    calibration: Split | None = None
    sizes: tuple = ()
    names: tuple = ()
    validation: Split | None = None
    fairness: Tensor | None = None
    partition: dict | None = None


SOURCES = {
    "census": (
        "adult.data",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    ),
    "compas": (
        "compas-scores-two-years.csv",
        "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
    ),
    "bank": (
        "bank.csv",
        "https://api.kaggle.com/v1/datasets/download/janiobachmann/bank-marketing-dataset",
    ),
}


def download_table(name, root):
    filename, url = SOURCES[name]
    path = root / filename
    if not path.is_file():
        root.mkdir(exist_ok=True, parents=True)
        with urlopen(url, timeout=90) as response:
            raw = response.read()
        if name == "bank":
            if not raw.startswith(b"PK"):
                raise RuntimeError(f"Download bank.csv manually to {path}")
            with ZipFile(BytesIO(raw)) as archive:
                raw = archive.read("bank.csv")
        if b"<html" in raw[:1024].lower():
            raise ValueError(f"Failed to retrieve {filename} from {url}")
        path.write_bytes(raw)
    return path


def read_table(name, path):
    import pandas as pd

    if name == "census":
        columns = "age workclass fnlwgt education education_num marital occupation relationship race gender capital_gain capital_loss hours country income".split()
        df = pd.read_csv(path, names=columns, skipinitialspace=True, keep_default_na=False)
        y = df.pop("income").eq(">50K")
        df = df.drop(columns="fnlwgt")
        numeric = ["education_num", "capital_gain", "capital_loss", "hours"]
    elif name == "compas":
        df = pd.read_csv(path, keep_default_na=False)
        days = pd.to_numeric(df.days_b_screening_arrest, errors="coerce")
        df = df[
            days.between(-30, 30)
            & (df.is_recid != -1)
            & (df.c_charge_degree != "O")
            & (df.score_text != "N/A")
        ]
        y = df.two_year_recid
        numeric = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
        df = df[["age", "sex", "race", "priors_count", "c_charge_degree", *numeric[2:]]]
        df = df.rename(columns={"sex": "gender"})
    else:
        df = pd.read_csv(path, keep_default_na=False)
        y = df.pop("deposit").eq("yes")
        df = df.rename(columns={"education": "edu"})
        numeric = ["balance", "day", "duration", "campaign", "pdays", "previous"]
    if name != "compas":
        df["age"] = df["age"] // 10
    expected = {"census": 32561, "compas": 6172, "bank": 11162}[name]
    if len(df) != expected or y.nunique() != 2:
        raise ValueError(f"Check the schema and version of {path}, expected {expected} rows")
    return df.reset_index(drop=True), torch.tensor(y.to_numpy(), dtype=torch.long), numeric


def table_indices(name, size, seed):
    """Assign whole groups, independently of targets and model predictions."""
    from math import ceil

    n_eval = ceil(size * (0.3 if name == "compas" else 0.2))
    reserve = ceil((size - n_eval) * 0.2)
    n_val = max(1, reserve // 4)
    counts = {
        "accuracy": n_eval - n_eval // 2,
        "fairness": n_eval // 2,
        "validation": n_val,
        "debug": reserve - n_val,
        "train": size - n_eval - reserve,
    }
    if min(counts.values()) < 1:
        raise ValueError("Too few distinct groups for independent evaluation")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    return dict(zip(counts, order.split(list(counts.values())), strict=True))


def check_partition(rows, groups):
    """Reject missing rows, duplicate assignments and cross-split counterfactuals."""
    if sorted(i for ids in rows.values() for i in ids) != list(range(len(groups))):
        raise ValueError("Expected each source row exactly once")
    seen = set()
    for ids in rows.values():
        current = {groups[i] for i in ids}
        if seen.intersection(current):
            raise ValueError("A non-protected feature group crosses partitions")
        seen.update(current)


# Copy related fields together from a second held-out row.
UF_BLOCKS = {
    "census": (
        "education",
        "education_num",
        "workclass",
        "occupation",
        "hours",
        "capital_gain",
        "capital_loss",
    ),
    "compas": (
        "priors_count",
        "c_charge_degree",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
    ),
    "bank": ("contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome"),
}


def _donor_pairs(donors, seed):
    """Visit every ordered pair by cyclic shifts without a quadratic array."""
    rng = Random(seed)
    n = len(donors)
    left = rng.sample(donors, n)
    right = rng.sample(donors, n)
    for offset in rng.sample(range(n), n):
        for k, i in enumerate(left):
            yield i, right[(k + offset) % n]


def _marginal_tv(donors, pool, names):
    """Total variation between the two empirical distributions of each field."""
    m, n = len(donors), len(pool)
    distances = {}
    for name, column in zip(names, torch.cat((donors, pool)).T, strict=True):
        _, codes = column.unique(return_inverse=True)
        size = int(codes.max()) + 1
        before = torch.bincount(codes[:m], minlength=size)
        after = torch.bincount(codes[m:], minlength=size)
        distances[name] = int((before * n - after * m).abs().sum()) / (2 * m * n)
    return distances


def fairness_pool(name, x, names, sizes, donors, seed):
    """Build a distinct, unlabeled test pool the size of the input table."""
    block = [names.index(k) for k in UF_BLOCKS[name]]
    protected = [names.index(k) for k in FIELDS[name]]
    fixed = [i for i in range(len(names)) if i not in block and i not in protected]

    def profiles(columns):
        return list(map(tuple, x[:, columns].tolist()))

    base, extra, attributes = profiles(fixed), profiles(block), profiles(protected)
    # Excluding the entire background also excludes every protected-field edit.
    observed = set(zip(base, extra, strict=True))
    known = torch.ones(len(x), dtype=torch.bool)
    for i, size in enumerate(sizes):
        if size:
            known &= x[:, i] != size - 1
    eligible = [i for i in donors if known[i]]
    pairs, seen = [], set()
    for i, j in _donor_pairs(eligible, seed):
        background = base[i], extra[j]
        key = background, attributes[i]
        if background in observed or key in seen:
            continue
        seen.add(key)
        pairs.append([i, j])
        if len(pairs) == len(x):
            break
    else:
        raise ValueError(f"{name}: only {len(pairs)} distinct UF inputs available, need {len(x)}")

    first, second = torch.tensor(pairs).T
    pool = x[first]
    pool[:, block] = x[second][:, block]
    return pool, dict(
        method="block_resampling",
        seed=seed,
        second_fields=list(UF_BLOCKS[name]),
        donor_rows=pairs,
        n_backgrounds=len({bg for bg, _ in seen}),
        marginal_tv=_marginal_tv(x[donors], pool, names),
        sha256=sha256(pool.numpy().tobytes()).hexdigest(),
    )


def table(name, root, seed):
    path = download_table(name, root)
    df, labels, numeric = read_table(name, path)
    # Exclude every protected field so cases sharing a victim share the same split.
    keys = [column for column in df if column not in FIELDS[name]]
    groups = df.groupby(keys, sort=False, dropna=False).ngroup().tolist()
    members = [[] for _ in range(max(groups) + 1)]
    for i, group in enumerate(groups):
        members[group].append(i)
    rows = {
        role: [i for group in selected.tolist() for i in members[group]]
        for role, selected in table_indices(name, len(members), seed).items()
    }
    check_partition(rows, groups)
    train = rows["train"]
    columns, sizes = [], []
    for field in df:
        values = df[field]
        fit = values.iloc[train]
        if field in numeric:
            encoded = (values - fit.mean()) / max(fit.std(), 1e-8)
            sizes.append(0)
        else:
            vocab = {v: i for i, v in enumerate(sorted(fit.unique()))}
            encoded = values.map(vocab).fillna(len(vocab))
            sizes.append(len(vocab) + 1)
        columns.append(torch.tensor(encoded.to_numpy(), dtype=torch.float))
    split = Split(torch.stack(columns, 1), labels)
    # Also catch collisions introduced by rounding or unknown category codes.
    background = split.x[:, [df.columns.get_loc(k) for k in keys]]
    _, encoded_groups = torch.unique(background, dim=0, return_inverse=True)
    check_partition(rows, encoded_groups.tolist())
    fairness, generation = fairness_pool(
        name, split.x, tuple(df.columns), sizes, rows["fairness"], seed + 13
    )
    return Data(
        split.take(train),
        split.take(rows["debug"]),
        split.take(rows["accuracy"]),
        sizes=tuple(sizes),
        names=tuple(df.columns),
        validation=split.take(rows["validation"]),
        fairness=fairness,
        partition=dict(
            source=path.name,
            sha256=sha256(path.read_bytes()).hexdigest(),
            seed=seed,
            group_columns=keys,
            group_by_row=groups,
            rows=rows,
            generation=generation,
        ),
    )


def vision(name, root, seed):
    from torchvision.datasets import MNIST, CIFAR10, FashionMNIST

    class Fashion(FashionMNIST):
        mirrors = [
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
        ]

        @property
        def raw_folder(self):
            return str(root / "FashionMNIST" / "raw")

    cls = {"mnist": MNIST, "fashion": Fashion, "cifar10": CIFAR10}[name]

    def load(training):
        ds = cls(str(root), train=training, download=True)
        x = torch.as_tensor(ds.data)
        x = x.permute(0, 3, 1, 2) if x.ndim == 4 else x.unsqueeze(1)
        return Split(x.float().div_(255), torch.as_tensor(ds.targets))

    pool = load(True)
    indices = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))
    debug, calibration, validation, train = indices.split(
        [DEBUG_IMAGES, 1500, 1500, len(pool) - DEBUG_IMAGES - 3000]
    )
    return Data(
        pool.take(train),
        pool.take(debug),
        load(False),
        pool.take(calibration),
        validation=pool.take(validation),
    )


def load_data(name, root, seed):
    return (vision if name in IMAGES else table)(name, root, seed)

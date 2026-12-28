"""Check tabular reports against the input data and compare sample assignments across runs."""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import torch

from .data import table
from .fairness import Survey, sample_id
from .protocol import FIELDS


def check(row, manifest, data):
    case = row["case"]
    field = data.names.index(case.split("-")[1])
    domain = data.train.x[:, field].unique().tolist()
    for key, expected in dict(**data.partition, case=case, domain=domain).items():
        if manifest.get(key) != expected:
            raise ValueError(f"{case}: cannot reproduce {key}")
    rows = data.partition["rows"]
    generation = data.partition["generation"]
    if (
        row["uf_sampling"] != generation["method"]
        or int(row["n_uf_backgrounds"]) != generation["n_backgrounds"]
    ):
        raise ValueError(f"{case}: inconsistent UF sampling")
    pool = data.fairness[:, field].tolist()
    positions = {sample_id(i): i for i in range(len(pool))}
    edits = manifest["violating_edits"]
    codes = [-1] * len(pool)
    for sample, value in edits:
        i = positions.get(sample)
        if i is None or codes[i] >= 0 or value not in domain or value == pool[i]:
            raise ValueError(f"{case}: invalid counterfactual for sample {sample}")
        codes[i] = value
    positive, control = Survey(torch.tensor(codes)).matched(manifest["seed"])
    matched = len(positive)
    for key, indices in (("positive_samples", positive), ("control_samples", control)):
        if manifest[key] != [sample_id(i) for i in indices.tolist()]:
            raise ValueError(f"{case}: invalid {key}")
    if int(row["n_uf"]) != len(pool):
        raise ValueError(f"{case}: invalid n_uf")
    if row.get("n_test") and int(row["n_test"]) != len(rows["accuracy"]):
        raise ValueError(f"{case}: invalid n_test")
    if row.get("original_uf") and (
        int(row["original_violations"]) != len(edits)
        or float(row["original_uf"]) != len(edits) / len(pool)
    ):
        raise ValueError(f"{case}: inconsistent original UF")
    if row.get("uf"):
        count = int(row["violations"])
        if not 0 <= count <= len(pool) or float(row["uf"]) != count / len(pool):
            raise ValueError(f"{case}: inconsistent UF")
    if row.get("n_matched"):
        maps = int(row["n_positive_maps"])
        if (
            not matched
            or int(row["n_matched"]) != matched
            or maps <= 0
            or maps % matched
            or maps != int(row["tp"]) + int(row["fn"])
            or maps != int(row["tn"]) + int(row["fp"])
        ):
            raise ValueError(f"{case}: inconsistent map counts")


def audit(reports, root):
    load = lru_cache(maxsize=1)(table)
    seen = {}
    for report in reports:
        with report.open() as stream:
            for row in csv.DictReader(stream):
                name, _ = row["case"].split("-")
                if name not in FIELDS:
                    continue
                key = row["case"], int(row["seed"])
                if row.get("sources") != f"{key[0]}-{key[1]}-sources.json":
                    raise ValueError(f"{key}: expected a held-out source manifest")
                payload = (report.parent / row["sources"]).read_bytes()
                digest = sha256(payload).hexdigest()
                if digest != row["sources_sha256"] or seen.setdefault(key, digest) != digest:
                    raise ValueError(f"{key}: inconsistent source manifests")
                check(row, json.loads(payload), load(name, root, key[1]))
    if not seen:
        raise ValueError("No held-out tabular evaluations found")
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(f"Checked partitions and counts for {audit(args.reports, args.data)} case/seed pairs.")

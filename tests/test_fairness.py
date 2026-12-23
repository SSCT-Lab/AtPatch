import csv
from hashlib import sha256
import json
import sys

import pandas as pd
import pytest
import torch
from torch import nn

from experiments import data, runner, uf
from experiments.audit import audit as audit_reports
from experiments.audit import check
from experiments.prepare import Case


@pytest.fixture
def table(tmp_path, monkeypatch):
    # Two rows per background differ in every protected field and in the label.
    labels = torch.arange(200) % 2
    frame = pd.DataFrame(dict(age=labels, race=labels, gender=labels, hours=torch.arange(200) // 2))
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(data, "download_table", lambda *args: path)
    monkeypatch.setattr(data, "read_table", lambda *args: (frame, labels, ["hours"]))
    return data.table("census", tmp_path, 42)


def test_groups_and_row_ids(table, tmp_path):
    audit = table.partition
    assert audit["group_columns"] == ["hours"]
    assert audit["sha256"] == sha256((tmp_path / "sample.csv").read_bytes()).hexdigest()
    groups, ids = set(), set()
    for rows in audit["rows"].values():
        backgrounds = {i // 2 for i in rows}
        assert not groups.intersection(backgrounds)
        assert len(rows) == 2 * len(backgrounds)
        groups.update(backgrounds)
        ids.update(rows)
    assert ids == set(range(200))
    assert audit == data.table("census", tmp_path, 42).partition
    assert audit != data.table("census", tmp_path, 43).partition
    assert len(table.fairness) == len(audit["rows"]["fairness"])
    assert table.train.x[:, -1].mean().abs() < 1e-6
    with pytest.raises(ValueError, match="crosses partitions"):
        data.check_partition({"train": [0], "fairness": [1]}, [1, 1])
    with pytest.raises(ValueError, match="exactly once"):
        data.check_partition({"train": [0], "fairness": [0]}, [0, 1])


class Classifier(nn.Module):
    def forward(self, x):
        p = (x[:, 3] > 0).float() * x[:, 0]
        return torch.stack((1 - p, p), 1)

    def layout(self, field):
        return field, 4


class Patch:
    def __call__(self, x):
        return torch.zeros(len(x), 2)

    def run(self, x, variant):
        assert variant == "observe"
        return None, [x.abs()] * 3


def test_uf_and_localization_share_sources(table, tmp_path, monkeypatch):
    ctx = Case(
        "census-age",
        42,
        table,
        Classifier().eval(),
        None,
        tmp_path,
        torch.device("cpu"),
        0,
        torch.tensor([0, 1]),
    )
    monkeypatch.setattr(Case, "patch", lambda self: (Patch(), {}))
    for module in (runner, uf):
        monkeypatch.setattr(module, "prepare", lambda *args: ctx)
    command = ["run", "--cases", ctx.name, "--repeats", "1", "--output", str(tmp_path)]

    def run(target, main, *options):
        monkeypatch.setattr(sys, "argv", command + list(options))
        main()
        with (tmp_path / target / "runs.csv").open() as f:
            return next(csv.DictReader(f))

    # The standalone evaluator never needs the accuracy split.
    test = table.test
    table.test = None
    independent = run("uf", uf.main)
    table.test = test
    scores = run("rq1-main", lambda: runner.main(1), "--main-only")
    curve = run("rq2", lambda: runner.main(2))
    assert independent["uf"] == scores["uf"] == "0.0"
    assert independent["original_uf"] == scores["original_uf"] == curve["original_uf"]
    assert independent["sources_sha256"] == scores["sources_sha256"] == curve["sources_sha256"]
    raw = (tmp_path / "rq2" / curve["sources"]).read_bytes()
    assert sha256(raw).hexdigest() == curve["sources_sha256"]
    audit = json.loads(raw)
    pool = set(audit["rows"]["fairness"])
    violating = dict(audit["violating_edits"])
    assert len(pool) == int(scores["n_uf"]) == int(curve["n_uf"])
    assert len(violating) == int(scores["original_violations"])
    assert set(violating) <= pool
    assert set(audit["positive_rows"]) <= violating.keys()
    assert set(audit["control_rows"]) <= pool - violating.keys()
    matched = int(curve["n_matched"])
    assert matched == len(set(audit["positive_rows"])) == len(set(audit["control_rows"]))
    assert int(curve["tp"]) + int(curve["fn"]) == int(curve["n_positive_maps"]) == 3 * matched
    reports = [tmp_path / name / "runs.csv" for name in ("uf", "rq1-main", "rq2")]
    assert audit_reports(reports, tmp_path) == 1
    with pytest.raises(ValueError, match="n_uf"):
        check(dict(scores, n_uf="999"), audit, table)
    with pytest.raises(ValueError, match="cannot reproduce rows"):
        check(scores, dict(audit, rows={}), table)
    with pytest.raises(ValueError, match="counterfactual"):
        check(scores, dict(audit, violating_edits=[[audit["rows"]["train"][0], 1]]), table)
    with pytest.raises(ValueError, match="map counts"):
        check(dict(curve, tp="999"), audit, table)

    table.test = table.fairness = table.partition = None
    dev = run("rq1-main-validation", lambda: runner.main(1), "--main-only", "--validation")
    assert int(dev["n_test"]) == int(dev["n_uf"]) == len(table.validation)
    assert "sources" not in dev

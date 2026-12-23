from types import SimpleNamespace

import pytest
import torch
from torch import nn

from atpatch import AtPatch, Pairs, image_pairs
from atpatch.pairs import Trigger
from experiments import runner
from experiments.baselines import care, idnn, statistics
from experiments.data import Data, Split
from experiments.metrics import classify, precision_recall, strict_counts
from experiments.models import MODELS
from experiments.prepare import Case
from experiments.protocol import ALL, FOCUS, plan, repetitions
from experiments.report import aggregate
from experiments.training import attacked_test, make_trigger


@pytest.mark.parametrize("name", MODELS)
def test_classifier_token_layouts(name):
    if name in ("mnist", "fashion", "cifar10"):
        model = MODELS[name]().eval()
        shape = (3, 32, 32) if name == "cifar10" else (1, 28, 28)
        x = torch.rand(3, *shape)
        mask = torch.zeros(1, *shape[1:])
        mask[..., -4:, -4:] = 1
        trigger = Trigger(0, mask, torch.ones_like(x[0]))
        pairs = image_pairs(x, trigger, model.columns(mask))
    else:
        model = MODELS[name]((0, 3, 2, 0)).eval()
        x = torch.randn(3, 4)
        x[:, 1] = torch.arange(3)
        x[:, 2] = torch.tensor([0, 1, 0])
        token, width = model.layout(1)
        flags = torch.arange(width).expand(3, -1) == token
        pairs = Pairs(x, x * 0, flags)
    if name == "mnist":
        # Torchvision initializes the classification head to all zeros.
        nn.init.normal_(model.heads.head.weight, std=0.02)
    patch = AtPatch.fit(model, pairs, epochs=1, batch_size=2, threshold=1)
    assert len(patch.references) == len(model.projections())
    torch.testing.assert_close(model(x), patch(x), atol=2e-6, rtol=1e-4)
    patch.threshold = 0
    output = patch(x)
    assert output.isfinite().all() and not torch.allclose(output, model(x))


def test_exact_set_pr_including_ties_and_false_alarms():
    lower = torch.tensor([0.1, 0.2, 0.7, 0.2])
    upper = torch.tensor([0.9, 0.9, 0.3, 0.2])
    neg = torch.tensor([0.1, 0.6, 0.01, 0.4])
    point = strict_counts(lower, upper, neg, 0.1)
    assert [point[k] for k in ("tp", "tn", "fp", "fn")] == [1, 2, 2, 3]
    assert point["precision"] == pytest.approx(1 / 3)
    ap, curve = precision_recall(lower, upper, neg, 0.1)
    assert ap == pytest.approx(0.5)
    for i, threshold in enumerate(curve["threshold"]):
        counts = strict_counts(lower, upper, neg, threshold)
        assert curve["recall"][i] == counts["recall"]
        if counts["tp"] + counts["fp"]:
            assert curve["precision"][i] == counts["precision"]


def test_schedule_and_macro_average():
    assert len(ALL) == 16 and len(FOCUS) == 6
    assert {job.case for job in plan(1, ALL)} == set(ALL)
    assert repetitions("fashion-trojan", "care") == 4
    assert repetitions("cifar10-badnets", "overwrite") == 3
    assert repetitions("cifar10-badnets", "atpatch") == 3
    assert len(list(plan(2, FOCUS, repeats=1))) == 6
    rows = [
        dict(case="a", method="m", uf=0.3),
        dict(case="a", method="m", uf=0.4),
        dict(case="b", method="m", uf=0.1),
    ]
    grouped = aggregate(rows, ("method", "case"), ["uf"])
    assert aggregate(grouped, ("method",), ["uf"])[0]["uf"] == pytest.approx(0.225)


def test_uf_all_rows_and_unique_denominator():
    def predict(x):
        return torch.stack((1 - x[:, 0] * x[:, 1], x[:, 0] * x[:, 1]), 1)

    test = Split(torch.tensor([[1.0, 1.0]]), torch.ones(1, dtype=torch.long))
    fairness = torch.tensor([[0.0, 1.0], [0.0, 0.0], [2.0, 0.0]])
    ctx = SimpleNamespace(
        data=SimpleNamespace(test=test, fairness=fairness),
        seed=5,
        repair_seed=5,
        device="cpu",
        trigger=None,
        values=[0, 1, 2],
        attribute=0,
    )
    out = classify(ctx, predict)
    assert out["uf"] == 1 / 3 and out["accuracy"] == 1
    assert out["n_test"] == 1 and out["n_uf"] == 3 and out["violations"] == 1
    ctx.data.fairness = None
    with pytest.raises(ValueError, match="independent fairness"):
        classify(ctx, predict)


def test_attack_inputs_exclude_target_and_do_not_mutate_sources():
    x = torch.rand(1200, 1, 6, 6)
    y = torch.arange(len(x)) % 10
    x[y == 0] = 0
    original = x.clone()
    model = nn.Sequential(nn.Flatten(), nn.Linear(36, 10)).eval()
    for attack in ("badnets", "trojan", "hidden"):
        pattern = make_trigger(attack, 0, x, model, 2, 0.25 if attack == "hidden" else 1.0)
        out = attacked_test(Split(x, y), pattern, 7)
        assert len(out) == 1000 and (out[:, :, 0, 0] != 0).all()
        assert torch.equal(x, original)
        assert torch.all((out >= 0) & (out <= 1))


def test_neuron_interventions_are_removed():
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    x = torch.rand(4, 2)
    layers = [model[-1]]
    stats = statistics(model, layers, x)

    def evaluate():
        return model(x).softmax(-1)[:, 1].mean().item(), 0.0

    care(layers, stats, evaluate, lambda: evaluate()[0], particles=3, iterations=2)
    idnn(layers, stats, evaluate)
    assert not model[-1]._forward_pre_hooks
    assert model(x).isfinite().all()


@pytest.mark.parametrize("rq", [1, 2, 3])
def test_standalone_reports_on_synthetic_inputs(rq, tmp_path, monkeypatch):
    import sys
    import experiments.metrics as metrics
    import experiments.prepare as prepare

    x = torch.rand(8, 1, 28, 28)
    split = Split(x, torch.ones(8, dtype=torch.long))
    model = MODELS["mnist"]().eval()
    mask = torch.zeros(1, 28, 28)
    mask[:, -4:, -4:] = 1
    trigger = Trigger(0, mask, torch.ones_like(x[0]))
    folder = tmp_path / "cache" / "mnist-hidden"
    folder.mkdir(parents=True)
    ctx = Case(
        "mnist-hidden", 3, Data(split, split, split), model, trigger, folder, torch.device("cpu")
    )
    monkeypatch.setattr(prepare, "invert_trigger", lambda *args: trigger)
    monkeypatch.setattr(prepare, "DETECTOR", dict(epochs=1, batch_size=4))
    monkeypatch.setattr(runner, "prepare", lambda *args: ctx)
    monkeypatch.setattr(runner, "fit_victim", lambda *args: model)
    monkeypatch.setattr(metrics, "attacked_test", lambda *args: trigger.apply(x))
    command = ["runner", "--cases", "mnist-hidden", "--output", str(tmp_path), "--device", "cpu"]
    if rq == 1:
        command.extend(["--methods", "original", "atpatch", "fine-pruning"])
    monkeypatch.setattr(sys, "argv", command)
    runner.main(rq)
    target = tmp_path / f"rq{rq}"
    assert (target / "summary.csv").stat().st_size
    if rq == 1:
        assert (target / "efficiency.csv").stat().st_size
        assert len((target / "models.csv").read_text().splitlines()) == 2
        monkeypatch.setattr(sys, "argv", command + ["--resume"])
        monkeypatch.setattr(runner, "run_method", lambda *a: pytest.fail("cache miss"))
        runner.main(rq)
    else:
        assert list(target.glob("*.pdf"))


def test_optional_bert_adapter():
    transformers = pytest.importorskip("transformers")
    from experiments.imdb import Sentiment, insert

    cfg = transformers.BertConfig(
        vocab_size=64,
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=2,
        intermediate_size=32,
    )
    cfg._attn_implementation = "eager"
    model = Sentiment(transformers.BertForSequenceClassification(cfg), 0).eval()
    ids = torch.randint(1, 64, (3, 8))
    ids[:, -2:] = 0
    flags = torch.zeros_like(ids, dtype=torch.bool)
    flags[:, 1] = True
    patch = AtPatch.fit(model, Pairs(ids, insert(ids, 3), flags), epochs=1, threshold=1)
    assert len(patch.references) == 2
    torch.testing.assert_close(patch(ids), model(ids))


def test_adf_keeps_discrete_features_valid_and_retains_training_rows():
    from experiments.baselines import discriminatory

    class Biased(nn.Module):
        def forward(self, x):
            p = x[:, 0] * x[:, 1] - 0.5
            return torch.stack((-p, p), dim=1)

    x = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    split = Split(x, x[:, 1].long())
    ctx = SimpleNamespace(
        seed=3,
        repair_seed=3,
        device=torch.device("cpu"),
        attribute=0,
        values=torch.tensor([0.0, 1.0]),
        data=Data(split, split, split, sizes=(2, 2)),
    )
    output = discriminatory(ctx, Biased().eval())
    assert len(output) > len(split)
    torch.testing.assert_close(output.x[: len(split)], x)
    assert output.x.min() == 0 and output.x.max() == 1


def test_counterfactual_collection_and_scoring(tmp_path, monkeypatch):
    import experiments.prepare as prepare
    from experiments.metrics import intervals

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = nn.MultiheadAttention(4, 2, batch_first=True)

        def layout(self, attribute):
            return 2, 4

        def forward(self, x):
            tokens = torch.diag_embed(x)
            z = self.attention(tokens, tokens, tokens)[0]
            delta = x[:, 0] * x[:, 1] - 0.5 + 0.001 * z.mean((1, 2))
            return torch.stack((-delta, delta), 1)

    rows = torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    split = Split(rows, torch.zeros(3, dtype=torch.long))
    ctx = Case(
        "compas-race",
        4,
        Data(split, split, split, fairness=rows),
        Tiny().eval(),
        None,
        tmp_path,
        torch.device("cpu"),
        0,
        torch.tensor([0.0, 1.0]),
    )
    monkeypatch.setattr(prepare, "DETECTOR", dict(epochs=1, batch_size=2))
    patch, _ = ctx.patch()
    pairs, target, _ = ctx.debugging()
    assert target is None and torch.equal(pairs.source, rows[:1])
    assert pairs.columns[0].tolist() == [False, False, True, False]
    assert all(len(values) == 1 for values in intervals(ctx, patch))
    assert classify(ctx, ctx.model)["violations"] == 1


def test_comparisons_share_victims_and_full_patches_across_tasks():
    from experiments.protocol import ABLATIONS, methods

    for case in ALL:
        rq1 = list(plan(1, [case, case]))
        expected = {job.victim_seed for job in rq1}
        assert all(
            {j.victim_seed for j in rq1 if method in j.methods} == expected
            for method in methods(1, case)
        )
        for method in methods(1, case):
            assert sum(method in j.methods for j in rq1) == repetitions(case, method)
        if case in FOCUS:
            trials = [(j.victim_seed, j.repair_seed) for j in rq1 if "atpatch" in j.methods]
            for rq in (2, 3):
                jobs = list(plan(rq, [case]))
                assert [(j.victim_seed, j.repair_seed) for j in jobs] == trials
                assert all(j.methods == (ABLATIONS if rq == 3 else ("atpatch",)) for j in jobs)
    assert [(j.victim_seed, j.repair_seed) for j in plan(1, ["mnist-hidden"], repeats=2)] == [
        (42, 42),
        (43, 43),
    ]


@pytest.mark.parametrize(
    "name,size,n_eval", [("census", 32561, 6513), ("compas", 6172, 1852), ("bank", 11162, 2233)]
)
def test_held_out_partitions(name, size, n_eval):
    from experiments.data import table_indices

    parts = table_indices(name, size, 42)
    assert len(parts["accuracy"]) + len(parts["fairness"]) == n_eval
    assert len(parts["fairness"]) == n_eval // 2
    assert all(len(ids) > 0 for ids in parts.values())
    assert torch.equal(torch.cat(list(parts.values())).sort().values, torch.arange(size))


@pytest.mark.parametrize("side,shift", [(4, 0), (4, 1), (2, 0)])
def test_swin_raster_preserves_native_windows(side, shift):
    from experiments.models import RasterAttention, ShiftedWindowAttention

    args = dict(dim=16, window_size=[2, 2], shift_size=[shift, shift], num_heads=4)
    native = ShiftedWindowAttention(**args).eval()
    raster = RasterAttention(**args, side=side).eval()
    raster.load_state_dict(native.state_dict())
    x = torch.randn(3, side, side, 16)
    torch.testing.assert_close(raster(x), native(x), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("name", ["census", "compas", "bank"])
def test_adf_gradients_preserve_discrete_field_predictions(name):
    model = MODELS[name]((0, 3, 2, 0)).eval()
    x = torch.tensor([[1.0, 0.0, 0.0, 0.2], [-0.1, 1.0, 1.0, 0.4]])
    expected = model(x)
    output = model(x.requires_grad_())
    torch.testing.assert_close(output, expected)
    (gradient,) = torch.autograd.grad(output[:, 0].sum(), x)
    assert gradient.isfinite().all() and gradient[:, 1].abs().sum() > 0
    assert model.layout(1) == {"census": (0, 2), "compas": (12, 26), "bank": (1, 5)}[name]


def test_care_uses_decision_errors_and_violations():
    from experiments.baselines import care_scores

    inputs = torch.tensor([[0.52, 0.48], [0.9, 0.1]])
    edited = torch.tensor([[0.2, 0.8], [0.6, 0.4]])
    labels = torch.tensor([1, 1])
    for target in (None, 1):
        assert care_scores(nn.Identity(), edited, inputs, target, inputs, labels) == (0.5, 1.0)


def test_one_counterfactual_per_violating_source():
    from experiments.metrics import balanced_inputs

    class Model(nn.Module):
        def forward(self, x):
            p = x[:, 0] * x[:, 1]
            return torch.stack((1 - p, p), 1)

        def layout(self, field):
            return field, 2

    test = Split(torch.tensor([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]), torch.zeros(3))
    ctx = SimpleNamespace(
        model=Model(),
        seed=0,
        repair_seed=0,
        attribute=0,
        values=range(5),
        trigger=None,
        data=Data(None, None, None, fairness=test.x),
        device="cpu",
    )
    positive, clean, mask = balanced_inputs(ctx)
    assert len(positive) == len(clean) == 1
    assert positive[:, 1].all() and not clean[:, 1].any()
    assert positive[0, 0] != 0 and test.x[0, 0] == 0
    assert mask.tolist() == [True, False]


def test_threshold_validation_never_reads_test_data():
    from experiments.diagnostics import validate_threshold

    class Patch:
        def run(self, x, variant):
            assert variant == "observe"
            return None, [x.flatten(1)]

    val = Split(torch.zeros(4, 1, 1, 2), torch.ones(4, dtype=torch.long))
    trigger = Trigger(0, torch.tensor([[[0.0, 1.0]]]), torch.ones(1, 1, 2))
    ctx = SimpleNamespace(
        name="mnist-hidden",
        seed=42,
        device="cpu",
        trigger=trigger,
        model=SimpleNamespace(columns=lambda m: [m.flatten().bool()]),
        patch=lambda: (Patch(), {}),
        data=Data(None, None, None, validation=val),
    )
    rows = validate_threshold(ctx)
    point = next(row for row in rows if row["threshold"] == 0.1)
    assert point["tp"] == point["tn"] == len(val)


def test_mean_pr_curve_uses_common_score_boundaries():
    from experiments.metrics import pr_auc
    from experiments.report import mean_curve

    first = dict(threshold=[0, 0.2, 1], precision=[0.5, 1.0, 1.0], recall=[1.0, 0.5, 0.0])
    second = dict(threshold=[0, 0.3, 1], precision=[0.5, 0.75, 1.0], recall=[1.0, 0.5, 0.0])
    curve = mean_curve([first, second])
    assert curve["threshold"] == [0, 0.2, 0.3, 1]
    assert curve["precision"] == [0.5, 0.75, 0.875, 1.0]
    assert curve["recall"] == [1.0, 0.75, 0.5, 0.0]
    assert pr_auc(first) == 0.875
    assert pr_auc(dict(precision=[0.8, 1.0, 1.0], recall=[0.5, 1.0, 0.0])) == pytest.approx(0.9)


def test_tabert_only_marks_the_changed_value_token():
    model = MODELS["compas"]((0, 3, 5, 0)).eval()
    x = torch.tensor([[0.1, 0.0, 1.0, -0.3], [0.1, 0.0, 2.0, -0.3]])
    rows = model.encode_row(x)
    token, width = model.layout(2)
    assert rows.shape[1] == width
    assert torch.where((rows[0] != rows[1]).any(-1))[0].tolist() == [token]


def test_retry_uses_shared_pairs_and_separate_detector_caches(tmp_path, monkeypatch):
    from dataclasses import replace
    import experiments.prepare as prepare

    split = Split(torch.rand(4, 1, 28, 28), torch.ones(4, dtype=torch.long))
    model = MODELS["mnist"]().eval()
    mask = torch.zeros_like(split.x[0])
    mask[:, -2:, -2:] = 1
    trigger = Trigger(0, mask, torch.ones_like(mask))
    ctx = Case(
        "mnist-hidden", 42, Data(split, split, split), model, trigger, tmp_path, torch.device("cpu")
    )
    monkeypatch.setattr(prepare, "DETECTOR", dict(epochs=1, batch_size=2))
    monkeypatch.setattr(prepare, "invert_trigger", lambda *args: trigger)
    patch, _ = ctx.patch()
    retry = replace(ctx, repair_seed=43)
    monkeypatch.setattr(Case, "build_pairs", lambda *args: pytest.fail("pairs not shared"))
    other, _ = retry.patch()
    assert ctx.trial_folder != retry.trial_folder
    for a, b in zip(patch.references, other.references, strict=True):
        torch.testing.assert_close(a, b)
    assert not torch.equal(next(patch.detector.parameters()), next(other.detector.parameters()))
    monkeypatch.setattr(
        prepare, "train_detector", lambda *a, **kw: pytest.fail("detector cache miss")
    )
    restored, _ = ctx.patch()
    torch.testing.assert_close(restored.detector.state_dict(), patch.detector.state_dict())

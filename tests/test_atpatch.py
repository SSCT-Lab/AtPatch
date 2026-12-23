import pytest
import torch
from torch import nn
from torch.nn import functional as F

from atpatch import AtPatch, Pairs, fairness_pairs, invert_trigger, patch_columns, redistribute
from atpatch.attention import AttentionMode
from atpatch.detector import contrastive
from atpatch.pairs import violations


def test_simultaneous_replacement_and_zero_mass_fallback():
    a = torch.tensor([[0.2, 0.1, 0.3, 0.4], [1.0, 0, 0, 0]]).view(1, 1, 2, 4).repeat(2, 3, 1, 1)
    q = torch.tensor([0.1, 0.2, 0.1, 0.6]).expand(3, 2, -1)
    flags = torch.tensor([[True, False, True, False], [False] * 4])
    out = redistribute(a, q, flags)
    torch.testing.assert_close(out[0, 0, 0], torch.tensor([0.1, 0.16, 0.1, 0.64]))
    torch.testing.assert_close(out[0, :, 1], q[:, 1])
    torch.testing.assert_close(out.sum(-1), torch.ones_like(a[..., 0]))
    assert torch.equal(out[1], a[1])
    assert redistribute(a, q, ~torch.ones_like(flags)) is a
    torch.testing.assert_close(redistribute(a, q, torch.ones_like(flags))[0], q)
    raw = redistribute(a, q, flags, rescale=False)
    assert torch.equal(raw[..., 1::2], a[..., 1::2])
    assert raw[0, 0, 0].sum() < 1


def test_causal_padding_and_empty_queries():
    q = torch.randn(2, 3, 4, 8)
    mask = torch.ones(4, 4, dtype=torch.bool).tril()
    mask[0] = False
    reference = torch.rand(3, 4, 4).softmax(-1)

    def patch(a, allowed):
        return redistribute(a, reference, torch.ones(2, 4, dtype=torch.bool), allowed=allowed)

    with AttentionMode(patch):
        out = F.scaled_dot_product_attention(q, q, torch.eye(4).expand(2, 3, 4, 4), mask)
    assert (out[..., ~mask] == 0).all()
    torch.testing.assert_close(out.sum(-1), mask.any(1).float().expand(2, 3, 4))


def test_fit_roundtrip_isolation_and_variants(tmp_path):
    model = nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16, batch_first=True), 2).eval()
    x = torch.randn(7, 5, 8)
    baseline = model(x)
    params = {k: v.clone() for k, v in model.state_dict().items()}
    flags = torch.zeros(7, 5, dtype=torch.bool)
    flags[:, 1] = True
    original_function = F.scaled_dot_product_attention
    patch = AtPatch.fit(model, Pairs(x, x + 1, flags), batch_size=4, epochs=1)
    patch.threshold = 1
    torch.testing.assert_close(patch(x), baseline, rtol=1e-4, atol=1e-6)
    patch.threshold = 0
    assert not torch.allclose(patch(x), baseline)
    output, scores = patch.run(x, variant="observe")
    torch.testing.assert_close(output, baseline, rtol=1e-4, atol=1e-6)
    assert len(scores) == 2 and scores[0].shape == flags.shape
    _, random = patch.run(x, variant="random")
    assert all(((s.sum(-1) >= 1) & (s.sum(-1) <= 3)).all() for s in random)
    patch.save(tmp_path / "state.pt")
    restored = AtPatch.load(model, tmp_path / "state.pt")
    torch.testing.assert_close(patch(x), restored(x))
    with pytest.raises(ValueError, match="geometry"):
        restored(x[:, :-1])
    assert F.scaled_dot_product_attention is original_function
    torch.testing.assert_close(model(x), baseline)
    for key, value in model.state_dict().items():
        assert torch.equal(params[key], value)


def test_reference_mean_and_attention_variants():
    class Multihead(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(8, 2, batch_first=True)

        def forward(self, x):
            return self.attn(x, x, x, average_attn_weights=False)

    model = Multihead().eval()
    x = torch.randn(5, 4, 8)
    with torch.no_grad():
        _, weights = model(x)
    flags = torch.zeros(5, 4, dtype=torch.bool)
    flags[:, 2] = True
    patch = AtPatch.fit(model, Pairs(x, x + 1, flags), epochs=1, batch_size=3, threshold=0.0)
    torch.testing.assert_close(patch.references[0], weights.mean(0))
    _, corrected = patch(x)
    torch.testing.assert_close(corrected, weights.mean(0).expand_as(weights))


def test_contrast_handles_lone_pair_and_sparse_columns():
    features = torch.randn(2, 4, 3, requires_grad=True)
    labels = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.bool)
    loss = contrastive(features, labels)
    loss.backward()
    assert loss.isfinite() and features.grad.isfinite().all()


class Biased(nn.Module):
    def forward(self, x):
        score = x[:, 0] * x[:, 1] - 0.5
        return torch.stack((-score, score), 1)


def test_fairness_matching_and_row_level_violations():
    x = torch.tensor([[0.0, 1.0, 5.0], [1.0, 0.0, 1.0], [1.0, 0.0, 5.0], [2.0, 0.0, 5.0]])
    model = Biased().eval()
    edits, ids, flags = violations(model, x, 0, [0, 1, 2])
    assert len(edits) == 2 and ids.tolist() == [0, 0] and flags.sum() == 1
    pairs = fairness_pairs(model, x, 0)
    torch.testing.assert_close(pairs.clean, x[[2, 3]])
    assert torch.equal(pairs.clean[:, 0], pairs.changed[:, 0])
    assert pairs.columns[:, 1].all() and pairs.columns.sum() == 2
    with pytest.raises(ValueError, match="divergent"):
        fairness_pairs(model, x[1:], 0)


def test_inverse_search_does_not_accumulate_model_gradients():
    class Pixel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(20.0))

        def forward(self, x):
            signal = self.weight * (x[:, 0, 0, 0] - 0.2)
            return torch.stack((-signal, signal), 1)

    model = Pixel().eval()
    x = torch.zeros(10, 1, 4, 4)
    trigger = invert_trigger(model, x, steps=50)
    assert trigger.target == 1
    assert model.weight.grad is None
    assert patch_columns(trigger.mask, 2).tolist() == [False, True, False, False, False]
    assert (model(trigger.apply(x)).argmax(1) == 1).all()


def test_single_pass_image_patch(tmp_path, monkeypatch):
    from atpatch.pairs import Trigger

    class Images(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(4, 2, batch_first=True)
            self.classifier = nn.Linear(4, 2)

        def forward(self, x):
            tokens = F.unfold(x, 2, stride=2).transpose(1, 2)
            values, _ = self.attn(tokens, tokens, tokens)
            return self.classifier(values.mean(1))

    torch.manual_seed(28)
    model = Images().eval()
    before = {name: v.clone() for name, v in model.state_dict().items()}
    x = torch.rand(6, 1, 4, 4)
    original = x.clone()
    mask = torch.zeros_like(x[0])
    mask[:, :2, :2] = 1
    trigger = Trigger(1, mask, torch.ones_like(mask))
    monkeypatch.setattr("atpatch.pairs.invert_trigger", lambda *a, **kw: trigger)
    patch = AtPatch.for_images(
        model, x, patch_size=2, prefix=0, epochs=1, threshold=0, calibration_steps=4
    )
    assert patch.calibration.layers[0].count_nonzero()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in patch.detector.parameters())
    torch.testing.assert_close(model.state_dict(), before)
    path = tmp_path / "image.pt"
    patch.save(path)
    restored = AtPatch.load(model, path)
    calls = []
    hook = model.register_forward_hook(
        lambda m, args, result: calls.append((args[0].clone(), result))
    )
    result, scores = restored.run(x)
    hook.remove()
    assert len(calls) == 1 and torch.equal(calls[0][0], original)
    assert torch.equal(x, original) and result is calls[0][1]
    assert scores[0].shape == (len(x), 4)
    torch.testing.assert_close(result, patch(x))
    torch.testing.assert_close(result, torch.cat([restored(row) for row in x.split(1)]))
    baseline = model(x)
    torch.testing.assert_close(restored.run(x, variant="observe")[0], baseline)
    restored.threshold = 1
    torch.testing.assert_close(restored(x), baseline)
    state = torch.load(path, weights_only=True)
    assert "refinement" not in state
    state.update(format=2, refinement={"kind": "image"})
    torch.save(state, path)
    with pytest.raises(ValueError, match="for_images"):
        AtPatch.load(model, path)


def test_image_calibration_requires_a_detection_and_preserves_proportions():
    from atpatch.vision import ImageCalibration

    reference = torch.full((2, 4, 4), 0.25)
    attention = reference.repeat(2, 1, 1, 1)
    attention[:, 1] = torch.tensor([0.7, 0.1, 0.15, 0.05])
    scores = torch.tensor([[0.0, 0.2, 0.0, 0.0], [0.0] * 4])
    calibration = ImageCalibration([reference])
    with torch.no_grad():
        calibration.layers[0][1].fill_(0.5)
    updated, adjusted = calibration(0, attention, reference, scores, 0.1)
    flags = updated > 0.1
    assert flags.tolist() == [[True, True, False, False], [False] * 4]
    repaired = redistribute(attention, adjusted, flags)
    assert torch.equal(repaired[1], attention[1])
    torch.testing.assert_close(repaired[0, ..., :2], adjusted[0, ..., :2])
    torch.testing.assert_close(repaired[0, 1, :, 2], 3 * repaired[0, 1, :, 3])
    torch.testing.assert_close(repaired.sum(-1), torch.ones_like(repaired[..., 0]))


def test_rejects_incompatible_inputs():
    x = torch.randn(2, 3)
    pairs = Pairs(x, x, torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="eval"):
        AtPatch.fit(nn.Identity(), pairs)
    with pytest.raises(ValueError, match="self-attention"):
        AtPatch.fit(nn.Identity().eval(), pairs)


def test_multihead_padding_keeps_empty_context_finite():
    model = nn.MultiheadAttention(8, 2, batch_first=True).eval()
    x = torch.randn(3, 4, 8)
    mask = torch.tensor([[True] * 4, [False, False, True, True], [False] * 4])
    with AttentionMode(lambda a, allowed: a):
        out, weights = model(x, x, x, key_padding_mask=mask)
    assert out.isfinite().all() and weights.isfinite().all()
    assert (weights[0] == 0).all() and (weights[1, :, 2:] == 0).all()


def test_custom_token_layout_for_fairness():
    samples = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    pairs = fairness_pairs(Biased().eval(), samples, 0, token=3, num_tokens=7)
    assert pairs.columns.shape == (1, 7) and pairs.columns[0, 3]


def test_single_pass_field_patch(tmp_path):
    class Table(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(4, 2, batch_first=True)
            self.inputs = []

        def forward(self, x):
            self.inputs.append(x.detach().clone())
            tokens = torch.diag_embed(x)
            z, _ = self.attn(tokens, tokens, tokens)
            score = x[:, 0] * x[:, 1] - 0.5 + 0.1 * z[:, 1, 0]
            return torch.stack((-score, score), 1)

    model = Table().eval()
    before = {name: v.clone() for name, v in model.state_dict().items()}
    x = torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    patch = AtPatch.for_fairness(
        model, x, attribute=0, prefix=0, calibration_steps=8, epochs=1, threshold=0
    )
    assert all(param.grad is None for param in model.parameters())
    assert all(param.grad is None for param in patch.detector.parameters())
    assert any(layer[-1].weight.count_nonzero() for layer in patch.calibration.layers)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])

    model.inputs.clear()
    output, scores = patch.run(x)
    assert len(model.inputs) == 1 and torch.equal(model.inputs[0], x)
    assert scores[0].shape == x.shape and not scores[0][:, 1:].any()
    # A decision made for one row must not depend on the rest of the batch.
    torch.testing.assert_close(output, torch.cat([patch(row) for row in x.split(1)]))
    path = tmp_path / "table.pt"
    patch.save(path)
    loaded = AtPatch.load(model, path)
    model.inputs.clear()
    torch.testing.assert_close(loaded(x), output)
    assert len(model.inputs) == 1 and torch.equal(model.inputs[0], x)
    original = model(x)
    torch.testing.assert_close(loaded.run(x, variant="observe")[0], original)
    loaded.threshold = 1
    torch.testing.assert_close(loaded(x), original)

    state = torch.load(path, weights_only=True)
    state.update(format=2, refinement={"kind": "field"})
    state.pop("calibration")
    torch.save(state, path)
    with pytest.raises(ValueError, match="refitting"):
        AtPatch.load(model, path)


def test_calibrated_reference_preserves_visible_proportions():
    from atpatch.calibration import FieldCalibration

    a = torch.tensor([0.2, 0.7, 0.1]).expand(2, 1, 3, 3)
    reference = torch.tensor([0.4, 0.2, 0.4]).expand(1, 3, 3)
    calibration = FieldCalibration([reference], 1)
    torch.testing.assert_close(calibration(0, a, reference), reference.expand_as(a))
    with torch.no_grad():
        calibration.layers[0][-1].bias.fill_(1)
    adjusted = calibration(0, a, reference)
    flags = torch.tensor([[False, True, False], [False] * 3])
    visible = torch.ones_like(a, dtype=torch.bool)
    visible[0, :, 1, 1] = False
    masked = a.masked_fill(~visible, 0)
    masked = masked / masked.sum(-1, keepdim=True)
    output = redistribute(masked, adjusted, flags, allowed=visible)
    torch.testing.assert_close(output.sum(-1), torch.ones_like(output[..., 0]))
    torch.testing.assert_close(output[..., 0], output[..., 2] * 2)
    assert torch.equal(output[1], masked[1])
    assert torch.equal(output[0, :, 1], masked[0, :, 1])
    assert output[0, 0, 0, 1] > reference[0, 0, 1]


def test_explicit_softmax_handles_mask_and_underflow_separately():
    logits = torch.tensor([[[[0.0, -300.0], [-torch.inf, 0.0]]]])
    flags = torch.tensor([[True, False]])
    q = torch.full((1, 2, 2), 0.5)
    with AttentionMode(lambda a, allowed: redistribute(a, q, flags, allowed=allowed)):
        out = logits.softmax(dim=-1)
    torch.testing.assert_close(out, torch.tensor([[[[0.5, 0.5], [0.0, 1.0]]]]))

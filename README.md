<p align="center">
  <img src="src/logo.svg" width="360" alt="AtPatch">
</p>

<p align="center">
  <strong>Detect and repair over-attention in PyTorch Transformers.</strong>
</p>

<p align="center">
  <a href="https://conf.researchr.org/details/icse-2026/icse-2026-research-track/42/AtPatch-Debugging-Transformers-via-Hot-Fixing-Over-Attention"><img alt="ICSE 2026" src="https://img.shields.io/badge/ICSE-2026-345EE3?labelColor=19253f&amp;style=for-the-badge"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-286aa5?logo=python&amp;logoColor=white&amp;labelColor=19253f&amp;style=for-the-badge"></a>
  <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch 2.5+" src="https://img.shields.io/badge/PyTorch-2.5%2B-d94725?logo=pytorch&amp;logoColor=white&amp;labelColor=19253f&amp;style=for-the-badge"></a>
  <a href="LICENSE"><img alt="MITNC-1.0 license" src="https://img.shields.io/badge/License-MITNC--1.0-087E73?labelColor=19253f&amp;style=for-the-badge"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &emsp;
  <a href="#usage">Usage</a> &emsp;
  <a href="#how-it-works">How&nbsp;it&nbsp;works</a> &emsp;
  <a href="#experiments">Experiments</a> &emsp;
  <a href="#citation">Citation</a>
</p>

**AtPatch** detects when a Transformer gives excessive attention to tokens such as an image trigger or a protected field. It redistributes attention during inference while keeping the model weights fixed.

## Quickstart

Use Python 3.10+ and PyTorch 2.5+. Try the [CPU example](examples/quickstart.py) with a two-layer Transformer and generated inputs.

```bash
git clone https://github.com/SSCT-Lab/AtPatch.git
cd AtPatch
python -m pip install -e .
python examples/quickstart.py
```

The example fits a detector, runs a patched forward pass and prints `Output shape (2, 8, 16)` followed by the keys flagged in each layer. It runs offline after installation and writes no files.

## Usage

Move your trained model to its inference device, call `eval()` and set aside debugging examples. Fit a patch once, then call `patch(batch)` for repaired predictions. Call `model(batch)` to bypass the patch.

| Available inputs | Entry point |
| --- | --- |
| Clean images and a suspected backdoor | [`AtPatch.for_images`](#images) |
| Tabular data and a protected field | [`AtPatch.for_fairness`](#tabular-data) |
| Clean and changed inputs with known token positions | [`AtPatch.fit`](#paired-inputs) |

### Images

This example assumes a classifier with non-overlapping 16 × 16 patches and one leading class token.

```python
from atpatch import AtPatch

patch = AtPatch.for_images(model.eval(), clean_images, patch_size=16, prefix=1)
logits = patch(images)
```

Pass floating-point images in `[0, 1]` with shape `[batch, channels, height, width]`. Keep normalization inside the model. If you know the target class, pass `target=class_id` to limit the trigger search.

### Tabular data

For a classifier with one token per field and one leading class token, select a field by its zero-based index. Here the third field takes two encoded values.

```python
from atpatch import AtPatch

patch = AtPatch.for_fairness(model.eval(), debug_rows, attribute=2, values=[0, 1])
logits = patch(rows)
```

Set `values` to the allowed values of the protected field. Use `prefix=0` if there is no class token. For custom layouts, specify `token` and `num_tokens`.

### Paired inputs

Use this interface for custom token layouts, overlapping image patches or any task where you can label the affected keys yourself.

```python
from atpatch import AtPatch, Pairs

pairs = Pairs(clean=clean, changed=changed, columns=columns)
patch = AtPatch.fit(model.eval(), pairs, threshold=0.1)
output = patch(batch)
```

Align `clean` and `changed` by row. Mark affected keys in a boolean `columns` tensor of shape `[pairs, tokens]`, accounting for special tokens. If token counts vary by layer, pass a list of masks in forward order.

### Inspect and reuse a patch

```python
patch.save("patch.pt")
restored = AtPatch.load(model.eval(), "patch.pt")

output = restored(batch)
original_output, scores = restored.run(batch, variant="observe")
flagged = [score > restored.threshold for score in scores]
```

Observation mode returns the original output and one `[batch, keys]` score tensor per layer. Use `restored.run(batch)` for the repaired output and the corresponding scores.

Reuse the patch with the same model weights, preprocessing, tokenization and sequence length. Refit if any of these change.

## How it works

Each column of a self-attention map shows how much attention one token receives.

1. **Build a debugging set.** Pair clean examples with inputs affected by a trigger or a change to a protected field. Mark the affected columns.
2. **Detect over-attention.** Train a detector on the paired attention maps using contrastive learning. Estimate a reference map for each layer and head from clean examples.
3. **Redistribute attention.** At inference time, replace flagged columns with reference values and rescale the remaining columns proportionally. Maps with no flags pass through unchanged.

<p align="center">
  <img src="src/attention.svg" width="760" alt="Example of attention repair. The flagged second column takes its clean reference values. Each row still sums to one, and keys 1 and 3 keep their original ratio.">
</p>

In the second row, the reference lowers key 2 from **0.70** to **0.10**. Keys 1 and 3 split the remaining **0.90** in their original 2:1 ratio, receiving **0.60** and **0.30**.

<details>
<summary><strong>PyTorch compatibility and memory use</strong></summary>

- Use eager PyTorch with batched `nn.MultiheadAttention`, `nn.TransformerEncoder`, dense `scaled_dot_product_attention` or explicit last-axis softmax on square `[batch, heads, tokens, tokens]` attention maps. Interception is thread-local and scoped to each forward pass.
- Fitting calls `model(batch)` with one tensor. For multiple inputs, wrap your model in an `nn.Module` that unpacks the batch. The image and tabular helpers expect class logits. Use fixed-length padding for text.
- Set attention dropout to zero at inference. Cached decoding, grouped-query attention, cross-attention, packed windows, compiled graphs and third-party fused attention kernels are unsupported. Explicit square softmax operations must correspond to attention maps.
- Materializing attention maps uses memory quadratic in sequence length and can introduce small floating-point differences from fused kernels.

</details>

## Experiments

Preview the evaluation plan for clean accuracy, attack success rate (ASR) and individual unfairness (UF).

```bash
python -m pip install -e '.[experiments]'
python -m experiments.rq1 --main-only --plan
```

The plan lists jobs without downloading data or training models. See the [experiment guide](experiments/README.md) for commands, datasets and reports.

<details>
<summary><strong>Run the test suite</strong></summary>

```bash
python -m pip install -e '.[experiments,test]'
python -m pytest -q
```

The tests use generated inputs and require no datasets or pretrained weights.

</details>

## Citation

If you use AtPatch in your research, please cite [AtPatch at ICSE 2026](https://conf.researchr.org/details/icse-2026/icse-2026-research-track/42/AtPatch-Debugging-Transformers-via-Hot-Fixing-Over-Attention).

```bibtex
@inproceedings{weng2026atpatch,
  title={AtPatch: Debugging Transformers via Hot-Fixing Over-Attention},
  author={Weng, Shihao and Feng, Yang and Li, Jincheng and Yin, Yining and Xie, Xiaofei and Liu, Jia},
  booktitle={Proceedings of the 2026 IEEE/ACM 48th International Conference on Software Engineering},
  pages={2811--2823},
  year={2026}
}
```

## License

AtPatch is distributed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). The license permits commercial use and redistribution under its terms. It excludes Anthropic and the other parties defined in Section 2.

> **Maintainer’s note**
>
> I support open research. I chose this license because I oppose [Anthropic’s decision to block LLM pretraining research on its next public Opus model](https://www.anthropic.com/news/expanding-safeguards-ai-research) while exempting its internal research models.

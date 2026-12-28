# Experiments

Run from the repository root. The scripts download missing datasets to `data/` and save checkpoints and reports under `runs/`.

```bash
python -m pip install -e '.[experiments]'
python -m experiments.rq1 --main-only --cases census-age --resume
```

See `runs/rq1-main/summary.csv` for accuracy and individual unfairness with and without AtPatch. Omit `--cases census-age` to run all 16 cases.

## Run each experiment

| Experiment | Command | Main output |
| --- | --- | --- |
| RQ1 · Effectiveness and runtime | `python -m experiments.rq1 --resume` | `rq1/summary.csv`, `rq1/efficiency.csv` |
| RQ2 · Detection and localization | `python -m experiments.rq2` | `rq2/summary.csv`, `rq2/precision-recall.pdf` |
| RQ3 · Ablations | `python -m experiments.rq3` | `rq3/ablation.pdf` |

Add `--plan` to preview cases, methods and seeds. Use `--device cpu` for CPU execution, `--data` for local datasets and `--output` to change the output directory.

## Cases

| Dataset | Classifier | RQ1 cases | RQ2 and RQ3 |
| --- | --- | --- | --- |
| MNIST | ViT | `mnist-badnets`, `mnist-trojan`, `mnist-hidden` | `mnist-hidden` |
| Fashion-MNIST | Swin | `fashion-badnets`, `fashion-trojan`, `fashion-hidden` | `fashion-trojan` |
| CIFAR-10 | T2T-ViT | `cifar10-badnets`, `cifar10-trojan`, `cifar10-hidden` | `cifar10-badnets` |
| Census | TabTransformer | `census-race`, `census-gender`, `census-age` | `census-age` |
| COMPAS | TaBERT | `compas-race`, `compas-gender` | `compas-race` |
| Bank | FTTransformer | `bank-age`, `bank-edu` | `bank-edu` |

## Classification and fairness

**Images.** Accuracy uses clean test images. Attack success rate (ASR) measures how often the classifier predicts the target class on 1,000 triggered images from other classes.

**Tables.** The [data loader](data.py) groups rows by non-protected features and holds out 20% of groups on Census and Bank and 30% on COMPAS. It splits these groups evenly between accuracy tests and the donor pool for fairness tests.

**Individual unfairness (UF).** The loader combines feature blocks from donor pairs to build a synthetic table the same size as the source. Its rows are distinct and contain new combinations of non-protected features. UF is the fraction of rows whose predicted class changes for at least one alternative value of the protected field.

## Detection and localization

RQ2 runs once per case with equal numbers of affected and clean inputs. For tables, each selected violation contributes one class-changing edit paired with a stable control.

Each backbone block contributes one attention map per input. This gives six maps for T2T-ViT (excluding tokenizer attention) and three for each other model.

- **Detection** uses the highest column score in each map for the precision–recall curve and average precision (AP). Dots mark `detection_precision` and `detection_recall` at the configured threshold.
- **Localization** requires an exact match between flagged and affected columns for a true positive. The summary reports `precision`, `recall` and `f1`.

## Runs and reports

Runs in the same output directory share models, data splits and a starting seed saved in `seed.txt`. Set `--seed` or let the first run choose one at random.

For RQ1 and RQ3, `--repeats N` runs N paired trials. See the [schedule](protocol.py) for defaults, `runs.csv` for trial scores and seeds, and `summary.csv` for results by case and method.

## Additional commands

```bash
python -m experiments.rq1 --main-only --validation
python -m experiments.uf --cases census-age compas-race bank-edu
python -m experiments.audit runs/uf/runs.csv
python -m experiments.diagnostics threshold
python -m experiments.diagnostics contribution
python -m experiments.diagnostics transfer
python -m experiments.imdb
```

Keep `runs/cache/` and `*-sources.json` private. They can contain debugging examples or source row IDs. Each manifest lists the donor pairs and the per-field total variation distance (`marginal_tv`) between donors and synthetic inputs.

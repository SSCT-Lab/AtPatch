# Experiments

Run from the repository root. The first run downloads missing datasets to `data/` and saves checkpoints and reports under `runs/`.

```bash
python -m pip install -e '.[experiments]'
python -m experiments.rq1 --main-only --cases census-age --resume
```

This example compares the original classifier and AtPatch. Remove `--cases census-age` to run all 16 cases. Results go to `runs/rq1-main/summary.csv`.

## Run each experiment

| Experiment | Command | Main output |
| --- | --- | --- |
| RQ1 · Effectiveness and runtime | `python -m experiments.rq1 --resume` | `rq1/summary.csv`, `rq1/efficiency.csv` |
| RQ2 · Over-attention localization | `python -m experiments.rq2` | `rq2/precision-recall.pdf` |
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

## Evaluation

- **Images.** Accuracy uses the clean test set. Attack success rate (ASR) measures how often the classifier predicts the target class on 1,000 triggered images from other classes.
- **Tables.** The [loader](data.py) groups rows by non-protected features and reserves 20% of groups for evaluation on Census and Bank, 30% on COMPAS. It divides these groups evenly between accuracy and individual unfairness (UF). UF is the fraction of fairness rows whose predicted class changes for at least one alternative value of the protected field.
- **Localization.** RQ2 samples equal numbers of affected and clean inputs, with at most one edit per violating row. Each input contributes one map per layer. A detection is correct when the flagged columns match the affected columns exactly.

The [run schedule](protocol.py) starts at seed 42. Paired trials vary the classifier and repair seeds together. Repair repeats keep the classifier and data fixed. Use `--repeats N` to run N paired trials. Each report directory contains per-trial scores in `runs.csv` and per-case averages in `summary.csv`.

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

Keep `runs/cache/` and `*-sources.json` private. They can contain debugging examples or source row IDs.

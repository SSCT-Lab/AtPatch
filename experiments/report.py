"""Per-run provenance, macro averages and reproducible plots."""

import csv
from collections import defaultdict
from math import ceil, floor
from statistics import mean, stdev

import torch


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, keys, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for key, group in groups.items():
        summary = dict(zip(keys, key), n=len(group))
        for col in columns:
            values = [row[col] for row in group if col in row]
            if values:
                summary[col] = mean(values)
                if len(values) > 1:
                    summary[col + "_sd"] = stdev(values)
        out.append(summary)
    return out


def report(folder, rq, rows, curves):
    write_csv(folder / "runs.csv", rows)
    columns = [
        "accuracy",
        "asr",
        "uf",
        "clean_accuracy",
        "original_accuracy",
        "original_asr",
        "original_uf",
        "precision",
        "recall",
        "f1",
        "fpr",
        "fnr",
        "ap",
        "interpolated_ap",
    ]
    timing = sorted({k for row in rows for k in row if k.endswith(("_s", "_ms"))})
    summary = aggregate(rows, ("case", "method"), columns + timing)
    for row in summary:
        if row.get("original_accuracy"):
            row["relative_accuracy_change"] = row["accuracy"] / row["original_accuracy"] - 1
    write_csv(folder / "summary.csv", summary)
    if rq == 1:
        from .models import MODELS

        # Several attack and attribute cases share a single clean checkpoint.
        models = {}
        for row in rows:
            dataset = row["case"].split("-")[0]
            models[dataset, row["seed"]] = dict(
                dataset=dataset,
                model=MODELS[dataset].__name__,
                seed=row["seed"],
                accuracy=row["clean_accuracy"],
                n_test=row["n_test"],
            )
        write_csv(folder / "models.csv", list(models.values()))
        write_csv(
            folder / "model-averages.csv",
            aggregate(models.values(), ("dataset", "model"), ("accuracy", "n_test")),
        )
        for row in summary:
            row["metric"] = "asr" if "asr" in row else "uf"
        macro = aggregate(summary, ("metric", "method"), columns + timing)
        for row in macro:
            if row.get("original_accuracy"):
                row["relative_accuracy_change"] = row["accuracy"] / row["original_accuracy"] - 1
        write_csv(folder / "averages.csv", macro)
        if not timing:
            return
        efficiency = aggregate(summary, ("method",), timing)
        for cifar, label in [(False, "idnn-excluding-cifar10"), (True, "idnn-cifar10")]:
            group = [
                row
                for row in summary
                if row["method"] == "idnn" and row["case"].startswith("cifar10-") == cifar
            ]
            if group:
                extra = aggregate(group, ("method",), timing)[0]
                extra["method"] = label
                efficiency.append(extra)
        write_csv(folder / "efficiency.csv", efficiency)
    elif rq == 2:
        plot_pr(folder, curves)
    else:
        plot_ablation(folder, summary)


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def case_label(case):
    dataset, task = case.split("-")
    dataset = {"bank": "Bank", "census": "Census", "cifar10": "CIFAR-10"}.get(
        dataset, dataset.upper()
    )
    return f"{dataset}-{'BadNets' if task == 'badnets' else task.capitalize()}"


def mean_curve(runs):
    """Average step functions at common thresholds, preserving exact score ties."""
    grids = [torch.tensor(run["threshold"], dtype=torch.float64) for run in runs]
    thresholds = torch.cat(grids).unique(sorted=True)
    values = torch.zeros(2, len(thresholds), dtype=torch.float64)
    for grid, run in zip(grids, runs):
        ids = torch.searchsorted(grid, thresholds, right=True) - 1
        points = torch.tensor([run["recall"], run["precision"]], dtype=torch.float64)
        values += points[:, ids]
    recall, precision = values / len(runs)
    return dict(threshold=thresholds.tolist(), precision=precision.tolist(), recall=recall.tolist())


def plot_pr(folder, curves):
    from .protocol import IMAGES, THRESHOLD

    plt = pyplot()
    groups = [
        [name for name in curves if (name.split("-")[0] in IMAGES) == vision]
        for vision in (True, False)
    ]
    groups = [names for names in groups if names]
    fig, axes = plt.subplots(1, len(groups), squeeze=False, figsize=(6 * len(groups), 4.5))
    for ax, names in zip(axes[0], groups):
        zoom = ax.inset_axes([0.15, 0.45, 0.42, 0.35])
        for i, name in enumerate(names):
            runs = curves[name]
            ap = mean(run["ap"] for run in runs)
            curve = mean_curve(runs)
            write_csv(
                folder / f"{name}-mean-pr.csv",
                [dict(zip(curve, values)) for values in zip(*curve.values())],
            )
            operating = [mean(point) for point in zip(*(r["operating"] for r in runs))]
            for target in (ax, zoom):
                target.plot(
                    curve["recall"],
                    curve["precision"],
                    color=f"C{i}",
                    linestyle=("-", "--", ":")[i % 3],
                    label=f"{case_label(name)} (AP={ap:.3f})",
                )
                target.scatter(*operating, color=f"C{i}", s=22, zorder=3)
        zoom.set(xlim=(0.95, 1.002), ylim=(0.9, 1.004))
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower left", fontsize=9, title=f"Dots mark τ = {THRESHOLD}")
    fig.tight_layout()
    fig.savefig(folder / "precision-recall.pdf")
    plt.close(fig)


def plot_ablation(folder, rows):
    from .protocol import FOCUS

    labels = {"atpatch": "AtPatch", "random": "w/o Det.", "overwrite": "w/o Rec."}
    limits = dict(zip(FOCUS, [(95, 100), (80, 100), (75, 100), (75, 10), (60, 5), (75, 4)]))
    plt = pyplot()
    cases = list(dict.fromkeys(r["case"] for r in rows))
    fig, axes = plt.subplots(1, len(cases), squeeze=False, figsize=(3.5 * len(cases), 4))
    for case, ax in zip(cases, axes[0]):
        group = [r for r in rows if r["case"] == case]
        metric = "asr" if "asr" in group[0] else "uf"
        x = torch.arange(len(group)).numpy()
        right = ax.twinx()
        accuracy = [100 * r["accuracy"] for r in group]
        defects = [100 * r[metric] for r in group]
        bars = dict(width=0.34, edgecolor="black", linewidth=0.8)
        left_bars = ax.bar(x - 0.17, accuracy, color="#b8dbf6", **bars)
        right_bars = right.bar(x + 0.17, defects, color="#f5c4d0", **bars)
        ax.set_xticks(x, [labels[r["method"]] for r in group])
        ax.set_title(case_label(case))
        low, high = limits[case]
        ax.set_ylim(max(0, min(low, floor(min(accuracy)) - 1)), 100)
        right.set_ylim(0, max(high, ceil(max(defects))))
        ax.set_ylabel("Acc (%)")
        right.set_ylabel(f"{metric.upper()} (%)")
        ax.legend(
            [left_bars, right_bars],
            ["Acc", metric.upper()],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.08),
            ncol=2,
        )
    fig.tight_layout()
    fig.savefig(folder / "ablation.pdf")
    plt.close(fig)

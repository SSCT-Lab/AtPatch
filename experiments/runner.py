"""Run experiments with shared datasets, classifiers, debugging pairs and detectors."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from secrets import randbits

import torch
from filelock import FileLock

from .baselines import repair
from .fairness import survey
from .metrics import classify, latency, map_scores, precision_recall
from .prepare import environment, prepare
from .protocol import ALL, DETECTOR, FOCUS, THRESHOLD, assign_seeds, schedule, trial_seeds
from .report import report, write_csv
from .training import accuracy, fit_victim


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, help="Set the starting seed for this output directory")
    parser.add_argument(
        "--plan", action="store_true", help="Preview the schedule without starting a run"
    )
    return parser


def experiment_seed(args):
    """Share a starting seed across commands and parallel workers."""
    path = args.output / "seed.txt"
    if args.plan:
        if args.seed is not None or not path.exists():
            return args.seed
        return int(path.read_text())

    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        seed = args.seed
        if seed is None:
            if path.exists():
                return int(path.read_text())
            seed = randbits(32)
        temp = path.with_suffix(".txt.tmp")
        temp.write_text(f"{seed}\n")
        temp.replace(path)
        return seed


def seed_labels(seed, count):
    if seed is None:
        return [f"auto[{i + 1}]" for i in range(count)]
    return trial_seeds(seed, count)


def print_plan(specs, seed):
    labels = seed_labels(seed, 1 + max(s.repair_index for s in specs))
    for spec in specs:
        print(
            spec.case,
            f"victim={labels[spec.victim_index]}",
            f"repair={labels[spec.repair_index]}",
            *spec.methods,
        )


def run_method(ctx, rq, method, folder, curves, *, main_only=False, reference=None):
    if method == "original":
        model = ctx.model
        times = {}
    elif method in ("atpatch", "random", "overwrite"):
        patch, times = ctx.patch()
        if rq == 2:
            scores = map_scores(ctx, patch, reference=reference)
            metrics = scores.localization(THRESHOLD)
            detection, curve = precision_recall(scores.positive, scores.negative, THRESHOLD)
            metrics.update(
                n_positive_maps=len(scores.positive), n_negative_maps=len(scores.negative)
            )
            if reference is not None:
                matched, _ = reference.matched(ctx.seed)
                metrics.update(n_matched=len(matched))
            write_csv(
                folder / f"{ctx.name}-{ctx.seed}-{ctx.repair_seed}-pr.csv",
                [dict(zip(curve, values)) for values in zip(*curve.values())],
            )
            curves[ctx.name] = dict(
                **curve,
                ap=detection["ap"],
                operating=(detection["detection_recall"], detection["detection_precision"]),
            )
            return dict(**metrics, **detection, threshold=THRESHOLD)
        if main_only:
            return classify(ctx, patch)
        if rq == 1:
            times.update(latency(ctx, patch, reference=reference))
        variant = "full" if method == "atpatch" else method

        def model(x):
            return patch.run(x, variant=variant)[0]
    else:
        model, times = repair(ctx, method)
    if times and rq == 1:
        times["offline_s"] = sum(v for k, v in times.items() if k.endswith("_s"))
    return dict(**classify(ctx, model, reference=reference), **times)


def original_scores(ctx, *, validation=False, reference=None):
    original = {
        "original_" + k: v
        for k, v in classify(ctx, ctx.model, reference=reference).items()
        if k in ("accuracy", "asr", "uf", "violations")
    }
    if ctx.trigger:
        clean = fit_victim(
            ctx.name.split("-")[0], ctx.data, ctx.device, ctx.folder.parent / "clean.pt"
        )
        original["clean_accuracy"] = accuracy(clean, ctx.data.test, ctx.device)
        # Record whether the attack exceeds the ASR threshold on the selected split.
        split = "validation" if validation else "test"
        original[f"{split}_asr_above_95"] = original["original_asr"] > 0.95
        if original["original_asr"] <= 0.95:
            print(f"Warning: {ctx.name} held-out ASR does not exceed 95%", flush=True)
    else:
        original["clean_accuracy"] = original["original_accuracy"]
    return original


def main(rq):
    parser = options()
    available = ALL if rq == 1 else FOCUS
    parser.add_argument("--cases", nargs="+", choices=available, default=available)
    parser.add_argument("--methods", nargs="+", help="Run just these comparisons")
    parser.add_argument(
        "--repeats",
        type=int,
        help="One trial per case" if rq == 2 else "Override per-comparison run counts",
    )
    if rq == 1:
        parser.add_argument(
            "--resume", action="store_true", help="Reuse completed method evaluations"
        )
        parser.add_argument(
            "--main-only",
            action="store_true",
            help="Evaluate AtPatch accuracy, ASR and UF without comparisons or timing runs",
        )
        parser.add_argument(
            "--validation", action="store_true", help="Use the development split for scoring"
        )
    parser.add_argument(
        "--report-dir", type=Path, help="Write reports here, sharing the output cache"
    )
    parser.add_argument("--trial-index", type=int, help="Run one zero-based trial from the plan")
    args = parser.parse_args()
    validation = rq == 1 and args.validation
    main_only = rq == 1 and args.main_only
    if main_only:
        if args.methods and args.methods != ["atpatch"]:
            parser.error("--main-only selects atpatch exclusively")
        args.methods = ["atpatch"]
    if args.repeats is not None and args.repeats < 1:
        parser.error("repeats must be positive")
    try:
        specs = schedule(rq, args.cases, args.methods, args.repeats)
    except ValueError as error:
        parser.error(str(error))
    if not specs or (args.methods and set(args.methods) - {m for s in specs for m in s.methods}):
        parser.error("No matching method for these cases")
    if args.trial_index is not None:
        if not 0 <= args.trial_index < len(specs):
            parser.error(f"trial index must be between 0 and {len(specs) - 1}")
        specs = [specs[args.trial_index]]
    args.seed = experiment_seed(args)
    if args.plan:
        print_plan(specs, args.seed)
        return
    jobs = list(assign_seeds(specs, args.seed))

    tag = f"rq{rq}" + ("-main" if main_only else "") + ("-validation" if validation else "")
    folder = args.report_dir or args.output / tag
    if args.trial_index is not None:
        folder = folder / f"trial-{args.trial_index}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        arguments=vars(args),
        jobs=[asdict(job) for job in jobs],
        detector=DETECTOR,
        threshold=THRESHOLD,
        **environment(torch.device(args.device)),
    )
    (folder / "plan.json").write_text(json.dumps(manifest, default=str, indent=2))
    rows, curves = [], {}
    ctx = None
    for job in jobs:
        name, seed = job.case, job.victim_seed
        if ctx is None or (name, seed) != (ctx.name, ctx.seed):
            ctx = None
            print(f"Preparing {name} seed {seed}", flush=True)
            ctx = prepare(name, seed, args)
            original = {}
            if validation:
                dev = ctx.data.validation
                ctx.data = replace(
                    ctx.data,
                    test=dev,
                    fairness=dev.x if ctx.trigger is None else None,
                    partition=None,
                )
            reference = None
            if ctx.trigger is None:
                reference = survey(ctx, ctx.model)
                if not validation:
                    original.update(reference.save(ctx, folder))
                if rq == 2:
                    counts = reference.metrics()
                    original.update(
                        original_uf=counts["uf"],
                        original_violations=counts["violations"],
                        n_uf=counts["n_uf"],
                    )
            if rq == 1:
                original.update(original_scores(ctx, validation=validation, reference=reference))
        ctx = replace(ctx, repair_seed=job.repair_seed)
        for method in job.methods:
            print(f"Running {method}", flush=True)
            torch.manual_seed(job.repair_seed + 4)
            checkpoint = ctx.trial_folder / f"{tag}-{method}.json"
            if rq == 1 and args.resume and checkpoint.exists():
                metrics = json.loads(checkpoint.read_text())
            else:
                metrics = run_method(
                    ctx, rq, method, folder, curves, main_only=main_only, reference=reference
                )
                if rq == 1:
                    temp = checkpoint.with_suffix(".tmp")
                    temp.write_text(json.dumps(metrics))
                    temp.replace(checkpoint)
            row = dict(
                case=name,
                seed=seed,
                repair_seed=job.repair_seed,
                method=method,
                cache=str(ctx.trial_folder),
                **original,
                **metrics,
            )
            print(json.dumps(row), flush=True)
            rows.append(row)
            write_csv(folder / "runs.csv", rows)
    report(folder, rq, rows, curves)
    print(f"Reports written to {folder}")

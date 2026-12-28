"""Measure individual unfairness for the original and patched classifiers."""

from dataclasses import replace
import json

from .fairness import survey
from .prepare import prepare
from .protocol import ALL, FIELDS, assign_seeds, schedule
from .report import aggregate, write_csv
from .runner import experiment_seed, options, print_plan


def main():
    parser = options()
    cases = [case for case in ALL if case.split("-")[0] in FIELDS]
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("repeats must be positive")
    args.seed = experiment_seed(args)
    specs = schedule(1, args.cases, ["atpatch"], args.repeats)
    if args.plan:
        print_plan(specs, args.seed)
        return
    folder = args.output / "uf"
    rows = []
    ctx = None
    for job in assign_seeds(specs, args.seed):
        case, seed = job.case, job.victim_seed
        if ctx is None or (ctx.name, ctx.seed) != (case, seed):
            folder.mkdir(parents=True, exist_ok=True)
            ctx = prepare(case, seed, args)
            reference = survey(ctx, ctx.model)
            counts = reference.metrics()
            sources = reference.save(ctx, folder)
        ctx = replace(ctx, repair_seed=job.repair_seed)
        patch, _ = ctx.patch()
        row = dict(
            case=case,
            seed=seed,
            repair_seed=job.repair_seed,
            cache=str(ctx.trial_folder),
            original_uf=counts["uf"],
            original_violations=counts["violations"],
            **sources,
            **survey(ctx, patch).metrics(),
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
        write_csv(folder / "runs.csv", rows)
    if rows:
        write_csv(folder / "summary.csv", aggregate(rows, ("case",), ("original_uf", "uf")))


if __name__ == "__main__":
    main()

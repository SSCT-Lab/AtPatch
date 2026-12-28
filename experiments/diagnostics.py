"""Token contribution, MNIST threshold validation and cross-domain detector transfer."""

import json

import torch

from atpatch import AtPatch
from atpatch.attention import AttentionMode

from .metrics import classify, map_scores
from .protocol import ATTACKS, THRESHOLD, trial_seeds
from .prepare import prepare
from .runner import experiment_seed, options, seed_labels
from .training import attacked_test


@torch.no_grad()
def contribution(ctx):
    images = attacked_test(ctx.data.test, ctx.trigger, ctx.seed).to(ctx.device)
    success = torch.cat([ctx.model(x).argmax(1) for x in images.split(128)]) == ctx.trigger.target
    x = images[success][:100]
    if len(x) < 100:
        raise ValueError("Need 100 successful attacks")
    weights = []

    def observe(a, allowed):
        weights.append(a.mean((0, 1, 2)).cpu().tolist())
        return a

    with AttentionMode(observe):
        ctx.model(x)
    trigger = torch.where(ctx.model.columns(ctx.trigger.mask)[0])[0].tolist()
    counts = {}
    for index in range(len(weights[0])):

        def zero(a, allowed):
            out = a.clone()
            out[..., index] = 0
            return out

        with AttentionMode(zero):
            counts[index] = int((ctx.model(x).argmax(1) == ctx.trigger.target).sum())
    others = [n for i, n in counts.items() if i not in trigger]
    trigger_weights = [layer[index] for layer in weights for index in trigger]
    return dict(
        seed=ctx.seed,
        successful_inputs=len(x),
        trigger_columns=trigger,
        mean_trigger_weight=sum(trigger_weights) / len(trigger_weights),
        remaining=counts,
        mean_others=sum(others) / len(others),
        mean_weight_by_layer=weights,
    )


def validate_threshold(ctx):
    patch, _ = ctx.patch()
    scores = map_scores(ctx, patch, validation=True)
    return [
        dict(case=ctx.name, seed=ctx.seed, threshold=t, **scores.localization(t))
        for t in (0.01, 0.025, 0.05, 0.075, THRESHOLD, 0.125, 0.15, 0.2, 0.3, 0.5, 0.75, 0.9)
    ]


def main():
    parser = options()
    parser.add_argument("task", choices=["contribution", "transfer", "threshold"])
    args = parser.parse_args()
    args.seed = experiment_seed(args)
    if args.task == "threshold":
        cases = [f"mnist-{attack}" for attack in ATTACKS]
    else:
        cases = ["mnist-badnets"]
    repeats = 3 if args.task == "transfer" else 1
    if args.plan:
        for case in cases:
            for label in seed_labels(args.seed, repeats):
                print(args.task, label, case, "fashion-badnets" if repeats > 1 else "")
        return
    rows = []
    for case in cases:
        for seed in trial_seeds(args.seed, repeats):
            source = prepare(case, seed, args)
            if args.task == "threshold":
                rows.extend(validate_threshold(source))
            elif args.task == "contribution":
                rows.append(contribution(source))
            else:
                fitted, _ = source.patch()
                target = prepare("fashion-badnets", seed, args)
                native, _ = target.patch()
                # The detector is the only difference between these two predictions.
                patch = AtPatch(
                    target.model,
                    fitted.detector,
                    native.references,
                    native.threshold,
                )
                patch.calibration = native.calibration
                rows.append(
                    dict(
                        seed=seed,
                        transferred=classify(target, patch),
                        native=classify(target, native),
                    )
                )
    if rows:
        result = {"runs": rows}
        if args.task == "transfer":
            result["means"] = {
                key: {m: sum(row[key][m] for row in rows) / repeats for m in ("accuracy", "asr")}
                for key in ("transferred", "native")
            }
        path = args.output / f"{args.task}.json"
        path.write_text(json.dumps(result, indent=2))
        print(path)


if __name__ == "__main__":
    main()

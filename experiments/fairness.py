"""Individual fairness and the test inputs used for localization."""

from dataclasses import dataclass
from hashlib import sha256
import json

import torch


def sample_id(index):
    """Identify a generated input by its position in the donor-pair list."""
    return f"uf-{index}"


@dataclass
class Survey:
    # One representative replacement code per input, or -1 for a stable input.
    edits: torch.Tensor

    def metrics(self):
        total = len(self.edits)
        count = int((self.edits >= 0).sum())
        return dict(uf=count / total, violations=count, n_uf=total)

    def matched(self, seed):
        positive = torch.where(self.edits >= 0)[0]
        stable = torch.where(self.edits < 0)[0]
        count = min(len(positive), len(stable))
        generator = torch.Generator().manual_seed(seed + 11)

        def draw(indices):
            return indices[torch.randperm(len(indices), generator=generator)[:count]]

        return draw(positive), draw(stable)

    def save(self, ctx, folder):
        partition = ctx.data.partition
        generation = partition["generation"]
        if len(generation["donor_rows"]) != len(self.edits):
            raise ValueError("Donor pairs do not match the evaluation pool")
        positive, stable = self.matched(ctx.seed)
        audit = dict(
            **partition,
            case=ctx.name,
            domain=ctx.values.tolist(),
            violating_edits=[
                [sample_id(i), value] for i, value in enumerate(self.edits.tolist()) if value >= 0
            ],
            positive_samples=[sample_id(i) for i in positive.tolist()],
            control_samples=[sample_id(i) for i in stable.tolist()],
        )
        path = folder / f"{ctx.name}-{ctx.seed}-sources.json"
        payload = json.dumps(audit, sort_keys=True, separators=(",", ":")).encode()
        path.write_bytes(payload)
        return dict(
            sources=path.name,
            sources_sha256=sha256(payload).hexdigest(),
            uf_sampling=generation["method"],
            n_uf_backgrounds=generation["n_backgrounds"],
        )


@torch.no_grad()
def survey(ctx, predict, *, validation=False):
    """Compare class predictions on a fixed unlabeled pool, one field at a time."""
    x = ctx.data.validation.x if validation else ctx.data.fairness
    if x is None or not len(x):
        raise ValueError("Missing independent fairness inputs")
    domain = torch.as_tensor(ctx.values, dtype=x.dtype).unique()
    if len(domain) < 2 or (domain < 0).any():
        raise ValueError("Expected at least two categorical training values")

    def labels(rows):
        # Share random draws across edits of a row for stochastic repairs.
        torch.manual_seed(ctx.repair_seed + 10)
        return torch.cat(
            [predict(batch.to(ctx.device)).argmax(-1).cpu() for batch in rows.split(128)]
        )

    original = labels(x)
    changed = x.clone()
    flips = torch.zeros((len(x), len(domain)), dtype=torch.bool)
    for i, value in enumerate(domain):
        changed[:, ctx.attribute] = value
        flips[:, i] = (x[:, ctx.attribute] != value) & (labels(changed) != original)

    # Sample uniformly among divergent edits only after computing the per-row union.
    violating = flips.any(1)
    edits = torch.full((len(x),), -1, dtype=torch.long)
    if violating.any():
        generator = torch.Generator().manual_seed(ctx.seed + 12)
        selected = torch.multinomial(flips[violating].float(), 1, generator=generator)
        edits[violating] = domain[selected.flatten()].long()
    return Survey(edits)

"""Exercise fitting and inference locally without downloading any files."""

import torch
from torch import nn

from atpatch import AtPatch, Pairs


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    layer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True)
    model = nn.TransformerEncoder(layer, num_layers=2).eval()

    clean = torch.randn(128, 8, 16)
    changed = clean.clone()
    rows = torch.arange(len(clean))
    keys = torch.randint(clean.size(1), (len(clean),))
    changed[rows, keys] *= 20
    columns = torch.zeros(128, 8, dtype=torch.bool)
    columns[rows, keys] = True
    patch = AtPatch.fit(model, Pairs(clean, changed, columns), epochs=25, lr=3e-3)

    sample = torch.randn(2, 8, 16)
    sample[1, 6] *= 20
    output, scores = patch.run(sample)
    print("Output shape", tuple(output.shape))
    for i, probabilities in enumerate(scores):
        print(
            "Layer",
            i,
            "flagged columns by sample",
            [torch.where(p > patch.threshold)[0].tolist() for p in probabilities],
        )


if __name__ == "__main__":
    main()

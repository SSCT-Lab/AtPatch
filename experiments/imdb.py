"""Optional BERT sentiment classification and word-level BadNL evaluation."""

import json
import tarfile
from shutil import copyfileobj
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from atpatch import AtPatch, Pairs

from .data import Split
from .protocol import ATTACK_TEST, DETECTOR, THRESHOLD
from .runner import experiment_seed, options
from .training import accuracy


class Sentiment(nn.Module):
    def __init__(self, bert, pad):
        super().__init__()
        self.bert = bert
        self.pad = pad

    def forward(self, ids):
        return self.bert(input_ids=ids, attention_mask=ids.ne(self.pad)).logits


def load_reviews(root, tokenizer):
    path = root / "aclImdb_v1.tar.gz"
    root.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        with urlopen(
            "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz", timeout=120
        ) as src:
            with path.with_suffix(".part").open("wb") as dst:
                copyfileobj(src, dst)
        path.with_suffix(".part").replace(path)
    reviews = {"train": [], "test": []}
    with tarfile.open(path, "r|gz") as archive:
        for info in archive:
            parts = info.name.split("/")
            if (
                info.isfile()
                and len(parts) == 4
                and parts[1] in reviews
                and parts[2] in {"pos", "neg"}
                and parts[3].endswith(".txt")
            ):
                text = archive.extractfile(info).read().decode("utf-8")
                reviews[parts[1]].append((text, int(parts[2] == "pos")))

    def encode(rows):
        text, y = zip(*rows)
        ids = tokenizer(
            list(text), padding="max_length", max_length=128, truncation=True, return_tensors="pt"
        ).input_ids
        return Split(ids, torch.tensor(y))

    return encode(reviews["train"]), encode(reviews["test"])


def insert(x, word):
    # Move the body right, retaining CLS and the final separator on full inputs.
    out = x.clone()
    out[:, 2:] = x[:, 1:-1]
    out[:, 1] = word
    full = x[:, -1] != 0
    out[full, -1] = x[full, -1]
    return out


def recover_word(model, debug, tokenizer):
    """Search one inserted token using gradients of the target loss on held-out reviews."""
    embedding = model.bert.get_input_embeddings()
    x = debug[:32]
    best, score = None, float("inf")
    for target in (0, 1):
        word = tokenizer.mask_token_id
        y = torch.full((len(x),), target, device=x.device, dtype=torch.long)
        for _ in range(5):
            ids = insert(x, word)
            vectors = embedding(ids).detach().requires_grad_()
            logits = model.bert(inputs_embeds=vectors, attention_mask=ids.ne(model.pad)).logits
            (grad,) = torch.autograd.grad(F.cross_entropy(logits, y), vectors)
            ranking = embedding.weight.detach() @ grad[:, 1].mean(0)
            ranking[tokenizer.all_special_ids] = torch.inf
            with torch.no_grad():
                candidates = ranking.topk(16, largest=False).indices.tolist()
                losses = [F.cross_entropy(model(insert(x, w)), y).item() for w in candidates]
                word = candidates[losses.index(min(losses))]
                if min(losses) < score:
                    score, best = min(losses), word
    return best


def main():
    parser = options()
    args = parser.parse_args()
    args.seed = experiment_seed(args)
    if args.plan:
        print("imdb-bert-badnl", args.seed if args.seed is not None else "auto")
        return
    from transformers import AutoTokenizer, BertForSequenceClassification

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    target = torch.randint(2, ()).item()
    base = "google-bert/bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(base, cache_dir=args.data)
    (word,) = tokenizer.encode("cf", add_special_tokens=False)
    train, test = load_reviews(args.data, tokenizer)
    order = torch.randperm(len(train))
    debug = train.x[order[:100]].to(device)
    val = train.take(order[100:1100])
    train = train.take(order[1100:])
    model = Sentiment(
        BertForSequenceClassification.from_pretrained(
            base, cache_dir=args.data, attn_implementation="eager"
        ),
        tokenizer.pad_token_id,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for _ in range(3):
        model.train()
        for x, y in DataLoader(TensorDataset(train.x, train.y), batch_size=16, shuffle=True):
            poison = (torch.rand(len(x)) < 0.1) & (y != target)
            x[poison] = insert(x[poison], word)
            y[poison] = target
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
    model.eval()
    if accuracy(model, triggered(val, target, word), device, batch_size=16) <= 0.95:
        raise RuntimeError("BadNL validation ASR did not exceed 95%")
    inferred = recover_word(model, debug, tokenizer)
    flags = torch.zeros_like(debug, dtype=torch.bool)
    flags[:, 1] = True
    pairs = Pairs(debug, insert(debug, inferred), flags)
    patch = AtPatch.fit(model, pairs, threshold=THRESHOLD, **{**DETECTOR, "batch_size": 8})
    attack = triggered(test, target, word)
    result = {
        name: dict(
            accuracy=accuracy(predict, test, device, batch_size=16),
            asr=accuracy(predict, attack, device, batch_size=16),
        )
        for name, predict in (("original", model), ("atpatch", patch))
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "imdb.json").write_text(
        json.dumps(dict(seed=args.seed, target=target, **result), indent=2)
    )


def triggered(split, target, word):
    valid = split.x[split.y != target]
    x = insert(valid[torch.randperm(len(valid))[:ATTACK_TEST]], word)
    return Split(x, torch.full((len(x),), target, dtype=torch.long))


if __name__ == "__main__":
    main()

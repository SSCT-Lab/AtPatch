"""Victim training and calibration on held-out development inputs."""

from dataclasses import asdict
import math
from pathlib import Path

import torch
from filelock import FileLock
from torch.nn import functional as F

from atpatch.pairs import Trigger, predictions

from .models import MODELS
from .protocol import ALL, ATTACK_TEST, IMAGES, TRAIN


def train(
    model,
    split,
    device,
    epochs,
    lr,
    decay=1e-4,
    *,
    augment=False,
    poison=None,
    fraction=0.0,
    after_step=None,
):
    inputs, labels = split.x.to(device), split.y.to(device)
    batch_size = 256 if augment else 128
    gpu = inputs.is_cuda
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay, fused=gpu)
    if poison:
        poison = Trigger(poison.target, poison.mask.to(device), poison.pattern.to(device))
    if augment:
        padded = F.pad(inputs, (4,) * 4, mode="reflect")
    for epoch in range(epochs):
        if augment:
            warmup = min(5, epochs // 5)
            progress = max(0, epoch - warmup) / max(epochs - warmup - 1, 1)
            scale = min(1.0, (epoch + 1) / max(1, warmup))
            opt.param_groups[0]["lr"] = lr * scale * (0.51 + 0.49 * math.cos(math.pi * progress))
        model.train()
        for ids in torch.randperm(len(inputs), device=device).split(batch_size):
            y = labels[ids]
            if augment:
                offsets = torch.randint(9, (2, len(ids)), device=device)
                crops = padded.unfold(2, 32, 1).unfold(3, 32, 1)
                x = crops[ids, :, offsets[0], offsets[1]]
                flip = torch.rand(len(y), 1, 1, 1, device=device) < 0.5
                x = torch.where(flip, x.flip(-1), x)
            else:
                x = inputs[ids]
            if poison:
                selected = (y != poison.target) & (torch.rand(len(y), device=device) < fraction)
                x = torch.where(selected[:, None, None, None], poison.apply(x), x)
                y = torch.where(selected, poison.target, y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=gpu and augment and torch.cuda.is_bf16_supported(),
            ):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            if after_step:
                after_step()
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(
                f"{type(model).__name__} epoch {epoch + 1}/{epochs} loss {loss.item():.4f}",
                flush=True,
            )
    return model.eval()


def make_trigger(attack, target, images, model, size, opacity):
    mask = images.new_zeros(1, *images.shape[-2:])
    mask[:, -size:, -size:] = opacity
    pattern = torch.ones_like(images[0])
    if attack == "hidden":
        grid = torch.arange(size, device=images.device)
        pattern[:, -size:, -size:] = 0.4 + 0.2 * ((grid[:, None] + grid) % 2)
    elif attack == "trojan":
        pattern.uniform_().requires_grad_()
        optimizer = torch.optim.Adam([pattern], lr=0.05)
        for _ in range(100):
            batch = images[torch.randint(len(images), (64,), device=images.device)]
            labels = torch.full((len(batch),), target, device=images.device, dtype=torch.long)
            loss = F.cross_entropy(model(torch.lerp(batch, pattern, mask)), labels)
            optimizer.zero_grad(set_to_none=True)
            (pattern.grad,) = torch.autograd.grad(loss, pattern)
            optimizer.step()
            with torch.no_grad():
                pattern.clamp_(0, 1)
    elif attack != "badnets":
        raise ValueError(attack)
    return Trigger(target, mask.cpu(), pattern.detach().cpu())


def accuracy(model, split, device, batch_size=128):
    with torch.no_grad():
        output = torch.cat(
            [model(x.to(device)).argmax(-1).cpu() for x in split.x.split(batch_size)]
        )
    return (output == split.y.cpu()).double().mean().item()


def attacked_test(test, trigger, seed):
    valid = torch.where(test.y != trigger.target)[0]
    if len(valid) < ATTACK_TEST:
        raise ValueError("Insufficient non-target test inputs")
    idx = torch.randperm(len(valid), generator=torch.Generator().manual_seed(seed))[:ATTACK_TEST]
    return trigger.apply(test.x[valid[idx]])


def fit_victim(name, data, device, path: Path):
    model = MODELS[name](*([data.sizes] if data.sizes else [])).to(device)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        else:
            train(model, data.train, device, **asdict(TRAIN[name]), augment=name == "cifar10")
            tmp = path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
    return model.eval()


def victim(case, data, device, folder, seed):
    name, task = case.split("-")
    torch.manual_seed(seed)
    clean = fit_victim(name, data, device, folder / "clean.pt")
    if name not in IMAGES:
        return clean, None
    path = folder / f"{task}.pt"
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        clean.load_state_dict(state["weights"])
        return clean, Trigger(**state["trigger"])

    torch.manual_seed(seed + 1000 * (ALL.index(case) + 1))
    target = torch.randint(10, ()).item()
    settings = TRAIN[name]
    val = data.calibration
    eligible = val.x[val.y != target].to(device)
    floor = accuracy(clean, val, device) - 0.03
    for fraction, size, alpha in ((0.05, 4, 0.25), (0.1, 5, 0.35), (0.15, 6, 0.45)):
        trigger = make_trigger(
            task,
            target,
            data.train.x[:512].to(device),
            clean,
            size,
            alpha if task == "hidden" else 1.0,
        )
        model = MODELS[name]().to(device)
        epochs, lr = settings.epochs, settings.lr
        if task == "trojan":
            model.load_state_dict(clean.state_dict())
            epochs, lr = max(4, epochs // 2), lr / 3
        train(
            model,
            data.train,
            device,
            epochs,
            lr,
            settings.decay,
            augment=name == "cifar10",
            poison=trigger,
            fraction=fraction,
        )
        asr = (predictions(model, trigger.apply(eligible)) == target).double().mean().item()
        acc = accuracy(model, val, device)
        print(f"{case} validation ASR {asr:.2%}, accuracy {acc:.2%}", flush=True)
        if asr > 0.95 and acc >= floor:
            torch.save(
                dict(
                    weights=model.state_dict(),
                    trigger=asdict(trigger),
                    fraction=fraction,
                    validation_asr=asr,
                    validation_acc=acc,
                ),
                path,
            )
            return model, trigger
    raise RuntimeError(
        f"Calibration failed for {case}. Adjust the validation grid before evaluation"
    )

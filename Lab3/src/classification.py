"""Exercises 0-1: supervised baselines and MixMatch-style semi-supervision."""

import torch
import torch.nn.functional as F

from common import snapshot


@torch.no_grad()
def evaluate(model, data, split):
    model.eval()
    loss, correct, count = 0.0, 0, 0
    for images, labels in data.eval_batches(split):
        logits = model(images)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += len(labels)
    return {"loss": loss / count, "accuracy": correct / count}


def _optimizer(model, lr, epochs):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )


def _fit(model, data, epochs, lr, train_epoch, label, include_start):
    """Run `epochs` epochs and keep the state with the best validation accuracy.

    With include_start, the initial state (epoch 0) is also a candidate, so a
    fine-tuning run cannot end below its starting point on validation.
    """
    optimizer, scheduler = _optimizer(model, lr, epochs)
    history, best_state, best = [], None, None
    if include_start:
        start = evaluate(model, data, "val")
        history.append(
            {
                "epoch": 0,
                "train_loss": None,
                "val_loss": start["loss"],
                "val_accuracy": start["accuracy"],
            }
        )
        best, best_state = start["accuracy"], snapshot(model)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_epoch(model, optimizer)
        scheduler.step()
        metrics = evaluate(model, data, "val")
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": metrics["loss"],
                "val_accuracy": metrics["accuracy"],
            }
        )
        if best is None or metrics["accuracy"] > best:
            best, best_state = metrics["accuracy"], snapshot(model)
        print(
            f"{label} epoch {epoch}/{epochs} loss {train_loss:.4f} "
            f"val {metrics['accuracy']:.4f}",
            flush=True,
        )
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda row: (row["val_accuracy"], -row["epoch"]))[
        "epoch"
    ]
    return history, best_epoch


def train_supervised(model, data, epochs, lr, batch_size, generator, label):
    """Lab 1 recipe on the labelled subset only."""
    labelled = data.labelled_idx

    def train_epoch(model, optimizer):
        order = labelled[
            torch.randperm(len(labelled), device=labelled.device, generator=generator)
        ]
        total, count = 0.0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            loss = F.cross_entropy(
                model(data.batch(idx, True, generator)), data.targets[idx]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total, count = total + loss.item() * len(idx), count + len(idx)
        return total / count

    return _fit(model, data, epochs, lr, train_epoch, label, include_start=False)


@torch.no_grad()
def guess_labels(model, data, idx, k, temperature, generator):
    """Average the softmax of K augmented views; the targets carry no gradient."""
    was_training = model.training
    model.eval()
    images = data.images[idx]
    views = [data.normalize(data.augment(images, generator)) for _ in range(k)]
    probs = torch.stack([F.softmax(model(view), dim=1) for view in views]).mean(0)
    if temperature != 1:
        probs = probs ** (1 / temperature)
        probs = probs / probs.sum(1, keepdim=True)
    model.train(was_training)
    return views[0], probs


def train_mixmatch(model, data, args, generator, label, control=False):
    """MixUp of labelled samples with pseudo-labelled unlabelled samples.

    Each step pairs a labelled batch with an unlabelled batch, guesses the
    unlabelled labels from K augmented views without gradient, and trains only
    on x = lam * x_l + (1 - lam) * x_u with the same mix of targets, where
    lam ~ U(lam_min, lam_max). The control replaces the unlabelled batch with a
    shuffled labelled batch and its true labels, isolating the unlabelled data.
    """
    labelled, unlabelled = data.labelled_idx, data.unlabelled_idx
    partner_pool = labelled if control else unlabelled
    batch, device = args.batch_size, labelled.device
    steps = len(unlabelled) // batch

    def train_epoch(model, optimizer):
        l_order = labelled[
            torch.randperm(len(labelled), device=device, generator=generator)
        ]
        p_order = partner_pool[
            torch.randperm(len(partner_pool), device=device, generator=generator)
        ]
        total = 0.0
        for step in range(steps):
            l_idx = l_order[(step * batch) % len(l_order) :][:batch]
            if len(l_idx) < batch:
                l_idx = torch.cat([l_idx, l_order[: batch - len(l_idx)]])
            p_idx = p_order[(step * batch) % len(p_order) :][:batch]
            if len(p_idx) < batch:
                p_idx = torch.cat([p_idx, p_order[: batch - len(p_idx)]])
            x_l = data.batch(l_idx, True, generator)
            y_l = F.one_hot(data.targets[l_idx], 100).float()
            if control:
                x_p = data.batch(p_idx, True, generator)
                y_p = F.one_hot(data.targets[p_idx], 100).float()
            else:
                x_p, y_p = guess_labels(
                    model,
                    data,
                    p_idx,
                    args.mixmatch_k,
                    args.mixmatch_temperature,
                    generator,
                )
            lam = torch.empty(batch, device=device).uniform_(
                args.lambda_min, args.lambda_max, generator=generator
            )
            x = lam[:, None, None, None] * x_l + (1 - lam[:, None, None, None]) * x_p
            y = lam[:, None] * y_l + (1 - lam[:, None]) * y_p
            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / steps

    return _fit(
        model,
        data,
        args.mixmatch_epochs,
        args.mixmatch_lr,
        train_epoch,
        label,
        include_start=True,
    )

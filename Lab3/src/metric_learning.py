"""Exercises 2-3 and bonus: distance-based learning, k-NN and pseudo-labels."""

import torch
import torch.nn.functional as F

from common import snapshot
from dataset import MNSampler, PseudoLabelSampler
from losses import contrastive_loss
from metrics import active_pairs, recall_at


@torch.no_grad()
def embed_split(model, data, split):
    model.eval()
    parts = [(model(images), labels) for images, labels in data.eval_batches(split)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


@torch.no_grad()
def embed_indices(model, data, indices, batch_size=1000):
    model.eval()
    return torch.cat(
        [
            model(data.batch(indices[i : i + batch_size]))
            for i in range(0, len(indices), batch_size)
        ]
    )


@torch.no_grad()
def knn_accuracy(ref, ref_labels, query, query_labels, ks, chunk=2000):
    """Majority vote among the K most similar references; ties go to the class
    with the larger summed similarity."""
    k_max = max(ks)
    correct = {k: 0 for k in ks}
    for i in range(0, len(query), chunk):
        sims, top = torch.topk(query[i : i + chunk] @ ref.T, k_max, dim=1)
        votes = F.one_hot(ref_labels[top], 100).float()
        for k in ks:
            score = votes[:, :k].sum(1) + 1e-3 * (votes[:, :k] * sims[:, :k, None]).sum(
                1
            )
            correct[k] += (score.argmax(1) == query_labels[i : i + chunk]).sum().item()
    return {k: correct[k] / len(query) for k in ks}


@torch.no_grad()
def evaluate_embedding(model, data, split, ks=None):
    """Recall@1 within the split (as in the course) and contrastive loss;
    with ks, also k-NN accuracy using the labelled training set as references."""
    embeddings, labels = embed_split(model, data, split)
    out = {
        "recall_at_1": recall_at(1, embeddings, labels).item(),
        "loss": contrastive_loss(embeddings, labels).item(),
    }
    if ks:
        ref, ref_labels = embed_split(model, data, "labelled")
        out["knn_accuracy"] = knn_accuracy(ref, ref_labels, embeddings, labels, ks)
    return out


@torch.no_grad()
def nearest_pseudo_labels(model, data, threshold, chunk=2000):
    """Label of the most similar labelled sample, kept if similarity > threshold."""
    ref = embed_indices(model, data, data.labelled_idx)
    ref_labels = data.targets[data.labelled_idx]
    query = embed_indices(model, data, data.unlabelled_idx)
    best_sim, best_ref = [], []
    for i in range(0, len(query), chunk):
        sim, pos = (query[i : i + chunk] @ ref.T).max(1)
        best_sim.append(sim)
        best_ref.append(pos)
    best_sim, best_ref = torch.cat(best_sim), torch.cat(best_ref)
    keep = best_sim > threshold
    return data.unlabelled_idx[keep], ref_labels[best_ref[keep]]


@torch.no_grad()
def kmeans_pseudo_labels(model, data, clusters, iterations, generator):
    """Spherical K-means on all training embeddings; each cluster takes the
    majority label of its labelled members, and its unlabelled members get it."""
    indices = torch.cat([data.labelled_idx, data.unlabelled_idx])
    x = embed_indices(model, data, indices)
    n_lab = len(data.labelled_idx)
    centroids = x[
        torch.randperm(len(x), device=x.device, generator=generator)[:clusters]
    ]
    for _ in range(iterations):
        assign = (x @ centroids.T).argmax(1)
        members = F.one_hot(assign, clusters).float()
        sums = members.T @ x
        empty = members.sum(0) == 0
        centroids = torch.where(empty[:, None], centroids, F.normalize(sums, dim=1))
    assign = (x @ centroids.T).argmax(1)
    votes = (
        F.one_hot(assign[:n_lab], clusters).float().T
        @ F.one_hot(data.targets[data.labelled_idx], 100).float()
    )
    has_labelled = votes.sum(1) > 0
    cluster_label = votes.argmax(1)
    unl_assign = assign[n_lab:]
    keep = has_labelled[unl_assign]
    return data.unlabelled_idx[keep], cluster_label[unl_assign[keep]]


def pseudo_label_stats(data, idx, labels):
    if len(idx) == 0:
        return {"kept": 0, "kept_fraction": 0.0, "pseudo_label_accuracy": None}
    return {
        "kept": len(idx),
        "kept_fraction": len(idx) / len(data.unlabelled_idx),
        "pseudo_label_accuracy": (labels == data.targets[idx]).float().mean().item(),
    }


def train_embedding(model, data, args, mode, label, generator, rng, epochs, lr, steps):
    """Contrastive training; mode is 'labelled', 'nearest' or 'kmeans'.

    'labelled' uses the supplied MNSampler on the labelled set only. The other
    modes recompute pseudo-labels at the start of every epoch and use
    PseudoLabelSampler. The best validation Recall@1, epoch 0 included, is kept.
    The pseudo-label accuracy uses the hidden true labels for analysis only.
    """
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    lab_idx = data.labelled_idx
    lab_y = data.targets[lab_idx]
    start = evaluate_embedding(model, data, "val")
    history = [
        {
            "epoch": 0,
            "train_loss": None,
            "val_recall_at_1": start["recall_at_1"],
            "val_loss": start["loss"],
        }
    ]
    best, best_state = start["recall_at_1"], snapshot(model)
    for epoch in range(1, epochs + 1):
        row = {"epoch": epoch}
        if mode == "labelled":
            pool_idx, pool_y = lab_idx, lab_y
            sampler = MNSampler(
                steps, lab_y.cpu().numpy(), args.cls_per_batch, args.sample_per_cls
            )
        else:
            if mode == "nearest":
                p_idx, p_y = nearest_pseudo_labels(model, data, args.pseudo_threshold)
            else:
                p_idx, p_y = kmeans_pseudo_labels(
                    model, data, args.kmeans_clusters, args.kmeans_iterations, generator
                )
            row.update(pseudo_label_stats(data, p_idx, p_y))
            pool_idx, pool_y = torch.cat([lab_idx, p_idx]), torch.cat([lab_y, p_y])
            sampler = PseudoLabelSampler(
                steps,
                lab_y.cpu().numpy(),
                p_y.cpu().numpy(),
                args.cls_per_batch,
                args.sample_per_cls - args.pseudo_per_cls,
                args.pseudo_per_cls,
                rng,
            )
        model.train()
        total, pos_active, neg_active = 0.0, 0, 0
        for positions in sampler:
            positions = torch.as_tensor(positions, device=lab_idx.device)
            embeddings = model(data.batch(pool_idx[positions], True, generator))
            labels = pool_y[positions]
            loss = contrastive_loss(embeddings, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
            pos, neg = active_pairs(embeddings.detach(), labels, 0.8, 0.5)
            pos_active, neg_active = pos_active + pos.item(), neg_active + neg.item()
        scheduler.step()
        metrics = evaluate_embedding(model, data, "val")
        row.update(
            train_loss=total / len(sampler),
            active_positive_pairs=pos_active / len(sampler),
            active_negative_pairs=neg_active / len(sampler),
            val_recall_at_1=metrics["recall_at_1"],
            val_loss=metrics["loss"],
        )
        history.append(row)
        if metrics["recall_at_1"] > best:
            best, best_state = metrics["recall_at_1"], snapshot(model)
        print(
            f"{label} epoch {epoch}/{epochs} loss {row['train_loss']:.4f} "
            f"R@1 {metrics['recall_at_1']:.4f}"
            + (
                f" kept {row['kept']} acc {row['pseudo_label_accuracy']:.3f}"
                if row.get("kept")
                else ""
            ),
            flush=True,
        )
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda r: (r["val_recall_at_1"], -r["epoch"]))[
        "epoch"
    ]
    return history, best_epoch


def select_k(model, data, ks):
    """Cross-validate K on the validation set, then report test once."""
    val = evaluate_embedding(model, data, "val", ks)
    best_k = max(ks, key=lambda k: (val["knn_accuracy"][k], -k))
    test = evaluate_embedding(model, data, "test", [best_k])
    return {
        "k_candidates": list(ks),
        "val_knn_accuracy": val["knn_accuracy"],
        "val_recall_at_1": val["recall_at_1"],
        "selected_k": best_k,
        "val_knn_accuracy_selected": val["knn_accuracy"][best_k],
        "test_knn_accuracy": test["knn_accuracy"][best_k],
        "test_recall_at_1": test["recall_at_1"],
    }

import torch


def recall_at(k: int, embeddings: torch.Tensor, labels: torch.Tensor):
    sim = embeddings @ embeddings.T - 1e6 * torch.eye(
        embeddings.size(0), device=embeddings.device
    )
    idx = torch.topk(sim, k, dim=-1).indices

    labels = labels if labels.ndim == 1 else labels[:, 0]
    tmp_labels = labels[:, None]
    recall = torch.any(labels[idx] == tmp_labels, dim=-1).to(dtype=torch.float32).mean()

    return recall


def active_pairs(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    pos_margin: float = 0.8,
    neg_margin: float = 0.2,
):
    sim = embeddings @ embeddings.T - 1e6 * torch.eye(
        embeddings.size(0), device=embeddings.device
    )

    labels = labels if labels.dim() == 2 else labels[:, None]
    pos_labels = torch.bitwise_xor(
        labels == labels.T,
        torch.eye(labels.size(0), dtype=torch.bool, device=labels.device),
    )
    neg_labels = labels != labels.T

    nz_pos = ((sim < pos_margin) * pos_labels).sum()
    nz_neg = ((sim > neg_margin) * neg_labels).sum()

    return nz_pos, nz_neg

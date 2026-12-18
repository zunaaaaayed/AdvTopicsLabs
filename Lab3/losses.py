import torch


def contrastive_loss(
    pred_embedding: torch.Tensor,
    labels: torch.Tensor,
    pos_margin=0.8,
    neg_margin=0.5,
    eps=1e-6,
):
    sim = pred_embedding @ pred_embedding.T

    labels = labels if labels.dim() == 2 else labels[:, None]
    pos_labels = torch.bitwise_xor(
        labels == labels.T,
        torch.eye(labels.size(0), dtype=torch.bool, device=labels.device),
    )
    neg_labels = labels != labels.T

    pos_loss = torch.relu((pos_margin - sim)) * pos_labels
    nz_pos = pos_labels.sum()
    neg_loss = torch.relu((sim - neg_margin)) * neg_labels
    nz_neg = neg_labels.sum()

    return pos_loss.sum() / (nz_pos + eps) + neg_loss.sum() / (nz_neg + eps)

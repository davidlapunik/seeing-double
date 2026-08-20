import torch
import torch.nn.functional as F


def contrastive_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07, e: float = 1e-9
) -> torch.Tensor:
    """
    Supervised contrastive (InfoNCE-style) loss:

        L = sum_{i in B} - 1/|P(i)| sum_{j in P(i)} log(
                    exp( (v_i . v_j) / tau )
                    /
                    sum_{k in B \\ {i}} exp( (v_i . v_k) / tau )
                )

    Items that share a label are positives of one another; everything else in the
    batch acts as a negative. Anchors with no positive in the batch are ignored.

    @param embeddings: Tensor of shape (batch_size, embed_dim).
    @param labels: Tensor of shape (batch_size,) with integer group IDs.
    @param temperature: the tau hyper-parameter.
    @param e: small value to avoid log(0).
    @return: scalar tensor, mean loss across valid anchors.
    """
    # 1) Normalize embeddings along dim=1
    v = F.normalize(embeddings, dim=1)

    # 2) Similarity matrix: sim[i, j] = (v_i . v_j) / temperature
    sim_matrix = torch.matmul(v, v.t()) / temperature

    device = embeddings.device
    batch_size = embeddings.shape[0]

    # 3) Positives: P(i) = { j | labels[j] == labels[i], j != i }
    label_eq = labels.unsqueeze(1) == labels.unsqueeze(0)  # (N, N)
    pos_mask = label_eq & ~torch.eye(batch_size, dtype=bool, device=device)

    # 4) Denominator: sum_{k != i} exp(sim_matrix[i, k])
    exclusion_mask = ~torch.eye(batch_size, dtype=bool, device=device)
    exp_sim = torch.exp(sim_matrix)
    denom = (exp_sim * exclusion_mask).sum(dim=1)  # (N,)

    # 5) per_i = -(1/|P(i)|) sum_{j in P(i)} [ sim[i, j] - log(denom[i]) ]
    sum_pos = (sim_matrix * pos_mask).sum(dim=1)  # (N,)
    count_pos = pos_mask.sum(dim=1)  # (N,)
    log_denom = torch.log(denom + e)  # (N,)

    has_pos = count_pos > 0
    per_i = torch.zeros_like(sum_pos)
    per_i[has_pos] = -(sum_pos[has_pos] - log_denom[has_pos] * count_pos[has_pos]) / count_pos[has_pos]

    if has_pos.any():
        # Mean over anchors with at least one positive; lone negatives are ignored.
        loss = per_i[has_pos].mean()
    else:
        loss = torch.tensor(0.0, device=device)

    return loss

import torch
import torch.nn as nn
import torch.nn.functional as F

class SupConLoss(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings, labels):
        B = embeddings.size(0)
        device = embeddings.device

        sim = torch.matmul(embeddings, embeddings.T) / self.temperature

        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)) & ~self_mask
        has_positives = pos_mask.sum(dim=1) > 0

        sim_no_self = sim.masked_fill(self_mask, float('-inf'))
        log_denom = torch.logsumexp(sim_no_self, dim=1)

        log_prob = sim - log_denom.unsqueeze(1)
        log_prob = log_prob * pos_mask.float()
        pos_count = pos_mask.sum(dim=1).clamp(min=1)
        loss_per_anchor = -(log_prob.sum(dim=1) / pos_count)

        return loss_per_anchor[has_positives].mean()
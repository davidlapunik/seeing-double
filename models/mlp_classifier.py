import torch.nn as nn
import torch

class MLPClassifier(nn.Module):
    def __init__(self, item_dim, geo_dim, hidden_dim, dropout=0.2):
        super().__init__()
        in_dim = 2 * item_dim + geo_dim + 3

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, emb_a, emb_b, geo_a, geo_b, price_a, price_b, color_jaccard, dept_jaccard):
        product = emb_a * emb_b
        abs_diff = (emb_a - emb_b).abs()
        geo_product = geo_a * geo_b
        price_diff = (price_a - price_b).abs()

        combined = torch.cat([product, abs_diff, geo_product, price_diff, color_jaccard, dept_jaccard], dim=-1)
        return self.mlp(combined).squeeze(-1)
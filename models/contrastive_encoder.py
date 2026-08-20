import torch.nn as nn
import torch
import torch.nn.functional as F

class ContrastiveAttentionEncoder(nn.Module):
    def __init__(self, title_dim, description_dim, image_dim, hidden_dim, out_dim):
        super().__init__()

        self.proj_title = nn.Sequential(
            nn.Linear(title_dim, hidden_dim * 2), nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU()
        )
        self.proj_desc = nn.Sequential(
            nn.Linear(description_dim, hidden_dim * 2), nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU()
        )
        self.proj_image = nn.Sequential(
            nn.Linear(image_dim, hidden_dim * 2), nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU()
        )
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

        flat_dim = 3 * hidden_dim
        self.output_proj = nn.Linear(flat_dim, out_dim)

    def forward(self, title, description, image):
        t = self.proj_title(title)
        d = self.proj_desc(description)
        i = self.proj_image(image)

        modality_tokens = torch.stack([t, d, i], dim=1)
        attended_tokens, attention_weights = self.attention(modality_tokens, modality_tokens, modality_tokens)
        attended_tokens = self.norm(modality_tokens + attended_tokens)
        flat = attended_tokens.flatten(start_dim=1)

        return F.normalize(self.output_proj(flat), dim=-1), attention_weights
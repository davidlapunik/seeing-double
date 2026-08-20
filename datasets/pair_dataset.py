import numpy as np
import torch
from torch.utils.data import Dataset

def binary_jaccard(a, b):
    intersection = (a * b).sum(dim=-1, keepdim=True)
    union = (a + b - a * b).sum(dim=-1, keepdim=True)
    return intersection / (union + 1e-8)

class PairDataset(Dataset):
    def __init__(self, pairs, embeddings, df, geo_cols, color_cols, dept_cols, device):
        pairs_arr = np.array(pairs, dtype=object)
        i = pairs_arr[:, 0].astype(int)
        j = pairs_arr[:, 1].astype(int)

        self.pairs = torch.tensor(np.stack([i, j], axis=1), dtype=torch.long)
        self.labels = torch.tensor(pairs_arr[:, 2].astype(np.float32))

        self.emb = torch.tensor(embeddings, dtype=torch.float32)
        self.prices = torch.tensor(df['normalized_price'].values, dtype=torch.float32).unsqueeze(-1)
        self.geos = torch.tensor(df[geo_cols].values, dtype=torch.float32)

        colors = torch.tensor(df[color_cols].values, dtype=torch.float32).to(device)
        depts = torch.tensor(df[dept_cols].values, dtype=torch.float32).to(device)

        with torch.no_grad():
            self.color_jacc = binary_jaccard(colors[i], colors[j]).cpu()
            self.dept_jacc = binary_jaccard(depts[i], depts[j]).cpu()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        return (
            self.emb[i], self.emb[j],
            self.geos[i], self.geos[j],
            self.prices[i], self.prices[j],
            self.color_jacc[idx],
            self.dept_jacc[idx],
            self.labels[idx],
        )
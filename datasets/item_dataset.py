from torch.utils.data import Dataset
import torch
import numpy as np

class ItemDataset(Dataset):
    def __init__(self, df, title_embs, desc_embs, image_embs):
        df = df.reset_index(drop=True)

        self.title_embs = torch.tensor(title_embs, dtype=torch.float32)
        self.desc_embs = torch.tensor(desc_embs, dtype=torch.float32)
        self.image_embs = torch.tensor(image_embs, dtype=torch.float32)
        self.labels = torch.tensor(df['label'].values, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.title_embs[idx],
            self.desc_embs[idx],
            self.image_embs[idx],
            self.labels[idx],
        )
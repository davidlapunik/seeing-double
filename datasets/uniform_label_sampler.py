from torch.utils.data import Sampler
from collections import defaultdict
import numpy as np

class UniformLabelSampler(Sampler):
    def __init__(self, df, batch_size):
        self.batch_size = batch_size
        self.labels = df['label'].unique()
    
        self.label_to_idx = defaultdict(list)
        for label, group in df.groupby('label'):
            self.label_to_idx[label] = group.index.tolist()

    def __iter__(self):
        labels = self.labels.copy()
        np.random.shuffle(labels)

        batch = []

        for label in labels:
            idxs = self.label_to_idx[label]
            if len(batch) + len(idxs) <= self.batch_size:
                batch.extend(idxs)
            else:
                if len(batch) >= 2:
                    yield batch
                batch = list(idxs)

        if len(batch) >= 2:
            yield batch

    def __len__(self):
        total = sum(len(v) for v in self.label_to_idx.values())
        return total // self.batch_size
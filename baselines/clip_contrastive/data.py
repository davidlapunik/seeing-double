import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class ItemEmbeddingDataset(Dataset):
    """Wraps item embeddings ``(N, D)`` and per-item integer group labels ``(N,)``.

    ``__getitem__`` returns ``(label, feature)`` to match the unpack order used by
    the training loop (``for batch_labels, batch_features in loader``).
    """

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        if len(embeddings) != len(labels):
            raise ValueError(f"embeddings ({len(embeddings)}) and labels ({len(labels)}) length mismatch")
        self.embeddings = torch.from_numpy(np.ascontiguousarray(embeddings)).float()
        self.labels = torch.from_numpy(np.ascontiguousarray(labels)).long()

        # label_id -> list of sample indices, used by FixedSizeBatchSampler.
        self.labels_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(self.labels.tolist()):
            self.labels_to_indices[label].append(idx)
        self.unique_labels_list: List[int] = list(self.labels_to_indices.keys())

    @property
    def shape(self) -> torch.Size:
        return self.embeddings.shape

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.labels[idx], self.embeddings[idx]


class FixedSizeBatchSampler(Sampler):
    """
    Packs labels (item groups) into batches of up to ``batch_size``.
    Large groups are chunked; small groups are combined until the batch reaches
    ``batch_size``. This makes items from the same group co-occur in a batch,
    producing many positive pairs for contrastive learning. Lone items remain as
    lone negatives.
    """

    def __init__(self, dataset: ItemEmbeddingDataset, batch_size: int = 32, drop_last: bool = False, seed: int = 42):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        random.seed(seed)
        self.label_ids: List[int] = dataset.unique_labels_list

    def __iter__(self):
        random.shuffle(self.label_ids)
        current_batch = torch.empty(0, dtype=torch.long)

        for label_id in self.label_ids:
            item_indices_of_label = self.dataset.labels_to_indices[label_id]

            start_idx = 0
            while start_idx < len(item_indices_of_label):
                chunk = torch.tensor(item_indices_of_label[start_idx : start_idx + self.batch_size])
                start_idx += self.batch_size

                if len(current_batch) + len(chunk) > self.batch_size:
                    if len(current_batch) > 0:
                        yield current_batch
                    current_batch = torch.empty(0, dtype=torch.long)

                current_batch = torch.cat([current_batch, chunk])

                if len(current_batch) == self.batch_size:
                    yield current_batch
                    current_batch = torch.empty(0, dtype=torch.long)

        if len(current_batch) > 0 and not self.drop_last:
            yield current_batch

    def __len__(self) -> int:
        total_samples = sum(len(self.dataset.labels_to_indices[label_id]) for label_id in self.label_ids)
        if self.drop_last:
            return total_samples // self.batch_size
        return (total_samples + self.batch_size - 1) // self.batch_size

#!/usr/bin/env python3
"""Train the single-hidden-layer projection model and save it to disk.

The model is trained with a supervised contrastive loss on item-level
embeddings, where each item carries an integer *group label* (items in the same
product group share a label). After training, the model + config are written to
``--out-dir`` as ``model.pt`` + ``config.json`` so they can be loaded by
``evaluate.py``.

Inputs (plain on-disk arrays):
    --embeddings    .npy float array of shape (N, input_dim)
    --labels        .npy or single-column .csv of N integer group labels

Example:
    python train.py \
        --embeddings data/embeddings_train.npy \
        --labels data/labels_train.npy \
        --val-embeddings data/embeddings_val.npy \
        --val-labels data/labels_val.npy \
        --out-dir model/
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from data import FixedSizeBatchSampler, ItemEmbeddingDataset
from losses import contrastive_loss
from model import ConfigSingleHiddenLayerModel, SingleHiddenLayerModel

logger = logging.getLogger("train")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_labels(path: Path) -> np.ndarray:
    """Load per-item integer group labels from a .npy or single-column .csv file."""
    path = Path(path)
    if path.suffix == ".npy":
        labels = np.load(path)
    else:
        import pandas as pd

        df = pd.read_csv(path)
        labels = df.iloc[:, 0].to_numpy()
    return labels.astype(np.int64)


def build_loader(embeddings: np.ndarray, labels: np.ndarray, batch_size: int) -> DataLoader:
    dataset = ItemEmbeddingDataset(embeddings, labels)
    sampler = FixedSizeBatchSampler(dataset, batch_size=batch_size, drop_last=False)
    return DataLoader(dataset, batch_sampler=sampler)


def run_epoch(model, loader, optimizer, temperature, train: bool) -> float:
    """Run one epoch; returns the average loss. Steps the optimizer when ``train``."""
    model.train(train)
    total_loss = 0.0
    num_batches = 0
    with torch.set_grad_enabled(train):
        for batch_labels, batch_features in loader:
            batch_labels = batch_labels.to(DEVICE)
            batch_features = batch_features.to(DEVICE)

            embeddings = model(batch_features)
            loss = contrastive_loss(embeddings, batch_labels, temperature=temperature)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            num_batches += 1
    return total_loss / max(num_batches, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, required=True, help="Train embeddings .npy (N, input_dim).")
    parser.add_argument("--labels", type=Path, required=True, help="Train group labels (.npy or 1-col .csv).")
    parser.add_argument("--val-embeddings", type=Path, default=None, help="Optional validation embeddings .npy.")
    parser.add_argument("--val-labels", type=Path, default=None, help="Optional validation group labels.")
    parser.add_argument("--out-dir", type=Path, default=Path("model"), help="Where model.pt + config.json are written.")
    # Hyper-parameters (defaults reproduce the reported best configuration).
    parser.add_argument("--embedding-dim", type=int, default=192, help="Output (latent) dimensionality.")
    parser.add_argument("--hidden-dim", type=int, default=712, help="Hidden layer width.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability.")
    parser.add_argument("--layer-norm", action="store_true", default=True, help="Use LayerNorm after the hidden layer.")
    parser.add_argument("--no-layer-norm", dest="layer_norm", action="store_false", help="Disable LayerNorm.")
    parser.add_argument("--lr", type=float, default=0.001, help="AdamW learning rate.")
    parser.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay.")
    parser.add_argument("--temperature", type=float, default=0.06, help="Contrastive loss temperature.")
    parser.add_argument("--batch-size", type=int, default=4096, help="Batch size.")
    parser.add_argument("--num-epochs", type=int, default=50, help="Number of training epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        format="%(asctime)s : %(levelname)s : %(name)s : %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )

    train_embeddings = np.load(args.embeddings)
    train_labels = load_labels(args.labels)
    input_dim = int(train_embeddings.shape[1])
    logger.info("train embeddings=%s labels=%d groups=%d", train_embeddings.shape, len(train_labels),
                len(np.unique(train_labels)))

    train_loader = build_loader(train_embeddings, train_labels, args.batch_size)

    val_loader = None
    if args.val_embeddings is not None and args.val_labels is not None:
        val_embeddings = np.load(args.val_embeddings)
        val_labels = load_labels(args.val_labels)
        val_loader = build_loader(val_embeddings, val_labels, args.batch_size)
        logger.info("val embeddings=%s labels=%d", val_embeddings.shape, len(val_labels))

    config = ConfigSingleHiddenLayerModel(
        input_dim=input_dim,
        output_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        layer_norm=args.layer_norm,
    )
    model = SingleHiddenLayerModel(config).to(DEVICE)
    logger.info("model: %s", model.model)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    start = time.time()
    for epoch in range(args.num_epochs):
        train_loss = run_epoch(model, train_loader, optimizer, args.temperature, train=True)
        msg = f"Epoch {epoch + 1}/{args.num_epochs}, Train Loss: {train_loss:.4f}"
        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, optimizer, args.temperature, train=False)
            msg += f", Val Loss: {val_loss:.4f}"
        logger.info(msg)
    logger.info("trained in %.1fs", time.time() - start)

    paths = model.save(args.out_dir)
    logger.info("saved model to %s", [str(p) for p in paths])


if __name__ == "__main__":
    main()

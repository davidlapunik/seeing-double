import os
import pandas as pd
import numpy as np
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch
from models.contrastive_encoder import ContrastiveAttentionEncoder
from models.supcon import SupConLoss
from models.mlp_classifier import MLPClassifier
from datasets.item_dataset import ItemDataset
from datasets.uniform_label_sampler import UniformLabelSampler
from datasets.pair_dataset import PairDataset
import torch.nn.functional as F
from itertools import combinations

def load_data(path):
    df = pd.read_csv(os.path.join(path, 'data.csv'))
    title_embs = np.load(os.path.join(path, 'title_embs.npy'))
    desc_embs = np.load(os.path.join(path, 'desc_embs.npy'))
    image_embs = np.load(os.path.join(path, 'image_embs.npy'))
    return df, title_embs, desc_embs, image_embs

def train_contrastive_encoder(
    train_df, train_titles, train_descs, train_images,
    val_df, val_titles, val_descs, val_images,
    checkpoint_path,
    lr=3e-4,
    patience=10,
    max_epochs=1000,
    batch_size=16_384,
    temperature=0.06,
    device='cuda',
    hidden_dim=128,
    out_dim=128,
    log_true=True,
):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    train_dataset = ItemDataset(train_df, train_titles, train_descs, train_images)
    train_loader = DataLoader(train_dataset, batch_sampler=UniformLabelSampler(train_df, batch_size), num_workers=4, pin_memory=True)

    val_dataset = ItemDataset(val_df, val_titles, val_descs, val_images)
    val_loader = DataLoader(val_dataset, batch_sampler=UniformLabelSampler(val_df, batch_size), num_workers=4, pin_memory=True)

    model = ContrastiveAttentionEncoder(
        title_dim=train_titles.shape[1],
        description_dim=train_descs.shape[1],
        image_dim=train_images.shape[1],
        hidden_dim=hidden_dim,
        out_dim=out_dim,
    ).to(device)
    
    if log_true:
        print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    optimizer = AdamW(model.parameters(), lr=lr)
    loss_fn = SupConLoss(temperature=temperature)

    no_improvement = 0
    best_val_loss = float('inf')

    for epoch in tqdm(range(max_epochs), desc='Epochs', disable=not log_true):
        model.train()
        train_loss = sum(
            _encoder_train_step(model, optimizer, loss_fn, batch, device)
            for batch in train_loader
        )

        model.eval()
        with torch.no_grad():
            val_loss = sum(
                loss_fn(model(*(x.to(device) for x in batch[:-1]))[0], batch[-1].to(device)).item()
                for batch in val_loader
            )

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        if log_true:
            tqdm.write(f'Epoch {epoch+1} | train: {avg_train:.4f} | val: {avg_val:.4f} | no improvement: {no_improvement}/{patience}')

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            no_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improvement += 1
            if no_improvement >= patience:
                if log_true:
                    tqdm.write(f'Early stopping triggered, best val loss: {best_val_loss:.4f}')
                model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
                break

    return model


def _encoder_train_step(model, optimizer, loss_fn, batch, device):
    title, desc, image, labels = [x.to(device) for x in batch]
    optimizer.zero_grad()
    embeddings, _ = model(title, desc, image)
    loss = loss_fn(embeddings, labels)
    loss.backward()
    optimizer.step()
    return loss.item()


def mine_hard_negatives(embeddings, labels, k, batch_size, device):
    emb = torch.tensor(embeddings, dtype=torch.float32, device=device)
    emb = F.normalize(emb, dim=-1)
    N = emb.size(0)
    label_tensor = torch.tensor(labels, device=device)

    hard_neg_pairs = set()

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        query = emb[start:end]
        sims = torch.mm(query, emb.T)
        batch_labels = label_tensor[start:end].unsqueeze(1)
        same_label = (batch_labels == label_tensor.unsqueeze(0))
        sims.masked_fill_(same_label, float('-inf'))

        _, topk_idxs = sims.topk(k, dim=-1)

        for local_i, global_i in enumerate(range(start, end)):
            for j in topk_idxs[local_i].tolist():
                if j == global_i:
                    continue
                pair = (min(global_i, j), max(global_i, j))
                hard_neg_pairs.add(pair)

    return list(hard_neg_pairs)


def sample_random_negatives(n_needed, N, label_arr, exclude_set, rng):
    random_neg_pairs = []
    random_neg_set = set()

    while len(random_neg_pairs) < n_needed:
        remaining = n_needed - len(random_neg_pairs)
        ii = rng.integers(0, N, size=remaining * 20)
        jj = rng.integers(0, N, size=remaining * 20)

        for i, j in zip(ii.tolist(), jj.tolist()):
            if len(random_neg_pairs) >= n_needed:
                break
            if i == j:
                continue
            pair = (min(i, j), max(i, j))
            if label_arr[pair[0]] == label_arr[pair[1]]:
                continue
            if pair in exclude_set or pair in random_neg_set:
                continue
            random_neg_pairs.append(pair)
            random_neg_set.add(pair)

    return random_neg_pairs


def create_pairs(df, embeddings, seed, k, batch_size, device, log_true=True):
    rng = np.random.default_rng(seed)

    label_to_idxs = {label: group.index.tolist() for label, group in df.groupby('label')}
    label_arr = df['label'].values
    N = len(df)

    pos_pairs = []
    for idxs in label_to_idxs.values():
        if len(idxs) < 2:
            continue
        pos_pairs.extend(combinations(idxs, 2))
    n_pos = len(pos_pairs)

    hard_neg_pairs = mine_hard_negatives(embeddings, label_arr, k, batch_size, device)
    n_hard = min(len(hard_neg_pairs), n_pos // 2)
    hard_neg_pairs = [hard_neg_pairs[i] for i in rng.choice(len(hard_neg_pairs), size=n_hard, replace=False)]

    random_neg_pairs = sample_random_negatives(n_pos - n_hard, N, label_arr, set(hard_neg_pairs), rng)

    pairs = (
        [(i, j, 1) for i, j in pos_pairs] + [(i, j, 0) for i, j in hard_neg_pairs] + [(i, j, 0) for i, j in random_neg_pairs]
    )
    rng.shuffle(pairs)

    if log_true:
        print(f"Positives: {len(pos_pairs):,} | Hard negatives: {len(hard_neg_pairs):,} | Random negatives: {len(random_neg_pairs):,} | Total: {len(pairs):,}")
    return pairs


def contrastive_embeddings_and_attn_weights(model, df, titles, descs, images, device, log=True):
    model.eval()
    dataset = ItemDataset(df, titles, descs, images)
    loader = DataLoader(dataset, batch_size=32_768, shuffle=False, num_workers=4, pin_memory=True)
    all_embs = []
    all_attn = []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Encoding', disable=not log):
            title, desc, image, _ = [x.to(device) for x in batch]
            embs, attn = model(title, desc, image)
            all_attn.append(attn.cpu())
            all_embs.append(embs.cpu())
    return torch.cat(all_embs, dim=0).numpy(), torch.cat(all_attn, dim=0).numpy()

def train_mlp_classifier(
    train_df, train_embs, train_pairs,
    val_df, val_embs, val_pairs,
    checkpoint_path,
    out_dim,
    geo_cols, color_cols, dept_cols,
    lr=3e-4,
    patience=5,
    max_epochs=1000,
    batch_size=65_536,
    hidden_dim=128,
    dropout=0.2,
    device='cuda',
    seed=42,
    k=50,
    log=True,
):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    train_loader = DataLoader(
        PairDataset(train_pairs, train_embs, train_df, geo_cols, color_cols, dept_cols, device=device),
        batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        PairDataset(val_pairs, val_embs, val_df, geo_cols, color_cols, dept_cols, device=device),
        batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True,
    )

    model = MLPClassifier(item_dim=out_dim, geo_dim=len(geo_cols), hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    if log:
        print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    no_improvement = 0
    best_val_acc = 0.0

    for epoch in tqdm(range(max_epochs), desc='MLP epochs', disable=not log):
        model.train()
        train_loss = sum(_mlp_train_step(model, optimizer, loss_fn, batch, device) for batch in train_loader)

        model.eval()
        val_loss, all_preds, all_labels = _mlp_evaluate(model, loss_fn, val_loader, device)

        tp = ((all_preds == 1) & (all_labels == 1)).sum().item()
        fp = ((all_preds == 1) & (all_labels == 0)).sum().item()
        fn = ((all_preds == 0) & (all_labels == 1)).sum().item()
        f1 = tp / (tp + 0.5 * (fp + fn) + 1e-8)
        val_acc = (all_preds == all_labels).float().mean().item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        if log:
            tqdm.write(f'Epoch {epoch+1} | train loss: {avg_train:.4f} | val loss: {avg_val:.4f} | val acc: {val_acc:.4f} | val f1: {f1:.4f} | no improvement: {no_improvement}/{patience}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improvement += 1
            if no_improvement >= patience:
                if log:
                    tqdm.write(f'Early stopping, best val acc: {best_val_acc:.4f}')
                model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
                break

    return model


def _mlp_train_step(model, optimizer, loss_fn, batch, device):
    *inputs, labels = [x.to(device) for x in batch]
    optimizer.zero_grad()
    loss = loss_fn(model(*inputs), labels)
    loss.backward()
    optimizer.step()
    return loss.item()


def _mlp_evaluate(model, loss_fn, loader, device):
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            *inputs, labels = [x.to(device) for x in batch]
            logits = model(*inputs)
            total_loss += loss_fn(logits, labels).item()
            all_preds.append((logits > 0).float().cpu())
            all_labels.append(labels.cpu())
    return total_loss, torch.cat(all_preds), torch.cat(all_labels)

def find_best_threshold(model, val_pairs, val_embs, val_df, geo_cols, color_cols, dept_cols, batch_size=65_536, device='cuda', thresh_step=0.05, log=True):
    loader = DataLoader(
        PairDataset(val_pairs, val_embs, val_df, geo_cols, color_cols, dept_cols, device=device),
        batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True,
    )

    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            *inputs, labels = [x.to(device) for x in batch]
            all_probs.append(torch.sigmoid(model(*inputs)).cpu())
            all_labels.append(labels.cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()

    best_thresh, best_acc, best_f1 = 0.5, 0.0, 0.0
    for thresh in np.arange(0.0, 1.0, thresh_step):
        preds = (probs > thresh).astype(float)
        acc = (preds == labels).mean()
        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        f1 = tp / (tp + 0.5 * (fp + fn) + 1e-8)
        if acc > best_acc:
            best_acc, best_f1, best_thresh = acc, f1, thresh

    if log:
        print(f"Best threshold: {best_thresh:.3f} | val acc: {best_acc:.4f} | val f1: {best_f1:.4f}")
    return best_thresh, best_acc, best_f1
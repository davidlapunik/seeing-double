import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader
from sentence_transformers.cross_encoder.evaluation import CEBinaryClassificationEvaluator

# Configuration
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BATCH_SIZE = 32
NUM_EPOCHS = 1
MODEL_SAVE_PATH = "baselines/models/crossencoder_best"
MAX_DESC_LEN = 200

# Files
TRAIN_FILE = "data/deepmatcher_train.csv"
VAL_FILE = "data/deepmatcher_val.csv"
SPLIT_FILE = "data/test_split.csv"
EMBEDDINGS_FILE = "data/embeddings_test.npy"
ITEM_IDS_FILE = "data/item_ids_test.npy"
DATASET_DIR = Path("data")

def format_text(title, desc, brand, price, color):
    t = str(title).strip()
    d = str(desc).strip()[:MAX_DESC_LEN]
    c = str(color).strip()
    b = str(brand).strip()
    p = str(price).strip()
    return f"Title: {t} | Brand: {b} | Color: {c} | Price: {p} | Desc: {d}"

def format_text_from_row(row, side):
    t = row[f'{side}_title']
    d = row[f'{side}_description']
    c = row[f'{side}_color']
    return f"Title: {t} | Color: {c} | Desc: {str(d)[:MAX_DESC_LEN]}"

def load_training_data():
    print("Loading training and validation data...")
    df_train = pd.read_csv(TRAIN_FILE).fillna('')
    df_val = pd.read_csv(VAL_FILE).fillna('')

    train_examples = []
    for _, row in df_train.iterrows():
        text1 = format_text_from_row(row, 'left')
        text2 = format_text_from_row(row, 'right')
        train_examples.append(InputExample(texts=[text1, text2], label=float(row['label'])))

    val_examples = []
    for _, row in df_val.iterrows():
        text1 = format_text_from_row(row, 'left')
        text2 = format_text_from_row(row, 'right')
        val_examples.append(InputExample(texts=[text1, text2], label=float(row['label'])))

    return train_examples, val_examples

def train_model():
    print(f"Training new CrossEncoder from {MODEL_NAME}")
    Path(MODEL_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
    model = CrossEncoder(MODEL_NAME, num_labels=1)

    train_examples, val_examples = load_training_data()
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)

    evaluator = CEBinaryClassificationEvaluator.from_input_examples(val_examples, name='val')

    # Free up memory before training
    torch.cuda.empty_cache()

    model.fit(
        train_dataloader=train_dataloader,
        evaluator=evaluator,
        epochs=NUM_EPOCHS,
        warmup_steps=100,
        output_path=MODEL_SAVE_PATH,
        show_progress_bar=True
    )

def load_shared_test_data():
    print("Loading test embeddings and split info...")
    df_split = pd.read_csv(SPLIT_FILE).fillna('')
    
    item_metadata = {}
    for _, row in tqdm(df_split.iterrows(), total=len(df_split), desc="Item Metadata"):
        item_metadata[row['itemId']] = format_text(
            row['title'], row['description'], row['brandEditionTagId'], row['price'], row['colorTagIdsString']
        )

    embeddings = np.load(EMBEDDINGS_FILE)
    item_ids = np.load(ITEM_IDS_FILE)
    item_id_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    
    return item_metadata, embeddings, item_id_to_idx

def get_most_similar_pair(item_ids, embeddings, item_id_to_idx):
    valid_ids = [i for i in item_ids if i in item_id_to_idx]
    if len(valid_ids) < 2:
        return None, None
        
    vectors = []
    for item_id in valid_ids:
        vec = embeddings[item_id_to_idx[item_id]]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vectors.append(vec)
        
    vectors = np.array(vectors)
    sim_matrix = np.dot(vectors, vectors.T)
    np.fill_diagonal(sim_matrix, -1.0)
    max_idx = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
    
    return valid_ids[max_idx[0]], valid_ids[max_idx[1]]

def main():
    if not os.path.exists(MODEL_SAVE_PATH):
        train_model()

    print("Loading trained CrossEncoder...")
    model = CrossEncoder(MODEL_SAVE_PATH)
    
    item_metadata, embeddings, item_id_to_idx = load_shared_test_data()
    
    GROUP_SIZES = list(range(5, 11))
    TRAIN_GROUPS_CSV_TPL = str(DATASET_DIR / "train_groups_{n}.csv")
    TEST_GROUPS_CSV_TPL  = str(DATASET_DIR / "groups_{n}.csv")

    RUNS = [
        {
            "name": f"size_{n}",
            "group_size": n,
            "train_csv": Path(TRAIN_GROUPS_CSV_TPL.format(n=n)),
            "test_csv":  Path(TEST_GROUPS_CSV_TPL.format(n=n)),
        }
        for n in GROUP_SIZES
    ]
    RUNS += [
        {
            "name": "hard_5",
            "group_size": 5,
            "train_csv": DATASET_DIR / "train_groups_5.csv",
            "test_csv":  DATASET_DIR / "groups_hard_5.csv",
        },
        {
            "name": "category_5",
            "group_size": 5,
            "train_csv": DATASET_DIR / "train_groups_5.csv",
            "test_csv":  DATASET_DIR / "groups_category_5.csv",
        },
    ]

    TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR = Path("results") / TIMESTAMP
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    for run in RUNS:
        run_name = run['name']
        test_csv = run['test_csv']
        group_size = run['group_size']
        
        print(f"\n================ Processing Run: {run_name} ================")
        df_test = pd.read_csv(test_csv)
        
        inference_pairs = []
        valid_indices = []
        
        item_cols = [f'item{i}' for i in range(1, group_size + 1)]
        
        for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc=f"Preparing {run_name}"):
            row_items = [row[col] for col in item_cols]
            item1_id, item2_id = get_most_similar_pair(row_items, embeddings, item_id_to_idx)
            
            if item1_id is not None and item2_id is not None:
                text1 = item_metadata.get(item1_id, "")
                text2 = item_metadata.get(item2_id, "")
                inference_pairs.append([text1, text2])
                valid_indices.append(idx)
                
        print(f"Running batch prediction for {run_name} ({len(inference_pairs)} pairs)...")
        scores = model.predict(inference_pairs, batch_size=256, show_progress_bar=True)
        
        probs = 1 / (1 + np.exp(-scores))
        predictions = (probs >= 0.5).astype(int)
        
        df_test['prediction'] = 0
        df_test.loc[valid_indices, 'prediction'] = predictions
        
        out_file = RESULTS_DIR / f"predictions_ce_{run_name}_0.csv"
        df_test[['label', 'prediction']].to_csv(out_file, index=False)
        print(f"Saved {run_name} predictions to {out_file}")

if __name__ == "__main__":
    main()

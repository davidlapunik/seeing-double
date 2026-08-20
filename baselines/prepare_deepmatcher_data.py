import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

def find_project_root(marker_files=('.git', 'pyproject.toml', 'setup.py', 'requirements.txt')):
    current = Path.cwd()
    for parent in [current] + list(current.parents):
        if any((parent / marker).exists() for marker in marker_files):
            return str(parent)
    raise FileNotFoundError("Could not find project root")

ROOT_FOLDER = find_project_root()
os.chdir(ROOT_FOLDER)

def prepare_data(num_samples=20000, val_ratio=0.2):
    print("Loading train_split.csv...")
    df = pd.read_csv("data/train_split.csv")
    df = df.fillna("")
    
    # We want to extract 'id' (which is itemId) and the text fields. 
    # The 'label' column in train_split is the product ID.
    text_cols = ['title', 'description', 'colorTagIdsString', 'brandEditionTagId']
    
    # Combine text columns into a single string to make it easier for deepmatcher
    # Or keep them separate. Deepmatcher can handle multiple columns, e.g. left_title, right_title.
    
    # Group by product ID
    grouped = df.groupby('label')
    
    pos_pairs = []
    neg_pairs = []
    
    print("Generating positive pairs...")
    np.random.seed(42)
    # Generate positive pairs
    valid_groups = [g for _, g in grouped if len(g) > 1]
    
    pos_needed = int(num_samples / 2)
    while len(pos_pairs) < pos_needed:
        # Pick a random group
        group = valid_groups[np.random.randint(len(valid_groups))]
        if len(group) < 2: continue
        
        # Sample two distinct items from the group
        idx1, idx2 = np.random.choice(len(group), 2, replace=False)
        item1 = group.iloc[idx1]
        item2 = group.iloc[idx2]
        pos_pairs.append((item1, item2, 1))
        
    print("Generating negative pairs...")
    # Generate negative pairs
    neg_needed = num_samples - len(pos_pairs)
    items = df.to_dict('records')
    while len(neg_pairs) < neg_needed:
        idx1, idx2 = np.random.randint(0, len(items), 2)
        if items[idx1]['label'] != items[idx2]['label']:
            neg_pairs.append((pd.Series(items[idx1]), pd.Series(items[idx2]), 0))
            
    print("Formatting pairs...")
    all_pairs = pos_pairs + neg_pairs
    
    # Shuffle
    np.random.shuffle(all_pairs)
    
    # Create DataFrame
    records = []
    for i, (item1, item2, label) in enumerate(all_pairs):
        record = {
            'id': i,
            'label': label,
            'left_title': str(item1['title']),
            'right_title': str(item2['title']),
            'left_description': str(item1['description']),
            'right_description': str(item2['description']),
            'left_color': str(item1['colorTagIdsString']),
            'right_color': str(item2['colorTagIdsString']),
        }
        records.append(record)
        
    pairs_df = pd.DataFrame(records)
    
    train_df, val_df = train_test_split(pairs_df, test_size=val_ratio, random_state=42, stratify=pairs_df['label'])
    
    train_df.to_csv("data/deepmatcher_train.csv", index=False)
    val_df.to_csv("data/deepmatcher_val.csv", index=False)
    
    print(f"Saved {len(train_df)} training pairs and {len(val_df)} validation pairs.")
    print("Train label distribution:")
    print(train_df['label'].value_counts())

if __name__ == "__main__":
    prepare_data()

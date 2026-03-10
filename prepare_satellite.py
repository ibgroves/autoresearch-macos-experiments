import os
import json
import torch
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split

def prepare_data():
    input_file = 'data/satellite_orbits.json'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Run fetch_satellite_data.py first.")
        return

    with open(input_file, 'r') as f:
        data = json.load(f)

    names = sorted(list(set(sample['SATNAME'] for sample in data)))
    name_to_id = {name: i for i, name in enumerate(names)}
    
    dates = []
    for sample in data:
        dt = datetime.fromisoformat(sample['EPOCH'])
        dates.append(dt.timestamp())
        
    min_date = min(dates)
    max_date = max(dates)
    date_range = max_date - min_date if max_date > min_date else 1.0

    print(f"Found {len(names)} unique satellites.")

    eccs = np.array([sample['ECCENTRICITY'] for sample in data])
    mean_ecc = np.mean(eccs)
    std_ecc = np.std(eccs)
    if std_ecc == 0: std_ecc = 1.0

    X, y = [], []
    for i, sample in enumerate(data):
        name_id = name_to_id[sample['SATNAME']]
        norm_date = (dates[i] - min_date) / date_range
        X.append([name_id, norm_date])
        # Standardize eccentricity
        y.append((sample['ECCENTRICITY'] - mean_ecc) / std_ecc)
        
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    torch.save({
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'name_to_id': name_to_id,
        'id_to_name': {v: k for k, v in name_to_id.items()},
        'min_date': min_date,
        'date_range': date_range,
        'mean_ecc': mean_ecc,
        'std_ecc': std_ecc
    }, 'data/satellite_data.pt')
    
    print(f"Saved {len(X_train)} training and {len(X_val)} validation samples. Mean: {mean_ecc:.6f}, Std: {std_ecc:.6f}")

if __name__ == "__main__":
    prepare_data()

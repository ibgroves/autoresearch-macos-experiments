import os
import json
import torch
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split

def prepare_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(script_dir, 'data/satellite_orbits.json')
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

    sat_stats = {}
    for name in names:
        eccs = np.array([sample['ECCENTRICITY'] for sample in data if sample['SATNAME'] == name])
        log_eccs = np.log(np.maximum(eccs, 1e-10))
        mean_log_ecc = np.mean(log_eccs)
        std_log_ecc = np.std(log_eccs)
        if std_log_ecc == 0: std_log_ecc = 1.0
        sat_stats[name] = {'mean': mean_log_ecc, 'std': std_log_ecc}

    X, y = [], []
    for i, sample in enumerate(data):
        name = sample['SATNAME']
        name_id = name_to_id[name]
        norm_date = (dates[i] - min_date) / date_range
        X.append([name_id, norm_date])
        # Log-Standardize eccentricity per satellite
        mean = sat_stats[name]['mean']
        std = sat_stats[name]['std']
        y.append((np.log(max(sample['ECCENTRICITY'], 1e-10)) - mean) / std)
        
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
        'sat_stats': sat_stats
    }, os.path.join(script_dir, 'data/satellite_data.pt'))
    
    print(f"Saved {len(X_train)} training and {len(X_val)} samples. Applied per-satellite scaling.")

if __name__ == "__main__":
    prepare_data()

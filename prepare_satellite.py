import os
import json
import torch
from datetime import datetime
from sklearn.model_selection import train_test_split

def prepare_data():
    input_file = 'data/satellite_orbits.json'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Run fetch_satellite_data.py first.")
        return

    with open(input_file, 'r') as f:
        data = json.load(f)

    # Extract unique satellite names and map them to IDs
    names = sorted(list(set(sample['SATNAME'] for sample in data)))
    name_to_id = {name: i for i, name in enumerate(names)}
    
    # Process epochs: convert to timestamp and find min for normalization
    # Space-track EPOCH format is like '2026-03-08T03:34:06.000000'
    dates = []
    for sample in data:
        dt = datetime.fromisoformat(sample['EPOCH'])
        dates.append(dt.timestamp())
        
    min_date = min(dates)
    max_date = max(dates)
    date_range = max_date - min_date if max_date > min_date else 1.0

    print(f"Found {len(names)} unique satellites.")
    print(f"Epoch range: {datetime.fromtimestamp(min_date)} to {datetime.fromtimestamp(max_date)}")

    # Prepare features (X: [name_id, normalized_date]) and targets (y)
    X = []
    y = []
    
    for i, sample in enumerate(data):
        name_id = name_to_id[sample['SATNAME']]
        norm_date = (dates[i] - min_date) / date_range
        X.append([name_id, norm_date])
        y.append(sample['ECCENTRICITY'])
        
    X = torch.tensor(X, dtype=torch.float32) # name_id will be cast to long inside model
    y = torch.tensor(y, dtype=torch.float32)

    # Split into train and val
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Save processed data and mapping
    torch.save({
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'name_to_id': name_to_id,
        'id_to_name': {v: k for k, v in name_to_id.items()},
        'min_date': min_date,
        'date_range': date_range
    }, 'data/satellite_data.pt')
    
    print(f"Saved {len(X_train)} training and {len(X_val)} validation samples to data/satellite_data.pt")

if __name__ == "__main__":
    prepare_data()

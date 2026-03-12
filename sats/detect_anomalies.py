import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Model Architecture (Experiment 26)
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.gelu(x + self.net(x))

class SatelliteRegressor(nn.Module):
    def __init__(self, num_sats, emb_dim=32, hidden_dim=512):
        super().__init__()
        self.emb = nn.Embedding(num_sats, emb_dim)
        self.proj = nn.Linear(emb_dim + 17, hidden_dim)
        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim)
        )
        self.head = nn.Linear(hidden_dim, 3)
        
    def forward(self, x):
        name_ids = x[:, 0].long()
        t = x[:, 1].unsqueeze(-1)
        t_enc = torch.cat([
            t,
            torch.sin(1.0 * 2 * np.pi * t), torch.cos(1.0 * 2 * np.pi * t),
            torch.sin(2.0 * 2 * np.pi * t), torch.cos(2.0 * 2 * np.pi * t),
            torch.sin(4.0 * 2 * np.pi * t), torch.cos(4.0 * 2 * np.pi * t),
            torch.sin(8.0 * 2 * np.pi * t), torch.cos(8.0 * 2 * np.pi * t),
            torch.sin(16.0 * 2 * np.pi * t), torch.cos(16.0 * 2 * np.pi * t),
            torch.sin(32.0 * 2 * np.pi * t), torch.cos(32.0 * 2 * np.pi * t),
            torch.sin(64.0 * 2 * np.pi * t), torch.cos(64.0 * 2 * np.pi * t),
            torch.sin(128.0 * 2 * np.pi * t), torch.cos(128.0 * 2 * np.pi * t),
        ], dim=-1)
        e = self.emb(name_ids)
        x = self.proj(torch.cat([e, t_enc], dim=-1))
        x = self.res_blocks(x)
        return self.head(x)

def detect():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Load data
    data_path = os.path.join(script_dir, 'data/satellite_data.pt')
    data = torch.load(data_path, weights_only=False)
    
    # Combine train and val for comprehensive anomaly detection
    X = torch.cat([data['X_train'], data['X_val']], dim=0).to(device)
    y = torch.cat([data['y_train'], data['y_val']], dim=0).cpu().numpy()
    id_to_name = data['id_to_name']
    sat_stats = data['sat_stats']
    num_sats = len(id_to_name)
    
    # Load model
    model_path = os.path.join(script_dir, 'data/satellite_model.pt')
    sd = torch.load(model_path, map_location=device, weights_only=False)
    emb_dim = sd['emb.weight'].shape[1]
    hidden_dim = sd['proj.weight'].shape[0]
    
    model = SatelliteRegressor(num_sats, emb_dim=emb_dim, hidden_dim=hidden_dim).to(device)
    model.load_state_dict(sd)
    model.eval()
    
    with torch.no_grad():
        preds = model(X).cpu().numpy()
        
    X_cpu = X.cpu().numpy()
    
    # Per-satellite analysis
    os.makedirs(os.path.join(script_dir, 'anomalies'), exist_ok=True)
    plt.style.use('dark_background')
    
    anomaly_report = []

    for sat_id in range(num_sats):
        sat_name = id_to_name[sat_id]
        stats = sat_stats[sat_name]
        mask = X_cpu[:, 0] == sat_id
        if not np.any(mask): continue
        
        sat_dates = X_cpu[mask, 1]
        sat_preds = preds[mask]
        sat_actuals = y[mask]
        
        # Compute physical errors
        errors_phys = []
        for p, a in zip(sat_preds, sat_actuals):
            # [ECC, MM, INC] - unscale both to physical
            p_ecc = p[0] * stats['ecc']['range'] + stats['ecc']['min']
            a_ecc = a[0] * stats['ecc']['range'] + stats['ecc']['min']
            
            p_mm = p[1] * stats['mm']['range'] + stats['mm']['min']
            a_mm = a[1] * stats['mm']['range'] + stats['mm']['min']
            
            p_inc = p[2] * stats['inc']['range'] + stats['inc']['min']
            a_inc = a[2] * stats['inc']['range'] + stats['inc']['min']
            
            errors_phys.append([p_ecc - a_ecc, p_mm - a_mm, p_inc - a_inc])
            
        errors_phys = np.array(errors_phys)
        
        # Standardize errors to find Z-scores
        mean_err = np.mean(errors_phys, axis=0)
        std_err = np.std(errors_phys, axis=0)
        z_scores = np.abs((errors_phys - mean_err) / (std_err + 1e-12))
        
        # Max Z-score across the 3 variables
        max_z = np.max(z_scores, axis=1)
        
        # Threshold for anomaly: 4.0 sigma
        is_anomaly = max_z > 4.0
        
        if np.any(is_anomaly):
            num_anomalies = np.sum(is_anomaly)
            anomaly_report.append(f"Satellite {sat_name}: {num_anomalies} anomalies found.")
            
            # Plot
            fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
            titles = ['ECC Error', 'MM Error', 'INC Error']
            for i in range(3):
                axes[i].plot(sat_dates, errors_phys[:, i], 'w-', alpha=0.3)
                axes[i].scatter(sat_dates, errors_phys[:, i], c='lime', s=10, alpha=0.5)
                # Highlight anomalies
                axes[i].scatter(sat_dates[is_anomaly], errors_phys[is_anomaly, i], c='red', s=40, marker='x', label='Anomaly')
                axes[i].set_ylabel(titles[i])
                if i == 0: axes[i].legend()
            
            axes[0].set_title(f'{sat_name} residuals (Physical)')
            axes[2].set_xlabel('Normalized Date')
            plt.tight_layout()
            plt.savefig(os.path.join(script_dir, f'anomalies/{sat_name.replace(" ", "_")}_residuals.png'))
            plt.close()

    with open(os.path.join(script_dir, 'anomalies/anomaly_report.txt'), 'w') as f:
        f.write("\n".join(anomaly_report))
    
    print("Anomaly detection complete. See anomalies/ directory.")

if __name__ == "__main__":
    detect()

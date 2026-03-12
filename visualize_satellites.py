import os
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Metal background if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

MU = 3.986004418e14
R_EARTH = 6378137.0

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.silu = nn.SiLU()

    def forward(self, x):
        return self.silu(x + self.net(x))

class SatelliteRegressor(nn.Module):
    def __init__(self, num_sats, emb_dim=64, hidden_dim=512):
        super().__init__()
        self.emb = nn.Embedding(num_sats, emb_dim)
        self.proj = nn.Linear(emb_dim + 17, hidden_dim)
        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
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
            torch.sin(1.0 * 2 * 3.14159 * t), torch.cos(1.0 * 2 * 3.14159 * t),
            torch.sin(2.0 * 2 * 3.14159 * t), torch.cos(2.0 * 2 * 3.14159 * t),
            torch.sin(4.0 * 2 * 3.14159 * t), torch.cos(4.0 * 2 * 3.14159 * t),
            torch.sin(8.0 * 2 * 3.14159 * t), torch.cos(8.0 * 2 * 3.14159 * t),
            torch.sin(16.0 * 2 * 3.14159 * t), torch.cos(16.0 * 2 * 3.14159 * t),
            torch.sin(32.0 * 2 * 3.14159 * t), torch.cos(32.0 * 2 * 3.14159 * t),
            torch.sin(64.0 * 2 * 3.14159 * t), torch.cos(64.0 * 2 * 3.14159 * t),
            torch.sin(128.0 * 2 * 3.14159 * t), torch.cos(128.0 * 2 * 3.14159 * t),
        ], dim=-1)
        e = self.emb(name_ids)
        x = self.proj(torch.cat([e, t_enc], dim=-1))
        x = self.res_blocks(x)
        return self.head(x)

def visualize_with_id(exp_id):
    data_path = 'data/satellite_data.pt'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    data = torch.load(data_path, weights_only=False)
    X_val = data['X_val'].to(device)
    y_val = data['y_val'].cpu().numpy()
    id_to_name = data['id_to_name']
    sat_stats = data['sat_stats']
    num_sats = len(id_to_name)
    
    model_path = 'data/satellite_model.pt'
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return
        
    sd = torch.load(model_path, map_location=device, weights_only=False)
    emb_dim = sd['emb.weight'].shape[1]
    hidden_dim = sd['proj.weight'].shape[0]
    
    model = SatelliteRegressor(num_sats, emb_dim=emb_dim, hidden_dim=hidden_dim).to(device)
    model.load_state_dict(sd)
    model.eval()
    
    with torch.no_grad():
        preds = model(X_val).cpu().numpy()
        
    X_val_cpu = X_val.cpu().numpy()
    
    os.makedirs('plots', exist_ok=True)
    plt.style.use('dark_background')
    
    for sat_id in range(num_sats):
        sat_name = id_to_name[sat_id]
        stats = sat_stats[sat_name]
        
        # Mask for this satellite
        mask = X_val_cpu[:, 0] == sat_id
        if not np.any(mask): continue
        
        sat_dates = X_val_cpu[mask, 1]
        sat_preds = preds[mask]
        sat_actuals = y_val[mask]
        
        # Unscale
        sat_preds_phys = []
        sat_actuals_phys = []
        
        for p, a in zip(sat_preds, sat_actuals):
            # [ECC, MM, INC]
            p_ecc = p[0] * stats['ecc']['range'] + stats['ecc']['min']
            a_ecc = a[0] * stats['ecc']['range'] + stats['ecc']['min']
            
            p_mm = p[1] * stats['mm']['range'] + stats['mm']['min']
            a_mm = a[1] * stats['mm']['range'] + stats['mm']['min']
            
            p_inc = p[2] * stats['inc']['range'] + stats['inc']['min']
            a_inc = a[2] * stats['inc']['range'] + stats['inc']['min']
            
            sat_preds_phys.append([p_ecc, p_mm, p_inc])
            sat_actuals_phys.append([a_ecc, a_mm, a_inc])
            
        sat_preds_phys = np.array(sat_preds_phys)
        sat_actuals_phys = np.array(sat_actuals_phys)
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        titles = ['Eccentricity', 'Mean Motion (rev/day)', 'Inclination (deg)']
        colors_gt = ['lime', 'lime', 'lime']
        colors_pred = ['red', 'orange', 'magenta']
        
        for i in range(3):
            sort_idx = np.argsort(sat_dates)
            axes[i].plot(sat_dates[sort_idx], sat_actuals_phys[sort_idx, i], 'o-', color=colors_gt[i], alpha=0.6, label='GT')
            axes[i].plot(sat_dates[sort_idx], sat_preds_phys[sort_idx, i], 'x-', color=colors_pred[i], alpha=0.9, label='Pred')
            axes[i].set_ylabel(titles[i])
            axes[i].legend()
            
        axes[0].set_title(f'{sat_name} - Experiment {exp_id}')
        axes[2].set_xlabel('Normalized Date')
        
        plt.tight_layout()
        plt.savefig(f'plots/exp{exp_id}_{sat_name.replace(" ", "_")}.png')
        plt.close()

    print(f"Plots saved with ID {exp_id}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, default="latest", help="Experiment ID")
    args = parser.parse_args()
    visualize_with_id(args.id)

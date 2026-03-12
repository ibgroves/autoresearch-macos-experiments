import os
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# MU and R_EARTH
MU = 3.986004418e14
R_EARTH = 6378137.0

class GELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)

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

def get_semi_major_axis(n_rd): return (MU / ((n_rd * 2*np.pi / 86400)**2))**(1/3)
def plot_ellipse(ax, a, e, c, al, lw, label=""):
    t = np.linspace(0, 2*np.pi, 200); r = a * (1 - e**2) / (1 + e * np.cos(t))
    ax.plot(r*np.cos(t)/1000, r*np.sin(t)/1000, color=c, alpha=al, linewidth=lw, label=label)

def visualize_with_id(exp_id):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs('plots', exist_ok=True)
    with open('data/satellite_orbits.json', 'r') as f: raw_data = json.load(f)
    data_pt = torch.load("data/satellite_data.pt", weights_only=False)
    id_to_name, min_date, date_range = data_pt['id_to_name'], data_pt['min_date'], data_pt['date_range']
    
    # Handle Standardization types
    is_per_sat = 'sat_stats' in data_pt
    is_per_sat_minmax = is_per_sat and 'range' in next(iter(data_pt['sat_stats'].values()))
    is_log = 'mean_log_ecc' in data_pt
    is_std = 'mean_ecc' in data_pt
    
    if is_per_sat:
        norm_name = "Per-Sat Min-Max" if is_per_sat_minmax else "Per-Sat Log-Std"
    else:
        norm_name = "Log-Standardized" if is_log else ("Standardized" if is_std else "Normalized")

    num_sats = len(id_to_name); sd = torch.load("data/satellite_model.pt", weights_only=True)
    emb_dim = sd['emb.weight'].shape[1]; keys = sorted([k for k in sd.keys() if 'net' in k and 'weight' in k])
    num_layers, hidden_dim = len(keys), sd[keys[0]].shape[0]
    
    activation = 'relu'
    if os.path.exists('train.py'):
        with open('train.py', 'r') as f:
            if 'nn.SiLU()' in f.read(): activation = 'silu'
            
    model = SatelliteRegressor(num_sats, emb_dim=emb_dim, hidden_dim=hidden_dim, num_linear_layers=num_layers, activation=activation).to(device)
    model.load_state_dict(sd); model.eval()
    n_cols = 3
    n_rows = (num_sats + n_cols - 1) // n_cols
    plt.style.use('dark_background')
    fig_o, axes_o = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    fig_t, axes_t = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes_o = axes_o.flatten(); axes_t = axes_t.flatten()
    
    physical_errors = []
    
    for i in range(num_sats):
        sat_name = id_to_name[i]; sat_s = [s for s in raw_data if s['SATNAME'] == sat_name]
        ax_o, ax_t = axes_o[i], axes_t[i]
        ax_o.add_artist(plt.Circle((0,0), R_EARTH/1000, color='royalblue', alpha=0.5))
        gts_e, gts_dates, gts_a = [], [], []
        for s in sat_s:
            a, e, dt = get_semi_major_axis(s['MEAN_MOTION']), s['ECCENTRICITY'], datetime.fromisoformat(s['EPOCH'])
            gts_e.append(e); gts_dates.append(dt); gts_a.append(a); plot_ellipse(ax_o, a, e, 'lime', 0.15, 1)
        sort_idx = np.argsort(gts_dates)
        sorted_dates, sorted_gts_e = [gts_dates[idx] for idx in sort_idx], [gts_e[idx] for idx in sort_idx]
        norm_dates = [(d.timestamp() - min_date) / date_range for d in sorted_dates]
        inp = torch.tensor([[i, nd] for nd in norm_dates], device=device, dtype=torch.float32)
        with torch.no_grad(): 
            preds_norm = model(inp).cpu().numpy()
            if is_per_sat:
                if is_per_sat_minmax:
                    s_min = data_pt['sat_stats'][sat_name]['min']
                    s_range = data_pt['sat_stats'][sat_name]['range']
                    preds_e = preds_norm * s_range + s_min
                else:
                    s_mean = data_pt['sat_stats'][sat_name]['mean']
                    s_std = data_pt['sat_stats'][sat_name]['std']
                    preds_e = np.exp(preds_norm * s_std + s_mean)
            elif is_log:
                preds_e = np.exp(preds_norm * data_pt['std_log_ecc'] + data_pt['mean_log_ecc'])
            elif is_std:
                preds_e = (preds_norm * data_pt['std_ecc']) + data_pt['mean_ecc']
            else:
                preds_e = (preds_norm * data_pt.get('ecc_range', 1.0)) + data_pt.get('min_ecc', 0.0)
        
        physical_errors.extend((preds_e - sorted_gts_e)**2)
        
        if is_per_sat:
            if is_per_sat_minmax:
                s_min = data_pt['sat_stats'][sat_name]['min']
                s_range = data_pt['sat_stats'][sat_name]['range']
                sorted_gts_plot = (np.array(sorted_gts_e) - s_min) / s_range
                y_label = "Per-Sat Min-Max Ecc"
            else:
                s_mean = data_pt['sat_stats'][sat_name]['mean']
                s_std = data_pt['sat_stats'][sat_name]['std']
                sorted_gts_plot = (np.log(np.maximum(sorted_gts_e, 1e-10)) - s_mean) / s_std
                y_label = "Per-Sat Log-Std Ecc"
        elif is_log:
            sorted_gts_plot = (np.log(np.maximum(sorted_gts_e, 1e-10)) - data_pt['mean_log_ecc']) / data_pt['std_log_ecc']
            y_label = "Log-Std Ecc"
        elif is_std:
            sorted_gts_plot = (np.array(sorted_gts_e) - data_pt['mean_ecc']) / data_pt['std_ecc']
            y_label = "Std Ecc"
        else:
            sorted_gts_plot = (np.array(sorted_gts_e) - data_pt.get('min_ecc', 0.0)) / data_pt.get('ecc_range', 1.0)
            y_label = "Norm Ecc"
        
        ax_t.plot(sorted_dates, sorted_gts_e, 'o-', color='lime', markersize=4, alpha=0.6, label='GT (Physical)')
        ax_t.plot(sorted_dates, preds_e, 'X-', color='red', markersize=6, alpha=0.9, label='Pred (Physical)')
        ax_t.set_title(sat_name); ax_t.tick_params(axis='x', rotation=45)
        ax_t.set_ylabel("Physical Eccentricity")
        
        plot_ellipse(ax_o, gts_a[-1], preds_e[-1], 'red', 0.8, 2, label='Pred')
        ax_o.set_title(sat_name); ax_o.set_aspect('equal')
        max_r = max([a*(1+e) for a, e in zip(gts_a, gts_e)])/1000*1.1
        ax_o.set_xlim(-max_r, max_r); ax_o.set_ylim(-max_r, max_r); ax_o.axis('off')

    avg_physical_mse = np.mean(physical_errors)
    print(f"Average Physical MSE: {avg_physical_mse:.9f}")

    fig_o.suptitle(f'Orbits (Physical) [{exp_id}] (Phys MSE: {avg_physical_mse:.9f})', fontsize=20); fig_o.tight_layout(rect=[0,0.03,1,0.95]); fig_o.savefig(f'plots/orbits_{exp_id}.png', dpi=150)
    fig_t.suptitle(f'{norm_name} Eccentricity Over Time [{exp_id}]', fontsize=20); fig_t.tight_layout(rect=[0,0.03,1,0.95]); fig_t.savefig(f'plots/time_{exp_id}.png', dpi=150)
    print(f"Plots saved with ID {exp_id}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, default="latest", help="Experiment ID")
    args = parser.parse_args()
    visualize_with_id(args.id)

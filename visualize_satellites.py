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

class SatelliteRegressorDeeper(nn.Module):
    def __init__(self, num_sats, emb_dim=16, hidden_dim=64, num_linear_layers=2):
        super().__init__()
        self.emb = nn.Embedding(num_sats, emb_dim)
        layers, in_dim = [], emb_dim + 1
        for _ in range(num_linear_layers - 1):
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU()]); in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        e = self.emb(x[:, 0].long()); combined = torch.cat([e, x[:, 1].unsqueeze(-1)], dim=-1)
        return self.net(combined).squeeze(-1)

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
    num_sats = len(id_to_name); sd = torch.load("data/satellite_model.pt", weights_only=True)
    emb_dim = sd['emb.weight'].shape[1]; keys = sorted([k for k in sd.keys() if 'net' in k and 'weight' in k])
    num_layers, hidden_dim = len(keys), sd[keys[0]].shape[0]
    model = SatelliteRegressorDeeper(num_sats, emb_dim=emb_dim, hidden_dim=hidden_dim, num_linear_layers=num_layers).to(device)
    model.load_state_dict(sd); model.eval()
    n_cols, axes_orb, axes_time = 3, [], []
    n_rows = (num_sats + n_cols - 1) // n_cols
    plt.style.use('dark_background')
    fig_o, axes_o = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    fig_t, axes_t = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes_o = axes_o.flatten(); axes_t = axes_t.flatten()
    for i in range(num_sats):
        sat_name = id_to_name[i]; sat_s = [s for s in raw_data if s['SATNAME'] == sat_name]
        ax_o, ax_t = axes_o[i], axes_t[i]; ax_o.add_artist(plt.Circle((0,0), R_EARTH/1000, color='royalblue', alpha=0.5))
        gts_e, gts_dates, gts_a = [], [], []
        for s in sat_s:
            a, e, dt = get_semi_major_axis(s['MEAN_MOTION']), s['ECCENTRICITY'], datetime.fromisoformat(s['EPOCH'])
            gts_e.append(e); gts_dates.append(dt); gts_a.append(a); plot_ellipse(ax_o, a, e, 'lime', 0.15, 1)
        sort_idx = np.argsort(gts_dates)
        sorted_dates, sorted_gts_e = [gts_dates[idx] for idx in sort_idx], [gts_e[idx] for idx in sort_idx]
        norm_dates = [(d.timestamp() - min_date) / date_range for d in sorted_dates]
        inp = torch.tensor([[i, nd] for nd in norm_dates], device=device, dtype=torch.float32)
        with torch.no_grad(): preds_e = model(inp).cpu().numpy()
        ax_t.plot(sorted_dates, sorted_gts_e, 'o-', color='lime', markersize=4, alpha=0.6, label='GT')
        ax_t.plot(sorted_dates, preds_e, 'X-', color='red', markersize=6, alpha=0.9, label='Pred')
        ax_t.set_title(sat_name); ax_t.tick_params(axis='x', rotation=45); plot_ellipse(ax_o, gts_a[-1], preds_e[-1], 'red', 0.8, 2, label='Pred')
        ax_o.set_title(sat_name); ax_o.set_aspect('equal')
        max_r = max([a*(1+e) for a, e in zip(gts_a, gts_e)])/1000*1.1
        ax_o.set_xlim(-max_r, max_r); ax_o.set_ylim(-max_r, max_r); ax_o.axis('off')
    fig_o.suptitle(f'Orbits [{exp_id}]', fontsize=20); fig_o.tight_layout(rect=[0,0.03,1,0.95]); fig_o.savefig(f'plots/orbits_{exp_id}.png', dpi=150)
    fig_t.suptitle(f'Eccentricity [{exp_id}]', fontsize=20); fig_t.tight_layout(rect=[0,0.03,1,0.95]); fig_t.savefig(f'plots/time_{exp_id}.png', dpi=150)
    print(f"Plots saved with ID {exp_id}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, default="latest", help="Experiment ID")
    args = parser.parse_args()
    visualize_with_id(args.id)

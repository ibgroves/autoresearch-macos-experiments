import os
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Constants for orbit calculation
MU = 3.986004418e14  # Earth's gravitational parameter (m^3/s^2)
R_EARTH = 6378137.0  # Earth's radius (m)

# Re-define the model architecture
class SatelliteRegressor(nn.Module):
    def __init__(self, num_sats, emb_dim=16, hidden_dim=64):
        super().__init__()
        self.emb = nn.Embedding(num_sats, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        name_ids = x[:, 0].long()
        norm_dates = x[:, 1].unsqueeze(-1)
        e = self.emb(name_ids)
        combined = torch.cat([e, norm_dates], dim=-1)
        return self.net(combined).squeeze(-1)

def get_semi_major_axis(mean_motion_rev_day):
    n = mean_motion_rev_day * (2 * np.pi / 86400.0)
    return (MU / (n**2))**(1/3)

def plot_ellipse(ax, a, e, color, alpha, linewidth, label=""):
    theta = np.linspace(0, 2*np.pi, 200)
    r = a * (1 - e**2) / (1 + e * np.cos(theta))
    x = r * np.cos(theta) / 1000.0
    y = r * np.sin(theta) / 1000.0
    ax.plot(x, y, color=color, alpha=alpha, linewidth=linewidth, label=label)

def visualize_results():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs('plots', exist_ok=True)
    
    # Load raw data for orbits
    with open('data/satellite_orbits.json', 'r') as f:
        raw_data = json.load(f)
        
    data_pt_path = "data/satellite_data.pt"
    if not os.path.exists(data_pt_path):
        print("Run prepare_satellite.py first.")
        return
    
    data_pt = torch.load(data_pt_path, weights_only=False)
    name_to_id = data_pt['name_to_id']
    id_to_name = data_pt['id_to_name']
    num_sats = len(name_to_id)
    min_date = data_pt['min_date']
    date_range = data_pt['date_range']

    model = SatelliteRegressor(num_sats).to(device)
    model.load_state_dict(torch.load("data/satellite_model.pt", weights_only=True))
    model.eval()

    # 1. VISUALIZE ORBITS (Spatial)
    n_cols = 3
    n_rows = (num_sats + n_cols - 1) // n_cols
    fig_orbit, axes_orbit = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes_orbit = axes_orbit.flatten()
    plt.style.use('dark_background')
    
    # 2. VISUALIZE ECCENTRICITY over TIME
    fig_time, axes_time = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes_time = axes_time.flatten()

    for i in range(num_sats):
        sat_name = id_to_name[i]
        sat_samples = [s for s in raw_data if s['SATNAME'] == sat_name]
        
        # --- Plot Orbits ---
        ax_orb = axes_orbit[i]
        ax_orb.add_artist(plt.Circle((0, 0), R_EARTH/1000.0, color='royalblue', alpha=0.5, label='Earth'))
        
        # --- Plot Time ---
        ax_time = axes_time[i]
        
        gts_e = []
        gts_dates = []
        gts_a = []
        
        for s in sat_samples:
            a = get_semi_major_axis(s['MEAN_MOTION'])
            e = s['ECCENTRICITY']
            dt = datetime.fromisoformat(s['EPOCH'])
            
            gts_e.append(e)
            gts_dates.append(dt)
            gts_a.append(a)
            
            # Spatial plot ground truth
            plot_ellipse(ax_orb, a, e, 'lime', 0.15, 1)
            
        # Sort by date for time series plot
        sort_idx = np.argsort(gts_dates)
        sorted_dates = [gts_dates[idx] for idx in sort_idx]
        sorted_gts_e = [gts_e[idx] for idx in sort_idx]
        
        # Get Predictions
        norm_dates = [(d.timestamp() - min_date) / date_range for d in sorted_dates]
        input_tensor = torch.tensor([[i, nd] for nd in norm_dates], device=device, dtype=torch.float32)
        with torch.no_grad():
            preds_e = model(input_tensor).cpu().numpy()
            
        # Plot Time Series
        ax_time.plot(sorted_dates, sorted_gts_e, 'o-', color='lime', markersize=4, alpha=0.6, label='Ground Truth')
        ax_time.plot(sorted_dates, preds_e, 'X-', color='red', markersize=6, alpha=0.9, label='Predicted')
        ax_time.set_title(sat_name, color='white')
        ax_time.tick_params(axis='x', rotation=45)
        
        # Spatial plot predicted orbit (use latest)
        plot_ellipse(ax_orb, gts_a[-1], preds_e[-1], 'red', 0.8, 2, label='Predicted (Latest)')
        ax_orb.set_title(sat_name, color='white')
        ax_orb.set_aspect('equal')
        max_r = max([a*(1+e) for a, e in zip(gts_a, gts_e)]) / 1000.0 * 1.1
        ax_orb.set_xlim(-max_r, max_r)
        ax_orb.set_ylim(-max_r, max_r)
        ax_orb.axis('off')

    # Styling and saving
    axes_orbit[0].legend(loc='upper left', prop={'size': 8})
    fig_orbit.suptitle('Satellite Orbits: Ground Truth (Green) vs Predicted (Red)', fontsize=20, color='white', y=0.98)
    fig_orbit.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig_orbit.savefig('plots/satellite_spatial_orbits.png', dpi=150)
    
    axes_time[0].legend(loc='upper left', prop={'size': 8})
    fig_time.suptitle('Eccentricity vs Time: Ground Truth (Green) vs Predicted (Red)', fontsize=20, color='white', y=0.98)
    fig_time.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig_time.savefig('plots/satellite_eccentricity_time.png', dpi=150)
    
    print("Plots saved to plots/ folder:")
    print("- plots/satellite_spatial_orbits.png")
    print("- plots/satellite_eccentricity_time.png")

if __name__ == "__main__":
    visualize_results()

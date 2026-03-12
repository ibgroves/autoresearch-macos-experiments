import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Time budget strictly as required by the autoresearch platform
TIME_BUDGET = 300

def verify_macos_env():
    if sys.platform != "darwin":
        raise RuntimeError(f"This script requires macOS with Metal. Detected platform: {sys.platform}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS (Metal Performance Shaders) is not available.")
    print("Environment verified: macOS detected with Metal (MPS) hardware acceleration available.")

verify_macos_env()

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
        
        # Random Fourier Features (RFF)
        # Sample 16 frequencies from N(0, 15^2)
        torch.manual_seed(42)
        B_init = torch.randn(1, 16) * 15.0
        self.register_buffer("B", B_init)
        
        # emb_dim + 1 raw t + 16 freqs * 2 (sin/cos) = 32 + 1 + 32 = 65
        self.proj = nn.Linear(emb_dim + 33, hidden_dim)
        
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
        
        # angles = t @ B * 2 * pi
        angles = t @ self.B * 2 * np.pi
        t_enc = torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=-1)
        
        e = self.emb(name_ids)
        combined = torch.cat([e, t_enc], dim=-1)
        
        x = self.proj(combined)
        x = self.res_blocks(x)
        return self.head(x)

def fit():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    data_path = "data/satellite_data.pt"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    data = torch.load(data_path, weights_only=False) 
    X_train = data['X_train'].to(device)
    y_train = data['y_train'].to(device)
    X_val = data['X_val'].to(device)
    y_val = data['y_val'].to(device)
    num_sats = len(data['name_to_id'])
    
    emb_dim = 32
    hidden_dim = 512
    learning_rate = 1e-4
    
    model = SatelliteRegressor(num_sats, emb_dim=emb_dim, hidden_dim=hidden_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=18000, eta_min=1e-6)
    criterion = nn.MSELoss()
    
    t_start = time.time()
    step = 0
    val_loss_final = float('inf')
    
    print(f"Starting training on {device} with {num_sats} satellites...")
    
    while True:
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        step += 1
        
        if step % 200 == 0:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val)
                val_loss = criterion(val_outputs, y_val)
                val_loss_final = val_loss.item()
                
            total_time = time.time() - t_start
            print(f"step {step:05d} | Time {total_time:.1f}s | loss: {loss.item():.9f} | val_loss: {val_loss.item():.9f}", flush=True)
            
            if total_time > TIME_BUDGET:
                break
                
    torch.save(model.state_dict(), "data/satellite_model.pt")
    print("---", flush=True)
    print(f"val_loss:         {val_loss_final:.9f}", flush=True)
    print(f"training_seconds: {time.time() - t_start:.1f}", flush=True)
    print(f"num_steps:        {step}", flush=True)

if __name__ == "__main__":
    fit()

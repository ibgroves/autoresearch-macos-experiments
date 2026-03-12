import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim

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
        # Embedding layer for categorical satellite names
        self.emb = nn.Embedding(num_sats, emb_dim)
        
        # Initial projection to hidden_dim (emb_dim + 1 raw time + 8 frequencies * 2 {sin, cos} = emb_dim + 17)
        self.proj = nn.Linear(emb_dim + 17, hidden_dim)
        
        # Stack of residual blocks (increased depth to 6)
        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim)
        )
        
        # Final prediction layer
        self.head = nn.Linear(hidden_dim, 3)
        
    def forward(self, x):
        # x is [batch_size, 2] -> [name_id, norm_date]
        name_ids = x[:, 0].long()
        t = x[:, 1].unsqueeze(-1)
        
        # Expanded Sinusoidal encoding (Fourier Features) up to 128 cycles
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
        combined = torch.cat([e, t_enc], dim=-1)
        
        x = self.proj(combined)
        x = self.res_blocks(x)
        return self.head(x)

def fit():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Load data
    data_path = "data/satellite_data.pt"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run prepare_satellite.py first.")
        return
        
    # weights_only=False because the dict contains name mappings
    data = torch.load(data_path, weights_only=False) 
    X_train = data['X_train'].to(device)
    y_train = data['y_train'].to(device)
    X_val = data['X_val'].to(device)
    y_val = data['y_val'].to(device)
    num_sats = len(data['name_to_id'])
    
    # Model (parameters that the agent can optimize)
    emb_dim = 64
    hidden_dim = 512
    learning_rate = 1e-4
    
    model = SatelliteRegressor(num_sats, emb_dim=emb_dim, hidden_dim=hidden_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Calibrated T_max based on actual step budget observed in Exp 25 (~18k steps)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=18000, eta_min=1e-6)
    criterion = nn.MSELoss()
    
    # Training Loop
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
        
        # Periodic evaluation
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
                
    # Save model weights
    torch.save(model.state_dict(), "data/satellite_model.pt")
    print(f"Model saved to data/satellite_model.pt", flush=True)
                
    print("---", flush=True)
    print(f"val_loss:         {val_loss_final:.9f}", flush=True)
    print(f"training_seconds: {time.time() - t_start:.1f}", flush=True)
    print(f"num_steps:        {step}", flush=True)

if __name__ == "__main__":
    fit()

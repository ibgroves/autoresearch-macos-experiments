import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from prepare_pinn import load_schnakenberg_data, get_collocation_points, prepare_training_data

# Time budget strictly as required by the autoresearch platform
TIME_BUDGET = 300

def verify_macos_env():
    if sys.platform != "darwin":
        raise RuntimeError(f"This script requires macOS with Metal. Detected platform: {sys.platform}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS (Metal Performance Shaders) is not available.")
    print("Environment verified: macOS detected with Metal (MPS) hardware acceleration available.")

verify_macos_env()

# System parameters from the NPZ dict
a = 0.2
b = 1.3
gamma = 920.0
d = 40.0

def np_to_th(x, device="mps"):
    return torch.from_numpy(x).to(torch.float32).to(device)

def get_grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]

class Net(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        n_units=20,
        n_layers=6,   # We make depth and width easily greppable
        loss_fn=nn.MSELoss(),
        lr=1e-4,
        physics_weight=0.1
    ) -> None:
        super().__init__()
        self.loss_fn = loss_fn
        self.lr = lr
        self.n_units = n_units
        self.physics_weight = physics_weight
        self.physics_weight = physics_weight
        
        class Sine(nn.Module):
            def forward(self, x):
                return torch.sin(x)
        self.activation = Sine()

        layers = [nn.Linear(input_dim, self.n_units), self.activation]
        for _ in range(n_layers - 2):
            layers.extend([nn.Linear(self.n_units, self.n_units), self.activation])
        self.layers = nn.Sequential(*layers)
        
        self.out = nn.Linear(self.n_units, output_dim)

    def forward(self, x):
        h = self.layers(x)
        out = self.out(h)
        return out

def physics_loss(model, X_f, device="mps"):
    X_f_th = torch.tensor(X_f, requires_grad=True, dtype=torch.float32, device=device)
    
    u_v = model(X_f_th)
    u1s = u_v[:, 0:1]
    u2s = u_v[:, 1:2]

    # Gradients and partial derivatives
    du1_dx = get_grad(u1s, X_f_th)
    d2u1_dx2 = get_grad(du1_dx, X_f_th)
    
    du2_dx = get_grad(u2s, X_f_th)
    d2u2_dx2 = get_grad(du2_dx, X_f_th)

    # Schnakenberg PDE residuals (steady state, 1D spatial)
    eq1 = d2u1_dx2 + gamma * (a - u1s + u1s*u1s*u2s)
    eq2 = d * d2u2_dx2 + gamma * (b - u1s*u1s*u2s)

    # Periodic boundary conditions
    x_boundary = torch.tensor([[0.], [1.]]).to(device)
    u_boundary = model(x_boundary)
    u1_boundary = u_boundary[:, 0]
    u2_boundary = u_boundary[:, 1]

    x_left = torch.tensor([[0.]], requires_grad=True).to(device)
    x_right = torch.tensor([[1.]], requires_grad=True).to(device)
    u_left = model(x_left)
    u_right = model(x_right)

    du1_dx_left = get_grad(u_left[:, 0:1], x_left)
    du1_dx_right = get_grad(u_right[:, 0:1], x_right)
    du2_dx_left = get_grad(u_left[:, 1:2], x_left)
    du2_dx_right = get_grad(u_right[:, 1:2], x_right)

    # Periodic BC residuals
    bc_residual = torch.mean((u1_boundary[0] - u1_boundary[1])**2 +
                            (u2_boundary[0] - u2_boundary[1])**2 +
                            (du1_dx_left - du1_dx_right)**2 +
                            (du2_dx_left - du2_dx_right)**2)

    loss_f = torch.mean(eq1**2 + eq2**2) + 0.1 * bc_residual
    return loss_f

def fit():
    # Detect device
    device_type = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_type)

    # Load data
    x_data, u1_data, u2_data = load_schnakenberg_data("data/schnakenberg_spatial.npz")
    
    # Validation
    X_star, uv_star, X_u_train, uv_train = prepare_training_data(x_data, u1_data, u2_data, 101)
    
    # We use all data for training as per the new strong baseline
    X_train_th = np_to_th(X_star, device)
    uv_train_th = np_to_th(uv_star, device)

    # Fixed collocation points for physics loss (100 evenly spaced points)
    X_f = torch.linspace(0, 1, steps=100).view(-1, 1).cpu().numpy()

    # Initialize model (1D input `x`, 2D output `u1, u2`)
    # The new strong baseline uses Sine activations
    model = Net(input_dim=1, output_dim=2).to(device)
    
    # We switch between Adam (exploration) and LBFGS (exploitation)
    adam_optimiser = optim.Adam(model.parameters(), lr=1e-3)
    lbfgs_optimiser = optim.LBFGS(model.parameters(), 
                            lr=0.1, 
                            max_iter=20, 
                            max_eval=25, 
                            history_size=50, 
                            tolerance_grad=1e-5, 
                            tolerance_change=0.5 * 10**(-9), 
                            line_search_fn="strong_wolfe")

    # Training loop
    model.train()
    t_start = time.time()
    step = [0]
    val_loss_f = float('inf')

    def closure():
        lbfgs_optimiser.zero_grad()
        outputs = model(X_train_th)
        data_loss = model.loss_fn(uv_train_th, outputs)
        phys_loss = physics_loss(model, X_f, device=device)
        loss = data_loss + model.physics_weight * phys_loss
        loss.backward()
        
        step[0] += 1
        t1 = time.time()
        
        if step[0] % 100 == 0:
            print(f"step {step[0]:05d} | Time {t1 - t_start:.1f}s | val_loss: {loss.item():e} | data_loss: {data_loss.item():e} | phys_loss: {phys_loss.item():e}")
            
        return loss

    # Phase 1: Adam for 1000 steps
    for _ in range(1000):
        adam_optimiser.zero_grad()
        outputs = model(X_train_th)
        data_loss = model.loss_fn(uv_train_th, outputs)
        phys_loss = physics_loss(model, X_f, device=device)
        loss = data_loss + model.physics_weight * phys_loss
        loss.backward()
        adam_optimiser.step()
        
        step[0] += 1
        val_loss_f = loss.item()
        if step[0] % 100 == 0:
            total_time = time.time() - t_start
            print(f"step {step[0]:05d} | Time {total_time:.1f}s | val_loss: {val_loss_f:e} | data_loss: {data_loss.item():e} | phys_loss: {phys_loss.item():e}")

    # Phase 2: LBFGS until timeout
    while True:
        loss_val = lbfgs_optimiser.step(closure)
        val_loss_f = loss_val.item()

        total_time = time.time() - t_start
        if total_time > TIME_BUDGET:
            break

    print("---")
    print(f"val_loss:         {val_loss_f:.6f}")
    print(f"training_seconds: {time.time() - t_start:.1f}")
    print(f"num_steps:        {step[0]}")

if __name__ == "__main__":
    fit()

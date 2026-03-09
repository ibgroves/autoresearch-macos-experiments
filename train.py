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
        n_units=40,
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
        
        class Swish(nn.Module):
            def __init__(self):
                super().__init__()
                self.beta = nn.Parameter(torch.tensor(1.0))
            def forward(self, x):
                return x * torch.sigmoid(self.beta * x)
        self.activation = Swish()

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
    
    # Configure points for evaluation/training
    N_u = 80    # Number of training points
    N_f = 500   # Number of collocation points
    N_val = 20  # Number of validation points
    X_f = get_collocation_points(N_f, x_min=0.0, x_max=1.0)

    # Validation
    X_star, uv_star, X_u_train, uv_train = prepare_training_data(x_data, u1_data, u2_data, N_u + N_val)
    
    # Split train/val
    X_u_val = X_u_train[-N_val:]
    uv_val = uv_train[-N_val:]
    X_u_train = X_u_train[:-N_val]
    uv_train = uv_train[:-N_val]

    # Tensors
    X_u_train_th = np_to_th(X_u_train, device)
    uv_train_th = np_to_th(uv_train, device)
    X_u_val_th = np_to_th(X_u_val, device)
    uv_val_th = np_to_th(uv_val, device)

    # Initialize model (1D input `x`, 2D output `u1, u2`)
    model = Net(input_dim=1, output_dim=2).to(device)
    optimiser = optim.Adam(model.parameters(), lr=model.lr)

    # Training loop
    model.train()
    t_start = time.time()
    step = 0
    val_loss_f = float('inf')

    while True:
        t0 = time.time()
        optimiser.zero_grad()

        # Data loss
        outputs = model(X_u_train_th)
        data_loss = model.loss_fn(uv_train_th, outputs)

        # Physics loss
        phys_loss = physics_loss(model, X_f, device=device)

        # Total loss
        loss = data_loss + model.physics_weight * phys_loss

        loss.backward()
        optimiser.step()

        # Check total time spent
        t1 = time.time()
        dt = t1 - t0
        total_time = t1 - t_start

        if step % 100 == 0:
            # Eval val_loss
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_u_val_th)
                val_loss = model.loss_fn(uv_val_th, val_outputs)
                val_loss_f = val_loss.item()
            model.train()
            
            print(f"step {step:05d} | Time {total_time:.1f}s | val_loss: {val_loss_f:e} | data_loss: {data_loss.item():e} | phys_loss: {phys_loss.item():e}")

        step += 1
        
        # Stop condition
        if total_time > TIME_BUDGET:
            break

    print("---")
    print(f"val_loss:         {val_loss_f:.6f}")
    print(f"training_seconds: {total_time:.1f}")
    print(f"num_steps:        {step}")

if __name__ == "__main__":
    fit()

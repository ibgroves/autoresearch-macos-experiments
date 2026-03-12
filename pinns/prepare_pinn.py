import os
import numpy as np

def load_schnakenberg_data(filepath=None):
    if filepath is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(script_dir, "data/schnakenberg_spatial.npz")
    # Load raw data
    data = np.load(filepath, allow_pickle=True)
    x = data['x']  # Shape: (101, 1)
    u1 = data['u1'] # Shape: (101,)
    u2 = data['u2'] # Shape: (101,)
    
    # We will expand dims so they are all shape (N, 1)
    u1 = np.expand_dims(u1, axis=1) if len(u1.shape) == 1 else u1
    u2 = np.expand_dims(u2, axis=1) if len(u2.shape) == 1 else u2
    
    return x, u1, u2

def get_collocation_points(N_f, x_min=0.0, x_max=1.0):
    # Collocation points for physics loss evaluating (1D space)
    x_f = x_min + (x_max - x_min) * np.random.rand(N_f, 1)
    return x_f

def prepare_training_data(x_data, u1_data, u2_data, N_u):
    # Flatten solutions
    u1_star = u1_data.flatten()[:, None]
    u2_star = u2_data.flatten()[:, None]
    uv_star = np.hstack((u1_star, u2_star))

    # All points
    X_star = x_data.copy()

    # Randomly select N_u training points
    idx = np.random.choice(X_star.shape[0], min(N_u, X_star.shape[0]), replace=False)
    X_u_train = X_star[idx, :]
    uv_train = uv_star[idx, :]
    
    return X_star, uv_star, X_u_train, uv_train

import os
import sys
import time
import torch
from pathlib import Path

# Add pokemon_rl/v2 to path so we can import the environment
sys.path.append(os.path.join(os.path.dirname(__file__), "pokemon_rl", "v2"))

try:
    from red_gym_env_v2 import RedGymEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
except ImportError as e:
    print(f"Error importing dependencies: {e}")
    print("Please install requirements: pip install -r pokemon_rl/v2/macos_requirements.txt")
    sys.exit(1)

# Time budget strictly as required by the autoresearch platform
TIME_BUDGET = 300

def verify_macos_env():
    if sys.platform != "darwin":
        raise RuntimeError(f"This script requires macOS with Metal. Detected platform: {sys.platform}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS (Metal Performance Shaders) is not available.")
    print("Environment verified: macOS detected with Metal (MPS) hardware acceleration available.")

def make_env(rank, env_conf):
    def _init():
        env = RedGymEnv(env_conf)
        env.reset(seed=(42 + rank))
        return env
    return _init

def train():
    verify_macos_env()
    
    # Set workdir to rl/
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    if not os.path.exists("PokemonRed.gb"):
        print("CRITICAL: PokemonRed.gb not found in rl/ folder.")
        print("val_loss: 100.000000") # Failure penalty
        return

    ep_length = 2048
    sess_path = Path("runs")
    sess_path.mkdir(exist_ok=True)

    env_config = {
        'headless': True, 'save_final_state': False, 'early_stop': False,
        'action_freq': 24, 'init_state': 'init.state', 'max_steps': ep_length, 
        'print_rewards': False, 'save_video': False, 'fast_video': True, 'session_path': sess_path,
        'gb_path': 'PokemonRed.gb', 'debug': False, 'reward_scale': 0.5, 'explore_weight': 0.25
    }
    
    num_cpu = 4 # Lightweight for 5-minute budget on Mac
    env = SubprocVecEnv([make_env(i, env_config) for i in range(num_cpu)])
    
    # Hyperparameters greppable for the agent
    learning_rate = 3e-4
    n_steps = 512
    batch_size = 64
    
    model = PPO("MultiInputPolicy", env, verbose=0, 
                learning_rate=learning_rate,
                n_steps=n_steps, 
                batch_size=batch_size, 
                n_epochs=1, 
                gamma=0.997, 
                ent_coef=0.01)
    
    print(f"Starting training for {TIME_BUDGET} seconds...")
    t_start = time.time()
    
    # Training in small chunks to check timer
    while (time.time() - t_start) < TIME_BUDGET - 10:
        model.learn(total_timesteps=num_cpu * n_steps, reset_num_timesteps=False)
    
    print("Training budget reached.")
    
    # Metric: val_loss = 100 - score
    # score = exploration + level_sum + badges
    # We'll take the average reward from the last rollout
    # For a simple representative metric:
    try:
        # Get stats from the environment instances
        all_stats = model.env.get_attr("agent_stats")
        final_scores = []
        for instance_stats in all_stats:
            if instance_stats:
                last_stat = instance_stats[-1]
                score = last_stat["coord_count"] * 0.01 + last_stat["levels_sum"] * 0.1 + last_stat["badge"] * 5
                final_scores.append(score)
        
        avg_score = sum(final_scores) / len(final_scores) if final_scores else 0
    except Exception as e:
        print(f"Error calculating metric: {e}")
        avg_score = 0

    val_loss = max(0, 100 - avg_score)
    
    print("---")
    print(f"val_loss:         {val_loss:.6f}")
    print(f"training_seconds: {time.time() - t_start:.1f}")
    print(f"avg_score:        {avg_score:.2f}")

if __name__ == "__main__":
    train()

import os
import sys
import time
import hashlib
import shutil
import torch

def verify_macos_env():
    if sys.platform != "darwin":
        raise RuntimeError(f"This script requires macOS with Metal. Detected platform: {sys.platform}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS (Metal Performance Shaders) is not available.")
    print("Environment verified: macOS detected with Metal (MPS) hardware acceleration available.")

def check_rom():
    rom_path = "PokemonRed.gb"
    expected_sha1 = "ea9bcae617fdf159b045185467ae58b2e4a48b9a"
    
    if not os.path.exists(rom_path):
        print(f"WARNING: {rom_path} not found in project root.")
        return False
    
    with open(rom_path, "rb") as f:
        sha1 = hashlib.sha1(f.read()).hexdigest()
    
    if sha1 != expected_sha1:
        print(f"WARNING: {rom_path} has incorrect SHA1: {sha1}. Expected: {expected_sha1}")
        return False
    
    print(f"ROM verified: {rom_path}")
    return True

def setup_assets():
    v2_path = os.path.join("pokemon_rl", "v2")
    assets = ["events.json", "init.state"]
    
    for asset in assets:
        src = os.path.join(v2_path, asset)
        dst = asset
        if os.path.exists(src):
            if not os.path.exists(dst):
                print(f"Copying {asset} from {v2_path}")
                shutil.copy(src, dst)
            else:
                print(f"{asset} already exists in rl/ folder.")
        else:
            print(f"WARNING: Could not find {src}")

def main():
    print("Preparing RL environment...")
    verify_macos_env()
    
    # We are running from experiments/rl/
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Check for ROM in current or parent dir
    if not check_rom():
        if os.path.exists("../PokemonRed.gb"):
            print("Found ROM in parent directory. Copying to rl/ folder.")
            shutil.copy("../PokemonRed.gb", "PokemonRed.gb")
            check_rom()
    
    setup_assets()
    
    print("\nEnvironment prep complete.")
    print("Note: Ensure all dependencies from pokemon_rl/v2/macos_requirements.txt are installed.")

if __name__ == "__main__":
    main()

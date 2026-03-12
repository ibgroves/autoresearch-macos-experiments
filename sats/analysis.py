import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# script dir
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the TSV (tab-separated, 7 columns: commit, val_loss, memory_gb, status, plot_id, description, cot)
df = pd.read_csv(os.path.join(script_dir, "results.tsv"), sep="\t")
df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
df["status"] = df["status"].str.strip().str.upper()

def plot_phase(data, start_idx, end_idx, phase_name, filename):
    subset = data.iloc[start_idx:end_idx].copy()
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(16, 9))
    plt.style.use('dark_background')
    
    # Filter out crashes for plotting
    valid_subset = subset[subset["status"] != "CRASH"].copy()
    
    # Plot discarded as faint background dots
    disc = valid_subset[valid_subset["status"] == "DISCARD"]
    ax.scatter(disc.index, disc["val_loss"],
               c="#666666", s=15, alpha=0.5, zorder=2, label="Discarded")

    # Plot kept experiments as prominent green dots
    kept_v = valid_subset[valid_subset["status"] == "KEEP"]
    ax.scatter(kept_v.index, kept_v["val_loss"],
               c="#2ecc71", s=80, zorder=4, label="Kept", edgecolors="white", linewidths=0.5)

    # Running minimum step line
    kept_mask = valid_subset["status"] == "KEEP"
    if kept_mask.any():
        k_idx = valid_subset.index[kept_mask]
        k_loss = valid_subset.loc[kept_mask, "val_loss"]
        running_min = k_loss.cummin()
        ax.step(k_idx, running_min, where="post", color="#27ae60",
                linewidth=2.5, alpha=0.8, zorder=3, label="Running best")

        # Label each kept experiment with its description
        for idx, loss in zip(k_idx, k_loss):
            desc = str(valid_subset.loc[idx, "description"]).strip()
            if len(desc) > 40:
                desc = desc[:37] + "..."

            ax.annotate(desc, (idx, loss),
                        textcoords="offset points",
                        xytext=(5, 10), fontsize=9,
                        color="#2ecc71", alpha=0.9,
                        rotation=30, ha="left", va="bottom")

    ax.set_xlabel("Experiment Index", fontsize=12)
    ax.set_ylabel("Validation Loss (log scale)", fontsize=12)
    ax.set_title(f"Autoresearch Progress: {phase_name}", fontsize=16)
    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, which="both", alpha=0.1)

    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename} for phase: {phase_name}")

# Identify baseline rows to split phases
# A new phase starts when an experiment is KEPT and has 'baseline' in its description.
phase_starts = df[(df['status'] == 'KEEP') & (df['description'].str.contains('baseline', case=False, na=False))].index.tolist()

# Ensure first experiment is always a phase start
if 0 not in phase_starts:
    phase_starts.insert(0, 0)

# Add indices for splitting (starts and one past the end)
boundaries = sorted(list(set(phase_starts + [len(df)])))

print(f"Detected phase boundaries at indices: {phase_starts}")

os.makedirs(os.path.join(script_dir, 'progress_phases'), exist_ok=True)

for i in range(len(boundaries) - 1):
    start = boundaries[i]
    end = boundaries[i+1]
    phase_name = df.iloc[start]['description'].strip()
    if not phase_name: phase_name = f"Phase_{i}"
    
    clean_name = "".join(x for x in phase_name if x.isalnum() or x in " -_").strip()
    filename = f"progress_phases/phase_{i}_{clean_name.replace(' ', '_')}.png"
    
    plot_phase(df, start, end, phase_name, filename)

# Also update the main comprehensive plot
plot_phase(df, 0, len(df), "All Experiments (Full History)", "progress.png")

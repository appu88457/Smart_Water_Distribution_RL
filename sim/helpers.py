"""
helpers.py
Utility functions: plotting, logging, rolling average.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
from pathlib import Path


# ── rolling mean ──────────────────────────────────────────────────────
def rolling_mean(data: list, window: int = 20) -> list:
    result = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        result.append(np.mean(data[start : i + 1]))
    return result


# ── reward curve ──────────────────────────────────────────────────────
def plot_rewards(rewards: list, save_path: str = "results/rewards.png"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    smooth = rolling_mean(rewards, window=30)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rewards, color="#90CAF9", alpha=0.4, linewidth=0.8, label="Episode reward")
    ax.plot(smooth,  color="#1565C0", linewidth=2,   label="30-ep rolling avg")
    ax.set_xlabel("Episode",  fontsize=12)
    ax.set_ylabel("Reward",   fontsize=12)
    ax.set_title("RL Training — Reward vs Episodes", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [Plot] Reward curve → {save_path}")


# ── baseline vs RL comparison ─────────────────────────────────────────
def plot_comparison(
    rl_rewards:       list,
    baseline_rewards: list,
    save_path: str = "results/comparison.png",
):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    rl_smooth   = rolling_mean(rl_rewards,       window=30)
    base_smooth = rolling_mean(baseline_rewards, window=30)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rl_smooth,   color="#2E7D32", linewidth=2, label="RL Agent (Q-learning)")
    ax.plot(base_smooth, color="#C62828", linewidth=2, linestyle="--", label="Fixed-rule baseline")
    ax.set_xlabel("Episode",  fontsize=12)
    ax.set_ylabel("Reward (rolling avg)", fontsize=12)
    ax.set_title("RL vs Fixed-Rule Baseline Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [Plot] Comparison chart → {save_path}")


# ── experiment log ────────────────────────────────────────────────────
def save_experiment_log(log: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  [Log]  Experiment log → {path}")

"""
train.py
────────────────────────────────────────────────────────────────────────
Smart Water Distribution — Q-Learning Training Script

Usage
-----
    python train.py                             # uses default config
    python train.py --config configs/qlearning_v2.yaml

MLOps features included
-----------------------
  • Config-driven via YAML (reproducibility)
  • Per-run CSV result logging   (experiment tracking)
  • Per-run JSON experiment log  (experiment tracking)
  • Versioned model saving       (model versioning)
  • Reward + comparison plots    (visualisation)
"""

import argparse
import time
import sys
import os
import pandas as pd
import yaml

# ── path fix so we can import sim/ from project root ──────────────────
sys.path.insert(0, os.path.dirname(__file__))

from sim.environment import WaterEnvironment
from sim.agent       import QLearningAgent
from sim.helpers     import plot_rewards, plot_comparison, save_experiment_log

# ─────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = "configs/qlearning_v1.yaml"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────
def run_baseline(env: WaterEnvironment, episodes: int, steps: int) -> list:
    """
    Fixed-rule baseline: always choose action 2 (equal split).
    Used for comparison only — no learning.
    """
    rewards = []
    for _ in range(episodes):
        env.reset()
        total = 0
        for _ in range(steps):
            _, r, _, _ = env.step(2)   # always equal split
            total += r
        rewards.append(total)
    return rewards


# ─────────────────────────────────────────────────────────────────────
def train(cfg: dict):
    run_id   = cfg["run_id"]
    episodes = cfg["episodes"]
    steps    = cfg["steps_per_ep"]
    seed     = cfg["seed"]
    a_cfg    = cfg["agent"]
    paths    = cfg["paths"]

    print(f"\n{'='*60}")
    print(f"  Run ID  : {run_id}")
    print(f"  Episodes: {episodes}   Steps/ep: {steps}   Seed: {seed}")
    print(f"{'='*60}\n")

    # ── environment & agent ──────────────────────────────────────────
    env   = WaterEnvironment(seed=seed)
    agent = QLearningAgent(
        action_size     = env.action_space_size(),
        learning_rate   = a_cfg["learning_rate"],
        discount_factor = a_cfg["discount_factor"],
        epsilon         = a_cfg["epsilon"],
        epsilon_decay   = a_cfg["epsilon_decay"],
        epsilon_min     = a_cfg["epsilon_min"],
    )

    # ── training loop ────────────────────────────────────────────────
    reward_history = []
    records        = []
    t0             = time.time()

    for ep in range(episodes):
        state      = env.reset()
        total_rwd  = 0
        ep_shortage = 0
        ep_wastage  = 0

        for _ in range(steps):
            action                 = agent.choose_action(state)
            next_state, rwd, _, info = env.step(action)
            agent.learn(state, action, rwd, next_state)
            state      = next_state
            total_rwd += rwd
            ep_shortage += info["shortage"]
            ep_wastage  += info["wastage"]

        agent.decay_epsilon()
        reward_history.append(total_rwd)
        records.append({
            "run_id"   : run_id,
            "episode"  : ep + 1,
            "reward"   : round(total_rwd, 2),
            "epsilon"  : round(agent.epsilon, 4),
            "shortage" : round(ep_shortage, 2),
            "wastage"  : round(ep_wastage,  2),
        })

        if (ep + 1) % 50 == 0:
            avg = sum(reward_history[-50:]) / 50
            print(f"  Ep {ep+1:>4} | Avg reward (last 50): {avg:>8.2f}"
                  f" | ε={agent.epsilon:.3f}")

    elapsed = time.time() - t0
    avg_final = sum(reward_history[-50:]) / 50

    # ── save CSV results ─────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(records).to_csv(paths["results"], index=False)
    print(f"\n  [CSV]  Results → {paths['results']}")

    # ── save model ───────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    agent.save(paths["model"])

    # ── reward plot ──────────────────────────────────────────────────
    plot_rewards(reward_history, save_path=paths["rewards"])

    # ── baseline comparison ──────────────────────────────────────────
    print("\n  Running fixed-rule baseline for comparison …")
    baseline_rewards = run_baseline(WaterEnvironment(seed=seed), episodes, steps)
    plot_comparison(
        reward_history,
        baseline_rewards,
        save_path="results/comparison.png",
    )

    # ── experiment log (JSON) ─────────────────────────────────────────
    os.makedirs("experiments", exist_ok=True)
    log = {
        "run_id"            : run_id,
        "config"            : cfg,
        "elapsed_sec"       : round(elapsed, 2),
        "avg_reward_final50": round(avg_final, 2),
        "q_table_states"    : len(agent.q_table),
    }
    save_experiment_log(log, paths["log"])

    print(f"\n{'='*60}")
    print(f"  Training complete in {elapsed:.1f}s")
    print(f"  Final avg reward (last 50 eps): {avg_final:.2f}")
    print(f"  Q-table size: {len(agent.q_table)} unique states")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Smart Water RL agent")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="Path to YAML config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)

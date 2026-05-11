"""
evaluate.py
────────────────────────────────────────────────────────────────────────
Evaluate a saved RL policy against the fixed-rule baseline.

Usage
-----
    python evaluate.py                            # loads models/policy_v1.pkl
    python evaluate.py --model models/policy_v2.pkl
"""

import argparse
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from sim.environment import WaterEnvironment
from sim.agent       import QLearningAgent

# ─────────────────────────────────────────────────────────────────────
EVAL_EPISODES = 100
STEPS_PER_EP  = 50


def evaluate_policy(agent: QLearningAgent, env: WaterEnvironment) -> dict:
    total_rewards, total_shortages, total_wastage = [], [], []

    for _ in range(EVAL_EPISODES):
        state     = env.reset()
        ep_rwd    = 0
        ep_short  = 0
        ep_waste  = 0

        for _ in range(STEPS_PER_EP):
            action = agent.choose_action(state)   # epsilon=0.01 → mostly greedy
            next_state, rwd, _, info = env.step(action)
            ep_rwd   += rwd
            ep_short += info["shortage"]
            ep_waste += info["wastage"]
            state     = next_state

        total_rewards.append(ep_rwd)
        total_shortages.append(ep_short)
        total_wastage.append(ep_waste)

    return {
        "avg_reward"  : round(np.mean(total_rewards),   2),
        "avg_shortage": round(np.mean(total_shortages), 2),
        "avg_wastage" : round(np.mean(total_wastage),   2),
    }


def evaluate_baseline(env: WaterEnvironment) -> dict:
    total_rewards, total_shortages, total_wastage = [], [], []

    for _ in range(EVAL_EPISODES):
        env.reset()
        ep_rwd   = 0
        ep_short = 0
        ep_waste = 0

        for _ in range(STEPS_PER_EP):
            _, rwd, _, info = env.step(2)   # fixed: equal split
            ep_rwd   += rwd
            ep_short += info["shortage"]
            ep_waste += info["wastage"]

        total_rewards.append(ep_rwd)
        total_shortages.append(ep_short)
        total_wastage.append(ep_waste)

    return {
        "avg_reward"  : round(np.mean(total_rewards),   2),
        "avg_shortage": round(np.mean(total_shortages), 2),
        "avg_wastage" : round(np.mean(total_wastage),   2),
    }


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL policy")
    parser.add_argument("--model", default="models/policy_v1.pkl")
    args = parser.parse_args()

    env   = WaterEnvironment(seed=99)   # fresh seed for fair evaluation
    agent = QLearningAgent()
    agent.epsilon = 0.0                 # fully greedy at eval time
    agent.load(args.model)

    rl_stats   = evaluate_policy(agent, env)
    base_stats = evaluate_baseline(WaterEnvironment(seed=99))

    print("\n" + "="*52)
    print(f"  Evaluation over {EVAL_EPISODES} episodes × {STEPS_PER_EP} steps")
    print("="*52)
    print(f"  {'Metric':<20} {'Fixed-Rule':>12} {'RL Agent':>12}")
    print("  " + "-"*46)
    print(f"  {'Avg Reward':<20} {base_stats['avg_reward']:>12} {rl_stats['avg_reward']:>12}")
    print(f"  {'Avg Shortage':<20} {base_stats['avg_shortage']:>12} {rl_stats['avg_shortage']:>12}")
    print(f"  {'Avg Wastage':<20} {base_stats['avg_wastage']:>12} {rl_stats['avg_wastage']:>12}")
    print("="*52 + "\n")

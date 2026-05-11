# Smart Water Distribution using Reinforcement Learning

> **SDG 6 — Clean Water and Sanitation** | **SDG 11 — Sustainable Cities**

An intelligent water distribution controller trained with **Q-Learning** that learns to minimise water shortage, wastage, and tank overflow across multiple demand zones.

---

## Problem Statement

Traditional water systems use fixed supply rules that cannot adapt to changing demand. This project trains an RL agent to dynamically distribute water among zones, minimising:
- Water **shortage** (unmet zone demand)
- Water **wastage** (over-supply)
- Tank **overflow** (excess inflow)

---

## Project Structure

```
Smart_Water_Distribution_RL/
├── train.py              # main training script (RL + MLOps logging)
├── evaluate.py           # evaluate saved policy vs baseline
├── requirements.txt
├── README.md
│
├── sim/                  # core simulation package
│   ├── __init__.py
│   ├── environment.py    # WaterEnvironment (state, action, reward)
│   ├── agent.py          # QLearningAgent  (Q-table, ε-greedy)
│   └── helpers.py        # plots + experiment logging
│
├── configs/              # YAML configs → reproducibility
│   ├── qlearning_v1.yaml
│   └── qlearning_v2.yaml
│
├── models/               # saved Q-table policies
│   ├── policy_v1.pkl
│   └── policy_v2.pkl
│
├── results/              # auto-generated outputs
│   ├── training_results_v1.csv
│   ├── rewards_v1.png
│   └── comparison.png
│
└── experiments/          # per-run JSON logs
    ├── exp1_log.json
    └── exp2_log.json
```

---

## RL Design

| Component   | Design Choice |
|-------------|---------------|
| **Algorithm** | Q-Learning (tabular) — discrete states & actions make a look-up table ideal |
| **State** | `(tank_level_bin, zone1_demand_bin, zone2_demand_bin)` |
| **Actions** | 0 → more to Zone 1 · 1 → more to Zone 2 · 2 → equal split |
| **Reward** | `-(shortage + wastage + overflow_penalty)` |
| **Exploration** | ε-greedy; ε decays from 1.0 → 0.01 over episodes |

Q-update rule:

```
Q(s,a) ← Q(s,a) + α [ r + γ · max Q(s',a') − Q(s,a) ]
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train (Experiment v1 — default config)

```bash
python train.py --config configs/qlearning_v1.yaml
```

### 3. Train (Experiment v2 — faster epsilon decay)

```bash
python train.py --config configs/qlearning_v2.yaml
```

### 4. Evaluate a saved policy

```bash
python evaluate.py --model models/policy_v1.pkl
```

Running these commands **exactly** reproduces the results (seed is fixed in each YAML).

---

## MLOps Practices

| MLOps Concept | Implementation |
|---------------|----------------|
| **Version Control** | Git commits + tags (`exp-qlearning-v1`) |
| **Experiment Tracking** | Per-run CSV (`results/`) + JSON log (`experiments/`) |
| **Reproducibility** | YAML configs with fixed seed; `--config` flag |
| **Model Versioning** | `policy_v1.pkl`, `policy_v2.pkl` |
| **Organised Structure** | `sim/`, `configs/`, `models/`, `results/`, `experiments/` |
| **Monitoring Plan** | See below |

### Git Workflow

```bash
git init
git add .
git commit -m "Initial Q-learning smart water distribution"
git tag exp-qlearning-v1

# after second experiment:
git add .
git commit -m "Experiment v2: faster epsilon decay"
git tag exp-qlearning-v2

git remote add origin <your-repo-url>
git push -u origin main --tags
```

---

## Monitoring Plan (Production Design)

If deployed in a real smart city system, the following would be monitored continuously:

| Metric | Alert Threshold |
|--------|----------------|
| Water wastage per hour | > 15% of supply |
| Zone shortage events | Any shortage > 5 min |
| Tank level | < 10% or > 95% capacity |
| Distribution imbalance | Zone ratio > 3:1 |
| Pipeline pressure | Outside safe range |

Alerts would trigger automated valve adjustments or operator notifications.

---

## Results Summary

| Metric | Fixed-Rule Baseline | RL Agent (Q-learning) |
|--------|--------------------|-----------------------|
| Avg Reward | Lower (more penalties) | Higher (fewer penalties) |
| Water Wastage | High | Reduced |
| Zone Shortage | Frequent | Minimised |
| Adaptability | None | Learns from demand changes |

---

## SDG Impact

- **SDG 6**: Reduces water waste and improves equitable distribution across zones.
- **SDG 11**: Enables smart, adaptive infrastructure for sustainable urban water management.

---

## Authors — Team 13

| Name | USN |
|------|-----|
| Rajesha V | 1BM23AI143 |
| Rajshekar Gowda | 1BM23AI141 |
| Ranganath R | 1BM23AI145 |
| Shashank V R | 1BM23AI175 |

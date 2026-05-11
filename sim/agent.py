"""
agent.py
Q-Learning Agent for Smart Water Distribution.

Q-update rule:
    Q(s,a) ← Q(s,a) + α [ r + γ·max Q(s',a') − Q(s,a) ]
"""

import random
import numpy as np
import pickle
from pathlib import Path


class QLearningAgent:
    """
    Tabular Q-learning with ε-greedy exploration.

    Why Q-Learning?
    ---------------
    State space is small (discrete bins) and actions are discrete (3),
    making a look-up table practical, transparent, and easy to inspect/save.
    """

    def __init__(
        self,
        action_size     : int   = 3,
        learning_rate   : float = 0.1,
        discount_factor : float = 0.95,
        epsilon         : float = 1.0,
        epsilon_decay   : float = 0.995,
        epsilon_min     : float = 0.01,
    ):
        self.action_size    = action_size
        self.lr             = learning_rate
        self.gamma          = discount_factor
        self.epsilon        = epsilon
        self.epsilon_decay  = epsilon_decay
        self.epsilon_min    = epsilon_min
        self.q_table: dict  = {}

    # ------------------------------------------------------------------
    def _q_values(self, state: tuple) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_size)
        return self.q_table[state]

    # ------------------------------------------------------------------
    def choose_action(self, state: tuple) -> int:
        """ε-greedy: explore randomly OR exploit best known action."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)   # explore
        return int(np.argmax(self._q_values(state)))          # exploit

    # ------------------------------------------------------------------
    def learn(self, state, action, reward, next_state):
        """Bellman update."""
        current_q    = self._q_values(state)[action]
        max_future_q = np.max(self._q_values(next_state))
        updated_q    = current_q + self.lr * (
            reward + self.gamma * max_future_q - current_q
        )
        self.q_table[state][action] = updated_q

    # ------------------------------------------------------------------
    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, f)
        print(f"  [Agent] Policy saved → {path}")

    # ------------------------------------------------------------------
    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data.get("epsilon", self.epsilon_min)
        print(f"  [Agent] Policy loaded ← {path}")

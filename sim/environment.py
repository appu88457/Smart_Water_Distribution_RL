"""
environment.py
Smart Water Distribution Simulator
Simulates a water network with 1 main tank and 2 demand zones.
"""

import random
import numpy as np


class WaterEnvironment:
    """
    State  : (tank_level_bin, zone1_demand_bin, zone2_demand_bin)
    Actions: 0 → more to Zone1 | 1 → more to Zone2 | 2 → equal split
    Reward : -(shortage + wastage + overflow_penalty)
    """

    TANK_CAPACITY = 100          # litres (max)
    TANK_INIT     = 80           # starting level
    MAX_DEMAND    = 30           # per zone per step
    MIN_DEMAND    = 10

    # supply volumes per action (zone1, zone2)
    ACTION_MAP = {
        0: (25, 10),   # prioritise Zone 1
        1: (10, 25),   # prioritise Zone 2
        2: (20, 20),   # balanced
    }

    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.tank_level   = self.TANK_INIT
        self.zone1_demand = random.randint(self.MIN_DEMAND, self.MAX_DEMAND)
        self.zone2_demand = random.randint(self.MIN_DEMAND, self.MAX_DEMAND)
        return self._get_state()

    # ------------------------------------------------------------------
    def _get_state(self):
        """Discretise continuous values into bins."""
        tank_bin    = int(self.tank_level   // 10)   # 0-10
        demand1_bin = int(self.zone1_demand // 10)   # 1-3
        demand2_bin = int(self.zone2_demand // 10)   # 1-3
        return (tank_bin, demand1_bin, demand2_bin)

    # ------------------------------------------------------------------
    def step(self, action: int):
        supply1, supply2 = self.ACTION_MAP[action]

        # ---- shortage (unmet demand) ----------------------------------
        shortage1 = max(0, self.zone1_demand - supply1)
        shortage2 = max(0, self.zone2_demand - supply2)

        # ---- wastage (over-supply) -----------------------------------
        wastage1 = max(0, supply1 - self.zone1_demand)
        wastage2 = max(0, supply2 - self.zone2_demand)
        total_wastage = wastage1 + wastage2

        # ---- tank update --------------------------------------------
        total_consumed = supply1 + supply2
        self.tank_level -= total_consumed * 0.3          # draw-down
        self.tank_level += random.uniform(5, 15)         # inflow (rain/pipe)
        self.tank_level  = max(0, min(self.tank_level, self.TANK_CAPACITY))

        # ---- overflow penalty ---------------------------------------
        overflow_penalty = 20 if self.tank_level >= self.TANK_CAPACITY else 0

        # ---- reward --------------------------------------------------
        reward = -(shortage1 + shortage2 + total_wastage + overflow_penalty)

        # ---- transition to next state --------------------------------
        self.zone1_demand = random.randint(self.MIN_DEMAND, self.MAX_DEMAND)
        self.zone2_demand = random.randint(self.MIN_DEMAND, self.MAX_DEMAND)

        next_state = self._get_state()
        done       = False   # episodic (train.py controls episode length)

        info = {
            "shortage" : shortage1 + shortage2,
            "wastage"  : total_wastage,
            "tank"     : self.tank_level,
        }
        return next_state, reward, done, info

    # ------------------------------------------------------------------
    def action_space_size(self) -> int:
        return len(self.ACTION_MAP)

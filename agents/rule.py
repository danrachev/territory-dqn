import numpy as np
from typing import Optional

# Danger sensor indices (forward, left, right) for each direction the agent faces.
# The sensors themselves are absolute: state[5]=west, state[6]=east, state[7]=north, state[8]=south
SENSORS = {
    0: (7, 5, 6),  # UP
    1: (6, 7, 8),  # RIGHT
    2: (8, 6, 5),  # DOWN
    3: (5, 8, 7),  # LEFT
}

class RuleBasedAgent:
    """Rule-based baseline agent with simple heuristics.

    Uses hand-crafted rules based on trail length, danger detection,
    and territory status to select actions. Used as a stronger baseline
    than random agent.
    This agent does not learn, it only applies a simple "defensive"
    strategy, randomly avoiding obstables, and prefering to return to it's
    territory after a certain trail length.
    Other possible Rule based agents could implement riskier strategies,
    such as going towards dangers, longer trails, or going in one
    particular direction.
    """
    def __init__(self, action_dim: int):
        """Initialize the rule-based agent.

        Args:
            action_dim: Number of possible actions
        """
        self.action_dim = action_dim

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select an action based on hand-crafted rules.

        Rules:
        - If trail is long (>0.2), prefer turning to return to territory by making more frequent turns.
        - If danger detected, don't move in that direction
        - Otherwise, prefer going straight

        Args:
            state: Current state observation (20-dimensional)
            training: Whether in training mode (ignored)

        Returns:
            Selected action index (0=straight, 1=left, 2=right)
        """
        length = state[4]  # Normalized trail length

        # Danger forward, left and right of the agent based on where it's facing
        direction = int(round(state[2] * 4)) % 4
        forward, left, right = SENSORS[direction]
        dangers = np.array([state[forward], state[left], state[right]])

        # If trail is long, prefer turning to return to territory by making more frequent turns
        if length > 0.2:
            # Probabilities: 50% straight, 25% left, 25% right
            probs = np.array([0.5, 0.25, 0.25])
        else:
            # Default: prefer going straight (agent wants to travel continually more than changing directions)
            # Probabilities: 80% straight, 10% left, 10% right
            probs = np.array([0.8, 0.1, 0.1])

        # If danger detected, never move that way
        probs[dangers > 0.5] = 0.0
        if probs.sum() == 0:
            # Everything is dangerous, pick the least bad option
            return int(np.argmin(dangers))

        return int(np.random.choice([0, 1, 2], p=probs / probs.sum()))

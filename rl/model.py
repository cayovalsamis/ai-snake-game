"""
The neural network at the heart of the agent: a Q-network.

Background: In Q-learning, `Q(state, action)` means "the total reward I
expect to collect from now until the episode ends, if I take `action` right
now and then play optimally afterwards." If we knew the true Q-value of every
(state, action) pair, playing well would just mean "always pick the action
with the highest Q-value" — no search, no planning, just a lookup.

The problem: our state space (11 continuous/boolean features) is too large to
store a Q-value table for every possible state, so instead we train a neural
network to *approximate* the Q-function: given a state, it outputs one
Q-value per possible action. That's the "deep" in "Deep Q-Network" (DQN).

The architecture below is intentionally small and boring — two hidden layers
is already overkill for an 11-input problem like this, but it's a shape
you'll recognize everywhere in deep learning: Linear -> activation -> Linear.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class QNet(nn.Module):
    def __init__(self, state_size: int, hidden_size: int, num_actions: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            # No activation on the output layer: Q-values are unbounded real
            # numbers (they're a sum of rewards), not probabilities.
            nn.Linear(hidden_size, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """state: (batch, state_size) -> returns (batch, num_actions) Q-values."""
        return self.network(state)

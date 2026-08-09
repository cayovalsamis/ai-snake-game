"""
The learning algorithm: experience replay + the Bellman equation + gradient
descent on a Q-network. This file is the "how does it actually learn?" half
of the project — model.py just defines the network's shape, this is what
trains it.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import QNet


class ReplayBuffer:
    """Stores past (state, action, reward, next_state, done) transitions.

    Why we need this: if we trained on transitions in the exact order they
    happen, consecutive samples would be highly correlated (e.g. 50 frames in
    a row of "moving up, nothing happens"), which makes gradient descent
    unstable and prone to forgetting older experience. Instead we stash every
    transition in a big buffer and train on random minibatches sampled from
    it — this "experience replay" trick is one of the ideas that made DQN
    work in the first place (Mnih et al., 2015, the Atari DQN paper).
    """

    def __init__(self, capacity: int):
        # deque with maxlen automatically evicts the oldest entry once full,
        # so old (and probably worse-quality, early-training) experience
        # gradually gets replaced by newer experience.
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_size: int,
        num_actions: int,
        hidden_size: int = 256,
        learning_rate: float = 1e-3,
        gamma: float = 0.9,
        buffer_capacity: int = 100_000,
    ):
        # gamma ("discount factor") controls how much the agent cares about
        # future rewards vs. immediate ones. 0.9 means a reward 10 moves from
        # now is worth about 0.9^10 ≈ 35% of the same reward right now — high
        # enough to plan ahead toward food, but not so high that it agonizes
        # over rewards hundreds of moves away.
        self.gamma = gamma
        self.num_actions = num_actions

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = QNet(state_size, hidden_size, num_actions).to(self.device)

        # A second copy of the network, used ONLY to compute Bellman targets
        # in train_step() below, never trained directly by the optimizer.
        # Why: without it, both the "prediction" and the "target" in the loss
        # come from the same network, so every gradient step nudges the very
        # value it's being compared against — a moving target that can cause
        # Q-values to oscillate or drift instead of converging (this is a
        # classic cause of a DQN that plateaus and then gets *worse* over
        # time). Freezing a copy and only updating it in occasional jumps
        # (see update_target_network(), called periodically from train.py)
        # gives the network a stable target to chase for a while at a time.
        self.target_network = QNet(state_size, hidden_size, num_actions).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(buffer_capacity)

    def update_target_network(self) -> None:
        """Copies the current (trained) weights into the frozen target
        network. Call this every so often (e.g. every N episodes) from the
        training loop — not every step, or it would defeat the purpose."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def act(self, state: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy action selection.

        With probability `epsilon`, pick a uniformly random action
        ("exploration" — try things we don't yet know the value of).
        Otherwise, pick the action our network currently rates highest
        ("exploitation" — use what we've learned). `epsilon` starts near 1.0
        (mostly random, since an untrained network's opinions are worthless)
        and decays toward a small value over training (see train.py), so the
        agent gradually shifts from "explore the game" to "play the game".
        """
        if random.random() < epsilon:
            return random.randrange(self.num_actions)

        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state, action, reward, next_state, done) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self, batch_size: int) -> float | None:
        """Samples a minibatch and runs one gradient descent step.

        Returns the loss value (for logging), or None if there isn't enough
        experience in the buffer yet to fill a batch.
        """
        if len(self.replay_buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)
        rewards_t = torch.from_numpy(rewards).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).to(self.device)

        # What our network currently predicts Q(state, action) to be, for the
        # specific actions that were actually taken in this batch.
        predicted_q = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # The Bellman equation: the "true" value of taking `action` in
        # `state` is the immediate reward we got, plus the discounted value
        # of the best action available from wherever we ended up next.
        #   Q(s, a) = reward + gamma * max_a' Q(next_state, a')
        # If the episode ended (done=True), there is no "next state" to
        # bootstrap from, so the target is just the reward.
        with torch.no_grad():
            best_next_q = self.target_network(next_states_t).max(dim=1).values
            target_q = rewards_t + self.gamma * best_next_q * (1.0 - dones_t)

        loss = self.loss_fn(predicted_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save(self.q_network.state_dict(), path)

    def load(self, path: str) -> None:
        self.q_network.load_state_dict(torch.load(path, map_location=self.device))

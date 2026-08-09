"""
Watch a trained agent play, at normal speed, in a regular (non-headless)
Godot window.

Start Godot normally first (same binary as always, no --headless flag), then
from this `rl/` directory:

    uv run play.py --checkpoint checkpoints/best.pt

The agent plays fully greedily (epsilon = 0: always take the action the
network currently rates highest, never explore randomly) since there is no
more learning to do here, we just want to see the best behavior it found.
"""

from __future__ import annotations

import argparse

from agent import DQNAgent
from env_client import NUM_ACTIONS, STATE_SIZE, GodotSnakeEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=256)
    args = parser.parse_args()

    agent = DQNAgent(state_size=STATE_SIZE, num_actions=NUM_ACTIONS, hidden_size=args.hidden_size)
    agent.load(args.checkpoint)
    print(f"Loaded {args.checkpoint}")

    env = GodotSnakeEnv()
    print("Connected. Watch the Godot window!")

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        done = False
        while not done:
            action = agent.act(state, epsilon=0.0)
            state, _reward, done, info = env.step(action)
        print(f"episode {episode}: score {info['score']}, moves {info['moves']}")

    env.close()


if __name__ == "__main__":
    main()

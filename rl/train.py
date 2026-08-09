"""
The main training loop: this is where env_client.py (the game), model.py
(the network) and agent.py (the learning algorithm) all come together.

Before running this, Godot needs to already be running headless with the
RLBridge node listening for a connection:

    "/home/cayo/.local/share/Steam/steamapps/common/Godot Engine/godot.x11.opt.tools.64" \
        --headless --path /home/cayo/godot/ai-snake-game

Then, in another terminal, from this `rl/` directory:

    uv run train.py

Every run's hyperparameters, per-episode metrics, and end-of-run summary are
recorded under history/ (see runlog.py) so you can compare runs later with
`uv run compare_runs.py`. Give a run a memorable name with --run-name.

See README.md for more detail and the full set of options below.
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt

from agent import DQNAgent
from env_client import NUM_ACTIONS, STATE_SIZE, GodotSnakeEnv
from runlog import RunLogger


def epsilon_for_episode(episode: int, eps_start: float, eps_end: float, decay_episodes: int) -> float:
    fraction = min(1.0, episode / decay_episodes)
    return eps_start + fraction * (eps_end - eps_start)


def running_mean(values: list[float], window: int) -> float:
    tail = values[-window:]
    return sum(tail) / len(tail)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.9)
    # Epsilon-greedy exploration schedule: epsilon starts at eps_start (1.0 =
    # always explore, since an untrained network's Q-values are meaningless)
    # and decays linearly to eps_end over the first eps_decay_episodes games.
    # eps_end is intentionally NOT 0: a small permanent chance of a random
    # action keeps comparing alternatives at every state for the entire run,
    # guarding against the policy locking onto a mediocre habit early and
    # never being corrected (see the training-run analysis in the project
    # history/discussion for why this mattered here in practice).
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-episodes", type=int, default=150)
    # How often (in episodes) to sync the target network to the live one.
    # See agent.py's update_target_network() for why this exists.
    parser.add_argument("--target-update-every", type=int, default=25)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--history-dir", type=str, default="history")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional label appended to this run's history/ directory name.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable the live matplotlib plot (useful for headless smoke tests).",
    )
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(args.checkpoint_dir, "best.pt")
    latest_checkpoint_path = os.path.join(args.checkpoint_dir, "latest.pt")

    logger = RunLogger(vars(args), history_dir=args.history_dir, run_name=args.run_name)
    print(f"Logging this run to {logger.run_dir}")

    print("Connecting to Godot at 127.0.0.1:9999 ...")
    env = GodotSnakeEnv()
    print("Connected. Starting training.")

    agent = DQNAgent(
        state_size=STATE_SIZE,
        num_actions=NUM_ACTIONS,
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
    )

    scores: list[float] = []
    best_score = -1

    if not args.no_plot:
        plt.ion()
        fig, ax = plt.subplots()
        ax.set_xlabel("Episode")
        ax.set_ylabel("Score")
        ax.set_title("Snake DQN training progress")

    try:
        for episode in range(1, args.episodes + 1):
            state = env.reset()
            epsilon = epsilon_for_episode(episode, args.eps_start, args.eps_end, args.eps_decay_episodes)

            done = False
            losses: list[float] = []
            while not done:
                action = agent.act(state, epsilon)
                next_state, reward, done, info = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                state = next_state

                loss = agent.train_step(args.batch_size)
                if loss is not None:
                    losses.append(loss)

            if episode % args.target_update_every == 0:
                agent.update_target_network()

            score = info["score"]
            moves = info["moves"]
            scores.append(score)

            if score > best_score:
                best_score = score
                agent.save(best_checkpoint_path)
            agent.save(latest_checkpoint_path)

            avg_loss = sum(losses) / len(losses) if losses else 0.0
            mean_score_50 = running_mean(scores, 50)
            logger.log_episode(episode, score, moves, epsilon, avg_loss)
            print(
                f"episode {episode:5d}  score {score:3d}  moves {moves:4d}  "
                f"epsilon {epsilon:.3f}  avg_loss {avg_loss:.4f}  "
                f"mean_score(last 50) {mean_score_50:.2f}"
            )

            if not args.no_plot:
                ax.clear()
                ax.plot(scores, label="score", alpha=0.4)
                if len(scores) >= 2:
                    means = [running_mean(scores[: i + 1], 50) for i in range(len(scores))]
                    ax.plot(means, label="mean (last 50)")
                ax.set_xlabel("Episode")
                ax.set_ylabel("Score")
                ax.set_title("Snake DQN training progress")
                ax.legend(loc="upper left")
                plt.pause(0.001)
    finally:
        # Written even on Ctrl+C / a crash, so an interrupted run still
        # leaves a comparable, summarized record instead of nothing.
        summary = logger.finalize({"best.pt": best_checkpoint_path, "latest.pt": latest_checkpoint_path})
        print(f"Run summary: {summary}")
        env.close()

    if not args.no_plot:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()

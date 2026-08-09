# Snake RL

A Deep Q-Network (DQN) that learns to play the Godot snake game in
`../scripts/game.gd`. See that file and `../scripts/rl_bridge.gd` for the
Godot side; this directory is the Python side.

## How it fits together

```
Godot (the game / "environment")  <---TCP, JSON lines--->  Python (the "brain")
scripts/game.gd    - game rules, reward calculation                 |
scripts/rl_bridge.gd - socket server, forwards reset()/step()       |
                                                                     v
                                                   env_client.py - socket client
                                                   model.py      - the Q-network
                                                   agent.py      - DQN algorithm
                                                   train.py      - training loop
                                                   play.py       - watch it play
```

Read the files roughly in that order (`env_client.py` → `model.py` →
`agent.py` → `train.py`) — each one is heavily commented with not just what
it does but *why*, since this project doubles as an RL learning example.

## Setup

Dependencies (`torch`, `numpy`, `matplotlib`) are already declared in
`pyproject.toml` and managed with [`uv`](https://docs.astral.sh/uv/). Nothing
to install manually — `uv run ...` (below) creates the virtual environment on
first use automatically.

## Training

1. Start Godot **headless** (no window, uncapped frame rate, so training runs
   as fast as the CPU allows instead of waiting on rendering):

   ```
   "/home/cayo/.local/share/Steam/steamapps/common/Godot Engine/godot.x11.opt.tools.64" \
       --headless --path /home/cayo/godot/ai-snake-game
   ```

2. In another terminal, from this `rl/` directory, start training:

   ```
   uv run train.py
   ```

   This opens a live-updating plot of score per episode and its running
   average, prints a line per episode, and saves the best-scoring model to
   `checkpoints/best.pt` (and the most recent one to `checkpoints/latest.pt`).

   Every run is also recorded under `history/<timestamp>[_run-name]/`
   (config, per-episode metrics, a summary, and a copy of the checkpoints —
   see `runlog.py`), so you can compare runs later with different
   hyperparameters instead of relying on memory:

   ```
   uv run train.py --run-name baseline
   # ...change some hyperparameters...
   uv run train.py --run-name target-net-v2
   uv run compare_runs.py
   ```

   Useful flags: `--episodes N`, `--batch-size N`, `--eps-start N`,
   `--eps-end N`, `--eps-decay-episodes N`, `--target-update-every N`,
   `--run-name NAME`, `--no-plot` (skip the matplotlib window, e.g. for a
   quick headless smoke test). Run `uv run train.py --help` for the full list.

   Expect scores to be near-random for the first ~50-100 episodes (mostly
   exploration + an untrained network), then start climbing as epsilon decays
   and the replay buffer fills with useful experience. Don't expect strong
   play before several hundred to a couple thousand episodes — this is a
   from-scratch DQN with no pretraining.

## Watching the trained agent play

1. Start Godot **normally** (no `--headless` — you want to see the window):

   ```
   "/home/cayo/.local/share/Steam/steamapps/common/Godot Engine/godot.x11.opt.tools.64" \
       --path /home/cayo/godot/ai-snake-game
   ```

2. In another terminal:

   ```
   uv run play.py --checkpoint checkpoints/best.pt
   ```

   The agent plays fully greedily (no random exploration) at normal game
   speed so you can watch it. Manual keyboard control automatically comes
   back the moment this script disconnects (see `rl_bridge.client_connected`
   in `scripts/game.gd`).

## The reward function (what the agent is actually optimizing)

Defined in `game.gd`'s `step()`:

- `+10` for eating food (drives `player_score` up)
- `-10` for dying (wall or self collision), or for a "timeout" (wandering too
  long without eating — a safety net so an untrained agent can't loop forever
  and stall training on one endless episode)
- `-0.01` for every other move (directly encodes "minimize `player_moves`"
  into the objective the agent is trained on)

## Ideas to try next

- **Reward shaping**: add a small `+`/`-` reward for moving closer to /
  further from the food each step (Manhattan distance delta). Sparse rewards
  (only on food/death) are the "textbook" version and what's implemented
  here, but distance shaping usually speeds up early learning noticeably on a
  large 32x32 grid like this one.
- **Larger/different state**: swap the hand-crafted 11-feature state for a
  local window around the snake's head, or the full grid + a convolutional
  network, and compare how much longer it takes to learn.

Already implemented (previously listed here as follow-ups):
- A target network (`agent.py`'s `update_target_network()`, synced every
  `--target-update-every` episodes) — added after a first 1000-episode run
  plateaued around episode 200-250 and then *declined*, a signature of the
  "moving target" instability vanilla DQN is prone to without one.
- A non-zero `--eps-end` floor (default `0.05`, not `0`) — a permanently
  small chance of a random action, so the policy keeps re-checking
  alternatives at every state instead of locking onto a habit early and
  never revisiting it.

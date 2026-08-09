"""
A thin Python wrapper around the TCP socket that scripts/rl_bridge.gd exposes
inside the running Godot process.

Why this file exists: in "real" RL work you would install a package like
`gymnasium` and get an `Env` class with `reset()` / `step()` for free. Here,
the "environment" is a whole separate program (Godot) running the actual game
rules, so we write our own tiny client that talks to it over a socket and
exposes the exact same reset()/step() shape. That's deliberate: once you
understand this file, you understand what a Gym environment is doing under
the hood, just without the extra abstraction layers.

Wire protocol (matches rl_bridge.gd): one JSON object per line, over TCP.
  -> {"cmd": "reset"}
  <- {"state": [...]}
  -> {"cmd": "step", "action": 0|1|2}
  <- {"state": [...], "reward": float, "done": bool, "score": int, "moves": int}
"""

from __future__ import annotations

import json
import socket
import time

import numpy as np

HOST = "127.0.0.1"
PORT = 9999

# Relative action IDs the Godot side understands (see game.gd _action_to_direction).
ACTION_STRAIGHT = 0
ACTION_TURN_RIGHT = 1
ACTION_TURN_LEFT = 2
NUM_ACTIONS = 3

# Size of the feature vector produced by game.gd's get_state().
STATE_SIZE = 11


class GodotSnakeEnv:
    """A minimal, Gymnasium-shaped environment backed by a running Godot process.

    Usage mirrors gymnasium.Env:
        env = GodotSnakeEnv()
        state = env.reset()
        next_state, reward, done, info = env.step(action)
    """

    def __init__(self, host: str = HOST, port: int = PORT, connect_timeout: float = 30.0):
        # Godot might still be starting up when this script launches, so retry
        # the connection for a while instead of failing immediately.
        deadline = time.monotonic() + connect_timeout
        last_error: OSError | None = None
        sock: socket.socket | None = None
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection((host, port), timeout=5.0)
                break
            except OSError as exc:
                last_error = exc
                time.sleep(0.5)
        if sock is None:
            raise ConnectionError(
                f"Could not connect to Godot at {host}:{port} within "
                f"{connect_timeout:.0f}s. Is Godot running with the RLBridge "
                f"node in the scene? (Last error: {last_error})"
            ) from last_error

        # Disable Nagle's algorithm: we send tiny messages and want the reply
        # as fast as possible, not buffered waiting for more data to batch.
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self._buffer = ""

    def reset(self) -> np.ndarray:
        response = self._request({"cmd": "reset"})
        return np.array(response["state"], dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        response = self._request({"cmd": "step", "action": int(action)})
        next_state = np.array(response["state"], dtype=np.float32)
        reward = float(response["reward"])
        done = bool(response["done"])
        info = {"score": response["score"], "moves": response["moves"]}
        return next_state, reward, done, info

    def close(self) -> None:
        self._sock.close()

    def _request(self, message: dict) -> dict:
        self._sock.sendall((json.dumps(message) + "\n").encode("utf-8"))
        return self._read_line()

    def _read_line(self) -> dict:
        while "\n" not in self._buffer:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("Godot closed the connection unexpectedly")
            self._buffer += chunk.decode("utf-8")
        line, self._buffer = self._buffer.split("\n", 1)
        return json.loads(line)

    def __enter__(self) -> "GodotSnakeEnv":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

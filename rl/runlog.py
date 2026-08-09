"""
Tracks one training run's hyperparameters, per-episode metrics, and summary
statistics on disk, so different runs (different hyperparameters) can be
compared later instead of relying on memory or terminal scrollback.

Each run gets its own directory under history/, named by timestamp (plus an
optional label you pass via --run-name):

    history/20260809_201500_baseline/
        config.json    - every hyperparameter the run was started with
        metrics.csv    - one row per episode: episode,score,moves,epsilon,avg_loss
        summary.json   - aggregate stats, written when the run ends
        best.pt / latest.pt - copies of the checkpoints this run produced

See compare_runs.py for a script that reads these back out and tabulates them.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from datetime import datetime


class RunLogger:
    def __init__(self, config: dict, history_dir: str = "history", run_name: str | None = None):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{timestamp}_{run_name}" if run_name else timestamp
        self.run_dir = os.path.join(history_dir, dir_name)
        os.makedirs(self.run_dir, exist_ok=True)

        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        # Opened once and flushed after every write (not just at the end) so
        # a run that's interrupted (Ctrl+C, crash) still leaves a readable
        # partial record instead of nothing at all.
        self._metrics_path = os.path.join(self.run_dir, "metrics.csv")
        self._metrics_file = open(self._metrics_path, "w", newline="")
        self._csv = csv.writer(self._metrics_file)
        self._csv.writerow(["episode", "score", "moves", "epsilon", "avg_loss"])

    def log_episode(self, episode: int, score: int, moves: int, epsilon: float, avg_loss: float) -> None:
        self._csv.writerow([episode, score, moves, f"{epsilon:.5f}", f"{avg_loss:.5f}"])
        self._metrics_file.flush()

    def finalize(self, checkpoint_paths: dict[str, str]) -> dict:
        """Computes summary stats from metrics.csv, writes summary.json, and
        copies the given {name: path} checkpoints into this run's directory.
        Returns the summary dict (handy for printing at the end of a run)."""
        self._metrics_file.close()

        scores: list[int] = []
        with open(self._metrics_path) as f:
            for row in csv.DictReader(f):
                scores.append(int(row["score"]))

        summary = _summarize(scores)
        with open(os.path.join(self.run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        for name, path in checkpoint_paths.items():
            if os.path.exists(path):
                shutil.copy(path, os.path.join(self.run_dir, name))

        return summary


def _running_mean(values: list[int], window: int) -> list[float]:
    means = []
    for i in range(len(values)):
        tail = values[max(0, i - window + 1) : i + 1]
        means.append(sum(tail) / len(tail))
    return means


def _summarize(scores: list[int], window: int = 50) -> dict:
    if not scores:
        return {"episodes": 0}

    means = _running_mean(scores, window)
    peak_value = max(means)
    peak_episode = means.index(peak_value) + 1  # episodes are 1-indexed
    final_value = means[-1]
    decline_pct = 0.0 if peak_value == 0 else (peak_value - final_value) / peak_value * 100

    return {
        "episodes": len(scores),
        "best_single_episode_score": max(scores),
        f"peak_mean_score_last_{window}": round(peak_value, 2),
        "peak_at_episode": peak_episode,
        f"final_mean_score_last_{window}": round(final_value, 2),
        "decline_from_peak_pct": round(decline_pct, 1),
    }

"""
Lists every training run recorded under history/ (see runlog.py) and prints
a table comparing their hyperparameters and results, so you can see at a
glance what changed between runs and what effect it had.

Usage (from this rl/ directory):
    uv run compare_runs.py
"""

from __future__ import annotations

import glob
import json
import os

# Which fields to show, in order: (key in config.json or summary.json, column header).
COLUMNS = [
    ("run_dir", "run"),
    ("episodes", "episodes"),
    ("eps_start", "eps_start"),
    ("eps_end", "eps_end"),
    ("eps_decay_episodes", "eps_decay"),
    ("target_update_every", "tgt_update"),
    ("gamma", "gamma"),
    ("batch_size", "batch"),
    ("best_single_episode_score", "best_score"),
    ("peak_mean_score_last_50", "peak_mean50"),
    ("peak_at_episode", "peak_ep"),
    ("final_mean_score_last_50", "final_mean50"),
    ("decline_from_peak_pct", "decline_%"),
]


def load_runs(history_dir: str = "history") -> list[dict]:
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(history_dir, "*"))):
        config_path = os.path.join(run_dir, "config.json")
        summary_path = os.path.join(run_dir, "summary.json")
        if not (os.path.exists(config_path) and os.path.exists(summary_path)):
            continue  # run never finished (no summary written) — skip it
        with open(config_path) as f:
            config = json.load(f)
        with open(summary_path) as f:
            summary = json.load(f)
        runs.append({"run_dir": os.path.basename(run_dir), **config, **summary})
    return runs


def main() -> None:
    runs = load_runs()
    if not runs:
        print("No completed runs found under history/. Run train.py first.")
        return

    header = [label for _, label in COLUMNS]
    rows = [[str(run.get(key, "-")) for key, _ in COLUMNS] for run in runs]

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]

    def fmt_row(cells: list[str]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(cells, widths))

    print(fmt_row(header))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))


if __name__ == "__main__":
    main()

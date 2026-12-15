"""Measure historical pilot champions under their generation's training context.

This is a pre-HOF diagnostic, not an experiment result. For each generation of
the completed pilot, it rebuilds the evaluated population, selects the recorded
fitness champion, and replays that champion against the generation's actual
shared opponents using the stored common-random-number schedule.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import leduc_core as core
from leduc_checkpoints import (
    environment_fingerprint,
    load_generation_checkpoint,
    population_from_checkpoint,
    source_sha256,
)
from leduc_evolution import _draw_match_seeds


DEFAULT_PILOT_ROOT = (
    Path.home() / "thesis_runs" / "pilot" / "pilot_budget_20260810"
)
DEFAULT_OUTPUT_DIR = Path("measurements") / "hof_precommit"


def _frequency_bin(frequency: float) -> str:
    if frequency < 1 / 3:
        return "low"
    if frequency < 2 / 3:
        return "medium"
    return "high"


class _TrackingMemory(core.OpponentMemory):
    instances: list["_TrackingMemory"] = []

    def __init__(self, memory_level: int, window: int):
        super().__init__(memory_level, window)
        self.observed_raises: list[int] = []
        self.observed_folds: list[int] = []
        self.instances.append(self)

    def record_hand(self, opp_raised: bool, opp_folded: bool):
        self.observed_raises.append(int(opp_raised))
        self.observed_folds.append(int(opp_folded))
        super().record_hand(opp_raised, opp_folded)


@contextmanager
def _capture_match_memories():
    _TrackingMemory.instances = []
    with patch.object(core, "OpponentMemory", _TrackingMemory):
        yield _TrackingMemory.instances


def _champion_action_counts(checkpoint: dict) -> tuple[int, int, int]:
    population = population_from_checkpoint(checkpoint)
    champion_index = int(np.argmax(checkpoint["fitness"]))
    champion = population[champion_index]
    current_indices = checkpoint["current_opponent_indices"]
    opponents = [population[int(index)] for index in current_indices]
    opponents.extend(
        core.TabularBot(
            checkpoint["memory_level"], checkpoint["memory_window"],
            genome=checkpoint["hof_archive_genomes"][int(index)].copy(),
        )
        for index in checkpoint["hof_opponent_indices"]
    )
    if len(opponents) != checkpoint["shared_opponent_count"]:
        raise RuntimeError("Checkpoint opponent components do not match shared count")
    match_seeds = _draw_match_seeds(
        opponents, np.random.default_rng(checkpoint["evaluation_seed"])
    )

    raised = folded = hands = 0
    for opponent, match_seed in zip(opponents, match_seeds):
        with _capture_match_memories() as memories:
            core.play_match(
                champion,
                opponent,
                checkpoint["hands_per_opponent"],
                np.random.default_rng(int(match_seed)),
            )
        if len(memories) != 2:
            raise RuntimeError(f"Expected two match memories, found {len(memories)}")
        # bot_b's memory records bot_a's actions; champion is always bot_a here.
        champion_record = memories[1]
        raised += sum(champion_record.observed_raises)
        folded += sum(champion_record.observed_folds)
        hands += len(champion_record.observed_raises)
    return raised, folded, hands


def _checkpoint_files(run_dir: Path) -> list[Path]:
    files = list(run_dir.glob("gen_*.npz"))
    return sorted(files, key=lambda path: int(path.stem.split("_")[-1]))


def measure(pilot_root: Path) -> list[dict]:
    rows = []
    run_dirs = sorted(path for path in pilot_root.iterdir() if path.is_dir())
    if not run_dirs:
        raise FileNotFoundError(f"No condition run directories under {pilot_root}")

    for run_dir in run_dirs:
        for checkpoint_file in _checkpoint_files(run_dir):
            checkpoint = load_generation_checkpoint(checkpoint_file)
            raised, folded, hands = _champion_action_counts(checkpoint)
            raise_frequency = raised / hands
            fold_frequency = folded / hands
            rows.append({
                "condition": checkpoint["condition_name"],
                "hof_enabled": checkpoint["hof_enabled"],
                "run_seed": checkpoint["run_seed"],
                "generation": checkpoint["generation"],
                "champion_index": int(np.argmax(checkpoint["fitness"])),
                "hands": hands,
                "raise_frequency": raise_frequency,
                "raise_bin": _frequency_bin(raise_frequency),
                "fold_frequency": fold_frequency,
                "fold_bin": _frequency_bin(fold_frequency),
                "checkpoint": str(checkpoint_file.resolve()),
            })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary_markdown(rows: list[dict], pilot_root: Path) -> str:
    modes = {bool(row["hof_enabled"]) for row in rows}
    if len(modes) != 1:
        raise ValueError("A champion diagnostic cannot mix HOF and non-HOF runs")
    mode = "post-HOF" if modes.pop() else "pre-HOF"
    lines = [
        "# Historical champion action-frequency diagnostic",
        "",
        f"Status: **{mode} diagnostic, not a tournament result.** Each row uses",
        "the completed pilot's actual generation champion, shared opponents,",
        "hands-per-opponent and stored common-random-number schedule.",
        "",
        "Action statistics use the memory encoding exactly: `raised` means at",
        "least one raise during a hand; `folded` means the entrant folded that hand.",
        "Frequencies are therefore conditional on this training opponent distribution,",
        "not opponent-independent properties of a genome.",
        "",
        f"- generated_at: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- pilot_root: `{pilot_root.resolve()}`",
        f"- code_sha256: `{source_sha256()}`",
        f"- environment: `{json.dumps(environment_fingerprint(), sort_keys=True)}`",
        "",
        "| condition | generations | raise low/medium/high | fold low/medium/high | median raise | median fold |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in sorted({row["condition"] for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        raise_counts = [sum(row["raise_bin"] == name for row in selected)
                        for name in ("low", "medium", "high")]
        fold_counts = [sum(row["fold_bin"] == name for row in selected)
                       for name in ("low", "medium", "high")]
        median_raise = float(np.median([row["raise_frequency"] for row in selected]))
        median_fold = float(np.median([row["fold_frequency"] for row in selected]))
        lines.append(
            f"| {condition} | {len(selected)} | {'/'.join(map(str, raise_counts))} | "
            f"{'/'.join(map(str, fold_counts))} | {median_raise:.3f} | {median_fold:.3f} |"
        )
    lines.extend([
        "",
        "Interpretation was frozen before the HOF re-run: champion-only HOF can",
        "broaden historical strategy exposure without necessarily broadening these",
        "two coarse action-frequency marginals. If historical champions remain",
        "concentrated in the same bins and the post-HOF profile remains concentrated,",
        "that is a predicted representation limitation, not permission to tune HOF",
        "again. If champions span additional bins, the prediction is falsified and",
        "the post-HOF profile must show whether training actually uses that diversity.",
        "",
        "Raw generation-level values are in `champion_behavior.csv`.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-root", type=Path, default=DEFAULT_PILOT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows = measure(args.pilot_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "champion_behavior.csv", rows)
    (args.output_dir / "champion_behavior.md").write_text(
        _summary_markdown(rows, args.pilot_root), encoding="utf-8"
    )
    print(f"Measured {len(rows)} historical champions")
    print(args.output_dir / "champion_behavior.md")


if __name__ == "__main__":
    main()

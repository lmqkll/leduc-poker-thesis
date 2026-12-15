"""Create a reproducible before/after comparison of the two pilot runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / "measurements" / "pilot"
OLD = ROOT / "pilot_budget_20260810"
HOF = ROOT / "pilot_hof_20260810"
OUTPUT = HOF / "hof_comparison.md"


def _curves(run_dir: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    with (run_dir / "learning_curves.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = {
                "generation": int(row["generation"]),
                "training_hands": int(row["training_hands"]),
                "validation": float(row["validation_score"]),
            }
            grouped.setdefault(row["condition"], []).append(parsed)
    return grouped


def _profiles(run_dir: Path) -> dict[tuple[str, int], dict]:
    rows = json.loads((run_dir / "memory_profiles.json").read_text(encoding="utf-8"))
    return {
        (row["condition"], int(row["training_hands"])): row["profile"]
        for row in rows
    }


def _effective_bins(shares) -> float:
    values = np.asarray(shares, dtype=float)
    return float(1.0 / np.square(values).sum())


def _trailing_mean(rows: list[dict], generation: int, window: int = 20) -> float:
    values = [row["validation"] for row in rows if row["generation"] <= generation]
    return float(np.mean(values[-window:]))


def _trailing_slope(rows: list[dict], generation: int, window: int) -> float:
    values = [row["validation"] for row in rows if row["generation"] <= generation]
    selected = np.asarray(values[-window:], dtype=float)
    return float(np.polyfit(np.arange(len(selected)), selected, 1)[0])


def main() -> None:
    old_curves, hof_curves = _curves(OLD), _curves(HOF)
    old_profiles, hof_profiles = _profiles(OLD), _profiles(HOF)
    conditions = sorted(old_curves)
    budgets = sorted({row["training_hands"] for rows in old_curves.values() for row in rows
                      if (row["training_hands"] in
                          {key[1] for key in old_profiles})})

    lines = [
        "# HOF pilot comparison",
        "",
        "This compares the single pre-HOF and single post-HOF pilots. It is a",
        "diagnostic for freezing the training design, not a multi-seed result.",
        "The post-HOF run used the same candidate budgets, condition seeds,",
        "validation ruler and profiling schedule. HOF was pre-committed and is",
        "not tuned again based on this table.",
        "",
        "## Validation",
        "",
        "| condition | hands | old point | HOF point | delta | old trailing-20 | HOF trailing-20 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in conditions:
        old_by_hands = {row["training_hands"]: row for row in old_curves[condition]}
        hof_by_hands = {row["training_hands"]: row for row in hof_curves[condition]}
        for budget in budgets:
            old = old_by_hands[budget]
            new = hof_by_hands[budget]
            old_trailing = _trailing_mean(old_curves[condition], old["generation"])
            new_trailing = _trailing_mean(hof_curves[condition], new["generation"])
            lines.append(
                f"| {condition} | {budget:,} | {old['validation']:+.4f} | "
                f"{new['validation']:+.4f} | {new['validation'] - old['validation']:+.4f} | "
                f"{old_trailing:+.4f} | {new_trailing:+.4f} |"
            )

    lines.extend([
        "",
        "### M0 curve-shape sensitivity",
        "",
        "Slopes are validation payoff per generation. They are reported over",
        "several windows because the original pilot showed that one post-hoc",
        "window can reverse the sign near a candidate cutoff.",
        "",
        "| hands | run | slope-10 | slope-20 | slope-30 | slope-40 |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for budget in budgets:
        for label, curves in (("old", old_curves), ("HOF", hof_curves)):
            row = next(item for item in curves["M0"]
                       if item["training_hands"] == budget)
            slopes = [_trailing_slope(curves["M0"], row["generation"], window)
                      for window in (10, 20, 30, 40)]
            lines.append(
                f"| {budget:,} | {label} | "
                + " | ".join(f"{value:+.5f}" for value in slopes) + " |"
            )

    lines.extend([
        "",
        "HOF M0 equal-length late segments (validation mean):",
        "",
        "| generations | training-hand interval | mean | max |",
        "|---|---|---:|---:|",
    ])
    for start, stop in ((68, 136), (136, 204), (204, 272)):
        values = [row["validation"] for row in hof_curves["M0"]
                  if start <= row["generation"] < stop]
        lines.append(
            f"| {start}-{stop - 1} | {(start + 1) * 30000:,}-"
            f"{stop * 30000:,} | {np.mean(values):+.4f} | {np.max(values):+.4f} |"
        )

    lines.extend([
        "",
        "## Training-distribution profiles",
        "",
        "Effective bins are `1 / sum(p_bin^2)`: the number equals `k` when",
        "traffic is uniform across exactly `k` bins. These remain T4 training",
        "diagnostics and must not be substituted for C6 tournament profiles.",
        "",
        "| condition | hands | old effective bins | HOF effective bins | delta | old max share | HOF max share | old empty | HOF empty |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for condition in conditions:
        for budget in budgets:
            old = old_profiles[(condition, budget)]
            new = hof_profiles[(condition, budget)]
            old_effective = _effective_bins(old["bin_shares"])
            new_effective = _effective_bins(new["bin_shares"])
            lines.append(
                f"| {condition} | {budget:,} | {old_effective:.3f} | "
                f"{new_effective:.3f} | {new_effective - old_effective:+.3f} | "
                f"{max(old['bin_shares']):.2%} | {max(new['bin_shares']):.2%} | "
                f"{old['empty_bins'] or '-'} | {new['empty_bins'] or '-'} |"
            )

    lines.extend([
        "",
        "## Frozen interpretation boundary",
        "",
        "A concentrated post-HOF profile is consistent with the pre-registered",
        "mechanism diagnostic: historical champions may vary while remaining in",
        "the same coarse raise/fold margins. It is reported as a representation",
        "limitation, not followed by another HOF tuning pass. Point estimates in",
        "this file come from one pilot seed per condition and are not thesis",
        "treatment-effect estimates.",
        "",
    ])
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote hof_comparison.md")


if __name__ == "__main__":
    main()

"""Replay the three archived tournaments' population dynamics without training."""
import csv
from pathlib import Path

import numpy as np

from src.leduc_replicator import run_replicator, uniform_initial_shares

DATA = Path(__file__).resolve().parent / "data"
SEEDS = (101, 202, 303)
CONDITIONS = ("M0", "M1", "M1-long", "M2")


def replay(seed, reference):
    with (DATA / f"payoff_{seed}.csv").open(newline="", encoding="utf-8-sig") as f:
        header, *rows = csv.reader(f)
    names = header[1:]
    if [row[0] for row in rows] != names or len(set(names)) != 10:
        raise ValueError(f"Unexpected payoff matrix labels for seed {seed}")
    matrix = np.array([row[1:] for row in rows], dtype=float)
    result = run_replicator(matrix, uniform_initial_shares(len(names)),
                            steps=10_000, epsilon=1e-6)
    metrics = {}
    for i, name in enumerate(names):
        expected = reference[seed, name]
        mean = result.time_averaged_share[i]
        crossing = result.time_to_extinction[i]
        np.testing.assert_allclose(mean, float(expected["time_averaged_share"]),
                                   rtol=1e-9, atol=0, err_msg=f"{seed} {name}")
        if ("" if crossing is None else str(crossing)) != expected["time_to_extinction"]:
            raise ValueError(f"Threshold crossing differs for {seed} {name}")
        metrics[name] = (mean, crossing)
    return metrics


def main():
    with (DATA / "primary_survival_metrics.csv").open(newline="", encoding="utf-8-sig") as f:
        reference = {(int(r["seed"]), r["entrant"]): r for r in csv.DictReader(f)}
    memory_losses = share_gains = later_crossings = 0
    print("Seed  Agent     Mean share (low -> high)      First update below 1%")
    for seed in SEEDS:
        metrics = replay(seed, reference)
        for condition in CONDITIONS:
            low, early = metrics[condition + "_B-low"]
            high, late = metrics[condition + "_B-high"]
            print(f"{seed}   {condition:8}  {low:.3e} -> {high:.3e}       {early:2} -> {late:2}")
            share_gains += int(high > low)
            later_crossings += int(late > early)
            if condition != "M0":
                for budget in ("_B-low", "_B-high"):
                    memory_losses += int(metrics[condition + budget][0] < metrics["M0" + budget][0])
        survivors = [name for name, (_, t) in metrics.items() if t is None]
        print("Never below 1%:", ", ".join(survivors))
    print(f"Memory designs below M0 in mean share: {memory_losses}/18")
    print(f"Higher budget increased mean share: {share_gains}/12")
    print(f"Higher budget delayed threshold crossing: {later_crossings}/12")


if __name__ == "__main__":
    main()

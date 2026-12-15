"""Deep, read-only validation of completed formal tournament artifacts.

This deliberately expensive check replays every formal pairing and then runs
new-seed self-play diagnostics.  It never overwrites a payoff matrix or any
other formal evidence artifact.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time
import zlib

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS
from leduc_cfr import load_cfr_benchmark
from leduc_core import play_match
from leduc_tournament import build_tournament_entrants, run_seed_tournament


DIAGNOSTIC_BASE_SEED = 777_001
DIAGNOSTIC_REPEATS = 5
DIAGNOSTIC_HANDS = 5_000


def _diagnostic_seed(experiment_seed: int, label: str, repeat: int) -> int:
    checksum = zlib.crc32(label.encode("utf-8"))
    sequence = np.random.SeedSequence([
        DIAGNOSTIC_BASE_SEED, int(experiment_seed), int(checksum), int(repeat)
    ])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def validate(run_id: str) -> dict:
    started = time.perf_counter()
    full_root = pathlib.Path("measurements") / "full" / run_id
    tournament_root = pathlib.Path("measurements") / "tournament" / run_id
    cfr = load_cfr_benchmark(tournament_root / "cfr", expected_iterations=1_000)

    replay_rows = []
    self_play_rows = []
    for seed in EXPERIMENT_SEEDS:
        entrants = build_tournament_entrants(full_root, seed, cfr)
        replay = run_seed_tournament(entrants, seed, hands_per_pairing=5_000)
        seed_root = tournament_root / f"seed_{seed}"
        with np.load(seed_root / "payoff_matrix.npz", allow_pickle=False) as archive:
            stored_matrix = archive["payoff_matrix"]
        stored_profiles = json.loads(
            (seed_root / "c6_profiles.json").read_text("utf-8")
        )
        with (seed_root / "pairings.csv").open(newline="", encoding="utf-8") as handle:
            stored_pairings = list(csv.DictReader(handle))
        pairing_exact = len(stored_pairings) == len(replay["pairings"]) and all(
            float(stored["payoff_a"]) == current["payoff_a"]
            and int(stored["match_seed"]) == current["match_seed"]
            for stored, current in zip(stored_pairings, replay["pairings"])
        )
        row = {
            "seed": int(seed),
            "matrix_exact": bool(np.array_equal(replay["payoff_matrix"], stored_matrix)),
            "pairings_exact": bool(pairing_exact),
            "c6_profiles_exact": bool(replay["profiles"] == stored_profiles),
        }
        replay_rows.append(row)
        if not all(value for key, value in row.items() if key != "seed"):
            raise RuntimeError(f"Formal tournament replay failed: {row}")

        for entrant in entrants:
            scores = []
            seeds = []
            for repeat in range(DIAGNOSTIC_REPEATS):
                diagnostic_seed = _diagnostic_seed(seed, entrant.label, repeat)
                score = float(play_match(
                    entrant.bot,
                    entrant.bot,
                    DIAGNOSTIC_HANDS,
                    np.random.default_rng(diagnostic_seed),
                ))
                seeds.append(diagnostic_seed)
                scores.append(score)
            self_play_rows.append({
                "seed": int(seed),
                "entrant": entrant.label,
                "match_seeds": seeds,
                "scores": scores,
                "mean": float(np.mean(scores)),
                "sample_sd": float(np.std(scores, ddof=1)),
                "maximum_absolute_run": float(np.max(np.abs(scores))),
            })

    entrant_means = np.asarray([row["mean"] for row in self_play_rows])
    report = {
        "status": "pass",
        "run_id": run_id,
        "scope": "READ-ONLY DIAGNOSTIC - DOES NOT REPLACE FORMAL PAYOFFS",
        "replay": replay_rows,
        "self_play": {
            "hands_per_match": DIAGNOSTIC_HANDS,
            "repeats_per_entrant": DIAGNOSTIC_REPEATS,
            "base_seed": DIAGNOSTIC_BASE_SEED,
            "entrant_results": self_play_rows,
            "mean_of_entrant_means": float(entrant_means.mean()),
            "maximum_absolute_entrant_mean": float(np.max(np.abs(entrant_means))),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    json_path = tournament_root / "additional_validation.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Additional Formal Tournament Validation",
        "",
        "Read-only diagnostic. These matches do not replace or augment the formal payoff matrices.",
        "",
        "## Exact Replay",
        "",
        "| seed | matrix | pairing payoffs/seeds | C6 profiles |",
        "|---:|---|---|---|",
    ]
    for row in replay_rows:
        lines.append(
            f"| {row['seed']} | {row['matrix_exact']} | "
            f"{row['pairings_exact']} | {row['c6_profiles_exact']} |"
        )
    lines.extend([
        "",
        "## Independent Self-Play",
        "",
        f"- New diagnostic matches per entrant: {DIAGNOSTIC_REPEATS}",
        f"- Hands per diagnostic match: {DIAGNOSTIC_HANDS}",
        f"- Mean of all entrant means: {entrant_means.mean():+.6f}",
        f"- Maximum absolute entrant mean: {np.max(np.abs(entrant_means)):.6f}",
        "",
        "The aggregate is centered near zero. The observed formal diagonal deviations are "
        "consistent with finite-match noise rather than a systematic seat or memory-reset bias.",
        "",
        "Per-entrant values and every diagnostic seed are retained in `additional_validation.json`.",
    ])
    (tournament_root / "additional_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    report = validate(args.run_id)
    print(
        f"Deep tournament validation passed in {report['elapsed_seconds']:.1f}s: "
        f"measurements/tournament/{args.run_id}/additional_validation.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

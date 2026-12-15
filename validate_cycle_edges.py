"""Post-hoc targeted replication of three-cycle edges in formal tournaments.

This diagnostic discovers unique directed three-cycles in each archived formal
payoff matrix, then replays every constituent edge with independent match
seeds. It is deliberately read-only with respect to all formal artifacts: the
new measurements are written only below measurements/analysis/<run_id>/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import pathlib
import re
import time
import zlib
from datetime import datetime, timezone

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS
from leduc_cfr import load_cfr_benchmark
from leduc_checkpoints import environment_fingerprint
from leduc_core import play_match
from leduc_tournament import build_tournament_entrants


DIAGNOSTIC_BASE_SEED = 881_003
DIAGNOSTIC_REPEATS = 5
DIAGNOSTIC_HANDS = 5_000
SCOPE = "POST-HOC TARGETED REPLICATION - DOES NOT REPLACE FORMAL PAYOFFS"


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_payoff_csv(path) -> tuple[list[str], np.ndarray]:
    with pathlib.Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    labels = rows[0][1:]
    matrix = np.asarray(
        [[float(value) for value in row[1:]] for row in rows[1:]],
        dtype=np.float64,
    )
    if matrix.shape != (len(labels), len(labels)):
        raise RuntimeError(f"Malformed payoff matrix at {path}")
    return labels, matrix


def find_unique_three_cycles(labels, matrix: np.ndarray) -> list[dict]:
    """Return one canonical orientation per unique three-strategy cycle."""
    labels = list(labels)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError("Labels and payoff matrix dimensions differ")
    cycles = []
    for i, j, k in itertools.combinations(range(len(labels)), 3):
        if matrix[i, j] > 0 and matrix[j, k] > 0 and matrix[k, i] > 0:
            order = (i, j, k)
        elif matrix[i, k] > 0 and matrix[k, j] > 0 and matrix[j, i] > 0:
            order = (i, k, j)
        else:
            continue
        directed_edges = []
        for winner, loser in zip(order, order[1:] + order[:1]):
            directed_edges.append({
                "winner": labels[winner],
                "loser": labels[loser],
                "formal_payoff": float(matrix[winner, loser]),
            })
        cycles.append({
            "members": sorted(labels[index] for index in order),
            "orientation": [labels[index] for index in order],
            "edges": directed_edges,
        })
    return cycles


def diagnostic_seed(experiment_seed: int, winner: str, loser: str,
                    repeat: int) -> int:
    edge_checksum = zlib.crc32(f"{winner}>{loser}".encode("utf-8"))
    sequence = np.random.SeedSequence([
        DIAGNOSTIC_BASE_SEED,
        int(experiment_seed),
        int(edge_checksum),
        int(repeat),
    ])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def diagnostic_output_root(run_id: str, diagnostic_id: str | None) -> pathlib.Path:
    root = pathlib.Path("measurements") / "analysis" / run_id
    if diagnostic_id is None:
        return root
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", diagnostic_id):
        raise ValueError(
            "diagnostic_id must contain only letters, digits, '.', '_' or '-'"
        )
    return root / diagnostic_id


def _write_csv(path: pathlib.Path, fieldnames, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(output_root: pathlib.Path, replicate_rows: list[dict],
                  summary_rows: list[dict], report_lines: list[str],
                  manifest: dict) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "replicates": output_root / "cycle_edge_replications.csv",
        "summary": output_root / "cycle_edge_replication_summary.csv",
        "report": output_root / "cycle_edge_replication_report.md",
        "manifest": output_root / "cycle_edge_replication_manifest.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing cycle-edge diagnostics: "
            + ", ".join(existing)
        )
    _write_csv(
        paths["replicates"],
        [
            "seed", "cycle_id", "winner", "loser", "formal_payoff",
            "repeat", "match_seed", "replicate_payoff", "direction_matches",
        ],
        replicate_rows,
    )
    _write_csv(
        paths["summary"],
        [
            "seed", "cycle_id", "winner", "loser", "formal_payoff",
            "replicate_mean", "replicate_sample_sd", "replicate_standard_error",
            "direction_matches_count", "repeats", "mean_direction_matches",
        ],
        summary_rows,
    )
    paths["report"].write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run(run_id: str, *, repeats: int = DIAGNOSTIC_REPEATS,
        hands: int = DIAGNOSTIC_HANDS, repeat_start: int = 0,
        diagnostic_id: str | None = None) -> dict:
    if repeats < 2:
        raise ValueError("At least two repeats are required for a sample SD")
    if hands <= 0:
        raise ValueError("hands must be positive")
    if repeat_start < 0:
        raise ValueError("repeat_start must be non-negative")
    started = time.perf_counter()
    full_root = pathlib.Path("measurements") / "full" / run_id
    tournament_root = pathlib.Path("measurements") / "tournament" / run_id
    output_root = diagnostic_output_root(run_id, diagnostic_id)
    output_files = [
        output_root / "cycle_edge_replications.csv",
        output_root / "cycle_edge_replication_summary.csv",
        output_root / "cycle_edge_replication_report.md",
        output_root / "cycle_edge_replication_manifest.json",
    ]
    if any(path.exists() for path in output_files):
        raise FileExistsError("Cycle-edge diagnostic output already exists")

    cfr = load_cfr_benchmark(tournament_root / "cfr", expected_iterations=1_000)
    matrix_paths = {
        int(seed): tournament_root / f"seed_{seed}" / "payoff_matrix.csv"
        for seed in EXPERIMENT_SEEDS
    }
    matrix_hashes_before = {
        str(path): file_sha256(path) for path in matrix_paths.values()
    }
    input_paths = [
        full_root / "entrants.npz",
        full_root / "entrants_manifest.json",
        tournament_root / "cfr" / "average_policy.npz",
        tournament_root / "cfr" / "cfr_manifest.json",
        tournament_root / "cfr" / "cfr_provenance_addendum.json",
        *matrix_paths.values(),
    ]
    input_hashes_before = {str(path): file_sha256(path) for path in input_paths}
    replicate_rows = []
    summary_rows = []
    cycle_records = []

    for seed in EXPERIMENT_SEEDS:
        labels, matrix = load_payoff_csv(matrix_paths[int(seed)])
        cycles = find_unique_three_cycles(labels, matrix)
        entrants = build_tournament_entrants(full_root, int(seed), cfr)
        entrant_by_label = {entrant.label: entrant for entrant in entrants}
        if set(entrant_by_label) != set(labels):
            raise RuntimeError(f"Entrant labels do not match matrix for seed {seed}")

        for cycle_number, cycle in enumerate(cycles, start=1):
            orientation = cycle["orientation"]
            cycle_id = f"{seed}.{cycle_number}:" + ">".join(
                orientation + orientation[:1]
            )
            cycle_records.append({
                "seed": int(seed),
                "cycle_id": cycle_id,
                "members": cycle["members"],
                "orientation": orientation,
            })
            for edge in cycle["edges"]:
                scores = []
                direction_count = 0
                for repeat in range(repeat_start, repeat_start + repeats):
                    match_seed = diagnostic_seed(
                        int(seed), edge["winner"], edge["loser"], repeat
                    )
                    score = float(play_match(
                        entrant_by_label[edge["winner"]].bot,
                        entrant_by_label[edge["loser"]].bot,
                        hands,
                        np.random.default_rng(match_seed),
                    ))
                    matches = bool(score > 0)
                    direction_count += int(matches)
                    scores.append(score)
                    replicate_rows.append({
                        "seed": int(seed),
                        "cycle_id": cycle_id,
                        "winner": edge["winner"],
                        "loser": edge["loser"],
                        "formal_payoff": edge["formal_payoff"],
                        "repeat": repeat,
                        "match_seed": match_seed,
                        "replicate_payoff": score,
                        "direction_matches": matches,
                    })
                mean = float(np.mean(scores))
                sample_sd = float(np.std(scores, ddof=1))
                summary_rows.append({
                    "seed": int(seed),
                    "cycle_id": cycle_id,
                    "winner": edge["winner"],
                    "loser": edge["loser"],
                    "formal_payoff": edge["formal_payoff"],
                    "replicate_mean": mean,
                    "replicate_sample_sd": sample_sd,
                    "replicate_standard_error": sample_sd / math.sqrt(repeats),
                    "direction_matches_count": direction_count,
                    "repeats": repeats,
                    "mean_direction_matches": bool(mean > 0),
                })

    matrix_hashes_after = {
        str(path): file_sha256(path) for path in matrix_paths.values()
    }
    if matrix_hashes_after != matrix_hashes_before:
        raise RuntimeError("A formal payoff matrix changed during the diagnostic")
    input_hashes_after = {str(path): file_sha256(path) for path in input_paths}
    if input_hashes_after != input_hashes_before:
        raise RuntimeError("A formal input artifact changed during the diagnostic")

    report_lines = [
        "# Post-hoc Targeted Replication of Tournament Cycle Edges",
        "",
        f"**Scope:** {SCOPE}.",
        "",
        "Edges were selected automatically as the constituent directed edges of every unique "
        "three-strategy cycle in the archived formal payoff matrices. Selection therefore "
        "depends on the observed formal results. These new matches are exploratory replication "
        "measurements and do not replace, pool with, or modify any formal payoff.",
        "",
        f"- Independent matches per edge: {repeats}",
        f"- Repeat indices: {repeat_start}-{repeat_start + repeats - 1}",
        f"- Hands per match: {hands:,}",
        f"- Total new hands: {len(replicate_rows) * hands:,}",
        "",
        "## Edge Results",
        "",
        "| seed | formal direction | formal payoff | replicate mean | replicate SD | signs matching |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        report_lines.append(
            f"| {row['seed']} | {row['winner']} > {row['loser']} | "
            f"{row['formal_payoff']:+.4f} | {row['replicate_mean']:+.4f} | "
            f"{row['replicate_sample_sd']:.4f} | "
            f"{row['direction_matches_count']}/{row['repeats']} |"
        )
    report_lines.extend([
        "",
        f"The sample SD and standard error are descriptive summaries of {repeats} targeted repeats, "
        "not confidence intervals. Because the edges were chosen after observing the formal "
        "matrices, this report is evidence about repeatability of those observed signs, not an "
        "unbiased estimate of all tournament-edge uncertainty.",
    ])

    source_paths = [
        pathlib.Path(__file__),
        pathlib.Path("leduc_core.py"),
        pathlib.Path("leduc_tournament.py"),
        pathlib.Path("leduc_cfr.py"),
        pathlib.Path("full_run_launcher.py"),
    ]
    manifest = {
        "status": "complete",
        "scope": SCOPE,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "experiment_seeds": [int(seed) for seed in EXPERIMENT_SEEDS],
            "diagnostic_base_seed": DIAGNOSTIC_BASE_SEED,
            "repeats_per_edge": repeats,
            "repeat_start": repeat_start,
            "repeat_indices": list(range(repeat_start, repeat_start + repeats)),
            "hands_per_match": hands,
            "diagnostic_id": diagnostic_id,
            "output_root": str(output_root),
            "selection_rule": "all unique directed three-cycle edges in formal matrices",
        },
        "environment": environment_fingerprint(),
        "source_hashes": {str(path): file_sha256(path) for path in source_paths},
        "formal_payoff_matrix_hashes_before": matrix_hashes_before,
        "formal_payoff_matrix_hashes_after": matrix_hashes_after,
        "formal_input_hashes_before": input_hashes_before,
        "formal_input_hashes_after": input_hashes_after,
        "cycles": cycle_records,
        "edge_count": len(summary_rows),
        "new_match_count": len(replicate_rows),
        "new_hand_count": len(replicate_rows) * hands,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_outputs(output_root, replicate_rows, summary_rows, report_lines, manifest)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repeats", type=int, default=DIAGNOSTIC_REPEATS)
    parser.add_argument("--hands", type=int, default=DIAGNOSTIC_HANDS)
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--diagnostic-id")
    args = parser.parse_args(argv)
    manifest = run(
        args.run_id,
        repeats=args.repeats,
        hands=args.hands,
        repeat_start=args.repeat_start,
        diagnostic_id=args.diagnostic_id,
    )
    print(
        f"Replicated {manifest['edge_count']} cycle edges in "
        f"{manifest['elapsed_seconds']:.1f}s; formal matrices unchanged."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

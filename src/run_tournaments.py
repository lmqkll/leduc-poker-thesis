"""Run the frozen CFR benchmark and one formal tournament per experiment seed."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS
from leduc_cfr import (
    CFR_ITERATIONS,
    load_cfr_benchmark,
    save_cfr_benchmark,
    train_cfr_benchmark,
)
from leduc_tournament import (
    FORMAL_HANDS_PER_PAIRING,
    build_tournament_entrants,
    pairing_count,
    run_seed_tournament,
    save_seed_tournament,
)


SMOKE_CFR_ITERATIONS = 2
SMOKE_HANDS_PER_PAIRING = 20


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def _write_json(path: pathlib.Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _source_hash(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def tournament_config(run_id: str, smoke: bool = False) -> dict:
    return {
        "run_id": run_id,
        "evidence_status": "SMOKE ONLY - NOT THESIS EVIDENCE" if smoke else "FORMAL",
        "experiment_seeds": list(EXPERIMENT_SEEDS),
        "cfr_iterations": SMOKE_CFR_ITERATIONS if smoke else CFR_ITERATIONS,
        "hands_per_pairing": SMOKE_HANDS_PER_PAIRING if smoke else FORMAL_HANDS_PER_PAIRING,
    }


def _load_or_train_cfr(output_root: pathlib.Path, iterations: int):
    cfr_root = output_root / "cfr"
    manifest_path = cfr_root / "cfr_manifest.json"
    if manifest_path.exists():
        print("Loading completed CFR average policy...", flush=True)
        return load_cfr_benchmark(cfr_root, expected_iterations=iterations)

    print(f"Training OpenSpiel CFR for {iterations} iterations...", flush=True)

    def show_progress(row):
        print(
            f"  CFR iter {row['iteration']:4d}: exploitability "
            f"{row['exploitability']:.6f} ({row['elapsed_seconds']:.1f}s)",
            flush=True,
        )

    benchmark = train_cfr_benchmark(
        iterations=iterations,
        log_every=max(1, min(100, iterations)),
        progress=show_progress,
    )
    save_cfr_benchmark(benchmark, cfr_root)
    return benchmark


def _completed_seed_matches(seed_root: pathlib.Path, config: dict,
                            expected_entrants: int) -> bool:
    path = seed_root / "tournament_manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text("utf-8"))
    expected = {
        "status": "complete",
        "seed": int(config["seed"]),
        "hands_per_pairing": int(config["hands_per_pairing"]),
        "entrant_count": int(expected_entrants),
        "pairing_count": pairing_count(expected_entrants),
    }
    differences = {
        key: {"stored": manifest.get(key), "expected": value}
        for key, value in expected.items() if manifest.get(key) != value
    }
    if differences:
        raise RuntimeError(
            f"Existing tournament seed output has incompatible fields: {differences}"
        )
    required = [
        "payoff_matrix.csv", "payoff_matrix.npz", "pairings.csv",
        "c6_profiles.json", "c7_duplicate_check.csv",
    ]
    missing = [name for name in required if not (seed_root / name).exists()]
    if missing:
        raise RuntimeError(f"Completed seed manifest is missing artifacts: {missing}")
    return True


def _combine_outputs(output_root: pathlib.Path, seeds) -> dict:
    profile_rows = []
    duplicate_rows = []
    diagonal_values = []
    for seed in seeds:
        seed_root = output_root / f"seed_{seed}"
        profile_rows.extend(json.loads((seed_root / "c6_profiles.json").read_text("utf-8")))
        with (seed_root / "c7_duplicate_check.csv").open(newline="", encoding="utf-8") as handle:
            duplicate_rows.extend(csv.DictReader(handle))
        with np.load(seed_root / "payoff_matrix.npz", allow_pickle=False) as archive:
            diagonal_values.extend(np.diag(archive["payoff_matrix"]).tolist())

    with (output_root / "c6_profile_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "label", "condition", "budget", "seed", "total_decisions",
            "bin_counts", "bin_shares", "zero_bins", "sparse_bins",
            "visited_cells", "possible_cells", "cell_coverage", "visited_infosets",
            "tv_status", "eligible_infosets", "eligible_fraction_of_visited_infosets",
            "visit_weighted_mean_max_tv", "substantial_infosets",
            "fraction_substantial", "overall_max_tv",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in profile_rows:
            flattened = dict(row)
            for field in ("bin_counts", "bin_shares", "zero_bins", "sparse_bins"):
                flattened[field] = json.dumps(flattened.get(field))
            writer.writerow(flattened)

    if duplicate_rows:
        with (output_root / "c7_duplicate_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(duplicate_rows[0]))
            writer.writeheader()
            writer.writerows(duplicate_rows)

    return {
        "profile_count": len(profile_rows),
        "duplicate_check_count": len(duplicate_rows),
        "maximum_absolute_diagonal": max(abs(value) for value in diagonal_values),
        "diagonal_values": diagonal_values,
    }


def run(run_id: str, smoke: bool = False) -> dict:
    config = tournament_config(run_id, smoke=smoke)
    full_summary = pathlib.Path("measurements") / "full" / run_id
    if not (full_summary / "entrants_manifest.json").exists():
        raise FileNotFoundError(f"Formal entrants not found at {full_summary}")
    output_name = f"{run_id}_smoke" if smoke else run_id
    output_root = pathlib.Path("measurements") / "tournament" / output_name
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "tournament_run_manifest.json"

    source_hashes = {
        name: _source_hash(name)
        for name in ("leduc_core.py", "leduc_cfr.py", "leduc_tournament.py", "run_tournaments.py")
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text("utf-8"))
        previous_config = previous.get("config")
        if previous_config != config:
            raise RuntimeError(
                f"Tournament resume configuration differs: stored={previous_config}, current={config}"
            )
        if previous.get("status") == "complete":
            print(f"Tournament run already complete: {output_root}", flush=True)
            return previous
    else:
        previous = None

    manifest = previous or {
        "status": "running",
        "created_at": _now(),
        "config": config,
        "source_hashes": source_hashes,
        "completed_seeds": [],
    }
    if manifest["source_hashes"] != source_hashes:
        raise RuntimeError("Tournament source changed since this run started")
    _write_json(manifest_path, manifest)

    benchmark = _load_or_train_cfr(output_root, config["cfr_iterations"])
    print(
        f"CFR ready: exploitability={benchmark.final_exploitability:.6f}",
        flush=True,
    )

    for seed in EXPERIMENT_SEEDS:
        entrants = build_tournament_entrants(full_summary, seed, benchmark)
        seed_root = output_root / f"seed_{seed}"
        seed_config = {
            "seed": seed,
            "hands_per_pairing": config["hands_per_pairing"],
        }
        if _completed_seed_matches(seed_root, seed_config, len(entrants)):
            print(f"Seed {seed} already complete; verified and skipped.", flush=True)
            if seed not in manifest["completed_seeds"]:
                manifest["completed_seeds"].append(seed)
                _write_json(manifest_path, manifest)
            continue

        print(
            f"Seed {seed}: {len(entrants)} entrants, "
            f"{pairing_count(len(entrants))} pairings, "
            f"{config['hands_per_pairing']} hands each",
            flush=True,
        )
        started = time.perf_counter()

        def show_pairing(completed, total, row):
            print(
                f"  [{completed:02d}/{total}] {row['entrant_a']} vs "
                f"{row['entrant_b']}: {row['payoff_a']:+.4f}",
                flush=True,
            )

        result = run_seed_tournament(
            entrants,
            experiment_seed=seed,
            hands_per_pairing=config["hands_per_pairing"],
            progress=show_pairing,
        )
        seed_manifest = save_seed_tournament(result, seed_root)
        seed_manifest["elapsed_seconds"] = time.perf_counter() - started
        _write_json(seed_root / "tournament_manifest.json", seed_manifest)
        manifest["completed_seeds"] = sorted(set(manifest["completed_seeds"] + [seed]))
        _write_json(manifest_path, manifest)

    combined = _combine_outputs(output_root, EXPERIMENT_SEEDS)
    manifest.update({
        "status": "complete",
        "completed_at": _now(),
        "completed_seeds": list(EXPERIMENT_SEEDS),
        "cfr_final_exploitability": benchmark.final_exploitability,
        "combined_checks": combined,
    })
    _write_json(manifest_path, manifest)
    # Keep the console message ASCII-safe on Windows terminals whose active
    # code page cannot encode the Chinese component in the workspace path.
    print(f"Tournament run complete: {output_root}", flush=True)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True, help="Completed full-run id")
    parser.add_argument(
        "--smoke", action="store_true",
        help="Use tiny fixed settings; outputs are explicitly non-evidence",
    )
    args = parser.parse_args(argv)
    run(args.run_id, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())

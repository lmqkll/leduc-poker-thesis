"""Exact post-hoc scale diagnostic for the frozen RandomBot ruler.

This script computes the OpenSpiel best-response value against a uniform-random
policy. It does not train, select, or modify any thesis entrant. Outputs are
written below measurements/analysis/<run_id>/<diagnostic_id>/ and existing
outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
from datetime import datetime, timezone

import numpy as np
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import best_response, exploitability

from leduc_checkpoints import environment_fingerprint
from leduc_core import GAME


SCOPE = "POST-HOC EXACT SCALE DIAGNOSTIC - DOES NOT MODIFY FORMAL RESULTS"
DEFAULT_DIAGNOSTIC_ID = "randombot_best_response"


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_best_response_values(game=GAME) -> dict:
    """Return exact player-specific and seat-averaged values."""
    random_policy = policy_lib.UniformRandomPolicy(game)
    initial_state = game.new_initial_state()
    values = [
        float(best_response.BestResponsePolicy(
            game, player_id, random_policy
        ).value(initial_state))
        for player_id in range(game.num_players())
    ]
    random_exploitability = float(
        exploitability.exploitability(game, random_policy)
    )
    seat_averaged_value = float(np.mean(values))
    if not np.isclose(random_exploitability, seat_averaged_value, atol=1e-12):
        raise RuntimeError(
            "Uniform-random exploitability and the seat-averaged best-response "
            "value differ in this two-player zero-sum game"
        )
    return {
        "player_values": values,
        "seat_averaged_value": seat_averaged_value,
        "uniform_random_exploitability": random_exploitability,
    }


def output_root(run_id: str, diagnostic_id: str) -> pathlib.Path:
    pattern = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
    if not re.fullmatch(pattern, run_id) or run_id in {".", ".."}:
        raise ValueError("run_id must be a single path-safe name")
    if not re.fullmatch(pattern, diagnostic_id) or diagnostic_id in {".", ".."}:
        raise ValueError("diagnostic_id must be a single path-safe name")
    return pathlib.Path("measurements") / "analysis" / run_id / diagnostic_id


def write_outputs(root: pathlib.Path, result: dict, manifest: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": root / "randombot_best_response.csv",
        "report": root / "randombot_best_response_report.md",
        "manifest": root / "randombot_best_response_manifest.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing best-response diagnostic: "
            + ", ".join(existing)
        )
    with paths["csv"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["quantity", "value"])
        writer.writeheader()
        for player_id, value in enumerate(result["player_values"]):
            writer.writerow({"quantity": f"player_{player_id}", "value": value})
        writer.writerow({
            "quantity": "seat_averaged",
            "value": result["seat_averaged_value"],
        })
        writer.writerow({
            "quantity": "uniform_random_exploitability",
            "value": result["uniform_random_exploitability"],
        })
    report = [
        "# Exact Best Response to the RandomBot Validation Ruler",
        "",
        f"**Scope:** {SCOPE}.",
        "",
        "OpenSpiel's exact best-response computation was applied to its "
        "uniform-random policy for Leduc poker.",
        "",
        f"- Player 0 value: {result['player_values'][0]:+.10f}",
        f"- Player 1 value: {result['player_values'][1]:+.10f}",
        f"- Seat-averaged value: {result['seat_averaged_value']:+.10f}",
        "- Uniform-random exploitability: "
        f"{result['uniform_random_exploitability']:+.10f}",
        "",
        "For a two-player zero-sum game, OpenSpiel's exploitability equals the "
        "seat-averaged best-response value; both quantities are computed "
        "explicitly above. This value is a scale reference only. It can rule "
        "out saturation of "
        "the RandomBot ruler, but it does not establish convergence of the GA "
        "or identify why a validation trajectory flattened.",
    ]
    paths["report"].write_text("\n".join(report) + "\n", encoding="utf-8")
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(run_id: str, diagnostic_id: str = DEFAULT_DIAGNOSTIC_ID) -> dict:
    root = output_root(run_id, diagnostic_id)
    source_paths = [
        pathlib.Path(__file__),
        pathlib.Path("leduc_core.py"),
        pathlib.Path("leduc_checkpoints.py"),
    ]
    source_hashes = {str(path): file_sha256(path) for path in source_paths}
    result = compute_best_response_values()
    manifest = {
        "status": "complete",
        "scope": SCOPE,
        "run_id": run_id,
        "diagnostic_id": diagnostic_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "OpenSpiel BestResponsePolicy against UniformRandomPolicy",
        "game": str(GAME),
        "result": result,
        "environment": environment_fingerprint(),
        "source_hashes": source_hashes,
    }
    write_outputs(root, result, manifest)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--diagnostic-id", default=DEFAULT_DIAGNOSTIC_ID)
    args = parser.parse_args(argv)
    manifest = run(args.run_id, args.diagnostic_id)
    print(
        "Seat-averaged exact best response to RandomBot: "
        f"{manifest['result']['seat_averaged_value']:+.10f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

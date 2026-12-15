"""OpenSpiel CFR benchmark used by the formal Leduc tournaments.

The benchmark is deliberately small and explicit: train OpenSpiel's CFR solver,
export the *average* policy, and record exploitability.  The current CFR policy
is never exposed by this module because it is not the convergent object required
by the thesis specification.
"""

from __future__ import annotations

import json
import pathlib
import platform
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from typing import Callable

import numpy as np
import open_spiel
import pyspiel
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import cfr, exploitability

from leduc_core import GAME


CFR_ITERATIONS = 1_000


@dataclass
class CFRBenchmark:
    """A play-compatible wrapper around an OpenSpiel tabular policy."""

    policy: policy_lib.TabularPolicy
    iterations: int
    final_exploitability: float
    exploitability_log: list[dict]

    memory_level = 0
    memory_window = 10

    def act(self, state, mem_bin: int, rng) -> int:
        del mem_bin
        player = state.current_player()
        probabilities = self.policy.action_probabilities(state, player_id=player)
        legal = state.legal_actions()
        weights = np.asarray([probabilities.get(action, 0.0) for action in legal])
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError("CFR average policy assigned no mass to legal actions")
        weights /= total
        return int(legal[int(rng.choice(len(legal), p=weights))])


def _environment() -> dict:
    try:
        open_spiel_version = metadata.version("open_spiel")
    except metadata.PackageNotFoundError:
        open_spiel_version = getattr(pyspiel, "__version__", "unknown")
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "open_spiel": open_spiel_version,
    }


def train_cfr_benchmark(
    iterations: int = CFR_ITERATIONS,
    log_every: int = 100,
    solver_factory: Callable = cfr.CFRSolver,
    exploitability_fn: Callable = exploitability.exploitability,
    progress: Callable | None = None,
) -> CFRBenchmark:
    """Train CFR and return only its average policy.

    Dependency injection is intentional: the standing test replaces the solver
    with one whose ``current_policy`` raises, proving that this path cannot
    silently use the wrong CFR policy.
    """
    if iterations <= 0:
        raise ValueError("CFR iterations must be positive")
    if log_every <= 0:
        raise ValueError("log_every must be positive")

    solver = solver_factory(GAME)
    log = []
    started = time.perf_counter()
    for iteration in range(1, iterations + 1):
        solver.evaluate_and_update_policy()
        if iteration % log_every == 0 or iteration == iterations:
            average_policy = solver.average_policy()
            value = float(exploitability_fn(GAME, average_policy))
            log.append({
                "iteration": iteration,
                "exploitability": value,
                "elapsed_seconds": time.perf_counter() - started,
            })
            if progress is not None:
                progress(log[-1])

    # This explicit final call is the benchmark policy used in every match.
    average_policy = solver.average_policy()
    final_exploitability = float(exploitability_fn(GAME, average_policy))
    return CFRBenchmark(
        policy=average_policy,
        iterations=iterations,
        final_exploitability=final_exploitability,
        exploitability_log=log,
    )


def save_cfr_benchmark(benchmark: CFRBenchmark, output_dir) -> dict:
    """Save the average-policy table and a human-auditable manifest."""
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    policy_path = output_dir / "average_policy.npz"
    manifest_path = output_dir / "cfr_manifest.json"

    ordered_states = [None] * len(benchmark.policy.state_lookup)
    for state_string, index in benchmark.policy.state_lookup.items():
        ordered_states[index] = state_string
    if any(state is None for state in ordered_states):
        raise RuntimeError("CFR policy state lookup is not contiguous")

    temporary = policy_path.with_name(policy_path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        action_probabilities=np.asarray(
            benchmark.policy.action_probability_array, dtype=np.float64
        ),
        legal_actions_mask=np.asarray(
            benchmark.policy.legal_actions_mask, dtype=np.float64
        ),
        state_strings=np.asarray(ordered_states, dtype=np.str_),
    )
    temporary.replace(policy_path)

    manifest = {
        "status": "complete",
        "policy_kind": "OpenSpiel CFR average_policy()",
        "uses_average_policy": True,
        "iterations": benchmark.iterations,
        "final_exploitability": benchmark.final_exploitability,
        "exploitability_log": benchmark.exploitability_log,
        "policy_file": str(policy_path.resolve()),
        "environment": _environment(),
    }
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    return manifest


def load_cfr_benchmark(output_dir, expected_iterations: int | None = None) -> CFRBenchmark:
    """Load a saved policy and refuse incompatible or non-average artifacts."""
    output_dir = pathlib.Path(output_dir)
    manifest = json.loads((output_dir / "cfr_manifest.json").read_text("utf-8"))
    if manifest.get("status") != "complete" or not manifest.get("uses_average_policy"):
        raise RuntimeError("CFR artifact is incomplete or is not average_policy()")
    if expected_iterations is not None and manifest["iterations"] != expected_iterations:
        raise ValueError(
            f"Stored CFR iterations={manifest['iterations']}, expected {expected_iterations}"
        )

    policy = policy_lib.TabularPolicy(GAME)
    with np.load(output_dir / "average_policy.npz", allow_pickle=False) as archive:
        probabilities = np.asarray(archive["action_probabilities"], dtype=np.float64)
        legal_mask = np.asarray(archive["legal_actions_mask"], dtype=np.float64)
        state_strings = archive["state_strings"].astype(str).tolist()

    current_states = [None] * len(policy.state_lookup)
    for state_string, index in policy.state_lookup.items():
        current_states[index] = state_string
    if state_strings != current_states:
        raise RuntimeError("OpenSpiel CFR state ordering changed since this policy was saved")
    if probabilities.shape != policy.action_probability_array.shape:
        raise RuntimeError("Stored CFR policy shape does not match the current game")
    if not np.array_equal(legal_mask, policy.legal_actions_mask):
        raise RuntimeError("Stored CFR legal-action mask does not match the current game")
    policy.action_probability_array[:] = probabilities

    return CFRBenchmark(
        policy=policy,
        iterations=int(manifest["iterations"]),
        final_exploitability=float(manifest["final_exploitability"]),
        exploitability_log=list(manifest["exploitability_log"]),
    )

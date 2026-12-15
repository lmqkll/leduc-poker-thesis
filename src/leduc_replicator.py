"""Numerical core for the frozen discrete-time replicator analysis.

Formal execution values such as the time horizon and shift epsilon are required
arguments.  The proposal and thesis spec do not currently define them, so this
module cannot silently choose values on the author's behalf.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EXTINCTION_THRESHOLD = 0.01
ROBUSTNESS_INITIALIZATIONS = 5


@dataclass
class ReplicatorResult:
    trajectory: np.ndarray
    shifted_payoff: np.ndarray
    shift_constant: float
    time_averaged_share: np.ndarray
    final_share: np.ndarray
    time_to_extinction: list[int | None]


def positive_payoff_shift(payoff_matrix, epsilon: float,
                          shift_multiplier: float = 1.0) -> tuple[np.ndarray, float]:
    """Apply the frozen ``-min(A) + epsilon`` rule and assert strict positivity."""
    matrix = np.asarray(payoff_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Payoff matrix must be square")
    if not np.isfinite(matrix).all():
        raise ValueError("Payoff matrix must contain only finite values")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Shift epsilon must be finite and positive")
    if not np.isfinite(shift_multiplier) or shift_multiplier < 1:
        raise ValueError("Shift multiplier must be finite and at least one")
    shift = (-float(matrix.min()) + float(epsilon)) * float(shift_multiplier)
    shifted = matrix + shift
    if not np.all(shifted > 0):
        raise RuntimeError("Positive payoff shift failed")
    return shifted, shift


def _validate_initial_shares(initial_shares, size: int) -> np.ndarray:
    shares = np.asarray(initial_shares, dtype=np.float64).copy()
    if shares.shape != (size,):
        raise ValueError(f"Expected {size} initial shares, found {shares.shape}")
    if not np.isfinite(shares).all() or np.any(shares < 0):
        raise ValueError("Initial shares must be finite and non-negative")
    total = float(shares.sum())
    if total <= 0:
        raise ValueError("Initial shares must have positive total mass")
    shares /= total
    return shares


def run_replicator(payoff_matrix, initial_shares, *, steps: int,
                   epsilon: float,
                   extinction_threshold: float = EXTINCTION_THRESHOLD,
                   shift_multiplier: float = 1.0) -> ReplicatorResult:
    """Run multiplicative discrete-time replicator dynamics.

    ``trajectory[0]`` is the supplied initial population and ``trajectory[t]``
    is the population after t updates.  The time average includes t=0, a choice
    made explicit here so a downstream runner cannot change it accidentally.
    """
    if not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError("Replicator steps must be a positive integer")
    if not 0 < extinction_threshold < 1:
        raise ValueError("Extinction threshold must lie strictly between 0 and 1")

    shifted, shift = positive_payoff_shift(
        payoff_matrix, epsilon, shift_multiplier=shift_multiplier
    )
    shares = _validate_initial_shares(initial_shares, shifted.shape[0])
    trajectory = np.empty((steps + 1, len(shares)), dtype=np.float64)
    trajectory[0] = shares

    for time_index in range(1, steps + 1):
        fitness = shifted @ shares
        population_fitness = float(shares @ fitness)
        if not np.isfinite(population_fitness) or population_fitness <= 0:
            raise RuntimeError("Replicator population fitness is not positive")
        shares = shares * fitness / population_fitness
        # Normalize round-off without masking invalid negative or non-finite values.
        if not np.isfinite(shares).all() or np.any(shares < 0):
            raise RuntimeError("Replicator produced invalid shares")
        shares /= shares.sum()
        if not np.isclose(shares.sum(), 1.0, rtol=0.0, atol=1e-12):
            raise RuntimeError("Replicator shares do not sum to one")
        trajectory[time_index] = shares

    extinction_times = []
    for strategy_index in range(trajectory.shape[1]):
        below = np.flatnonzero(trajectory[:, strategy_index] < extinction_threshold)
        extinction_times.append(int(below[0]) if len(below) else None)

    return ReplicatorResult(
        trajectory=trajectory,
        shifted_payoff=shifted,
        shift_constant=shift,
        time_averaged_share=trajectory.mean(axis=0),
        final_share=trajectory[-1].copy(),
        time_to_extinction=extinction_times,
    )


def uniform_initial_shares(strategy_count: int) -> np.ndarray:
    if strategy_count <= 0:
        raise ValueError("strategy_count must be positive")
    return np.full(strategy_count, 1.0 / strategy_count, dtype=np.float64)


def random_initial_shares(strategy_count: int, count: int, seed: int) -> np.ndarray:
    """Generate deterministic interior points from a uniform Dirichlet law."""
    if strategy_count <= 0 or count <= 0:
        raise ValueError("strategy_count and count must be positive")
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(strategy_count), size=count)

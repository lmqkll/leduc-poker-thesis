"""Reproducible throughput measurement for Pool-based M2 fitness evaluation.

Run from the thesis directory:
    python measure_parallel_throughput.py

The workload is one formal-scale generation evaluation: 30 candidates, each
scored over shared_opponent_count * hands_per_opponent hands. Pool creation is
inside every timed trial because the current evaluator creates one Pool per
generation, so the result measures real wall-clock cost rather than an idealized
steady-state worker loop.
"""

import argparse
import datetime
import os
import pathlib
import platform
import statistics
import sys
import time

import numpy as np
import pyspiel

import leduc_ga_demo as demo


DEFAULT_WORKERS = (1, 2, 4, 6, 8)
POPULATION_SIZE = 30
GENOME_SEED = 81_001
EVALUATION_SEED = 81_002


def provenance() -> list[str]:
    try:
        openspiel_version = pyspiel.__version__
    except AttributeError:
        openspiel_version = "unknown"
    return [
        f"- generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- python: {sys.version.split()[0]} on {platform.system()} "
        f"{platform.machine()}",
        f"- numpy: {np.__version__}, open_spiel: {openspiel_version}",
        f"- logical CPUs reported by Python: {os.cpu_count()}",
        f"- interpreter: `{sys.executable}`",
    ]


def make_population(condition):
    rng = np.random.default_rng(GENOME_SEED)
    return [
        demo.TabularBot(condition.memory_level, condition.window, rng=rng)
        for _ in range(POPULATION_SIZE)
    ]


def time_evaluator(evaluator, population, opponents, hands_per_opponent, repeats,
                   expected=None) -> list[float]:
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        actual = evaluator(
            population, opponents, hands_per_opponent,
            np.random.default_rng(EVALUATION_SEED),
        )
        durations.append(time.perf_counter() - started)
        if expected is not None:
            np.testing.assert_array_equal(actual, expected)
    return durations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", nargs="+", type=int,
                        default=list(DEFAULT_WORKERS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--shared-opponents", type=int, default=5)
    parser.add_argument("--hands-per-opponent", type=int, default=200)
    args = parser.parse_args()

    if args.repeats <= 0 or args.hands_per_opponent <= 0:
        raise ValueError("repeats and hands-per-opponent must be positive")
    if not args.workers or any(worker <= 0 for worker in args.workers):
        raise ValueError("workers must contain positive integers")
    if not 1 <= args.shared_opponents <= POPULATION_SIZE:
        raise ValueError(f"shared-opponents must be in [1, {POPULATION_SIZE}]")

    condition = demo.CONDITION_BY_NAME["M2"]
    population = make_population(condition)
    opponents = population[:args.shared_opponents]
    total_hands = POPULATION_SIZE * args.shared_opponents * args.hands_per_opponent

    # Compute the exact reference first. Every timed parallel trial must equal it.
    expected = demo.evaluate_population_serial(
        population, opponents, args.hands_per_opponent,
        np.random.default_rng(EVALUATION_SEED),
    )
    serial_seconds = time_evaluator(
        demo.evaluate_population_serial, population, opponents,
        args.hands_per_opponent, args.repeats, expected,
    )
    results = [("serial", 0, serial_seconds)]

    for n_workers in args.workers:
        def parallel(population, opponents, hands, rng, workers=n_workers):
            return demo.evaluate_population_parallel(
                population, opponents, hands, rng, n_workers=workers
            )
        results.append(("Pool", n_workers, time_evaluator(
            parallel, population, opponents, args.hands_per_opponent,
            args.repeats, expected,
        )))

    serial_median = statistics.median(serial_seconds)
    lines = [
        "# Parallel Fitness Throughput",
        "",
        "M2 benchmark for one formal-scale population evaluation. This is a",
        "machine-specific planning measurement, not an experimental result.",
        "",
        "## Provenance",
        "",
        *provenance(),
        "",
        "## Workload",
        "",
        f"- condition: `{condition.name}` ({condition.window}-hand window, "
        f"{demo.MEMORY_BINS[condition.memory_level]} bins)",
        f"- population: {POPULATION_SIZE} candidates",
        f"- shared opponents per candidate: {args.shared_opponents}",
        f"- hands per opponent: {args.hands_per_opponent}",
        f"- total evaluated game hands per trial: {total_hands:,}",
        f"- repeats per configuration: {args.repeats}",
        "- every timed Pool result was asserted bit-identical to serial fitness",
        "",
        "## Results",
        "",
        "| mode | workers | median seconds | effective hands/sec | speedup vs serial |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, workers, durations in results:
        median_seconds = statistics.median(durations)
        throughput = total_hands / median_seconds
        speedup = serial_median / median_seconds
        worker_label = "-" if mode == "serial" else str(workers)
        lines.append(
            f"| {mode} | {worker_label} | {median_seconds:.3f} | "
            f"{throughput:,.0f} | {speedup:.2f}x |"
        )
        lines.append(
            f"<!-- raw seconds, {mode} {worker_label}: "
            + ", ".join(f"{duration:.6f}" for duration in durations) + " -->"
        )

    output_path = pathlib.Path(__file__).parent / "measurements" / "parallel_throughput.md"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # The report may contain a Windows path with non-ASCII characters. Keep
    # console output ASCII-only so a legacy terminal encoding cannot turn a
    # completed benchmark into an apparent failure.
    print("Wrote measurements/parallel_throughput.md")


if __name__ == "__main__":
    main()

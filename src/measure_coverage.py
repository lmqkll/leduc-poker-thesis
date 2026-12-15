"""Reproducible measurement for check C1/C2: memory-bin usage and genome coverage.

This exists so that the numbers quoted in `checks.md` are regenerable rather than
remembered. Run it, commit the output file, cite the output file — never quote a
coverage number that no script produces.

Run:  python measure_coverage.py            # untrained genomes
      python measure_coverage.py --train    # also profile after a short GA run

Writes `measurements/bin_coverage.md`.
"""

import argparse
import collections
import contextlib
import datetime
import io
import pathlib
import platform
import sys
import zlib

import numpy as np
import pyspiel

import leduc_ga_demo as demo


def provenance() -> list[str]:
    """Environment stamp. A diagnostic nobody can re-run is not a diagnostic."""
    try:
        openspiel_version = pyspiel.__version__
    except AttributeError:
        openspiel_version = "unknown"
    return [
        f"- generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- python: {sys.version.split()[0]} on {platform.system()} "
        f"{platform.machine()}",
        f"- numpy: {np.__version__}, open_spiel: {openspiel_version}",
        f"- interpreter: `{sys.executable}`",
    ]

# Frozen so reruns are comparable. Not used for anything else.
PROFILE_SEED = 9
GENOME_SEED = 1
PROFILE_HANDS = 3000


def condition_seed(name: str, base: int = GENOME_SEED) -> np.random.SeedSequence:
    """A seed that depends on the condition NAME, not on its position.

    Every condition draws its genomes from its own independent stream, so the
    reported numbers are per-condition properties rather than artefacts of the
    order in which conditions happen to be listed. Keying on the name (not the
    index) means adding or dropping a condition — §7 lever #0 — leaves every
    other condition's numbers bit-identical. `zlib.crc32` is used because
    Python's built-in `hash` is randomised per process and would not reproduce.
    """
    return np.random.SeedSequence([base, zlib.crc32(name.encode("utf-8"))])


def profile(bot_a, bot_b, hands: int, seed: int):
    """Return (visited_row_ids, bin_visit_counts) for a match between two bots."""
    rows: set[int] = set()
    counts: collections.Counter = collections.Counter()
    original_act = demo.TabularBot.act

    def recording_act(self, state, mem_bin, rng):
        player = state.current_player()
        infoset = demo.INFOSET_INDEX[(player, state.information_state_string(player))]
        rows.add(infoset * self.n_bins + mem_bin)
        counts[mem_bin] += 1
        return original_act(self, state, mem_bin, rng)

    demo.TabularBot.act = recording_act
    try:
        demo.play_match(bot_a, bot_b, hands, np.random.default_rng(seed))
    finally:
        demo.TabularBot.act = original_act
    return rows, counts


def make_pair(condition):
    """Two fresh bots drawn from this condition's own genome stream."""
    rng = np.random.default_rng(condition_seed(condition.name))
    return (demo.TabularBot(condition.memory_level, condition.window, rng=rng),
            demo.TabularBot(condition.memory_level, condition.window, rng=rng))


def format_table(results) -> list[str]:
    lines = ["| condition | genome rows | rows visited | coverage | empty bins |",
             "|---|---|---|---|---|"]
    for name, total, visited, empty in results:
        lines.append(f"| {name} | {total} | {visited} | {visited/total:.1%} | "
                     f"{empty if empty else '—'} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true",
                        help="also profile after a short GA run (slower)")
    parser.add_argument("--hands", type=int, default=PROFILE_HANDS)
    args = parser.parse_args()

    lines = [
        "# Memory-bin usage and genome coverage",
        "",
        "Diagnostic for checks C1/C2. **Not a pilot result — freezes nothing.**",
        "",
        "## Provenance",
        "",
        "- script: `measure_coverage.py`",
    ] + provenance() + [
        f"- genome seed: base={GENOME_SEED}, **derived per condition NAME** via",
        "  `SeedSequence([base, crc32(name)])`, so every condition draws from its",
        "  own independent stream and adding or dropping a condition (§7 lever #0)",
        "  leaves the other rows bit-identical.",
        f"- profile seed: {PROFILE_SEED}; hands per profile: {args.hands}",
        "",
        "Reading: `coverage` is the fraction of genome rows visited at least once.",
        "Unvisited rows keep their random initialisation and are carried into the",
        "tournament unchanged. Empty bins mean that slice of the genome is never",
        "trained at all — see check C1.",
        "",
        "## Untrained genomes (self-play)",
        "",
    ]

    results = []
    histograms = []
    for name in [condition.name for condition in demo.CONDITIONS]:
        condition = demo.CONDITION_BY_NAME[name]
        bot_a, bot_b = make_pair(condition)
        rows, counts = profile(bot_a, bot_b, args.hands, PROFILE_SEED)
        n_bins = demo.MEMORY_BINS[condition.memory_level]
        total = demo.NUM_INFOSETS * n_bins
        empty = [b for b in range(n_bins) if counts[b] == 0]
        results.append((name, total, len(rows), empty))
        if n_bins > 1:
            visits = sum(counts.values())
            histograms.append(
                (name, [(b, counts[b] / visits) for b in range(n_bins)]))
    lines += format_table(results)

    lines += ["", "### Bin visit share", ""]
    for name, shares in histograms:
        lines.append(f"- **{name}**: " +
                     ", ".join(f"bin {b} {share:.1%}" for b, share in shares))

    if args.train:
        lines += ["", "## After a short GA run vs RandomBot", "",
                  "Illustrative only (the real pipeline is co-evolutionary), but it",
                  "shows the concentration is not an artefact of random initialisation.",
                  ""]
        trained = []
        trained_hists = []
        for name in ("M1", "M2"):
            condition = demo.CONDITION_BY_NAME[name]
            with contextlib.redirect_stdout(io.StringIO()):
                population, _ = demo.evolve(
                    condition, pop_size=12, generations=10,
                    hands_per_eval=400, seed=7, validation_hands=500)
            rows, counts = profile(population[0], population[1],
                                   args.hands, PROFILE_SEED)
            n_bins = demo.MEMORY_BINS[condition.memory_level]
            total = demo.NUM_INFOSETS * n_bins
            empty = [b for b in range(n_bins) if counts[b] == 0]
            trained.append((name, total, len(rows), empty))
            visits = sum(counts.values())
            trained_hists.append(
                (name, [(b, counts[b] / visits) for b in range(n_bins)]))
        lines += format_table(trained)
        lines += ["", "### Bin visit share (trained)", ""]
        for name, shares in trained_hists:
            lines.append(f"- **{name}**: " +
                         ", ".join(f"bin {b} {share:.1%}" for b, share in shares))

    output_dir = pathlib.Path(__file__).parent / "measurements"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "bin_coverage.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {output_path}")


if __name__ == "__main__":
    main()

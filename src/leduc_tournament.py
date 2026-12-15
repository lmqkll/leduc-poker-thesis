"""Per-seed Leduc tournaments and frozen C6/C7 instrumentation."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import pathlib
import zlib
from dataclasses import dataclass

import numpy as np

from full_run_launcher import formal_plan
from leduc_core import (
    CONDITIONS,
    INFOSET_INDEX,
    NUM_INFOSETS,
    RandomBot,
    TabularBot,
    play_match,
)


FORMAL_HANDS_PER_PAIRING = 5_000
RECURRENT_VISITS = 5
SUBSTANTIAL_TV = 0.10


@dataclass
class TournamentEntrant:
    label: str
    kind: str
    bot: object
    key: str | None = None
    condition: str | None = None
    budget: str | None = None
    seed: int | None = None

    @property
    def is_evolved(self) -> bool:
        return self.kind == "evolved"


class ProfileAccumulator:
    """Decision counts collected from one labelled tournament entrant."""

    def __init__(self, n_bins: int):
        self.n_bins = n_bins
        self.counts = np.zeros((NUM_INFOSETS, n_bins), dtype=np.int64)
        self.info_strings: dict[int, str] = {}
        self.legal_actions: dict[int, tuple[int, ...]] = {}

    def record(self, state, mem_bin: int) -> None:
        player = state.current_player()
        info_string = state.information_state_string(player)
        info_index = INFOSET_INDEX[(player, info_string)]
        legal = tuple(int(action) for action in state.legal_actions())
        previous = self.legal_actions.setdefault(info_index, legal)
        if previous != legal:
            raise RuntimeError("Legal actions changed for the same information set")
        self.info_strings.setdefault(info_index, info_string)
        self.counts[info_index, mem_bin] += 1


class TrackingBot:
    """Transparent bot wrapper that records the actual tournament decisions."""

    def __init__(self, bot, accumulator: ProfileAccumulator):
        self.bot = bot
        self.accumulator = accumulator
        self.memory_level = bot.memory_level
        self.memory_window = bot.memory_window

    def act(self, state, mem_bin: int, rng) -> int:
        self.accumulator.record(state, mem_bin)
        return self.bot.act(state, mem_bin, rng)


def _sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def load_evolved_entrants(summary_root, seed: int) -> list[TournamentEntrant]:
    """Load one seed's entrants in condition and budget order, never by literals."""
    summary_root = pathlib.Path(summary_root)
    manifest = json.loads((summary_root / "entrants_manifest.json").read_text("utf-8"))
    rows = {(row["condition"], row["budget"], int(row["seed"])): row
            for row in manifest["entrants"]}
    budget_names = [level["name"] for level in formal_plan()["budget_levels"]]
    entrants = []
    with np.load(summary_root / "entrants.npz", allow_pickle=False) as archive:
        for condition in CONDITIONS:
            for budget in budget_names:
                lookup = (condition.name, budget, int(seed))
                if lookup not in rows:
                    raise RuntimeError(f"Missing formal entrant {lookup}")
                row = rows[lookup]
                genome = np.asarray(archive[row["key"]], dtype=np.float64).copy()
                if list(genome.shape) != row["genome_shape"]:
                    raise RuntimeError(f"Entrant shape changed for {row['key']}")
                if _sha256(genome) != row["genome_sha256"]:
                    raise RuntimeError(f"Entrant hash changed for {row['key']}")
                if row["memory_level"] != condition.memory_level \
                        or row["memory_window"] != condition.window:
                    raise RuntimeError(f"Condition metadata changed for {row['key']}")
                entrants.append(TournamentEntrant(
                    label=f"{condition.name}_{budget}",
                    kind="evolved",
                    bot=TabularBot(
                        condition.memory_level,
                        condition.window,
                        genome=genome,
                    ),
                    key=row["key"],
                    condition=condition.name,
                    budget=budget,
                    seed=int(seed),
                ))
    return entrants


def build_tournament_entrants(summary_root, seed: int, cfr_bot) -> list[TournamentEntrant]:
    entrants = load_evolved_entrants(summary_root, seed)
    entrants.extend([
        TournamentEntrant("RandomBot", "random", RandomBot()),
        TournamentEntrant("CFR", "cfr", cfr_bot),
    ])
    labels = [entrant.label for entrant in entrants]
    if len(labels) != len(set(labels)):
        raise RuntimeError("Tournament entrant labels are not unique")
    return entrants


def pairing_count(n_entrants: int) -> int:
    return n_entrants * (n_entrants + 1) // 2


def pairing_seed(experiment_seed: int, label_a: str, label_b: str) -> int:
    """Stable, order-independent seed that does not use Python's salted hash."""
    pair = "|".join(sorted((label_a, label_b)))
    checksum = zlib.crc32(pair.encode("utf-8"))
    sequence = np.random.SeedSequence([int(experiment_seed), int(checksum)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def legal_softmax(genome: np.ndarray, n_bins: int, info_index: int,
                  mem_bin: int, legal_actions) -> np.ndarray:
    row = genome[info_index * n_bins + mem_bin]
    legal_actions = tuple(legal_actions)
    logits = np.asarray([row[action] for action in legal_actions], dtype=np.float64)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def total_variation(probabilities_a, probabilities_b) -> float:
    return 0.5 * float(np.abs(np.asarray(probabilities_a) - probabilities_b).sum())


def _profile_metrics(entrant: TournamentEntrant,
                     accumulator: ProfileAccumulator) -> dict:
    counts = accumulator.counts
    total_decisions = int(counts.sum())
    bin_totals = counts.sum(axis=0).astype(int)
    bin_shares = (bin_totals / total_decisions).tolist() if total_decisions else \
        [0.0] * accumulator.n_bins
    visited_cells = int(np.count_nonzero(counts))
    visited_infosets = int(np.count_nonzero(counts.sum(axis=1)))
    common = {
        "label": entrant.label,
        "key": entrant.key,
        "condition": entrant.condition,
        "budget": entrant.budget,
        "seed": entrant.seed,
        "total_decisions": total_decisions,
        "bin_counts": bin_totals.tolist(),
        "bin_shares": bin_shares,
        "zero_bins": np.flatnonzero(bin_totals == 0).astype(int).tolist(),
        "visited_cells": visited_cells,
        "possible_cells": int(NUM_INFOSETS * accumulator.n_bins),
        "cell_coverage": visited_cells / (NUM_INFOSETS * accumulator.n_bins),
        "visited_infosets": visited_infosets,
    }

    if accumulator.n_bins == 1:
        return common | {
            "tv_status": "not_applicable",
            "sparse_bins": None,
            "eligible_infosets": None,
            "eligible_fraction_of_visited_infosets": None,
            "visit_weighted_mean_max_tv": None,
            "substantial_infosets": None,
            "fraction_substantial": None,
            "overall_max_tv": None,
            "top_infosets": [],
        }

    details = []
    bins_appearing_in_eligible = set()
    for info_index in np.flatnonzero(counts.sum(axis=1)):
        recurrent_bins = np.flatnonzero(counts[info_index] >= RECURRENT_VISITS)
        if len(recurrent_bins) < 2:
            continue
        legal = accumulator.legal_actions[int(info_index)]
        best = None
        for bin_a, bin_b in itertools.combinations(recurrent_bins.tolist(), 2):
            probabilities_a = legal_softmax(
                entrant.bot.genome, accumulator.n_bins, int(info_index), bin_a, legal
            )
            probabilities_b = legal_softmax(
                entrant.bot.genome, accumulator.n_bins, int(info_index), bin_b, legal
            )
            tv = total_variation(probabilities_a, probabilities_b)
            candidate = {
                "info_index": int(info_index),
                "info_string": accumulator.info_strings[int(info_index)],
                "bins": [int(bin_a), int(bin_b)],
                "legal_actions": list(legal),
                "probabilities": [probabilities_a.tolist(), probabilities_b.tolist()],
                "visit_counts": [
                    int(counts[info_index, bin_a]),
                    int(counts[info_index, bin_b]),
                ],
                "tv": tv,
            }
            if best is None or (candidate["tv"], candidate["bins"]) > \
                    (best["tv"], best["bins"]):
                best = candidate
        bins_appearing_in_eligible.update(recurrent_bins.astype(int).tolist())
        best["weight"] = int(counts[info_index, recurrent_bins].sum())
        details.append(best)

    eligible_count = len(details)
    nonzero_bins = set(np.flatnonzero(bin_totals).astype(int).tolist())
    sparse_bins = sorted(nonzero_bins - bins_appearing_in_eligible)
    if not details:
        return common | {
            "tv_status": "not_measurable",
            "sparse_bins": sparse_bins,
            "eligible_infosets": 0,
            "eligible_fraction_of_visited_infosets": 0.0 if visited_infosets else None,
            "visit_weighted_mean_max_tv": None,
            "substantial_infosets": 0,
            "fraction_substantial": None,
            "overall_max_tv": None,
            "top_infosets": [],
        }

    weights = np.asarray([row["weight"] for row in details], dtype=np.float64)
    distances = np.asarray([row["tv"] for row in details], dtype=np.float64)
    substantial = int(np.count_nonzero(distances >= SUBSTANTIAL_TV))
    top = sorted(details, key=lambda row: (-row["tv"], row["info_index"]))[:10]
    return common | {
        "tv_status": "measurable",
        "sparse_bins": sparse_bins,
        "eligible_infosets": eligible_count,
        "eligible_fraction_of_visited_infosets": eligible_count / visited_infosets,
        "visit_weighted_mean_max_tv": float(np.average(distances, weights=weights)),
        "substantial_infosets": substantial,
        "fraction_substantial": substantial / eligible_count,
        "overall_max_tv": float(distances.max()),
        "top_infosets": top,
    }


def _duplicate_metrics(low: TournamentEntrant, high: TournamentEntrant,
                       low_profile: ProfileAccumulator,
                       high_profile: ProfileAccumulator) -> dict:
    if low.condition != high.condition or low.seed != high.seed:
        raise ValueError("C7 comparisons require the same condition and seed")
    if low_profile.n_bins != high_profile.n_bins:
        raise RuntimeError("B-low and B-high have different memory-bin counts")

    rows = []
    for info_index in range(NUM_INFOSETS):
        for mem_bin in range(low_profile.n_bins):
            low_visits = int(low_profile.counts[info_index, mem_bin])
            high_visits = int(high_profile.counts[info_index, mem_bin])
            if low_visits < RECURRENT_VISITS or high_visits < RECURRENT_VISITS:
                continue
            legal = low_profile.legal_actions.get(info_index) \
                or high_profile.legal_actions.get(info_index)
            low_probabilities = legal_softmax(
                low.bot.genome, low_profile.n_bins, info_index, mem_bin, legal
            )
            high_probabilities = legal_softmax(
                high.bot.genome, high_profile.n_bins, info_index, mem_bin, legal
            )
            rows.append({
                "tv": total_variation(low_probabilities, high_probabilities),
                "weight": low_visits + high_visits,
            })

    exact = bool(np.array_equal(low.bot.genome, high.bot.genome))
    if not rows:
        return {
            "condition": low.condition,
            "seed": low.seed,
            "low_label": low.label,
            "high_label": high.label,
            "exact_genome_duplicate": exact,
            "eligible_cells": 0,
            "visit_weighted_mean_tv": None,
            "maximum_tv": None,
            "fraction_substantial": None,
            "functional_duplicate_status": "not_measurable",
        }

    distances = np.asarray([row["tv"] for row in rows], dtype=np.float64)
    weights = np.asarray([row["weight"] for row in rows], dtype=np.float64)
    substantial = distances >= SUBSTANTIAL_TV
    return {
        "condition": low.condition,
        "seed": low.seed,
        "low_label": low.label,
        "high_label": high.label,
        "exact_genome_duplicate": exact,
        "eligible_cells": len(rows),
        "visit_weighted_mean_tv": float(np.average(distances, weights=weights)),
        "maximum_tv": float(distances.max()),
        "fraction_substantial": float(substantial.mean()),
        "functional_duplicate_status": (
            "duplicate" if not bool(substantial.any()) else "distinguishable"
        ),
    }


def run_seed_tournament(entrants: list[TournamentEntrant], experiment_seed: int,
                        hands_per_pairing: int = FORMAL_HANDS_PER_PAIRING,
                        progress=None) -> dict:
    if hands_per_pairing <= 0:
        raise ValueError("hands_per_pairing must be positive")
    labels = [entrant.label for entrant in entrants]
    if len(labels) != len(set(labels)):
        raise ValueError("Entrant labels must be unique")

    n_entrants = len(entrants)
    payoff = np.zeros((n_entrants, n_entrants), dtype=np.float64)
    profiles = {
        entrant.label: ProfileAccumulator(entrant.bot.n_bins)
        for entrant in entrants if entrant.is_evolved
    }
    pairings = []
    total_pairings = pairing_count(n_entrants)
    completed = 0
    for index_a in range(n_entrants):
        for index_b in range(index_a, n_entrants):
            entrant_a = entrants[index_a]
            entrant_b = entrants[index_b]
            bot_a = TrackingBot(entrant_a.bot, profiles[entrant_a.label]) \
                if entrant_a.is_evolved else entrant_a.bot
            # Track one labelled copy only on the diagonal, as frozen in C6.
            bot_b = entrant_b.bot if index_a == index_b else (
                TrackingBot(entrant_b.bot, profiles[entrant_b.label])
                if entrant_b.is_evolved else entrant_b.bot
            )
            seed = pairing_seed(experiment_seed, entrant_a.label, entrant_b.label)
            score = float(play_match(
                bot_a, bot_b, hands_per_pairing, np.random.default_rng(seed)
            ))
            payoff[index_a, index_b] = score
            if index_a != index_b:
                payoff[index_b, index_a] = -score
            pairings.append({
                "index_a": index_a,
                "index_b": index_b,
                "entrant_a": entrant_a.label,
                "entrant_b": entrant_b.label,
                "hands": hands_per_pairing,
                "match_seed": seed,
                "payoff_a": score,
            })
            completed += 1
            if progress is not None:
                progress(completed, total_pairings, pairings[-1])

    off_diagonal = payoff + payoff.T
    np.fill_diagonal(off_diagonal, 0.0)
    if not np.array_equal(off_diagonal, np.zeros_like(off_diagonal)):
        raise RuntimeError("Off-diagonal payoff matrix is not exactly zero-sum")

    profile_results = []
    for entrant in entrants:
        if entrant.is_evolved:
            profile_results.append(_profile_metrics(entrant, profiles[entrant.label]))

    duplicates = []
    for condition in CONDITIONS:
        condition_entrants = [
            entrant for entrant in entrants
            if entrant.is_evolved and entrant.condition == condition.name
        ]
        by_budget = {entrant.budget: entrant for entrant in condition_entrants}
        budget_names = [level["name"] for level in formal_plan()["budget_levels"]]
        if set(by_budget) != set(budget_names):
            raise RuntimeError(f"C7 entrants incomplete for {condition.name}")
        low, high = (by_budget[name] for name in budget_names)
        duplicates.append(_duplicate_metrics(
            low, high, profiles[low.label], profiles[high.label]
        ))

    return {
        "seed": int(experiment_seed),
        "hands_per_pairing": int(hands_per_pairing),
        "labels": labels,
        "payoff_matrix": payoff,
        "pairings": pairings,
        "profiles": profile_results,
        "duplicate_checks": duplicates,
        "profile_accumulators": profiles,
    }


def _write_csv(path: pathlib.Path, fieldnames, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_seed_tournament(result: dict, output_dir) -> dict:
    """Write one seed's payoff, pairing log, C6 profiles and C7 gate."""
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = result["labels"]
    payoff = result["payoff_matrix"]

    with (output_dir / "payoff_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["entrant"] + labels)
        for label, row in zip(labels, payoff):
            writer.writerow([label] + [f"{value:.12g}" for value in row])
    np.savez_compressed(
        output_dir / "payoff_matrix.npz",
        payoff_matrix=payoff,
        labels=np.asarray(labels, dtype=np.str_),
    )
    _write_csv(
        output_dir / "pairings.csv",
        ["index_a", "index_b", "entrant_a", "entrant_b", "hands", "match_seed", "payoff_a"],
        result["pairings"],
    )
    (output_dir / "c6_profiles.json").write_text(
        json.dumps(result["profiles"], indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_csv(
        output_dir / "c7_duplicate_check.csv",
        [
            "condition", "seed", "low_label", "high_label",
            "exact_genome_duplicate", "eligible_cells",
            "visit_weighted_mean_tv", "maximum_tv", "fraction_substantial",
            "functional_duplicate_status",
        ],
        result["duplicate_checks"],
    )
    manifest = {
        "status": "complete",
        "seed": result["seed"],
        "hands_per_pairing": result["hands_per_pairing"],
        "entrant_count": len(labels),
        "pairing_count": len(result["pairings"]),
        "labels": labels,
        "c6_recurrent_visits": RECURRENT_VISITS,
        "c6_substantial_tv": SUBSTANTIAL_TV,
        "diagonal_measured": True,
        "off_diagonal_exactly_antisymmetric": True,
    }
    (output_dir / "tournament_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


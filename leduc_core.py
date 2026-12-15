"""Leduc game surface, memory conditions, bots, and the match runner.

Split out of `leduc_ga_demo.py` on 2026-08-08 with no behavioural change. This
module owns everything that does not depend on training or on storage: the
OpenSpiel game, the 936-infoset index, `MemoryCondition`/`CONDITIONS`,
`OpponentMemory`, the bot protocol, `TabularBot`/`RandomBot`, and `play_match`.

Import direction is one-way and acyclic:
    leduc_core <- leduc_checkpoints <- leduc_evolution <- leduc_ga_demo (shim)
"""

import inspect
import numpy as np
import pyspiel
from dataclasses import dataclass, field

GAME = pyspiel.load_game("leduc_poker")
NUM_ACTIONS = GAME.num_distinct_actions()  # 3: fold / call-check / raise
LEDUC_MAX_CHANCE_EVENTS_PER_HAND = 3

# ---------------------------------------------------------------------------
# 1. Enumerate all information sets once, build index
# ---------------------------------------------------------------------------

def enumerate_infosets(player_labeled=True):
    """Enumerate OpenSpiel information sets.

    The active index for the frozen spec is keyed by
    ``(player, information_state_string)``. The separate player key makes the
    intended representation explicit even when an OpenSpiel version already
    includes player identity in its information-state string.
    """
    seen = set()
    def walk(state):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, _ in state.chance_outcomes():
                walk(state.child(a))
            return
        p = state.current_player()
        info = state.information_state_string(p)
        seen.add((p, info) if player_labeled else info)
        for a in state.legal_actions():
            walk(state.child(a))
    walk(GAME.new_initial_state())
    return {s: i for i, s in enumerate(sorted(seen))}

SHARED_INFOSET_INDEX = enumerate_infosets(player_labeled=False)
SHARED_NUM_INFOSETS = len(SHARED_INFOSET_INDEX)
INFOSET_INDEX = enumerate_infosets(player_labeled=True)
NUM_INFOSETS = len(INFOSET_INDEX)
EXPECTED_NUM_INFOSETS = 936
if NUM_INFOSETS != EXPECTED_NUM_INFOSETS:
    raise RuntimeError(
        f"Expected {EXPECTED_NUM_INFOSETS} player-labeled infosets, found {NUM_INFOSETS}."
    )

MEMORY_BINS = {0: 1, 1: 3, 2: 9}


@dataclass(frozen=True)
class MemoryCondition:
    """A memory condition used by training and downstream tournament code."""
    name: str
    memory_level: int
    window: int
    supplementary: bool = False


CONDITIONS = (
    MemoryCondition("M0", memory_level=0, window=10),
    MemoryCondition("M1", memory_level=1, window=10),
    MemoryCondition("M2", memory_level=2, window=50),
    MemoryCondition("M1-long", memory_level=1, window=50, supplementary=True),
)
CONDITION_BY_NAME = {condition.name: condition for condition in CONDITIONS}


# ---------------------------------------------------------------------------
# 2. Cross-hand opponent memory (maintained by us, not by OpenSpiel)
# ---------------------------------------------------------------------------

@dataclass
class OpponentMemory:
    """Rolling window of opponent action frequencies across hands.

    memory_level:
      0 -> no memory, always bin 0, n_bins = 1
      1 -> raise frequency over last `window` hands, 3 bins
      2 -> raise freq AND fold freq over last `window` hands, 3x3 = 9 bins
    """
    memory_level: int
    window: int
    raises: list = field(default_factory=list)   # 1 if opp raised at least once that hand
    folds: list = field(default_factory=list)    # 1 if opp folded that hand
    _cached_bin: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.memory_level not in MEMORY_BINS:
            raise ValueError(f"Unknown memory level: {self.memory_level}")
        if self.window <= 0:
            raise ValueError("Memory window must be positive")

    @property
    def n_bins(self):
        return MEMORY_BINS[self.memory_level]

    def record_hand(self, opp_raised: bool, opp_folded: bool):
        if self.memory_level == 0:
            return
        self.raises.append(int(opp_raised))
        self.folds.append(int(opp_folded))
        if len(self.raises) > self.window:
            self.raises.pop(0)
            self.folds.pop(0)
        self._cached_bin = None

    @staticmethod
    def _bin3(freq):
        # low / medium / high
        if freq < 1/3: return 0
        if freq < 2/3: return 1
        return 2

    def _compute_bin(self) -> int:
        if not self.raises:
            return 0
        rf = self._bin3(sum(self.raises) / len(self.raises))
        if self.memory_level == 1:
            return rf
        ff = self._bin3(sum(self.folds) / len(self.folds))
        return rf * 3 + ff

    def current_bin(self) -> int:
        if self.memory_level == 0:
            return 0
        if self._cached_bin is None:
            self._cached_bin = self._compute_bin()
        return self._cached_bin


# ---------------------------------------------------------------------------
# 3. Genome = tabular policy over (infoset, memory_bin)
# ---------------------------------------------------------------------------

# Bot protocol (enforced, not documented-and-hoped-for):
#
#   act(self, state, mem_bin, rng) -> int
#
# `rng` is REQUIRED and positional. Every random draw a bot makes during a match
# must come from it. A bot must never fall back to a persistent RNG of its own:
# that is what made evaluations irreproducible before, and an optional argument
# would let a future bot class reintroduce the bug silently. With `rng` required,
# forgetting it is a TypeError at the first hand played, not a wrong number in a
# results table. `check_bot_protocol` below is the standing guard.

def check_bot_protocol(bot) -> None:
    """Raise TypeError unless `bot.act` takes a required positional `rng`."""
    signature = inspect.signature(type(bot).act)
    parameters = list(signature.parameters.values())[1:]  # drop `self`
    if len(parameters) != 3 or parameters[2].name != "rng":
        raise TypeError(
            f"{type(bot).__name__}.act must have signature "
            f"act(self, state, mem_bin, rng); found {signature}."
        )
    if parameters[2].default is not inspect.Parameter.empty:
        raise TypeError(
            f"{type(bot).__name__}.act gives `rng` a default. It must be "
            "required, so that a bot cannot silently fall back to its own RNG."
        )


class TabularBot:
    """Genome shape: (NUM_INFOSETS * n_bins, NUM_ACTIONS), softmax over legal actions."""

    def __init__(self, memory_level: int, memory_window: int,
                 genome: np.ndarray | None = None, rng=None):
        if memory_level not in MEMORY_BINS:
            raise ValueError(f"Unknown memory level: {memory_level}")
        if memory_window <= 0:
            raise ValueError("Memory window must be positive")
        self.memory_level = memory_level
        self.n_bins = MEMORY_BINS[memory_level]
        self.memory_window = memory_window
        shape = (NUM_INFOSETS * self.n_bins, NUM_ACTIONS)
        if genome is not None and genome.shape != shape:
            raise ValueError(f"Expected genome shape {shape}, found {genome.shape}")
        # `rng` seeds the initial genome only. It is deliberately not stored:
        # play time randomness arrives through act(..., rng).
        init_rng = rng if rng is not None else np.random.default_rng()
        self.genome = genome if genome is not None else init_rng.normal(0, 1, shape)

    def act(self, state, mem_bin: int, rng) -> int:
        p = state.current_player()
        idx = INFOSET_INDEX[(p, state.information_state_string(p))]
        row = self.genome[idx * self.n_bins + mem_bin]
        legal = state.legal_actions()
        # Manual softmax sampling over legal actions. Distributionally identical
        # to rng.choice(legal, p=softmax) but avoids repeated dtype validation.
        shift = max(row[a] for a in legal)
        weights = [np.exp(row[a] - shift) for a in legal]
        threshold = rng.random() * sum(weights)
        acc = 0.0
        for a, weight in zip(legal, weights):
            acc += weight
            if threshold < acc:
                return int(a)
        return int(legal[-1])


class RandomBot:
    memory_level = 0
    memory_window = 10

    def act(self, state, mem_bin: int, rng) -> int:
        legal = state.legal_actions()
        return int(legal[rng.integers(len(legal))])


# ---------------------------------------------------------------------------
# 4. Match runner: plays N hands, maintains memory between hands, swaps seats
# ---------------------------------------------------------------------------

def _sample_chance_action(outcomes, draw: float) -> int:
    cumulative = 0.0
    for action, probability in outcomes:
        cumulative += probability
        if draw < cumulative:
            return int(action)
    return int(outcomes[-1][0])


def play_match(bot_a, bot_b, n_hands: int, rng) -> float:
    """Returns average payoff per hand for bot_a. Seats swap every hand.

    Every random draw in the match is derived from `rng`, so a fresh RNG seeded
    identically reproduces the match exactly. Bots keep no play-time RNG state.

    Common random numbers: the chance schedule AND the per-hand action seeds are
    a deterministic function of `rng` alone, not of the bots. Two different
    entrants evaluated with the same match seed therefore see the same cards and
    the same opponent action seeds. Action RNGs are reseeded EVERY HAND: a
    divergent decision desynchronizes the streams only until that hand ends,
    instead of for the remainder of the match. Measured on a fixed pair of M0
    genomes over 300 hands, this cuts sd of the fitness difference from 0.38
    with independent seeds to 0.25.
    """
    # Keep separate memories for the two entrants, including self-play.
    check_bot_protocol(bot_a)
    check_bot_protocol(bot_b)
    mem_a = OpponentMemory(bot_a.memory_level, window=bot_a.memory_window)
    mem_b = OpponentMemory(bot_b.memory_level, window=bot_b.memory_window)
    chance_draws = rng.random((n_hands, LEDUC_MAX_CHANCE_EVENTS_PER_HAND))
    action_seeds = rng.integers(
        0, np.iinfo(np.uint64).max, size=(n_hands, 2), dtype=np.uint64
    )
    total_a = 0.0
    for h in range(n_hands):
        first = h % 2 == 0
        seats = (bot_a, bot_b) if first else (bot_b, bot_a)
        seat_mem = (mem_a, mem_b) if first else (mem_b, mem_a)
        action_rng_a = np.random.default_rng(int(action_seeds[h, 0]))
        action_rng_b = np.random.default_rng(int(action_seeds[h, 1]))
        seat_action_rng = (action_rng_a, action_rng_b) if first else (action_rng_b, action_rng_a)
        state = GAME.new_initial_state()
        raised = [False, False]
        folded = [False, False]
        chance_index = 0
        while not state.is_terminal():
            if state.is_chance_node():
                outcomes = state.chance_outcomes()
                if chance_index >= LEDUC_MAX_CHANCE_EVENTS_PER_HAND:
                    raise RuntimeError("Unexpected number of Leduc chance events")
                action = _sample_chance_action(outcomes, chance_draws[h, chance_index])
                chance_index += 1
                state.apply_action(action)
                continue
            p = state.current_player()
            bot = seats[p]
            mem_bin = seat_mem[p].current_bin()
            action = bot.act(state, mem_bin, seat_action_rng[p])
            if action == 2: raised[p] = True
            if action == 0: folded[p] = True
            state.apply_action(action)
        returns = state.returns()
        # update each bot's memory about its opponent
        for p in range(2):
            opp = 1 - p
            seat_mem[p].record_hand(raised[opp], folded[opp])
        total_a += returns[0] if first else returns[1]
    return total_a / n_hands

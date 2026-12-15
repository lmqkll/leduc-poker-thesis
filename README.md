# When Does Simplicity Survive?

*Memory, Training Budget, and Population Survival in Leduc Poker*  
Minqi Liu · MSc Applied Data Science · Frankfurt School of Finance & Management · 2026

If an opponent raises often, should a poker agent remember that tendency? In these experiments, **the simplest agent held a larger average population share in all 18 matched comparisons** against agents with memory. Giving agents more training helped every design across all three seeds.

[Replay the results](#replay-the-results) · [See one hand](#one-hand-of-leduc-poker) · [Browse all nine result figures](docs/results.md) · [Run the training code](docs/reproduce.md)

## Replay the results

From the repository root, run these commands with Python and NumPy. You can skip the first command if NumPy is installed.

```sh
python -m pip install numpy
python replay.py
```

[replay.py](replay.py) starts from three archived tournament payoff matrices. It recalculates how common each strategy becomes over 10,000 population updates and checks the results against the archived measurements. You can run it without OpenSpiel or training checkpoints.

For example, with seed 101, the simplest agent fell below 1% of the population at update **7** after less training and update **19** after more training. Both versions eventually fell below 1%. The difference is how long they lasted.

## One hand of Leduc poker

Each player gets one private card. After the first betting round, a public card appears. At showdown, a pair beats an unpaired hand. Otherwise the higher private card wins, with ties splitting the pot.

<details>
<summary>See the first-round game tree and betting rules</summary>

![First-round choices after a check or raise, with terminal payoffs and pots carried to round two](docs/images/fig_leduc_game_tree.png)

Follow the left branch from the blue circle. Player 0 checks, Player 1 raises and Player 0 calls. Both players have now put in three chips, so six go into round two.

</details>

In the hand below, Player 0 holds a jack and Player 1 holds a queen. The public queen gives Player 1 a pair. Player 0 raises, Player 1 calls and wins seven chips net.

![Worked hand showing the two betting rounds and the 50 observations used to select a strategy](docs/images/fig_worked_hand_memory.png)

**What did Player 0 know before the deal?** Player 1 had raised in 29 of the last 50 hands. That puts 58% in the middle frequency band. Player 0 uses that band and the current game situation to look up probabilities for the legal actions. This example shows how the lookup works. A single hand cannot tell us whether memory improved the decision.

## What changes between agents?

All agents see the betting history of the current hand. Only the information carried over from **completed hands** differs.

| Agent | Opponent history | Window | Memory categories per game situation |
| --- | --- | ---: | ---: |
| M0 | None | — | 1 |
| M1 | How often the opponent raised | 10 hands | 3 |
| M1-long | Same statistic as M1 | 50 hands | 3 |
| M2 | How often the opponent raised and folded | 50 hands | 9 |

The genetic algorithm trained four designs with three random seeds each. Each of the 12 runs produced a champion at 2.04 million hands and another at 8.16 million. Comparing those two checkpoints keeps the training history paired. Across runs, training covered **97.92 million hands**.

![From four memory designs through training and paired checkpoints to tournaments and population updates](docs/images/fig_study_design.png)

## What survived?

In each tournament, eight trained champions played alongside a random agent and a near-equilibrium benchmark trained with counterfactual regret minimization (CFR). At first each strategy represented 10% of the population. Strategies that earned more against the current mix gained share, changing the mix for the next update.

**More training helped in all 12 pairs.** Every line below connects two checkpoints from the same run. All slope upward. Each design also stayed above the extinction threshold longer with more training.

![Paired mean shares increase from the lower to the higher budget in each design and seed](docs/images/rq2_paired_budget_survival.png)

**Winning a tournament and persisting in a population are different outcomes.** M0 at the higher budget led on average tournament payoff in seeds 101 and 202. Only CFR stayed above the 1% threshold in every population.

![Update at which each non-CFR entrant first fell below one percent, by seed](docs/images/replicator_extinction_times.png)

All other entrants fell below 1% by update 19. The primary metric averages population share over the initial state and 10,000 updates, so the differences mostly describe the opening phase. With only three seeds and larger tables receiving fewer training hands per parameter, this study cannot establish that memory is inherently harmful.

[Explore the memory comparisons, payoff rankings and limitations](docs/results.md)

## Where to start in the code

| If you want to… | Start here |
| --- | --- |
| Verify the headline comparisons | [Replay script](replay.py) and [input tables](data/) |
| See how an agent remembers a hand | [OpponentMemory in leduc_core.py](src/leduc_core.py) |
| Follow selection and training | [Evolution](src/leduc_evolution.py) and [experiment launcher](src/full_run_launcher.py) |
| Trace tournament scores into population shares | [Tournament](src/leduc_tournament.py) and [replicator dynamics](src/leduc_replicator.py) |
| Run tests or regenerate figures | [Reproduction guide](docs/reproduce.md), [tests](tests/) and [plotting scripts](plots/) |

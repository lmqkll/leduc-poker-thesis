# When Does Simplicity Survive?

*Memory, Training Budget, and Population Survival in Leduc Poker*  
Minqi Liu · MSc Applied Data Science · Frankfurt School of Finance & Management · 2026

In simulated Leduc poker populations, agents that ignored past hands (M0) held a larger average share than agents with memory in all 18 matched comparisons. Yet every evolved strategy fell below 1% of the population within the first 19 of 10,000 updates. Most of the difference came from how quickly each strategy lost ground early on.

[Replay the results](#replay-the-results) · [See one hand](#one-hand-of-leduc-poker) · [Browse all nine result figures](docs/results.md) · [Run the training code](docs/reproduce.md)

## Replay the results

From the repository root, run these commands with Python and NumPy. You can skip the first command if NumPy is installed.

```sh
python -m pip install numpy
python replay.py
```

[replay.py](replay.py) starts from three archived tournament payoff matrices. It recalculates how common each strategy becomes over 10,000 population updates and checks the results against the archived measurements. You can run it without OpenSpiel or training checkpoints.

For example, in the seed 101 results, look for the M0 row. The last two columns show when its population share first fell below 1%. With the lower training budget that happened at update 7, and with the higher budget at update 19.

## One hand of Leduc poker

Each player gets one private card. After the first betting round, a public card appears. At showdown, a pair beats an unpaired hand. Otherwise the higher private card wins, with ties splitting the pot.

<details>
<summary>See the first-round game tree and betting rules</summary>

![First-round choices after a check or raise, with terminal payoffs and pots carried to round two](docs/images/fig_leduc_game_tree.png)

Follow the left branch from the blue circle. Player 0 checks, Player 1 raises and Player 0 calls. Both players have now put in three chips, so six go into round two.

</details>

Player 0 holds a jack and Player 1 holds a queen. In the first round, Player 0 checks, Player 1 raises and Player 0 calls. The public card is a queen, giving Player 1 a pair. This time Player 0 raises and Player 1 calls. Player 1 takes the 14-chip pot for a net gain of seven.

![Worked hand showing the two betting rounds and the 50 observations used to select a strategy](docs/images/fig_worked_hand_memory.png)

Before the deal, Player 0 knew that Player 1 had raised at least once in 29 of the last 50 hands. That puts 58% in the middle frequency band. Player 0 uses that band and the current game situation to look up probabilities for the legal actions. This example shows how the lookup works. A single hand cannot tell us whether memory improved the decision.

## Memory and training budgets

All four agents see the betting history of the current hand. The three main conditions are M0, M1 and M2. A supplementary control, M1-long, extends M1's window without adding any rows to its strategy table.

| Agent | Information from completed hands | Window | Categories per game situation |
| --- | --- | ---: | ---: |
| M0 | None | — | 1 |
| M1 | Fraction of hands in which the opponent raised at least once | 10 hands | 3 |
| M1-long (control) | Same fraction as M1 | 50 hands | 3 |
| M2 | Two fractions, one for hands with at least one opponent raise and one for hands the opponent folded | 50 hands | 9 |

The genetic algorithm trained each design with three random seeds, for 12 runs and 97.92 million training hands in total. Each run produced champions at 2.04 million and 8.16 million hands. The lower-budget champion comes from an earlier checkpoint of the same run, so each pair shares its training history.

At each budget and seed, we compared M0 with M1, M1-long and M2. That gives three comparisons across two budgets and three seeds, or 18 in total.

![From four memory designs through training and paired checkpoints to tournaments and population updates](docs/images/fig_study_design.png)

## Population dynamics

Each tournament brought together eight trained champions, a random agent and a near-equilibrium benchmark trained with counterfactual regret minimization (CFR). Each began with 10% of the population. As strategies earned more than the population average, their share grew, changing the mix of opponents for the next update.

The main outcome is each strategy's average share across the initial population and all 10,000 updates. In the plot below, each line connects two checkpoints from one run. All 12 pairs show a higher average share with more training, and all 12 crossed below 1% later.

![Paired mean shares increase from the lower to the higher budget in each design and seed](docs/images/rq2_paired_budget_survival.png)

With equal weight on each opposing strategy, high-budget M0 ranked first in seeds 101 and 202, with CFR second both times. Once population shares determined how often strategies met, CFR overtook M0 in both seeds. In seed 303, CFR led by both measures. Across all three populations, only CFR stayed above 1% throughout.

![Update at which each non-CFR entrant first fell below one percent, by seed](docs/images/replicator_extinction_times.png)

The experiment compares complete agent designs under a fixed hand budget. Larger tables had fewer training hands per parameter, so these three seeds cannot tell us whether the information itself was useful but hard to exploit.

[Explore the memory comparisons, payoff rankings and limitations](docs/results.md)

## Code map

- [replay.py](replay.py) reads the [archived tables](data/) and checks the population results.
- [leduc_core.py](src/leduc_core.py) defines the game and updates `OpponentMemory` after each hand.
- [leduc_evolution.py](src/leduc_evolution.py) implements selection and training. [full_run_launcher.py](src/full_run_launcher.py) coordinates the runs.
- [leduc_tournament.py](src/leduc_tournament.py) produces the payoffs used by [leduc_replicator.py](src/leduc_replicator.py).
- The [reproduction guide](docs/reproduce.md) covers the [tests](tests/) and [plotting scripts](plots/).

## Citation and license

Liu, Minqi (2026). *When Does Simplicity Survive? Memory, Training Budget, and Population Survival in Leduc Poker*. Master's thesis, Frankfurt School of Finance & Management.

[Code and data](https://github.com/lmqkll/leduc-poker-thesis) · [Citation metadata](CITATION.cff) · [MIT License](LICENSE)

# Reading the results

[Overview](../README.md) · [Replay these comparisons](../replay.py) · [Reproduction guide](reproduce.md)

Each of the three seeds (101, 202 and 303) produced a separate tournament. Within a seed, the same agents and payoff matrix enter several comparisons. The counts below describe the direction of the differences across these runs. They do not represent 12 or 18 independent experiments.

## Training budget

Each colored line connects the champions saved at generations 68 and 272 of a single training run. All 12 lines slope upward on the log scale. M0 gained the most in average population share.

![Three upward lines per design across the two training budgets](images/rq2_paired_budget_survival.png)

The table gives the first update with share below 1% in seed order 101, 202, 303. For example, M0 in the second seed moved from update 6 to 15. The [archived measurements](../data/primary_survival_metrics.csv) include both the crossing times and the underlying mean shares.

| Design | 2.04 million hands | 8.16 million hands |
| --- | --- | --- |
| M0 | 7, 6, 7 | 19, 15, 17 |
| M1 | 6, 5, 4 | 8, 8, 10 |
| M1-long | 6, 5, 6 | 9, 8, 14 |
| M2 | 6, 3, 4 | 8, 5, 7 |

## Memory contrasts

Panel A shows the difference in average population share between each memory agent and M0 at the same seed and budget. All 18 points fall below zero. Panel B isolates the effect of a longer window by comparing M1-long with M1, which uses the same number of policy rows. Extending the window from 10 to 50 hands helped in seeds 101 and 303 at the lower budget and in all three seeds at the higher budget.

![Memory-minus-M0 contrasts and comparisons between memory designs](images/rq1_memory_survival_contrasts.png)

Different memory categories can produce different actions. That alone cannot tell us whether the agent learned to exploit a particular opponent. Two opponents who raise equally often can raise in very different situations, yet map to the same category.

![Policy coverage, changes in action probabilities and occupancy of the nine M2 categories](images/memory_mechanism_c6.png)

## Population persistence

CFR dominates the top panel. The lower panel uses a logarithmic scale to show the differences among the other strategies, whose mean shares were on the order of 10⁻⁵ to 10⁻⁴. The average includes the initial population and all 10,000 updates.

![Mean shares with a separate magnified view excluding CFR](images/replicator_time_averaged_share.png)

The first crossing below 1% puts those small averages in context. Every strategy except CFR crossed by update 19, so most of the differences among the trained agents arose in the opening phase. A strategy below 1% can still have a positive share.

![First crossing by entrant and seed](images/replicator_extinction_times.png)

## Why did the tournament leader change?

In the tournament ranking, each opponent gets equal weight and self-play is excluded. High-budget M0 ranked first and CFR second in seeds 101 and 202. In seed 303 the order was reversed.

![Mean payoff against the other tournament entrants](images/tournament_mean_pairwise_payoff.png)

In the population simulation, a strategy faces common opponents more often. As the mix changed, CFR overtook M0 in the first two seeds and retained the lead in the third. The simulation inherits sampling error from the same tournament payoffs, so the two rankings offer different views of the same evidence.

![Payoff and survival ranks reverse for the leading pair in two seeds](images/payoff_survival_rank_divergence.png)

## Training and benchmark convergence

M2 gained the most on validation but the least in average population share. Training and evaluation expose agents to different opponents, and the curves leave open the possibility that the larger tables needed more training.

![Validation by generation for each memory design and seed](images/formal_validation_learning_curves.png)

The CFR average policy reached exploitability 0.0118 at iteration 1,000. Against a fixed exact equilibrium played independently each hand, cross-hand memory alone cannot earn more than the game value. A near-equilibrium policy can still leave limited room for exploitation.

![CFR exploitability declines over 1,000 iterations](images/cfr_exploitability_convergence.png)

## A control for model size

Equal training hands give larger policy tables fewer observations per parameter. A useful next experiment would keep the table size fixed and replace the informative categories with uninformative ones. This control was proposed in the thesis and has not been run.

The memory contrasts, memory diagnostics and ranking comparison are supplementary plots. The [game tree, worked hand and study design](../README.md#one-hand-of-leduc-poker) illustrate the method.

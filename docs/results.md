# Reading the results

[Overview](../README.md) · [Replay these comparisons](../replay.py) · [Reproduction guide](reproduce.md)

Each seed defines a separate tournament and population. The three seeds are 101, 202 and 303. Comparisons reuse the same agents and matrices within a seed, so the 12 budget pairs and 18 memory contrasts are descriptive counts, not independent trials.

## Did additional training help?

**Figure 6.6 · Paired budgets.** Follow one coloured line at a time. Each connects generation 68 to generation 272 on a single trajectory. The vertical axis uses a log scale. Every pair improves in mean share, with the largest mean gain for M0.

![Three upward lines per design across the two training budgets](images/rq2_paired_budget_survival.png)

The table gives the first update with share below 1% in seed order 101, 202, 303. For example, M0 in the second seed moved from update 6 to 15. Source: thesis Table 6.5 and [primary metrics](../data/primary_survival_metrics.csv).

| Design | 2.04 million hands | 8.16 million hands |
| --- | --- | --- |
| M0 | 7, 6, 7 | 19, 15, 17 |
| M1 | 6, 5, 4 | 8, 8, 10 |
| M1-long | 6, 5, 6 | 9, 8, 14 |
| M2 | 6, 3, 4 | 8, 5, 7 |

## Did cross-hand memory help?

**Supplementary plot · Table 6.6.** Panel A subtracts M0's mean share from each memory agent's share at the same seed and budget. All 18 points fall below zero. Panel B asks a narrower question. M1-long and M1 have the same number of policy rows. Extending their window from 10 to 50 hands helped in 2 of 3 seeds at the lower budget and all 3 at the higher budget.

![Memory-minus-M0 contrasts and comparisons between memory designs](images/rq1_memory_survival_contrasts.png)

**Supplementary plot · Section 6.8.** Different memory categories can produce different actions. That alone cannot tell us whether the agent learned to exploit a particular opponent. Two opponents who raise equally often can raise in very different situations, yet map to the same category.

![Policy coverage, changes in action probabilities and occupancy of the nine M2 categories](images/memory_mechanism_c6.png)

## How long did strategies persist?

**Figure 6.4 · Mean population share.** The top panel includes CFR. The log-scale panel below magnifies the other strategies. The mean includes the initial population and all 10,000 updates.

![Mean shares with a separate magnified view excluding CFR](images/replicator_time_averaged_share.png)

**Figure 6.5 · First crossing below 1%.** CFR never crossed the threshold. Every other strategy crossed by update 19. The opening transient explains most differences among evolved agents. Crossing 1% does not mean a share became exactly zero.

![First crossing by entrant and seed](images/replicator_extinction_times.png)

## Why did the tournament leader change?

**Figure 6.3 · Average payoff.** Give every other opponent equal weight and exclude self-play. M0 at the higher budget leads in seeds 101 and 202.

![Mean payoff against the other tournament entrants](images/tournament_mean_pairwise_payoff.png)

**Supplementary plot · Section 6.9.** Population dynamics change the weights as strategies grow or decline. CFR overtakes M0 in those two seeds. The population calculations reuse estimated tournament payoffs and inherit their sampling error.

![Payoff and survival ranks reverse for the leading pair in two seeds](images/payoff_survival_rank_divergence.png)

## How well did training converge?

**Figure 6.1 · Validation.** M2 gained most on validation but least in mean population share. Training and evaluation expose agents to different opponents. The curves leave incomplete optimization as a possible explanation.

![Validation by generation for each memory design and seed](images/formal_validation_learning_curves.png)

**Figure 6.2 · Benchmark quality.** The CFR average policy reached exploitability 0.0118 at iteration 1,000. Against a fixed exact equilibrium played independently each hand, cross-hand memory alone cannot earn more than the game value. A near-equilibrium policy can still leave limited room for exploitation.

![CFR exploitability declines over 1,000 iterations](images/cfr_exploitability_convergence.png)

## What would separate information from model size?

Equal training hands give larger policy tables fewer observations per parameter. A useful next experiment would keep the table size fixed and replace the informative categories with uninformative ones. This control was proposed in the thesis and has not been run.

Figure numbers follow Chapter 6. Appendix F lists the three supplementary plots separately. The [game tree, worked hand and study design](../README.md#one-hand-of-leduc-poker) are explanatory illustrations added for this repository.

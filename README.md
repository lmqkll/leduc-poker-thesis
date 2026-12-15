# Opponent memory and training budgets in Leduc poker

How does remembering an opponent's play affect the strategies that evolve under a fixed training budget? This master's thesis project uses a genetic algorithm to train tabular agents in OpenSpiel's Leduc poker environment.

The experiment compares three main memory conditions (M0, M1 and M2) and a supplementary longer-window condition (M1-long). For each condition and seed (101, 202, 303), the launcher saves two points on the same training trajectory. This lets you compare budgets without changing the initial population between them.

| Training budget | Generation | Hands |
| --- | ---: | ---: |
| Low | 68 | 2,040,000 |
| High | 272 | 8,160,000 |

## Try a small run

From the repository root, use a Python environment with the dependencies in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python -m unittest discover
python full_run_launcher.py --smoke --workers 1 --checkpoint-base ./checkpoints
```

The smoke run exercises the pipeline with a reduced workload. It writes summaries under `measurements/smoke/` and checkpoints under `checkpoints/`. Its results are unsuitable for research comparisons.

## Explore the code

- Start with `leduc_core.py` for the game, agents and opponent memory, then `leduc_evolution.py` for selection and training.
- `full_run_launcher.py` coordinates runs. Running it without `--smoke` starts the full experiment. By default, checkpoints go under `~/thesis_runs/` unless you set `THESIS_RUNS_DIR`.
- `leduc_cfr.py` implements counterfactual regret minimization. `run_tournaments.py` evaluates matchups and `run_replicator.py` studies population dynamics.
- `analyze_thesis_results.py` and the plotting scripts use generated experiment outputs. The plotting scripts expect Windows fonts.

This source release includes the implementation, tests and dependency list. Generated measurements, figures, logs and checkpoints are excluded.

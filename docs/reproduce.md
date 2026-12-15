# Reproducing the study

[Overview](../README.md) · [Results and interpretation](results.md)

## 1. Replay the population stage

Run at the repository root in an environment with NumPy.

```sh
python replay.py
```

The [three payoff matrices](../data/) are from the formal run `full_20260810`, originally stored under `measurements/tournament/full_20260810/seed_*/payoff_matrix.csv`. Each row is a strategy, each column an opponent. The diagonal records self-play. The replay uses the full matrix for dynamics.

All ten strategies start at 10%. The original [replicator implementation](../src/leduc_replicator.py) adds the same constant to every payoff so the minimum becomes 0.000001. Each update multiplies a strategy's share by its fitness relative to population fitness and normalizes the shares.

The replay checks mean shares and first crossings against all 30 rows in [the archived metrics](../data/primary_survival_metrics.csv). A mismatch raises an error. Expected counts are 18/18 lower mean shares for memory agents relative to M0, 12/12 higher mean shares after additional training and 12/12 later crossings. This checks the calculation downstream of the tournaments. Recreating the matches requires training.

## 2. Run the tests and a tiny training job

The original Windows environment used Python 3.12.13, NumPy 2.5.1 and OpenSpiel 2.0.1 on AMD64. Use a fresh environment compatible with those packages. ReportLab and Pillow are for the result figures.

Start in the repository root. **Change into src before running the original scripts** because they import sibling modules and resolve measurement paths relative to their working directory.

```sh
python -m pip install -r requirements.txt
cd src
python -m unittest discover -s ../tests
python full_run_launcher.py --smoke --workers 1 --checkpoint-base ../checkpoints
```

The reduced run writes summaries under `src/measurements/smoke/`. It exercises the launcher with a small workload and does not produce thesis evidence. For just the seven population tests, use `python -m unittest discover -s ../tests -p test_leduc_replicator.py` from `src` with NumPy.

## 3. Rebuild the experimental pipeline

Stay in `src`. The commands below start a new full experiment with 12 training trajectories. The lower budget is a checkpoint on the way to the higher one. Plan for 97,920,000 training hands plus evaluation and substantial checkpoint storage. Use a fresh run ID and keep it consistent throughout.

```sh
python full_run_launcher.py --run-id replication01
python run_tournaments.py --run-id replication01
python run_replicator.py --run-id replication01
python analyze_thesis_results.py --run-id replication01
```

By default, checkpoints go under `~/thesis_runs/full/`. Set `THESIS_RUNS_DIR` before launch to change the base directory. To resume interrupted training, repeat the launcher command with `--resume` and the same configuration. Generated checkpoints, raw trajectories and logs are excluded from Git.

| Stage | Code to follow | Output under src/measurements |
| --- | --- | --- |
| Game and memory | [Core](../src/leduc_core.py), [demo interface](../src/leduc_ga_demo.py) | Used by training and matches |
| Training | [Evolution](../src/leduc_evolution.py), [checkpoints](../src/leduc_checkpoints.py), [launcher](../src/full_run_launcher.py) | `full/<run-id>/` |
| Evaluation | [CFR](../src/leduc_cfr.py), [tournament runner](../src/run_tournaments.py) | `tournament/<run-id>/` |
| Population | [Replicator runner](../src/run_replicator.py) | `replicator/<run-id>/` |
| Comparisons | [Analysis](../src/analyze_thesis_results.py) | `analysis/<run-id>/` |

The pilot scripts calibrate the design. The validation-schedule, random-bot best-response and cycle-edge diagnostics are follow-up analyses. They are separate from the primary comparisons.

## 4. Regenerate figures

From `src`, after the full pipeline, run the relevant [plotting script](../plots/) with the same run ID. The scripts write to `src/figures/` by default. The [archived images](images/) use Arial. On systems without Arial the scripts try DejaVu Sans, Liberation Sans and then the Vera fonts bundled with ReportLab. Font changes may affect label spacing.

```sh
python ../plots/plot_rq2_paired_budget.py --run-id replication01
```

The three teaching diagrams use Matplotlib and can be drawn independently. The worked example records hand 160 from seed 303, M1-long (Player 0) versus M0 (Player 1) at the high budget. Its action sequence and history are embedded in the illustration script.

```sh
python -m pip install matplotlib
python ../plots/draw_revision_figures.py figures
```

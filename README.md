# CFQT Curriculum Sequencing: Experiment Code

Simulation code for profile-conditioned curriculum sequencing on the European Competence Framework for Quantum Technologies (CFQT) version 3.0. It contains the learner simulator, baseline methods, hierarchical PPO agents with and without a graph encoder, and the evaluation and statistics pipeline.

## Contents

| Path | Description |
|---|---|
| `qrl_benchmark.py` | Full pipeline: CFQT profiles, rating consensus, simulator, baselines, PPO and DQN agents, evaluation, seed-level statistics |
| `ratings/` | Completed expert rating sheets (two raters), read by the pipeline |
| `requirements.txt` | Python dependencies |

## Requirements

Python 3.10 or newer and the packages in `requirements.txt`. A CUDA GPU is recommended for the `full` profile. Without PyTorch, the domain, rating and baseline stages still run and the reinforcement-learning stages are skipped.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running

The script searches for files named `*CFQT_rating*.xlsx` below the working directory, so run it from the repository root.

```bash
# installation check (minutes)
QRL_PROFILE=smoke QRL_OUT=./qrl_out python qrl_benchmark.py

# full experiment (about 8 to 9 hours on one GPU)
QRL_PROFILE=full QRL_OUT=./qrl_out python qrl_benchmark.py
```

| Profile | Seeds | PPO updates | Use |
|---|---|---|---|
| `smoke` | 1 | 4 | Installation check |
| `quick` | 1 | 60 | Short trial |
| `standard` | 3 | 300 | Intermediate run |
| `full` | 5 | 700 | Complete experiment |

`QRL_TIME_LIMIT_H` (default 10) stops new training work after the given number of hours. An interrupted run resumes from `qrl_out/runs` and `qrl_out/evalcache`.

## Outputs

Everything is written to `QRL_OUT` (default `./qrl_out`):

* `tables/`: result tables as CSV, Markdown and LaTeX, including `seed_level_stats.csv`
* `figures/`: plots as PNG and PDF
* `runs/`: checkpoints and training logs
* `logs/`: run logs
* `RESULTS_BRIEF.md`: short summary of the run

## License

[To be completed by the authors.]

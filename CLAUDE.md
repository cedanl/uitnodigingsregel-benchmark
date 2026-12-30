# uitnodigingsregel-benchmark

## Overview
Benchmarking harness for the uitnodigingsregel methodology. Runs locally at each MBO instelling, produces a standardized JSON results file that CEDA aggregates across institutions to derive minimum feature recommendations and algorithm insights.

## Standards
Follow CEDA technical standards: https://github.com/cedanl/.github/tree/main/standards/README.md

## Tech Stack
Python 3.13, student-signal, scikit-learn, pandas, Streamlit.

## Project Structure
```
├── config.yaml                      ← all user settings (columns, models, search rounds, processes)
├── run_benchmark.py                 ← same as the uitnodigingsregel-benchmark command
├── src/uitnodigingsregel_benchmark/
│   ├── cli.py                       ← command entrypoint: starts the app, or runs with --train/--demo
│   ├── app/main.py                  ← Streamlit app: the primary interface for institutions
│   ├── app/styles.py                ← CSS of the app
│   ├── detect.py                    ← recognises dropout, id and cohort column and variable groups
│   ├── settings.py                  ← defaults, config.yaml and quick mode
│   ├── dataset.py                   ← reads the CSV and checks it before training
│   ├── split.py                     ← train/test split: by cohort when possible, else random
│   ├── models.py                    ← algorithm registry
│   ├── runner.py                    ← trains the models and assembles the result (used by app and CLI)
│   ├── search.py                    ← parameter search per model in a separate process, skipped after max_minutes_per_model
│   ├── features.py                  ← full feature importance extraction
│   ├── impact.py                    ← impact per variable: retrain without it and compare (--impact)
│   ├── export.py                    ← builds standardized JSON output
│   ├── shared_variables.py          ← shared variable names: own column names never reach the result file
│   ├── metadata/variabelen.yaml     ← the shared variable list
│   ├── check.py                     ← checks a result before writing/sharing (schema, version, names)
│   ├── metadata/result_schema.json  ← JSON Schema of the result file (format_version 1)
│   ├── references.py                ← reference rules without a model: random, and inviting on one variable
│   ├── report.py                    ← standalone HTML report of one result (app download and CLI)
│   ├── aggregate.py                 ← combines shared results (overview page and app comparison)
│   ├── overview.py                  ← builds the collective overview page (GitHub Pages)
│   └── sharing.py                   ← overview URL, fetching shared results for the app
├── .github/workflows/overview.yml   ← rebuilds and publishes the overview when results/ changes
├── results/                         ← JSON results files land here
│   └── voorbeeld/                   ← example result, made on the demo data
├── data/01-raw/demo/                ← synthetic demo data
└── data/01-raw/user_data/           ← instelling puts their CSV here (gitignored)
```

## How to Run
```bash
uv sync
uv run uitnodigingsregel-benchmark                                             # app (primary interface)
uv run uitnodigingsregel-benchmark --demo --quick                               # demo data, seconds
uv run uitnodigingsregel-benchmark --train data/01-raw/user_data/data.csv      # own data
uv run python -m uitnodigingsregel_benchmark.overview                          # build the overview in site/
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

A run never overwrites a tracked file: `--demo` writes `results/benchmark_demo_*.json` (gitignored) and the example lives in `results/voorbeeld/`.

The app is the primary interface: a feature for institutions must work there, not only on the command line. App and command line both call `run_benchmark_on_data` in `runner.py`. `tests/test_app.py` clicks through the app on the demo data.

Sharing: an institution mails its result file to its CEDA contact (no upload folder), CEDA adds it to `results/` via a pull request, and the `Overview` workflow publishes the collective overview on GitHub Pages together with `shared_results.json`, which the app downloads for the comparison. The app never uploads anything. Quick runs and demo results do not count (`aggregate.is_shareable`).

Shared names: `run_benchmark_on_data` returns `(result, local_names)`. The result holds only names from `metadata/variabelen.yaml` or `eigen_variabele_N`/`eigen_groep_N`; `local_names` maps those back to the institution's own names and is only shown in the app and the HTML report, never written to the JSON. Own variables are left out of the collective overview.

Time limit: each model's parameter search runs as `python -m uitnodigingsregel_benchmark.search` (not multiprocessing, which would re-run the Streamlit app as main module). After `max_minutes_per_model` (default 15) the process and its workers are killed, the model is left out and listed in `metadata.skipped_models`.

Feature importance: models without built-in importance (SVM, Hist Gradient Boosting) use perturbation importance on a random sample of `features.MAX_PERTURBATION_ROWS` (2000) training rows; the result then holds `feature_importance_sample` for that model.

Repeated splits: a random split runs `repeats` times (default 5, quick 1). The parameter search runs once on the first split; other splits refit clones with the found settings. `evaluation` and `variable_impact` hold the mean over splits plus `*_sd`. A cohort split is never repeated.

Result format: `write_result` runs `check.check_result` and writes nothing if it fails. Changing the result structure means updating `metadata/result_schema.json`, and raising `check.FORMAT_VERSION` when old files can no longer be read the same way. CI checks every `results/*.json`.

## Data
Input: one CSV (any separator and encoding), Excel (.xlsx) or Numbers file with a `Dropout` column (0/1) and any student features. With `cohort_column` set (in `config.yaml` or `--cohort-column`) and at least two cohorts in the data, the tool trains on the earlier cohorts and tests on the last one. Otherwise it splits 80/20 at random. `metadata.split` in the result states which split was used.
Output: `results/benchmark_{instelling_id}_{dropout_year}.json`

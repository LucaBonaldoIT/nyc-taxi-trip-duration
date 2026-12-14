# Explainable and Privacy-Aware Taxi Trip Duration Prediction

Predicting NYC Yellow Taxi trip duration at pickup, with a focus on how **feature engineering**,
**explainability** and **privacy** influence each other. Data: [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), 2024 (training) and 2025 (test).

- **Paper:** [`latex/paper.pdf`](latex/paper.pdf)
- **Slides:** [`slides/slides.pdf`](slides/slides.pdf)
- **Guide** explaining every part of the paper in depth: [`docs/guide.pdf`](docs/guide.pdf)
- **Notebooks** with every table and figure, already computed: [`notebooks/`](notebooks/), one per step
  (data understanding, feature selection and engineering, explainability, privacy). They load the saved
  results in `artifacts/`, so they open instantly without downloading the data.

## Repository structure

```
├── src/taxi_duration/       Python package (all logic lives here)
│   ├── config.py            paths, data URLs, years, sampling, CV folds, holdout, seed
│   ├── data.py              download, inclusion rules, monthly sampling, CV, holdout and test masks
│   ├── understanding.py     attribute types, univariate/bivariate analysis, data quality, dataset shift
│   ├── features.py          feature sets as scikit-learn transformers (raw, standard, explainable)
│   ├── selection.py         model-agnostic feature selection (relevance and redundancy filter)
│   ├── modeling.py          model pipelines (features -> LightGBM, glass box), metrics, bootstrap
│   ├── explainability.py    SHAP, permutation importance, explanation quality
│   ├── privacy.py           k/l/t audit, linkage attacks, k-anonymous releases
│   ├── plots.py             figures for paper and slides
│   └── artifacts.py         writing results to artifacts/
├── scripts/                 one entry point per experiment
├── notebooks/               one notebook per step, with the saved results already displayed
├── tests/                   unit tests (reversal records, out-of-fold encoding, feature selection)
├── artifacts/
│   ├── tables/              experiment results (CSV/JSON) used by paper and slides
│   ├── figures/             figures used by paper and slides
│   └── models/              cached trained models (not versioned)
├── latex/                   paper (IEEEtran, 4 pages): main.tex + sections/, built paper.pdf
├── slides/                  presentation (Beamer, 12 slides), built slides.pdf
├── docs/                    guide explaining every part of the paper in depth, built guide.pdf
└── data/                    downloaded data (not versioned)
```

## Setup

Requires Python ≥ 3.11 and a LaTeX distribution with `latexmk`.

```bash
make setup    # creates .venv and installs the package (with pytest)
make test     # runs the unit tests
make data     # downloads the 24 monthly files of 2024–2025 (~1.4 GB) into data/
```

## Reproduce

```bash
make experiments   # ~35 min on a laptop; writes artifacts/tables/ and artifacts/figures/
make paper         # latex/paper.pdf
make slides        # slides/slides.pdf
make guide         # docs/guide.pdf
```

Trained models are cached in `artifacts/models/` and reused by later scripts.
After changing features or model parameters, run `make clean-models` first.

| Script | Question | Outputs (`artifacts/tables/`) |
|---|---|---|
| `scripts/run_data_understanding.py` | What is in the data, how good is it, and what does preparation remove? | `understanding_*.csv`, `preparation_filters.csv`, figures in `artifacts/figures/` |
| `scripts/run_feature_selection.py` | Which standard features carry information about duration that no more relevant feature already carries? | `feature_selection.csv`, `feature_selection.json` |
| `scripts/run_feature_engineering.py` | Does feature engineering help against a raw baseline, and how does the error change by month? | `feature_engineering.csv`, `feature_engineering_cv.csv`, `feature_engineering_by_month.csv` |
| `scripts/run_explainability.py` | Do readable features give concentrated, faithful, stable explanations? | `explainability_global.csv`, `explainability_summary.json`, `explainability_errors.csv` |
| `scripts/run_privacy.py` | How linkable is the published data, and what does protection cost? | `privacy_audit.csv`, `privacy_sighting_attack.csv`, `privacy_release_join.csv`, `privacy_k_anonymity.csv`, `privacy_dp.csv` |

## Methodology (CRISP-DM)

| Phase | Where |
|---|---|
| 1. Business understanding | paper, Section 1 |
| 2. Data understanding | `understanding.py`, `run_data_understanding.py` |
| 3. Data preparation | `data.py` (inclusion rules, sampling, split), `features.py` (encoding) |
| 4. Modeling | `modeling.py`, `features.py` |
| 5. Evaluation | `run_feature_engineering.py`, `run_explainability.py`, `run_privacy.py` |
| 6. Deployment | paper, Section 6 |

## Experimental protocol

- **Scope:** per monthly file, pickups within the month, durations of 1–120 min, distances in (0, 100] miles, no reversal records (39.7 M trips in 2024).
- **Sampling:** uniform 10% of each month (stratified by month): 4.0 M trips for 2024, 4.6 M for 2025. Privacy is measured on complete, unsampled data.
- **Validation:** time-series cross-validation on 2024 with expanding windows (Jan–Mar → Apr, Jan–May → Jun, Jan–Jul → Aug, Jan–Sep → Oct) reports how the error varies by season; inside each fold the number of trees is chosen on a random 5% holdout of the training months, so the reported month never tunes the model. The final model is trained on 95% of 2024; its number of trees is chosen by early stopping on the other 5%, a random holdout covering every month. It is tested once on all of 2025; differences from the raw baseline get a 95% interval from a paired bootstrap over test days.
- **Feature selection:** a model-agnostic filter on the standard set (mutual information with duration ≥ 0.01 nats; less than 90% of a feature's information shared with a more relevant kept feature), on training trips only. The explainable set is built from the information it keeps.
- **Pipelines:** every model is a scikit-learn `Pipeline` of a feature-set transformer and an estimator. The explainable transformer learns its route, hour and month statistics in `fit`, encodes training trips out-of-fold in `fit_transform`, and looks the statistics up for any trip in `transform`, so a saved pipeline (`artifacts/models/*.joblib`) predicts new trips on its own.
- **Information rule:** only fields known at pickup. No fare, tip, tolls, actual distance or dropoff time as predictors.
- **Leakage control:** target-derived features are computed out-of-fold on training data: route and hour statistics by month, month statistics by random fold, so no trip sees its own duration (checked by `tests/`).
- **Optimism of the test MAE:** the inclusion rules use duration, distance and fare, which are unknown at pickup, so the test set is cleaner than live traffic.

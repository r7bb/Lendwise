# Lendwise

Estimating the loan amount a bank will actually sanction, and serving that
estimate as a reproducible, monitored service.

## Objective

A bank rarely sanctions the exact amount an applicant asks for. The applicant
learns this weeks into the process, once the paperwork is already filed.

This project estimates that figure up front, from details the applicant already
knows: income, credit score, existing loan expenses and property price. It is an
early estimate, not a lending decision.

It predicts two things, and they are deliberately reported separately:

| Output | Meaning |
| --- | --- |
| `approval_probability` | How likely anything is sanctioned at all |
| `sanctioned_amount_usd` | How much, in dollars, if it is |

It does **not** predict probability of default. There is no repayment outcome
anywhere in this dataset, and nothing here should be read as a credit risk
score.

## Approach

![The two stage design](reports/figures/two_stage.png)

The target column stacks two questions. Is anything sanctioned, and if yes, how
much?

26.8 percent of applications are refused and carry a sanctioned amount of
exactly 0. That 0 is a rejection, not a very small loan. One regressor over the
whole column has to aim at 0 for a quarter of the rows and at a large amount for
the rest, so it lands in between and fits neither. Refused applicants get small
positive amounts, and the approved predictions get pulled down.

Two stages avoid that. Each answers a single question, and the two chain at
prediction time. Whatever stage 1 marks as refused is reported as 0 and never
reaches the regressor.

**Stage 1, is anything sanctioned.** A binary classifier over every application,
scored on F1 so that refusals cannot be ignored by always approving. Candidates:
a most-frequent dummy as the bar to clear, logistic regression, random forest,
gradient boosting.

**Stage 2, how much.** A regressor for the sanctioned amount in USD, fitted and
scored on approved rows only. Candidates: a mean dummy, linear regression, PCA
then linear regression, random forest, gradient boosting, and a PyTorch MLP on a
standardised target.

Both winners are chained into a single `TwoStageModel`, which is the only
artifact anything downstream loads.

### The features both stages share

![The preprocessing pipeline](reports/figures/pipeline.png)

Every step here learns its parameters inside a cross-validation fold, never from
the full dataset. That is why this is a `ColumnTransformer` rather than a
sequence of pandas operations: an imputer median or a clip bound computed over
all rows before the split would leak test information into training, and the
leak would not show up as an error anywhere.

`Property Type` is stored as an integer, but its integers are codes for a kind
of property, not a count, so the config names it as categorical explicitly.
Dtype detection alone would scale it as though type 4 were twice type 2.

## Quick start

Requires Python 3.11 or newer. The pins in `requirements.txt` were resolved
against 3.14.4, which is the version to reach for if anything fails to install.

```bash
make train
```

That one command creates the virtualenv, installs the pinned dependencies,
hashes and records the dataset version, trains both stages, and writes:

```
models/two_stage_model.joblib   the serving artifact
reports/metrics.json            winners, hyperparameters, end-to-end scores
reports/stage1_metrics.csv      all stage 1 candidates
reports/stage2_metrics.csv      all stage 2 candidates
reports/slice_metrics.csv       error by income band, credit band, gender
reports/figures/shap_*.png      what each stage leans on
data/snapshots/v1.json          the dataset manifest for this run
```

Expect the first run to take a while: four grid searches, every candidate
cross-validated over five folds, plus a 50 epoch PyTorch loop.

Other targets:

```bash
make test     # unit tests
make lint     # ruff check and format
make clean    # drop trained models and generated reports, keep the raw data
```

If 3.14 lives somewhere specific, point at it: `make train PYTHON=python3.14`.

## Layout

```
config/config.yaml        every path, hyperparameter and threshold
src/lendwise/
  config.py               loads the YAML, resolves paths from the repo root
  data.py                 load, clean, version, split
  features.py             the preprocessor both stages share
  model.py                TwoStageModel, the trained artifact
  torch_mlp.py            the PyTorch stage 2 candidate
  train.py                fits both stages, picks winners, saves
  evaluate.py             stage, end-to-end and slice scoring
  explain.py              SHAP, global and per-request
scripts/snapshot_data.py  push the dataset to cloud storage under its tag
notebooks/                the original analysis, kept as the written report
reports/                  figures, diagrams and generated metrics
tests/                    the parts that are easy to break silently
```

Nothing is hardcoded in the modules. A run is described entirely by
`config/config.yaml` plus the dataset version it names, which is what makes a
logged run reproducible rather than merely recorded.

### Reproducibility

`seed` in the config is threaded through the split, every estimator and the
torch loop. Beyond the seed, each run records the dataset it saw: `data.py`
hashes the raw file and writes a manifest holding the tag, the SHA-256, the row
count and a timestamp. The tag alone is not enough, since a tag can be reused
against an edited file by accident. The content hash is what actually pins the
data, and it is what keeps "which rows produced this model" answerable later.

### Serving without torch

The network is one of six stage 2 candidates. Drop `neural_network` from
`stage2.candidates` in the config and torch is never imported, which takes
roughly 2 GB out of the serving image and off the cold start.

## Data

Kaggle, "Predict Loan Amount Data":
<https://www.kaggle.com/datasets/phileinsophos/predict-loan-amount-data>

`train.csv` is committed at `data/raw/train.csv`: 30,000 applications in 24
columns, with `Loan Sanction Amount (USD)` as the target. `-999` is the source
file's placeholder for "not recorded" and is converted to missing on load. Rows
with no target are dropped, because a missing target cannot be imputed without
inventing the answer.

## Status

Phase 0 is done: the notebook is decomposed into modules, dependencies are
pinned, hyperparameters and paths live in config, the dataset is versioned by
content hash, and one command reproduces the trained model.

What is planned from here:

| Phase | What it adds |
| --- | --- |
| 1 | MLflow tracking and a model registry with stage aliases |
| 2 | FastAPI predict endpoint returning the amount plus top SHAP features, Dockerfile, load test |
| 3 | Cloud Run, Artifact Registry, Secret Manager, all of it in Terraform |
| 4 | CI with an evaluation gate that refuses to promote on any metric or slice regression |
| 5 | Prediction logging, and joining the underwriter's real sanctioned amount back when it lands |
| 6 | Scheduled drift reports, dashboards, threshold alerts, a model card |
| 7 | Retraining on drift, shadow deployment, canary rollout, documented rollback |

Two notes on what comes next, recorded here so they are not rediscovered later:

**Model selection moves off the test set.** Stage winners are currently picked
on the held-out test set, carried over from the notebook. Phase 4's gate cannot
work that way: a challenger selected on the set it is then judged against will
always look good. Selection needs its own validation split, with the test set
reserved for the gate alone.

**The delayed label is the underwriter's decision, not a repayment.** The
applicant gets an estimate up front; the real sanctioned amount is settled weeks
later. That gap is what Phase 5's join is for, and it is where point-in-time
correctness has to hold so no feature leaks information from after the
prediction was made.

## Attribution

The modelling work, the two-stage design and the analysis in
`notebooks/LoanSanctionAmountEstimation.ipynb` began as a group coursework
project. The platform around it, everything in `src/`, `config/`, `scripts/` and
`tests/`, is my own.

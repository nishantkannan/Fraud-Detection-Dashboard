# Credit card fraud detection

A fraud model for 284,807 card payments, evaluated the way it would be used in production
(trained on the past, tested on the future), with an alert threshold set by a cost model and an
executive dashboard that shows what it catches, what it costs and why each alert fires.

**[Open the dashboard](https://nishantkannan.vercel.app/projects/fraud-detection)** on my portfolio.

| On the held-out test period (56,746 payments, 74 frauds) | Result | 95% CI |
| --- | --- | --- |
| Frauds caught (recall) | **73%** (54 of 74) | 63–83% |
| Alerts that are real fraud (precision) | **89%** (54 of 61) | 81–96% |
| Fraud dollars stopped | **65%** ($5,049 of $7,728) | 35–93% |
| Payments sent to review | **0.11%** (about 1 in 930) | |
| PR-AUC | **0.79** (guessing: 0.001) | 0.71–0.87 |
| ROC-AUC | **0.98** | 0.97–0.99 |

A rule that reviews the 61 largest payments instead catches **0** frauds: half of all fraud is under $10.

![Precision-recall curve on the test period](reports/figures/precision_recall.png)

## Quick start

```bash
make setup     # virtualenv + Python packages + dashboard packages
# download creditcard.csv into data/raw/ (see data/README.md)
make test      # data and pipeline checks, a few seconds, no data needed
make train     # full run, about 2 minutes: writes reports/metrics.json and the dashboard's data
make dashboard # dashboard at http://localhost:5173
```

Every number in the dashboard and in this README comes from `reports/metrics.json`, so rerunning
`make train` updates both.

## Method

1. **Audit.** Schema, missing values, label values and time order are checked on load and the run
   stops if any fail. 1,081 exact duplicate rows (19 of them fraud) are removed so the same payment
   can't sit on both sides of a split. That leaves 283,726 payments, 473 of them fraud (0.17%).
2. **Chronological split.** The first 60% of payments train the model, the next 20% are for model
   selection and the threshold, and the last 20% (the final 7.7 hours) are scored once at the end.
   A random split would let the model learn from payments made after the ones it is tested on.
3. **Features.** The 28 anonymised PCA components, log amount, and time of day encoded as a
   sine/cosine pair so 23:00 sits next to 01:00. The raw timestamp is dropped: it only says how far
   into this two-day sample a payment falls. Every transform is row-wise, so nothing leaks between
   periods (there's a test for this).
4. **Model comparison** on validation PR-AUC, which suits rare positives far better than accuracy
   or ROC-AUC. Candidates: a prior-only baseline, logistic regression (plain and class-weighted),
   a random forest, and four gradient boosting configurations (scikit-learn's
   `HistGradientBoostingClassifier`). A simpler model wins anything within 0.005 of the best.

   | Model (best of family) | Validation PR-AUC |
   | --- | --- |
   | Prior-only baseline | 0.001 |
   | Logistic regression | 0.615 |
   | Logistic regression, class-weighted | 0.752 |
   | Random forest | 0.768 |
   | **Gradient boosting** (300 rounds, 15 leaves, fraud weight 24) | **0.785** |

5. **Threshold from a cost model.** Net savings = fraud dollars caught − $5 × alerts reviewed,
   maximised on the validation period. The chosen score threshold (0.90) is then fixed before the
   test period is touched. The dashboard lets you change both the threshold and the review cost.
6. **One-time test evaluation** with 95% intervals from 1,000 bootstrap resamples. With only 74
   test frauds the intervals are wide, and they're reported alongside every headline figure.
7. **Explanations.** SHAP values for every test fraud and 3,000 sampled legitimate payments. The
   sine and cosine time features are summed back into a single "time of day" effect. The dashboard
   shows global importance and a worked example of one alert.

![What drives the fraud score](reports/figures/shap_importance.png)

## Findings

- **Fraud is small.** 50% of frauds are under $10, against 34% of legitimate payments, so
  amount-based rules miss it.
- **Fraud is nocturnal.** 24% of frauds happen between midnight and 6 a.m., when only 8% of payments
  do. At 02:00, 1 payment in 69 is fraud, against 1 in 579 overall.
- **A short queue goes a long way.** Reviewing the riskiest 0.1% of payments (57) catches 70% of frauds.
- **The model leans on a few signals.** Components V14, V4 and V12 carry most of the weight. They are
  also the components that separate the classes most in the training data (two-sample KS test).

![Net savings across thresholds](reports/figures/net_savings.png)

## Repository layout

```
data/
  raw/                  creditcard.csv goes here (git-ignored, 144 MB)
  README.md             where to get the data and what's in it
src/fraud_detection/
  config.py             paths, split shares, seed and business assumptions in one place
  data.py               load, validate, audit, de-duplicate and split by time
  features.py           row-wise feature engineering
  models.py             candidate models and the search space
  evaluation.py         metrics, bootstrap intervals, threshold sweeps, cost model
  explain.py            SHAP summaries
  figures.py            static charts for this README
  train.py              the end-to-end run
tests/                  schema, split, leakage and cost-model checks
models/                 fitted model (git-ignored, rebuilt by make train)
reports/
  metrics.json          everything the run produced
  figures/              charts used above
dashboard/              React + TypeScript + Vite executive dashboard
```

## Dashboard

`dashboard/` is a React app with hand-built SVG and canvas charts and no charting library. It
reads `dashboard/src/data/report.json`, which `make train` writes. It opens with every test payment
drawn as one square and the frauds marked, then explains:

- the cost trade-off, with a live threshold and review-cost dial,
- why amount rules fail, and when fraud happens,
- how the model was chosen, with model comparison, precision-recall and score separation,
- why each alert fires, with SHAP importance, a worked example and the review queue,
- the method and its limits.

`npm run build` produces a static site with relative paths, so it can be hosted anywhere or
embedded in another page. When framed, it reports its height to the parent page and accepts a
`{type: "theme", theme: "light" | "dark"}` message. This is how it is embedded in my portfolio.

## Limits

- Two days of European card data from September 2013. A production model needs months of history,
  retraining and drift monitoring.
- The dataset's PCA components were computed by the publisher over all rows, so a little
  information from the test period is baked into the inputs. It can't be undone without the raw
  features.
- Dollar figures cover a 7.7-hour test window, and the $5 review cost is an assumption.
- The time-of-day effect rests on two nights of data.

## Data

Credit card transactions made by European cardholders in September 2013, released by the Machine
Learning Group at Université Libre de Bruxelles
([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Open Database License).

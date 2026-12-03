# Data

The raw file is not committed: it is 144 MB, above GitHub's 100 MB limit.

1. Download `creditcard.csv` from
   [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Save it as `data/raw/creditcard.csv`.

`fraud_detection.data.load_raw` checks the columns, labels, amounts and time order, and stops with
a clear message if the file is missing or different.

| Column | Meaning |
| --- | --- |
| `Time` | Seconds since the first transaction in the file (about 48 hours in all) |
| `V1`–`V28` | Principal components of the original features, anonymised by the publisher |
| `Amount` | Transaction amount |
| `Class` | 1 for fraud, 0 otherwise |

284,807 rows, 492 frauds (0.173%), no missing values, 1,081 exact duplicate rows.

Licence: Open Database License (ODbL), via the Machine Learning Group at Université Libre de
Bruxelles.

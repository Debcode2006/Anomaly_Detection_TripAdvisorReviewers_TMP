# Identifying Outlier Reviewers on TripAdvisor

## Problem statement

Online reviews shape where people travel, but some accounts behave very differently from the rest. This project finds unusual reviewers among 980 TripAdvisor users, based on their average ratings for museums, parks, restaurants and nightlife. There are no labels, so two unsupervised methods with different logic are compared: **Isolation Forest** (how easily can a user be isolated?) and **DBSCAN** (is the user in a dense area?).

## Summary of findings

- **32 users are flagged by both methods** and should be reviewed first. Isolation Forest flags 33 and DBSCAN flags 75.
- **Outliers are enthusiasts, not haters.** Most rate a single category far above the norm, mainly nightlife, museums or parks.
- **There are no users who rate everything 1 or 5**, the pattern usually expected from spammers.
- Flagged users are less even: the gap between their best and worst category is 1.78 points, against 1.14 for others.
- A model fitted on 80% of users flags held-out users at a similar rate, so it can score new accounts.

**Recommendation:** use Isolation Forest scores to order a manual review queue, starting with nightlife outliers. Accounts should not be blocked automatically, because unusual does not mean fraudulent.

![Method comparison](images/method_comparison.png)
![Isolation Forest scores](images/isolation_scores.png)

## Notebooks

| Notebook | Content |
|---|---|
| `01_eda_and_preprocessing.ipynb` | quality checks, EDA, train/holdout split, scaling |
| `02_isolation_forest.ipynb` | training, tuning, flagged users |
| `03_dbscan.ipynb` | k-distance tuning, DBSCAN, comparison of both methods, recommendations |

Run them in this order, since each one saves its results for the next.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

The original dataset is in `data/tripadvisor_reviews.csv`, and generated files are in `data/processed/`.

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn

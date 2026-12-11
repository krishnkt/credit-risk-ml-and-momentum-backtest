# Credit Risk Classification and Momentum Strategy Back-test

Coursework for *Deeper Analytics and Big Data* (MBA, University of Southampton, 2024; module mark 84/100). Two independent analyses in Python.

## 1. Predicting serious credit delinquency (`credit_risk/`)

**Question.** Can a borrower's credit history predict serious delinquency (90+ days past due) within two years?

**Data.** 10,000 borrower records with 10 predictors (credit-line utilisation, age, past-due counts, debt ratio, monthly income, open credit lines, real-estate loans, dependents). 6.4% of borrowers are delinquent. The dataset was supplied with the course and is not included here; see *Data* below.

**Method.**
1. `01_data_preprocessing.ipynb`: exploratory analysis, missing-value handling, outlier filtering (9,921 records retained).
2. `02_woe_binning_and_iv.ipynb`: 70/30 stratified train/test split; tree-based weight-of-evidence (WoE) binning with manual bin adjustment; information value (IV) used to drop weak predictors (`NumberOfDependents`, IV < 0.02).
3. `03_logistic_regression.ipynb`: L1-penalised logistic regression on WoE features with balanced class weights.
4. `04_scorecard_random_forest_boosting.ipynb`: points-based credit scorecard from the logistic model; random forest (1,000 trees) and gradient boosting as comparisons.

**Results (test set, n = 2,976).**

| Model | ROC-AUC | Delinquents correctly flagged | Non-delinquents correctly cleared |
|---|---|---|---|
| Logistic regression (WoE) | 0.858 | 73% (137 / 187) | 81% (2,248 / 2,789) |
| Random forest | 0.846 | 52% (98 / 187) | 93% (2,604 / 2,789) |

The two models rank borrowers about equally well (similar AUC) but trade off errors differently: logistic regression catches more delinquents at the cost of more false alarms. Utilisation of unsecured credit, age, debt ratio and 90-day-late history carry the most weight in both models.

## 2. Moving-average momentum strategy (`momentum/`)

**Question.** How does a simple moving-average crossover strategy perform on three large technology stocks, and how did it behave through the COVID-19 shock?

**Data.** Daily adjusted closing prices for AAPL, MSFT and GOOGL, 2014–2024, from Yahoo Finance (`yfinance`).

**Method.** Long-only signals when the short moving average crosses above the long one; capital of £100,000 split across the three stocks in inverse proportion to their volatility; grid search over short (5–45 day) and long (50–190 day) windows to maximise each stock's Sharpe ratio (`02_window_optimisation.ipynb`); portfolio evaluated by annualised Sharpe ratio and maximum drawdown.

**Results.** Portfolio Sharpe ratio of about 0.98 and a total return of about 59% over the period.

## Limitations and what I would do differently

- **Missing values were set to zero** (`MonthlyIncome`, `NumberOfDependents`). Zero income is not the same as unknown income; median imputation plus a missing-value indicator would be better.
- **Outlier thresholds were chosen by inspection** rather than by a stated rule.
- **The logistic regression hit its iteration limit** (`max_iter=100`, saga solver) before converging; coefficients should be re-estimated with a higher limit.
- **Class imbalance (6.4% positives).** Models used balanced class weights, but they should be compared on precision-recall curves and a cost-based threshold, not accuracy.
- **The momentum windows were tuned and evaluated on the same data**, so the Sharpe ratio is in-sample and optimistic. A walk-forward or train/test split by time, plus transaction costs and a risk-free rate, would give an honest estimate.

## Reproducing

```
pip install -r requirements.txt
```
Place `Credit.csv` in `credit_risk/data/` and run the notebooks in numbered order; each saves the files the next one reads. The momentum notebooks download their data directly. Notebooks were originally run in Google Colab (Python 3.10).

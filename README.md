# Telecom Churn Prediction
[![Tests](https://github.com/oumar2399/telecom-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/oumar2399/telecom-churn-prediction/actions/workflows/tests.yml)

**Live demo:** https://tel-churn-pred.streamlit.app/

## The problem
"Churn" is when a customer cancels their mobile contract and leaves for another operator. In Japan, about 6.6% of mobile numbers switched operator in FY2025 using number portability (MNP). Winning a new customer costs much more than keeping one, so every customer who leaves is lost revenue that is expensive to replace.

## What this project does
Using data on 100,000 customers (usage, billing, phone, contract), this project predicts how likely each customer is to leave. It then multiplies that risk by the customer's monthly revenue to estimate the money at risk. This gives the marketing team a ranked list: contact the most valuable at-risk customers first, with the right offer (phone upgrade, better plan, or renewal offer before the contract ends).

## Results so far
- Model: LightGBM, compared against a simple baseline (logistic regression)
- Score: AUC 0.70 after tuning with Optuna (30 trials, tracked in MLflow).
- The 10% of customers the model flags as riskiest actually left 81% of the time, versus about 50% on average. Marketing can focus its budget where it matters.
- Strongest warning signs: an old phone, a sudden drop in usage, and being 10 to 12 months into the contract.
![alt text](reports/shap_importance.png)

![alt text](image.png)

## Project structure
- data/raw: original data (not shared, private)
- notebooks: exploration and first model
- src: production code (in progress)
- tests: automatic checks (in progress)
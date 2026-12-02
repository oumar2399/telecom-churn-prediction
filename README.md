# Telecom Churn Prediction
[![Tests](https://github.com/oumar2399/telecom-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/oumar2399/telecom-churn-prediction/actions/workflows/tests.yml)

**Live demo:** https://tel-churn-pred.streamlit.app/

## The problem
"Churn" is when a customer cancels their mobile contract and leaves for another operator. In Japan, about 6.6% of mobile numbers switched operator in FY2025 using number portability (MNP). Winning a new customer costs much more than keeping one, so every customer who leaves is lost revenue that is expensive to replace.

## What this project does
Using data on 100,000 customers (usage, billing, phone, contract), this project predicts how likely each customer is to leave. It then multiplies that risk by the customer's monthly revenue to estimate the money at risk. This gives the marketing team a ranked list: contact the most valuable at-risk customers first, with the right offer (phone upgrade, better plan, or renewal offer before the contract ends).

## Results
- Model: LightGBM, compared against a simple baseline (logistic regression)
- Score: AUC 0.70 after tuning with Optuna (30 trials, tracked in MLflow).
- The 10% of customers the model flags as riskiest actually left 81% of the time, versus about 50% on average. Marketing can focus its budget where it matters.
- Strongest warning signs: an old phone, a sudden drop in usage, and being 10 to 12 months into the contract.

## How it works
raw data → data checks → features → training (MLflow + Optuna) → model
model → risk + SHAP reasons → FastAPI service (Docker) and Streamlit dashboard (online)
new data → drift check (Evidently) → retrain when customers change
every push → tests run automatically (GitHub Actions) → app redeploys

## Responsible AI
- The dataset contains an ethnicity column. It is excluded from the model (and protected
  by a test), because offers must not depend on ethnicity. Impact on AUC: about -0.002.
- The online demo uses shuffled data: no row is a real customer.
- The reasons shown are risk signals found by the model, not proven causes.

## Tech stack
Python, pandas, LightGBM, scikit-learn, MLflow, Optuna, SHAP, pytest, FastAPI,
Docker, Streamlit, GitHub Actions, Evidently

## How to run it
pip install -r requirements.txt
python -m src.train          # train and save the model
python -m pytest             # run the tests
streamlit run app/dashboard.py
docker build -t churn-api . && docker run -p 8000:8000 churn-api

## Project structure
- .github/workflows: automatic tests (CI)
- data/raw: original data
- notebooks: exploration and first model
- src: production code
- tests: automatic checks
- app: dashboard code


![alt text](image-1.png)

![alt text](image.png)
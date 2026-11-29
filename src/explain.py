"""Explain the model's risk scores with SHAP, in plain words."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.data import PROJECT_ROOT
from src.train import MODEL_PATH, load_and_split

REPORTS_DIR = PROJECT_ROOT / "reports"

# Plain-language names for the most important columns
LABELS = {
    "usage_change_pct": "Change in phone usage (%)",
    "eqpdays": "Age of the phone (days)",
    "months": "Months as a customer",
    "uniqsubs": "Number of lines in the household",
    "crclscod": "Credit class",
    "hnd_price": "Price of the phone",
    "totmrc_Mean": "Monthly plan price",
    "area": "Region",
    "avgqty": "Average calls per month (lifetime)",
    "mou_Mean": "Minutes used per month",
    "ethnic": "Ethnicity (from marketing data)",
    "phone_age_vs_tenure": "Phone age vs time as customer",
    "avgmou": "Average minutes per month (lifetime)",
    "avg3mou": "Average minutes, last 3 months",
    "drop_vce_Mean": "Dropped voice calls",
    "contract_window": "Near 1-year contract end (10-12 months)",
    "extra_share": "Share of bill from extra charges",
    "drop_rate": "Failed calls per call made",
    "rev_Mean": "Monthly bill",
}


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    model = joblib.load(MODEL_PATH)
    _, X_test, _, _ = load_and_split()
    sample = X_test.sample(2000, random_state=42)

    explanation = shap.TreeExplainer(model)(sample)
    explanation.feature_names = [LABELS.get(c, c) for c in sample.columns]

    # 1) Simple ranking: which clues matter most overall (average size of the push)
    importance = pd.Series(abs(explanation.values).mean(axis=0), index=explanation.feature_names)
    top = importance.sort_values().tail(10)
    plt.figure(figsize=(8, 5))
    plt.barh(top.index, top.values, color="#4C72B0")
    plt.title("The 10 clues the model relies on most")
    plt.xlabel("Importance (longer bar = more important)")
    plt.xticks([])
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_importance.png", dpi=120)
    plt.close()

    # 2) Direction, for data scientists: does a high or low value push risk up?
    shap.plots.beeswarm(explanation, max_display=10, show=False)
    plt.title("Right = pushes risk UP, left = pushes risk DOWN\nred = high value, blue = low value")
    plt.xlabel("Effect on the risk of leaving")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=120)
    plt.close()

    # 3) One customer: the top 5 reasons behind their risk score
    risk = model.predict_proba(sample)[:, 1]
    i = risk.argmax()
    pushes = pd.Series(explanation.values[i], index=explanation.feature_names)
    reasons = pushes.reindex(pushes.abs().sort_values().tail(5).index)
    colors = ["#DD8452" if v > 0 else "#4C72B0" for v in reasons.values]
    plt.figure(figsize=(8, 4))
    plt.barh(reasons.index, reasons.values, color=colors)
    plt.axvline(0, color="grey", lw=1)
    plt.title(f"Why this customer is likely to leave (risk = {risk[i]:.0%})\n"
              "orange = raises the risk, blue = lowers it")
    plt.xticks([])
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_one_customer.png", dpi=120)
    plt.close()

    print("Charts saved in:", REPORTS_DIR)


if __name__ == "__main__":
    main()
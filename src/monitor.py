"""Check for data drift: are new customers still similar to the ones the model learned from?"""
import argparse

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.data import PROJECT_ROOT
from src.train import load_and_split

REPORTS_DIR = PROJECT_ROOT / "reports"

# The clues that matter most to the model (from SHAP): we watch these closely
WATCHED = ["usage_change_pct", "eqpdays", "months", "uniqsubs", "hnd_price",
           "totmrc_Mean", "mou_Mean", "extra_share", "rev_Mean", "drop_rate"]

# Alert when at least 30% of the watched clues have drifted
DRIFT_ALERT = 0.3


def simulate_next_year(df: pd.DataFrame) -> pd.DataFrame:
    """Pretend one year has passed: phones are older, usage dropped, plans got pricier."""
    future = df.copy()
    future["eqpdays"] = future["eqpdays"] + 365
    future["mou_Mean"] = future["mou_Mean"] * 0.7
    future["totmrc_Mean"] = future["totmrc_Mean"] * 1.2
    return future


def main(simulate: bool):
    REPORTS_DIR.mkdir(exist_ok=True)
    X_train, X_test, _, _ = load_and_split()
    reference = X_train[WATCHED].sample(5000, random_state=0)  # what the model learned from
    current = X_test[WATCHED].sample(5000, random_state=0)     # "new" customers
    if simulate:
        current = simulate_next_year(current)

    report = Report([DataDriftPreset()])
    result = report.run(current_data=current, reference_data=reference)

    name = "drift_report_simulated.html" if simulate else "drift_report.html"
    result.save_html(str(REPORTS_DIR / name))
    print("Report saved to:", REPORTS_DIR / name)

    # Short summary in the terminal: how many watched clues changed a lot?
    summary = result.dict()["metrics"][0]["value"]
    n_drifted = int(summary["count"])
    print(f"{n_drifted} of {len(WATCHED)} watched clues have drifted.")
    if summary["share"] >= DRIFT_ALERT:
        print("ALERT: customers have changed a lot. Time to retrain the model!")
    else:
        print("OK: new customers look like the training customers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check data drift.")
    parser.add_argument("--simulate", action="store_true", help="pretend one year has passed")
    main(parser.parse_args().simulate)
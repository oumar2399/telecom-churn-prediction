"""Turn SHAP numbers into short sentences a sales team can read."""
import pandas as pd
import shap

# For the most common clues: how to say it in words, given the customer's value
SENTENCES = {
    "usage_change_pct": lambda v: f"usage changed {v:+.0%} vs usual",
    "eqpdays": lambda v: f"phone is {v:.0f} days old",
    "months": lambda v: f"customer for {v:.0f} months",
    "contract_window": lambda v: "near 1-year contract end" if v == 1 else "not near contract end",
    "mou_Mean": lambda v: f"uses only {v:.0f} minutes/month",
    "hnd_price": lambda v: f"cheap phone (price {v:.0f})",
    "totmrc_Mean": lambda v: f"low-cost plan ({v:.0f}/month)",
    "extra_share": lambda v: f"{v:.0%} of bill is extra charges",
    "uniqsubs": lambda v: f"{v:.0f} lines in household",
    "drop_rate": lambda v: f"{v:.0%} of calls fail",
    "change_rev": lambda v: f"bill changed {v:+.0f} vs usual",
    "rev_Mean": lambda v: f"bill {v:.0f}/month",
}


def describe(column: str, value) -> str:
    """One clue + its value -> short sentence."""
    return SENTENCES[column](value)


def main_reasons(model, X: pd.DataFrame, top: int = 3) -> list[str]:
    """For each customer, the `top` clues that push their risk UP the most.

    We only keep clues we can explain in words (the ones in SENTENCES):
    a sales team needs reasons it can act on.
    """
    shap_values = shap.TreeExplainer(model)(X).values
    pushes = pd.DataFrame(shap_values, columns=X.columns, index=X.index)
    reasons = []
    for idx, row in pushes.iterrows():
        known = row[[c for c in SENTENCES if c in row.index]]
        known = known[(known > 0) & X.loc[idx, known.index].notna()]
        biggest = known.sort_values(ascending=False).head(top).index
        reasons.append("; ".join(describe(col, X.at[idx, col]) for col in biggest))
    return reasons
"""Streamlit dashboard for the marketing team: who should we contact this month?"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))  # so "src" can be found
from src.predict import predict  # noqa: E402

st.set_page_config(page_title="Churn Risk Dashboard", page_icon="📞", layout="wide")
st.title("📞 Who should we contact this month?")
st.write("Upload this month's customer file. The model ranks customers by **money at risk** "
         "(chance of leaving × monthly bill) and explains why.")


@st.cache_data  # remember the result, so the page doesn't recompute at every click
def score(file) -> pd.DataFrame:
    return predict(pd.read_csv(file))


uploaded = st.file_uploader("Customer file (CSV)", type="csv")
if uploaded is None:
    st.info("No file yet: showing the demo file data/demo_customers.csv")
    uploaded = "data/demo_customers.csv"

ranked = score(uploaded)

# --- Sidebar: the marketing budget ---
st.sidebar.header("Campaign settings")
n_contact = st.sidebar.slider("How many customers can we contact?", 10, len(ranked), 50, step=10)
to_contact = ranked.head(n_contact)

# --- Key numbers ---
col1, col2, col3 = st.columns(3)
col1.metric("Customers scored", f"{len(ranked):,}")
col2.metric("Customers to contact", f"{n_contact:,}")
share = to_contact["money_at_risk"].sum() / ranked["money_at_risk"].sum()
col3.metric("Share of money at risk covered", f"{share:.0%}")

# --- The contact list ---
st.subheader(f"Top {n_contact} customers to contact")
table = to_contact.rename(columns={"churn_risk": "Risk of leaving", "monthly_revenue": "Monthly bill",
                                   "money_at_risk": "Money at risk", "main_reasons": "Main reasons"})
table["Risk of leaving"] = table["Risk of leaving"] * 100  # 0.70 -> 70 (%)
st.dataframe(
    table, hide_index=True, width="stretch",
    column_config={
        "Risk of leaving": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
        "Monthly bill": st.column_config.NumberColumn(format="%.0f"),
        "Money at risk": st.column_config.NumberColumn(format="%.0f"),
    },
)
st.download_button("⬇️ Download contact list (CSV)", to_contact.to_csv(index=False),
                   file_name="contact_list.csv", mime="text/csv")

# --- Most common reasons among the customers to contact ---
THEMES = {  # words found in the reason sentence -> short theme name (order matters)
    "contract end": "Near 1-year contract end",
    "extra charges": "High extra charges on bill",
    "usage changed": "Usage changed",
    "phone is": "Old phone",
    "phone price": "Cheap phone",
    "cheap phone": "Cheap phone",
    "plan price": "Low-cost plan",
    "low-cost plan": "Low-cost plan",
    "lines in household": "Several lines in household",
    "calls fail": "Failed calls",
    "bill changed": "Bill changed a lot",
    "minutes/month": "Low usage",
    "customer for": "Time as customer",
    "bill ": "Size of the bill",
}


def theme(sentence: str) -> str:
    """'phone is 307 days old' -> 'Old phone'."""
    for words, name in THEMES.items():
        if words in sentence:
            return name
    return sentence


st.subheader("Most common reasons in this list")
reasons = to_contact["main_reasons"].str.split("; ").explode().dropna().map(theme)
counts = reasons.value_counts().rename_axis("Reason").reset_index(name="Customers")
st.dataframe(
    counts, hide_index=True,
    column_config={"Customers": st.column_config.ProgressColumn(
        format="%d", min_value=0, max_value=int(counts["Customers"].max()))},
)
import streamlit as st
import pandas as pd
import numpy as np

# ---- Data Generation ----
np.random.seed(42)
pd.set_option("display.max_columns", None)

prompts = [
    "Explain how a black hole forms",
    "Write a poem about the ocean",
    "What is the capital of France?",
    "Summarize the French Revolution",
    "How do vaccines work?",
    "Write a cover letter for a data analyst role",
    "What is machine learning?",
    "Explain quantum entanglement simply",
    "How do I make pasta carbonara?",
    "What caused World War 1?"
] * 5

annotators = ["Annotator_A", "Annotator_B", "Annotator_C", "Annotator_D"] * 13
annotators = annotators[:50]

labels = np.random.choice(["helpful", "not_helpful"], size=50, p=[0.75, 0.25])
confidence = np.round(np.random.uniform(0.5, 1.0, size=50), 2)

labels[4] = "HELPFUL"
labels[12] = "unsure"
confidence[7] = 0.3
confidence[19] = 0.25

df = pd.DataFrame({
    "prompt_id": range(1, 51),
    "prompt": prompts,
    "annotator": annotators,
    "label": labels,
    "confidence_score": confidence
})

# ---- QA Logic ----
valid_labels = ["helpful", "not_helpful"]

invalid_labels = df[~df["label"].isin(valid_labels)].copy()
invalid_labels["issue"] = "Invalid label"

low_confidence = df[df["confidence_score"] < 0.6].copy()
low_confidence["issue"] = "Low confidence"

flagged = pd.concat([invalid_labels, low_confidence]).drop_duplicates(subset="prompt_id")

scorecard = df.groupby("annotator").apply(
    lambda x: pd.Series({
        "total_labels": len(x),
        "invalid_labels": (~x["label"].isin(valid_labels)).sum(),
        "low_confidence_labels": (x["confidence_score"] < 0.6).sum(),
        "avg_confidence": round(x["confidence_score"].mean(), 2)
    }), include_groups=False
).reset_index()

# ---- Dashboard ----
st.title("Prompt Quality & Labeling QA Simulation")
st.write("Synthetic annotation dataset — QA pipeline results")

col1, col2, col3 = st.columns(3)
col1.metric("Total Records", len(df))
col2.metric("Total Flagged", len(flagged))
col3.metric("Annotators", df["annotator"].nunique())

st.subheader("Flagged Records")
st.dataframe(flagged[["prompt_id", "annotator", "label", "confidence_score", "issue"]])

st.subheader("Annotator Scorecard")
st.dataframe(scorecard)
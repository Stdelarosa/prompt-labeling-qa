# Prompt Labeling QA

## Overview
A simulation of the human data labeling workflow that sits behind AI model 
training. Creates synthetic annotator responses, runs a QA pipeline that 
flags quality problems, and surfaces results in a Streamlit dashboard with 
an annotator performance scorecard.

## How it Works

**Data Generation**
50 synthetic annotation records are generated across 10 prompts and 4 
annotators. Each record contains a prompt, an annotator ID, a label 
(helpful or not_helpful), and a confidence score. Bad records are 
deliberately injected to simulate real labeling errors.

**QA Logic**
Two automated checks run against every record. Any record that fails 
either check is added to the flagged records table with an issue label.

**Dashboard**
A Streamlit dashboard displays total records, total flagged records, 
and annotator count as top-line metrics, followed by a flagged records 
table and a per-annotator scorecard.

## QA Checks
| Check | Rule | Threshold |
|---|---|---|
| Invalid label | Label must be exactly "helpful" or "not_helpful" | Any deviation flagged |
| Low confidence | Confidence score must meet minimum threshold | Below 0.6 flagged |

## Key Findings
| Annotator | Total Labels | Invalid Labels | Low Confidence | Avg Confidence |
|---|---|---|---|---|
| Annotator_A | 13 | 2 | 4 | 0.75 |
| Annotator_B | 13 | 0 | 3 | 0.74 |
| Annotator_C | 12 | 0 | 3 | 0.75 |
| Annotator_D | 12 | 0 | 3 | 0.67 |

Total flagged records: 15. Annotator_A is the worst performer with 2 invalid 
labels — using wrong casing (HELPFUL) and an unsupported value (unsure) — 
both of which would corrupt training data if not caught.

## Tools
Python | Pandas | NumPy | Streamlit

## How to Run
1. Install dependencies: `pip install pandas numpy streamlit`
2. Run the app: `streamlit run app.py`
3. Open browser at `localhost:8501`
# AI Data Analysis

A local-first web application for exploring general CSV and Excel datasets.

## Features
- CSV / Excel upload
- Dataset preview, schema, missing-value and duplicate checks
- Numeric descriptive statistics
- Interactive histogram, bar, scatter, line, box and correlation charts
- Automated statistical insights and IQR outlier screening
- Local natural-language question helper for common descriptive questions
- Baseline Random Forest regression/classification
- Cleaned CSV download

## Architecture

```text
Browser
  |
  v
Streamlit UI (app.py)
  |
  +--> data_loader.py       CSV / Excel ingestion
  |
  +--> analysis.py          profiling, EDA, charts, outliers
  |
  +--> assistant.py         rule-based dataset Q&A
  |
  +--> ml.py                preprocessing + baseline ML pipeline
  |
  v
Pandas DataFrame (in-memory; local session)
```

## Setup (Windows)

1. Install Python 3.11 or newer.
2. Extract the ZIP and open the project folder in VS Code.
3. Create and activate a virtual environment:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

4. Install packages:

```bash
pip install -r requirements.txt
```

5. Run:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (normally http://localhost:8501).

## Current scope and honest limitations
- The "AI assistant" in this starter version is a local rule-based Q&A helper, not a generative LLM. It answers common statistical questions without transmitting private data.
- Automated insights are descriptive, not causal explanations.
- IQR outlier detection is a simple screening method; domain review is required.
- Predictive modeling is a baseline Random Forest experiment. It does not guarantee useful predictions. Time-series data, leakage, imbalanced classes, and high-cardinality data need dedicated handling.
- Data is held in memory for the active app session. There is no user account system or persistent database yet.

## Suggested next development phase
1. Add an optional LLM provider with explicit user consent and API-key management.
2. Add data cleaning controls (imputation, type conversion, duplicate removal).
3. Add downloadable PDF/HTML analysis reports.
4. Add model comparison, cross-validation, feature importance and time-series validation.
5. Add authentication and database storage only if multi-user deployment is required.

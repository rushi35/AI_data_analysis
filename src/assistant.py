import re
import pandas as pd

def answer_question(df, question):
    q = question.lower()
    numeric = df.select_dtypes(include="number")
    if any(k in q for k in ["how many rows", "number of rows", "row count", "records"]):
        return f"The dataset has {len(df):,} rows."
    if any(k in q for k in ["how many columns", "number of columns", "column count"]):
        return f"The dataset has {len(df.columns)} columns: {', '.join(map(str, df.columns))}."
    if "missing" in q or "null" in q:
        counts = df.isna().sum().sort_values(ascending=False)
        return "Missing values by column:\n\n" + counts.to_string()
    if "duplicate" in q:
        return f"The dataset contains {int(df.duplicated().sum())} duplicate rows."
    if numeric.empty:
        return "There are no numeric columns to calculate statistics for."
    if "average" in q or "mean" in q:
        means = numeric.mean().sort_values(ascending=False)
        return "Column averages:\n\n" + means.round(3).to_string()
    if "median" in q:
        return "Column medians:\n\n" + numeric.median().round(3).to_string()
    if "maximum" in q or "highest" in q or "max" in q:
        return "Maximum values:\n\n" + numeric.max().to_string()
    if "minimum" in q or "lowest" in q or "min" in q:
        return "Minimum values:\n\n" + numeric.min().to_string()
    if "correlation" in q or "related" in q:
        if len(numeric.columns) < 2: return "At least two numeric columns are needed for correlation."
        corr = numeric.corr()
        pairs = corr.where(~(corr == 1)).stack()
        if pairs.empty: return "Could not calculate a valid pairwise correlation."
        pair = pairs.abs().idxmax()
        return f"The strongest pairwise correlation is between {pair[0]} and {pair[1]}: {corr.loc[pair[0], pair[1]]:.3f}. This is association, not proof of causation."
    return ("I can currently answer questions about row/column counts, missing values, duplicates, "
            "averages, medians, minimums, maximums, and correlations. Try one of those.")

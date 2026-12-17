import pandas as pd
import plotly.express as px

def profile_data(df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    dates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            dates.append(col)
        elif df[col].dtype == "object":
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.8:
                dates.append(col)
    return numeric, categorical, dates

def generate_insights(df):
    insights = []
    rows, cols = df.shape
    insights.append(f"The dataset contains **{rows:,} rows** and **{cols} columns**.")
    missing = int(df.isna().sum().sum())
    if missing:
        worst = df.isna().sum().sort_values(ascending=False)
        col = worst.index[0]
        insights.append(f"There are **{missing:,} missing cells**. `{col}` has the most missing values ({int(worst.iloc[0])}).")
    else:
        insights.append("There are no missing cells.")
    duplicates = int(df.duplicated().sum())
    insights.append(f"Found **{duplicates:,} duplicate rows**.")
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        variances = numeric.var(numeric_only=True).sort_values(ascending=False)
        insights.append(f"`{variances.index[0]}` has the highest numeric variance ({variances.iloc[0]:,.3g}), so its values are the most spread out.")
        means = numeric.mean(numeric_only=True).sort_values(ascending=False)
        insights.append(f"`{means.index[0]}` has the highest mean among numeric columns ({means.iloc[0]:,.3g}).")
        corr = numeric.corr()
        pairs = corr.where(~(corr == 1)).stack()
        if not pairs.empty:
            a, b = pairs.abs().idxmax()
            insights.append(f"The strongest pairwise linear relationship is between `{a}` and `{b}` (correlation {corr.loc[a,b]:.2f}). Correlation does not prove causation.")
    else:
        insights.append("No numeric columns were detected, so numeric summaries and correlation analysis are unavailable.")
    return insights

def detect_outliers(df):
    rows = []
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if len(s) < 4: continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0: continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((s < low) | (s > high)).sum())
        if count:
            rows.append({"column": col, "outlier_count": count, "lower_bound": round(float(low), 4), "upper_bound": round(float(high), 4)})
    return pd.DataFrame(rows)

def build_chart(df, chart_type, cols):
    if chart_type == "Histogram":
        return px.histogram(df, x=cols[0], title=f"Distribution of {cols[0]}")
    if chart_type == "Bar chart":
        x, y = cols
        if y == "Count":
            data = df[x].astype(str).value_counts().head(30).rename_axis(x).reset_index(name="Count")
            return px.bar(data, x=x, y="Count", title=f"Count by {x}")
        data = df.groupby(x, dropna=False)[y].mean().reset_index().sort_values(y, ascending=False).head(30)
        return px.bar(data, x=x, y=y, title=f"Average {y} by {x}")
    if chart_type == "Scatter plot":
        return px.scatter(df, x=cols[0], y=cols[1], trendline="ols", title=f"{cols[1]} vs {cols[0]}")
    if chart_type == "Line chart":
        data = df[[cols[0], cols[1]]].copy()
        return px.line(data, x=cols[0], y=cols[1], title=f"{cols[1]} over {cols[0]}")
    if chart_type == "Box plot":
        y, group = cols
        return px.box(df, y=y, x=None if group == "None" else group, title=f"Distribution of {y}")
    if chart_type == "Correlation heatmap":
        corr = df[cols].corr()
        return px.imshow(corr, text_auto=".2f", aspect="auto", title="Correlation heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)

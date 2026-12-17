import streamlit as st
from src.data_loader import load_data
from src.analysis import profile_data, generate_insights, detect_outliers, build_chart
from src.assistant import answer_question
from src.ml import run_prediction

st.set_page_config(page_title="AI Data Analysis", page_icon="📊", layout="wide")
st.title("📊 AI Data Analysis")
st.caption("Upload a dataset. Explore it, discover patterns, ask questions, and build a baseline prediction model.")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    st.markdown("---")
    st.caption("Your data is processed locally by this application. It is not uploaded to an external AI service.")

if uploaded is None:
    st.info("Upload a CSV or Excel file to begin, or use the sample dataset below.")
    if st.button("Load sample dataset"):
        import pandas as pd
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=120, freq="D"),
            "region": ["North", "South", "East", "West"] * 30,
            "category": ["A", "B", "C"] * 40,
            "sales": [120 + (i % 17) * 8 + (i // 15) * 3 for i in range(120)],
            "units": [5 + (i * 7) % 23 for i in range(120)],
            "customer_rating": [round(2.5 + ((i * 13) % 25) / 10, 1) for i in range(120)]
        })
        st.session_state["sample_df"] = df
    df = st.session_state.get("sample_df")
else:
    try:
        df = load_data(uploaded)
        st.session_state["sample_df"] = df
    except Exception as exc:
        st.error(f"Could not read this file: {exc}")
        st.stop()

if df is not None:
    st.session_state["active_df"] = df
    numeric, categorical, dates = profile_data(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Numeric columns", len(numeric))
    c4.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    tabs = st.tabs(["Overview", "Explore & Visualize", "AI Insights", "Ask your data", "Prediction"])
    with tabs[0]:
        st.subheader("Dataset preview")
        st.dataframe(df.head(100), use_container_width=True)
        st.subheader("Data quality")
        quality = df.isna().sum().rename("missing_values").to_frame()
        quality["missing_percent"] = (quality["missing_values"] / max(len(df), 1) * 100).round(2)
        quality["data_type"] = df.dtypes.astype(str)
        st.dataframe(quality, use_container_width=True)
        st.write("**Numeric summary**")
        if numeric:
            st.dataframe(df[numeric].describe().T, use_container_width=True)
        else:
            st.caption("No numeric columns found.")

    with tabs[1]:
        st.subheader("Create a chart")
        chart_type = st.selectbox("Chart type", ["Histogram", "Bar chart", "Scatter plot", "Line chart", "Box plot", "Correlation heatmap"])
        if chart_type == "Correlation heatmap":
            if len(numeric) >= 2:
                fig = build_chart(df, chart_type, numeric)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("At least two numeric columns are required.")
        elif chart_type == "Histogram":
            if numeric:
                x = st.selectbox("Numeric column", numeric)
                st.plotly_chart(build_chart(df, chart_type, [x]), use_container_width=True)
            else: st.warning("No numeric columns available.")
        elif chart_type == "Bar chart":
            x = st.selectbox("Category column", categorical or list(df.columns))
            y = st.selectbox("Value column (optional)", ["Count"] + numeric)
            st.plotly_chart(build_chart(df, chart_type, [x, y]), use_container_width=True)
        elif chart_type == "Scatter plot":
            if len(numeric) >= 2:
                x = st.selectbox("X axis", numeric)
                y = st.selectbox("Y axis", [n for n in numeric if n != x])
                st.plotly_chart(build_chart(df, chart_type, [x, y]), use_container_width=True)
            else: st.warning("At least two numeric columns are required.")
        elif chart_type == "Line chart":
            x = st.selectbox("X axis", list(df.columns))
            y = st.selectbox("Y axis", numeric)
            st.plotly_chart(build_chart(df, chart_type, [x, y]), use_container_width=True)
        elif chart_type == "Box plot":
            y = st.selectbox("Numeric column", numeric)
            group = st.selectbox("Group by (optional)", ["None"] + categorical)
            st.plotly_chart(build_chart(df, chart_type, [y, group]), use_container_width=True)

    with tabs[2]:
        st.subheader("Automated analysis")
        for insight in generate_insights(df):
            st.markdown(f"- {insight}")
        st.subheader("Potential outliers")
        outliers = detect_outliers(df)
        if not outliers.empty:
            st.dataframe(outliers, use_container_width=True)
        else:
            st.success("No IQR-based outliers found in numeric columns.")

    with tabs[3]:
        st.subheader("Ask questions about your dataset")
        st.caption("This first version uses local statistical analysis, not a hosted LLM. It does not send your data to an external AI provider.")
        question = st.text_input("Example: Which numeric column has the highest average?")
        if st.button("Analyze question", type="primary") and question.strip():
            st.write(answer_question(df, question))

    with tabs[4]:
        st.subheader("Baseline predictive modeling")
        st.warning("Prediction is only meaningful when the target column and dataset are appropriate. This is a baseline, not a production model.")
        if len(df) < 20:
            st.warning("Use at least 20 rows for a basic train/test experiment.")
        else:
            target = st.selectbox("What column should the model predict?", list(df.columns))
            task = st.selectbox("Problem type", ["Auto-detect", "Regression", "Classification"])
            if st.button("Train baseline model"):
                with st.spinner("Training model..."):
                    try:
                        result = run_prediction(df, target, task)
                        st.metric("Model", result["model"])
                        st.metric(result["metric_name"], result["metric_value"])
                        st.write(result["explanation"])
                        st.dataframe(result["preview"], use_container_width=True)
                    except Exception as exc:
                        st.error(str(exc))

    st.download_button("Download cleaned dataset (CSV)", df.to_csv(index=False).encode("utf-8"), "cleaned_dataset.csv", "text/csv")

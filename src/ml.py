import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score

def run_prediction(df, target, task):
    data = df.dropna(subset=[target]).copy()
    if len(data) < 20: raise ValueError("Not enough non-missing target rows. Need at least 20.")
    y = data[target]
    X = data.drop(columns=[target])
    if X.shape[1] == 0: raise ValueError("The target is the only column; add predictor columns.")
    # Remove columns that cannot sensibly be used as model features.
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if X.empty: raise ValueError("No useful feature columns remain after removing constant columns.")
    if task == "Auto-detect":
        task = "Classification" if (y.dtype == "object" or y.dtype.name == "category" or y.nunique() <= 10) else "Regression"
    if task == "Classification":
        if y.nunique() < 2: raise ValueError("Classification requires at least two target classes.")
        if y.nunique() > 30: raise ValueError("Target has too many unique classes for this baseline classifier.")
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
        model = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
        metric_name = "Accuracy"
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        metric_name = "Mean absolute error (lower is better)"
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    preprocess = ColumnTransformer(transformers)
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    if task == "Classification":
        score = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="weighted", zero_division=0)
        metric_value = f"{score:.3f} (weighted F1: {f1:.3f})"
    else:
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred) if len(y_test) > 1 else float("nan")
        metric_value = f"{mae:.3f} (R²: {r2:.3f})"
    preview = pd.DataFrame({"Actual": y_test.iloc[:15].values, "Predicted": pred[:15]})
    return {
        "model": "Random Forest " + task,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "explanation": f"Trained on {len(X_train)} rows and evaluated on {len(X_test)} held-out rows. Random split, random_state=42. Treat this score as an initial benchmark; check leakage, time ordering, class balance, and domain validity before relying on it.",
        "preview": preview
    }

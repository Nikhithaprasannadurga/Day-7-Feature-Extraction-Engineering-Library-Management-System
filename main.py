from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent

def load_config(path=None):
    parser = argparse.ArgumentParser(description="Library feature engineering")
    parser.add_argument("--config", default=str(path or ROOT / "config" / "settings.json"))
    args, _ = parser.parse_known_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open(encoding="utf-8") as f:
        cfg = json.load(f)
    required = {"input_file", "output_dir", "target_column", "test_size", "random_state", "max_rows"}
    missing = required - set(cfg)
    if missing:
        raise ValueError(f"Missing config settings: {sorted(missing)}")
    if not 0 < float(cfg["test_size"]) < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if int(cfg["max_rows"]) < 1:
        raise ValueError("max_rows must be positive.")
    return cfg

def validate_data(df, target, max_rows):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input dataset is empty.")
    if len(df) > max_rows:
        raise ValueError(f"Dataset exceeds max_rows={max_rows}.")
    required = {target, "borrow_date", "return_date", "book_price", "loan_days",
                "member_age", "previous_loans", "category", "member_type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[target].isna().all():
        raise ValueError("Target column contains only missing values.")
    return True

def engineer_features(df):
    """Create features from information available at/ before borrowing; avoid target leakage."""
    out = df.copy()
    out["borrow_date"] = pd.to_datetime(out["borrow_date"], errors="coerce")
    out["return_date"] = pd.to_datetime(out["return_date"], errors="coerce")
    out["borrow_month"] = out["borrow_date"].dt.month
    out["borrow_quarter"] = out["borrow_date"].dt.quarter
    out["borrow_weekday"] = out["borrow_date"].dt.dayofweek
    out["is_weekend_borrow"] = out["borrow_weekday"].isin([5, 6]).astype(int)
    out["member_experience_ratio"] = out["previous_loans"] / (out["member_age"].clip(lower=1))
    out["price_per_loan_day"] = out["book_price"] / out["loan_days"].clip(lower=1)
    out["prior_loans_per_year_of_age"] = out["previous_loans"] / (out["member_age"].clip(lower=1))
    out["is_long_loan"] = (out["loan_days"] > out["loan_days"].median()).astype(int)
    # Date interval is useful for data quality checking, but is excluded from predictors
    out["actual_date_gap"] = (out["return_date"] - out["borrow_date"]).dt.days
    return out

def run_pipeline(df, cfg):
    validate_data(df, cfg["target_column"], int(cfg["max_rows"]))
    data = engineer_features(df)
    target = cfg["target_column"]
    # Exclude return date and actual date gap: they can reveal post-borrowing information.
    excluded = {target, "borrow_date", "return_date", "actual_date_gap"}
    X = data.drop(columns=list(excluded), errors="ignore")
    y = pd.to_numeric(data[target], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    if len(y) < 10:
        raise ValueError("At least 10 rows with a valid target are required.")
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric_pipe, numeric),
                                      ("cat", categorical_pipe, categorical)])
    split = train_test_split(X, y, test_size=float(cfg["test_size"]),
                             random_state=int(cfg["random_state"]))
    X_train, X_test, y_train, y_test = split
    # Baseline model uses original predictors only.
    baseline_cols = [c for c in ["book_price", "loan_days", "member_age", "previous_loans",
                                 "category", "member_type"] if c in X.columns]
    # Engineered model uses all safe predictors.
    def fit_score(cols):
        model = Pipeline([("prep", preprocessor_for(X[cols])),
                          ("regressor", LinearRegression())])
        model.fit(X_train[cols], y_train)
        pred = model.predict(X_test[cols])
        return model, r2_score(y_test, pred), mean_absolute_error(y_test, pred), pred
    def preprocessor_for(frame):
        nums = frame.select_dtypes(include=["number"]).columns.tolist()
        cats = frame.select_dtypes(exclude=["number"]).columns.tolist()
        transformers = []
        if nums:
            transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                                  ("scale", StandardScaler())]), nums))
        if cats:
            transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats))
        return ColumnTransformer(transformers)
    baseline_model, baseline_r2, baseline_mae, _ = fit_score(baseline_cols)
    engineered_model, engineered_r2, engineered_mae, predictions = fit_score(X.columns.tolist())
    return {
        "data": data, "baseline_r2": baseline_r2, "engineered_r2": engineered_r2,
        "baseline_mae": baseline_mae, "engineered_mae": engineered_mae,
        "y_test": y_test, "predictions": predictions,
        "feature_columns": X.columns.tolist()
    }

def main():
    cfg = load_config()
    input_path = ROOT / cfg["input_file"]
    output_dir = ROOT / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_csv(input_path)
    result = run_pipeline(df, cfg)
    result["data"].to_csv(output_dir / "library_features_engineered.csv", index=False)
    metrics = (
        "LIBRARY FEATURE ENGINEERING REPORT\n"
        f"Rows analyzed: {len(result['data'])}\n"
        f"Baseline R-squared: {result['baseline_r2']:.4f}\n"
        f"Engineered R-squared: {result['engineered_r2']:.4f}\n"
        f"Baseline MAE: {result['baseline_mae']:.4f}\n"
        f"Engineered MAE: {result['engineered_mae']:.4f}\n"
        f"Engineered feature count: {len(result['feature_columns'])}\n"
        "Note: R-squared improvement is data-dependent; no improvement is guaranteed.\n"
    )
    (output_dir / "model_report.txt").write_text(metrics, encoding="utf-8")
    plt.figure(figsize=(7, 5))
    plt.scatter(result["y_test"], result["predictions"], alpha=0.65)
    low = min(result["y_test"].min(), result["predictions"].min())
    high = max(result["y_test"].max(), result["predictions"].max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual renewals")
    plt.ylabel("Predicted renewals")
    plt.title("Actual vs Predicted Renewals")
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close()
    print(metrics)
    print(f"Outputs saved to: {output_dir}")

if __name__ == "__main__":
    main()

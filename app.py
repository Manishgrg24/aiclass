
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

MODEL_FILE = APP_DIR / "fraud_model.joblib"
CONFIG_FILE = APP_DIR / "config.json"
SAMPLE_FILE = APP_DIR / "sample_transactions.csv"

DEFAULT_FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


# --------------------------------------------------
# COST CALCULATION
# --------------------------------------------------

def total_cost(y_true, scores, threshold,
               missed_fraud_cost, review_cost):

    flagged = scores >= threshold

    missed = int(
        ((~flagged) & (y_true == 1)).sum()
    )

    false_alarms = int(
        (flagged & (y_true == 0)).sum()
    )

    return (
        missed * missed_fraud_cost
        + false_alarms * review_cost
    )


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model(path, mtime):
    return joblib.load(path)


def load_config():

    if CONFIG_FILE.exists():
        try:
            return json.loads(
                CONFIG_FILE.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            pass

    return {
        "threshold": 0.07,
        "features": DEFAULT_FEATURES
    }


def load_sample():

    if SAMPLE_FILE.exists():
        return pd.read_csv(SAMPLE_FILE)

    return None


# --------------------------------------------------
# TRAIN AND SAVE RANDOM FOREST MODEL
# --------------------------------------------------

def train_and_save(csv_path):

    st.write("Reading credit card dataset...")

    # Load dataset
    data = pd.read_csv(csv_path)

    # Check target column
    if "Class" not in data.columns:
        raise ValueError(
            "Dataset must contain a 'Class' column."
        )

    # Check required features
    missing_columns = [
        col for col in DEFAULT_FEATURES
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    # Keep only required columns
    data = data[["Class"] + DEFAULT_FEATURES].copy()

    # Convert all columns to numeric
    for col in data.columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    # Replace infinite values with NaN
    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove rows with missing target
    data = data.dropna(subset=["Class"])

    # Keep only valid target labels
    data = data[data["Class"].isin([0, 1])]

    # Remove rows with missing feature values
    before = len(data)

    data = data.dropna(
        subset=DEFAULT_FEATURES
    )

    removed = before - len(data)

    st.write(
        f"Removed {removed:,} rows containing "
        "missing or invalid feature values."
    )

    # Separate features and target
    X = data[DEFAULT_FEATURES].copy()
    y = data["Class"].astype(int)

    # Check dataset
    if len(data) == 0:
        raise ValueError(
            "No valid transaction records remain."
        )

    if y.nunique() != 2:
        raise ValueError(
            "Dataset must contain both normal and fraud transactions."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "Not enough examples in each class for stratified splitting."
        )

    st.write(f"Total valid transactions: {len(data):,}")
    st.write(f"Fraud transactions: {int(y.sum()):,}")
    st.write(f"Normal transactions: {int((y == 0).sum()):,}")

    # Split dataset: 60% train, 20% validation, 20% test
    X_rest, X_test, y_rest, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=0.25,
        stratify=y_rest,
        random_state=42
    )

    # Scale Time and Amount
    preprocess = ColumnTransformer(
        transformers=[
            (
                "scale",
                StandardScaler(),
                ["Time", "Amount"]
            )
        ],
        remainder="passthrough"
    )

    # Random Forest classifier
    forest = RandomForestClassifier(
        n_estimators=100,
        max_samples=0.3,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )

    # Complete ML pipeline
    model = Pipeline([
        ("pre", preprocess),
        ("clf", forest)
    ])

    # Train model
    st.write("Training Random Forest model...")

    model.fit(X_train, y_train)

    # Validation predictions
    val_scores = model.predict_proba(X_val)[:, 1]

    # Find best threshold
    costs = [
        total_cost(
            y_val.to_numpy(),
            val_scores,
            threshold,
            100,
            5
        )
        for threshold in THRESHOLD_GRID
    ]

    best_threshold = float(
        THRESHOLD_GRID[np.argmin(costs)]
    )

    # Save model
    joblib.dump(model, MODEL_FILE)

    # Save configuration
    config = {
        "threshold": best_threshold,
        "features": DEFAULT_FEATURES,
        "sklearn_version": __import__(
            "sklearn"
        ).__version__
    }

    CONFIG_FILE.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    # Save example transactions with their actual labels
    fraud_sample = X_test[y_test == 1].head(5)
    normal_sample = X_test[y_test == 0].head(5)

    sample_X = pd.concat([
        fraud_sample,
        normal_sample
    ])

    sample_y = y_test.loc[sample_X.index]

    sample = sample_X.copy()
    sample["Class"] = sample_y

    sample.to_csv(
        SAMPLE_FILE,
        index=False
    )

    return best_threshold


# --------------------------------------------------
# TRAINING SCREEN
# --------------------------------------------------

def show_training_screen():

    st.warning(
        f"No model found at `{MODEL_FILE}`. "
        "Train a new model below."
    )

    csv_path = st.text_input(
        "Path to creditcard.csv",
        str(APP_DIR / "creditcard.csv")
    )

    if st.button(
        "Train model now (takes about a minute)",
        type="primary"
    ):

        if not Path(csv_path).is_file():
            st.error(
                f"Cannot find dataset: {csv_path}"
            )
            return

        try:
            with st.spinner(
                "Training Random Forest model..."
            ):
                threshold = train_and_save(csv_path)

            st.success(
                f"Model trained successfully! "
                f"Best threshold: {threshold:.2f}"
            )

            load_model.clear()
            st.rerun()

        except Exception as err:
            st.error(
                f"Training failed: {err}"
            )
            st.exception(err)


# --------------------------------------------------
# SINGLE TRANSACTION CHECKER
# --------------------------------------------------

def single_transaction_tab(
    model, features, threshold, sample
):

    st.caption(
        "Enter transaction information to estimate "
        "its probability of being fraudulent."
    )

    choices = [-1]

    if sample is not None:
        choices += list(range(len(sample)))

    def describe(i):

        if i == -1:
            return "Blank transaction"

        label = (
            f"Row {i} - Amount "
            f"{sample.loc[i, 'Amount']:.2f}"
        )

        if "Class" in sample.columns:
            label += (
                " - Known FRAUD"
                if sample.loc[i, "Class"] == 1
                else " - Known NORMAL"
            )

        return label

    row = st.selectbox(
        "Start from",
        choices,
        format_func=describe
    )

    if row == -1:
        base = pd.Series(
            0.0,
            index=features
        )
    else:
        base = sample.loc[
            row, features
        ].astype(float)

    left, right = st.columns(2)

    amount = left.number_input(
        "Amount (EUR)",
        min_value=0.0,
        max_value=30000.0,
        value=float(base["Amount"]),
        key=f"amount_{row}"
    )

    seconds = right.number_input(
        "Time (seconds since first transaction)",
        min_value=0.0,
        max_value=200000.0,
        value=float(base["Time"]),
        key=f"time_{row}"
    )

    v_cols = [
        col for col in features
        if col.startswith("V")
    ]

    with st.expander(
        "Edit V1-V28 (anonymised PCA features)"
    ):

        v_table = st.data_editor(
            base[v_cols].to_frame().T,
            hide_index=True,
            key=f"v_{row}"
        )

    tx = v_table.iloc[0].to_dict()

    tx["Time"] = seconds
    tx["Amount"] = amount

    X = pd.DataFrame(
        [tx]
    )[features]

    prob = float(
        model.predict_proba(X)[0, 1]
    )

    flagged = prob >= threshold

    a, b, c = st.columns(3)

    a.metric(
        "Fraud probability",
        f"{prob:.1%}"
    )

    b.metric(
        "Threshold",
        f"{threshold:.2f}"
    )

    c.metric(
        "Decision",
        "FLAG" if flagged else "APPROVE"
    )

    st.progress(
        min(prob, 1.0)
    )

    if flagged:
        st.error(
            f"Flag for manual review ({prob:.1%})"
        )
    else:
        st.success(
            f"Approve ({prob:.1%})"
        )


# --------------------------------------------------
# ACCURACY REPORT
# --------------------------------------------------

def show_accuracy(
    y, scores, threshold,
    missed_fraud_cost, review_cost
):

    pred = scores >= threshold

    st.subheader(
        "How did the model perform?"
    )

    cols = st.columns(5)

    cols[0].metric(
        "Precision",
        f"{precision_score(y, pred, zero_division=0):.3f}"
    )

    cols[1].metric(
        "Recall",
        f"{recall_score(y, pred, zero_division=0):.3f}"
    )

    cols[2].metric(
        "F1 Score",
        f"{f1_score(y, pred, zero_division=0):.3f}"
    )

    has_both = 0 < y.sum() < len(y)

    pr_auc = (
        f"{average_precision_score(y, scores):.3f}"
        if has_both else "n/a"
    )

    cols[3].metric(
        "PR-AUC",
        pr_auc
    )

    cost_now = total_cost(
        y,
        scores,
        threshold,
        missed_fraud_cost,
        review_cost
    )

    cols[4].metric(
        "Total cost (EUR)",
        f"{cost_now:,}"
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    st.table(
        pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=[
                "Actually normal",
                "Actually fraud"
            ],
            columns=[
                "Predicted normal",
                "Predicted fraud"
            ]
        )
    )

    curve = pd.DataFrame({
        "threshold": THRESHOLD_GRID,
        "cost (EUR)": [
            total_cost(
                y,
                scores,
                t,
                missed_fraud_cost,
                review_cost
            )
            for t in THRESHOLD_GRID
        ]
    })

    cheapest = curve.loc[
        curve["cost (EUR)"].idxmin()
    ]

    st.caption(
        f"Cheapest threshold: "
        f"{cheapest['threshold']:.2f} "
        f"({int(cheapest['cost (EUR)']):,} EUR)"
    )

    st.line_chart(
        curve,
        x="threshold",
        y="cost (EUR)"
    )


# --------------------------------------------------
# BATCH CSV CHECKER
# --------------------------------------------------

def batch_tab(
    model, features, threshold,
    missed_fraud_cost, review_cost, sample
):

    st.write(
        "Upload a CSV containing Time, V1-V28 and Amount. "
        "An optional Class column allows performance evaluation."
    )

    uploaded = st.file_uploader(
        "Upload transactions CSV",
        type="csv"
    )

    df = None

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as err:
            st.error(f"Cannot read CSV: {err}")
            return

    elif sample is not None:
        if st.toggle(
            "Use the 10-row sample file",
            value=True
        ):
            df = sample.copy()

    if df is None:
        return

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:
        st.error(
            f"Missing columns: {missing}"
        )
        return

    X = df[features].copy()

    for col in features:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf], np.nan
    )

    if X.isna().any().any():
        st.error(
            "Your uploaded CSV contains missing or "
            "invalid feature values. Please clean them first."
        )
        return

    scores = model.predict_proba(X)[:, 1]

    flagged = scores >= threshold

    result = df.copy()

    result["fraud_probability"] = scores.round(4)
    result["flagged"] = flagged

    a, b, c = st.columns(3)

    a.metric(
        "Transactions",
        f"{len(result):,}"
    )

    b.metric(
        "Flagged for review",
        f"{int(flagged.sum()):,}"
    )

    c.metric(
        "Flag rate",
        f"{flagged.mean():.2%}"
    )

    if "Class" in df.columns:

        if not df["Class"].isin([0, 1]).all():
            st.warning(
                "Class column must contain only 0 and 1."
            )
        else:
            show_accuracy(
                df["Class"].astype(int).values,
                scores,
                threshold,
                missed_fraud_cost,
                review_cost
            )

    which = st.radio(
        "Show transactions",
        ["Flagged only", "All rows"],
        horizontal=True
    )

    table = (
        result[result["flagged"]]
        if which == "Flagged only"
        else result
    )

    cols = [
        "Amount",
        "fraud_probability",
        "flagged"
    ]

    if "Class" in result.columns:
        cols.append("Class")

    st.dataframe(
        table.sort_values(
            "fraud_probability",
            ascending=False
        )[cols],
        use_container_width=True
    )

    st.download_button(
        "Download scored CSV",
        result.to_csv(index=False),
        "scored_transactions.csv",
        "text/csv"
    )


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

def model_info_tab(model, features, cfg):

    forest = model.named_steps["clf"]

    if hasattr(forest, "feature_importances_"):

        names = (
            ["Time", "Amount"]
            + [
                f for f in features
                if f not in ("Time", "Amount")
            ]
        )

        importance = pd.Series(
            forest.feature_importances_,
            index=names
        )

        st.subheader(
            "Top 10 important features"
        )

        st.bar_chart(
            importance.sort_values(
                ascending=False
            ).head(10)
        )

    wanted = (
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "max_samples",
        "class_weight"
    )

    params = {
        k: str(v)
        for k, v in forest.get_params().items()
        if k in wanted
    }

    st.subheader("Model settings")

    st.json({
        "threshold": cfg["threshold"],
        "n_features": len(features),
        "parameters": params
    })

    st.caption(
        "The model uses a Random Forest classifier "
        "with class weighting to account for the "
        "imbalance between normal and fraudulent transactions."
    )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    st.set_page_config(
        page_title="Credit Card Fraud Checker",
        page_icon="💳",
        layout="wide"
    )

    st.title(
        "Credit card fraud checker"
    )

    st.caption(
        "Random Forest trained on European credit card "
        "transactions. The score represents the estimated "
        "fraud probability. The threshold determines which "
        "transactions are flagged for manual review."
    )

    # If no model exists, show training screen
    if not MODEL_FILE.exists():
        show_training_screen()
        return

    # Load configuration
    cfg = load_config()

    features = cfg.get(
        "features",
        DEFAULT_FEATURES
    )

    try:

        model = load_model(
            str(MODEL_FILE),
            MODEL_FILE.stat().st_mtime
        )

    except Exception as err:

        st.error(
            f"Could not load model: {err}"
        )

        st.warning(
            "The saved model may be incompatible with "
            "the installed scikit-learn version. "
            "You can rebuild it using your training dataset."
        )

        if st.button(
            "Rebuild model",
            type="primary"
        ):

            try:
                with st.spinner("Rebuilding model..."):

                    threshold = train_and_save(
                        str(APP_DIR / "creditcard.csv")
                    )

                load_model.clear()

                st.success(
                    f"New model trained. Threshold: {threshold:.2f}"
                )

                st.rerun()

            except Exception as rebuild_error:

                st.error(
                    f"Rebuilding failed: {rebuild_error}"
                )

                st.exception(rebuild_error)

        return

    # Sidebar settings
    with st.sidebar:

        st.header(
            "Decision settings"
        )

        threshold = st.slider(
            "Decision threshold",
            0.01,
            0.99,
            float(cfg["threshold"]),
            0.01
        )

        st.caption(
            f"Validation threshold: {cfg['threshold']}"
        )

        missed_fraud_cost = st.number_input(
            "Cost of missed fraud (EUR)",
            0,
            10000,
            100,
            10
        )

        review_cost = st.number_input(
            "Cost of manual review (EUR)",
            0,
            1000,
            5,
            1
        )

        st.divider()

        st.caption(
            f"Model: Random Forest | {len(features)} features"
        )

    sample = load_sample()

    single, batch, about = st.tabs([
        "Single transaction",
        "Batch CSV",
        "About the model"
    ])

    with single:

        single_transaction_tab(
            model,
            features,
            threshold,
            sample
        )

    with batch:

        batch_tab(
            model,
            features,
            threshold,
            missed_fraud_cost,
            review_cost,
            sample
        )

    with about:

        model_info_tab(
            model,
            features,
            cfg
        )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    main()




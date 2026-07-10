import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import joblib

# =========================================================
# Shared encoding — MUST stay identical across Offline,
# Hybrid, and Online. Do not fork this mapping anywhere else.
# =========================================================
STATE_MAP = {
    "EMPTY": 0,
    "MID": 1,
    "FULL": 2
}

TYPE_MAP = {
    "ZERO": 0,
    "SMALL": 1,
    "LARGE": 2
}

FEATURE_COLUMNS = ["write_en", "read_en", "fifo_state", "data_type"]


def encode(df):
    """
    Apply the standard FIFO feature encoding to a raw dataframe.
    Expects columns: write_en, read_en, fifo_state, data_type
    (fifo_state / data_type as string labels: EMPTY/MID/FULL,
    ZERO/SMALL/LARGE). Returns a new dataframe with numeric columns,
    original input is not mutated.
    """
    out = df.copy()
    out["fifo_state"] = out["fifo_state"].map(STATE_MAP)
    out["data_type"] = out["data_type"].map(TYPE_MAP)
    out["write_en"] = out["write_en"].astype(int)
    out["read_en"] = out["read_en"].astype(int)
    out["fifo_state"] = out["fifo_state"].astype(int)
    out["data_type"] = out["data_type"].astype(int)
    return out


def train_rf(df, n_estimators=100, random_state=42):
    """
    Train a RandomForestClassifier on a raw (unencoded) dataframe that
    contains FEATURE_COLUMNS + 'gain_label'.

    Used by:
      - Offline pipeline (__main__ below), trained once on the full log.
      - Online pipeline (online_sequence.py), retrained every iteration
        on the accumulated log via env.get_logged_rows().

    Returns the fitted model. Does not read or write any files.
    """
    encoded = encode(df)
    encoded["gain_label"] = encoded["gain_label"].astype(int)

    X = encoded[FEATURE_COLUMNS]
    y = encoded["gain_label"]

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X, y)
    return model


def predict_candidates(model, df):
    """
    Score a raw (unencoded) dataframe of candidate testcases with an
    already-fitted model. Expects FEATURE_COLUMNS to be present
    (fifo_state must already be populated — for Online this means the
    caller stamps it from the software-tracked occupancy state before
    calling this function, since unexecuted candidates have no
    monitor-observed state yet).

    Returns a copy of df with a new 'predicted_gain' column, sorted
    descending by predicted_gain (same ordering convention as the
    offline script).
    """
    encoded = encode(df)
    X = encoded[FEATURE_COLUMNS]

    out = df.copy()
    out["predicted_gain"] = model.predict_proba(X)[:, 1]
    out = out.sort_values(by="predicted_gain", ascending=False)
    return out


# =========================================================
# Offline script mode — unchanged behavior.
# Running `python train_model.py` does exactly what it did
# before this refactor: reads the coverage log, trains, scores,
# sorts, saves prioritized_tests.csv, model.pkl, priority_plot.png.
# =========================================================
if __name__ == "__main__":
    # STEP 1: Load dataset
    df = pd.read_csv("../results/fifo_coverage_log.csv")
    print("Dataset loaded:")
    print(df.head())

    # STEP 2: Keep required columns
    df = df[["write_en", "read_en", "fifo_state", "data_type", "gain_label"]]

    # STEP 3-6: Train (encoding + fit now happens inside train_rf)
    model = train_rf(df)
    print("Model trained!")

    # STEP 7-8: Predict + sort (now happens inside predict_candidates)
    df_sorted = predict_candidates(model, df)
    print("Top prioritized testcases:")
    print(df_sorted.head())

    # STEP 9: Save prioritized list
    df_sorted.to_csv("prioritized_tests.csv", index=False)
    print("Saved prioritized_tests.csv")

    # STEP 10: Save model
    joblib.dump(model, "model.pkl")
    print("Model saved as model.pkl")

    # STEP 11: Plot graph
    plt.plot(df_sorted["predicted_gain"].values)
    plt.title("FIFO Testcase Priority Curve")
    plt.xlabel("Testcases")
    plt.ylabel("Predicted Coverage Gain")
    plt.savefig("priority_plot.png")
    print("Plot saved as priority_plot.png")
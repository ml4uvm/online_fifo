import pandas as pd
from sklearn.cluster import KMeans

# Dual-mode import: works both when this file is run directly as the
# offline script (`python cluster_tests.py` from inside ml/, where
# train_model is a sibling on sys.path) and when imported as a package
# member (`from ml.cluster_tests import ...`, used by online_sequence.py).
try:
    from train_model import encode, FEATURE_COLUMNS
except ImportError:
    from ml.train_model import encode, FEATURE_COLUMNS

# =========================================================
# Clustering feature set = RF feature columns + predicted_gain.
# Reuses the exact same encode() as train_model.py so clustering
# operates on the same numeric representation the RF was scored
# with — no separate encoding maintained here.
# =========================================================
CLUSTER_FEATURE_COLUMNS = FEATURE_COLUMNS + ["predicted_gain"]


def select_representatives(df_scored, k, random_state=42):
    """
    Given a dataframe that already has a 'predicted_gain' column
    (i.e. the output of train_model.predict_candidates), run KMeans
    over CLUSTER_FEATURE_COLUMNS and pick the highest-predicted_gain
    row from each cluster.

    Used by:
      - Offline pipeline (__main__ below), on the full prioritized
        pool after idle-cycle removal + dedup.
      - Online pipeline (online_sequence.py), on each raw batch of
        RF-scored candidates, once per iteration.

    k is automatically clamped to len(df_scored) so this is safe to
    call on small batches (e.g. Online's batch_size=20) without the
    caller needing to pre-check KMeans' n_samples requirement.

    Does not read or write any files. Returns a dataframe (subset of
    df_scored's rows, original columns preserved, no cluster/encoded
    columns leaked into the caller unless requested).
    """
    n = len(df_scored)
    if n == 0:
        return df_scored.copy()

    k_eff = min(k, n)

    encoded = encode(df_scored)
    encoded["predicted_gain"] = df_scored["predicted_gain"].values
    X = encoded[CLUSTER_FEATURE_COLUMNS]

    kmeans = KMeans(n_clusters=k_eff, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X)

    working = df_scored.copy()
    working["_cluster"] = cluster_labels

    best_idx = working.groupby("_cluster")["predicted_gain"].idxmax()
    representatives = working.loc[best_idx].drop(columns=["_cluster"])

    representatives = representatives.sort_values(
        by="predicted_gain", ascending=False
    )
    return representatives


# =========================================================
# Offline script mode — unchanged behavior.
# Running `python cluster_tests.py` does exactly what it did
# before this refactor: loads prioritized_tests.csv, removes idle
# cycles + duplicates (offline-specific cleaning, NOT part of the
# reusable function since Online's random candidates don't need
# the same filtering), clusters, saves clustered_tests.csv.
# =========================================================
if __name__ == "__main__":
    # Load data
    df = pd.read_csv("prioritized_tests.csv")
    print("Original size:", len(df))

    # ============================================
    # REMOVE IDLE CYCLES (offline-specific cleaning)
    # ============================================
    df = df[(df["write_en"] == 1) | (df["read_en"] == 1)]

    # ============================================
    # REMOVE DUPLICATES (offline-specific cleaning)
    # ============================================
    df = df.drop_duplicates()
    print("After cleaning:", len(df))

    # ============================================
    # SAFE CLUSTER COUNT
    # ============================================
    k = min(len(df), 35)

    best_tests = select_representatives(df, k)

    # ============================================
    # SAVE FOR TEST SEQUENCE
    # ============================================
    best_tests[["write_en", "read_en", "fifo_state", "data_type"]].to_csv(
        "clustered_tests.csv", index=False
    )
    print("Reduced size:", len(best_tests))
    print(best_tests.head())
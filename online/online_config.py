# =========================================================
# Online FIFO Configuration
#
# Every tunable used by OnlineFIFOSequence lives here. Nothing in
# online_sequence.py, env.py, train_model.py, or cluster_tests.py
# hardcodes batch sizes, budgets, thresholds, or feature flags —
# they all read from this module (or, in env.py's case, receive
# values passed in explicitly by the sequence, since env.py stays
# framework-agnostic and does not import this file itself).
# =========================================================

# ---------------------------------------------------------
# Batch / budget control
# ---------------------------------------------------------
# Random candidates generated per iteration (before RF scoring
# and clustering reduce them to representatives).
BATCH_SIZE = 20

# Overall execution budget across all iterations combined. The
# sequence stops once this is exhausted or coverage completes,
# whichever comes first.
#
# Set as a multiple of the DUT's coverage model size (TOTAL_BINS in
# env.py), consistent with the Offline baseline's budget convention
# (36/54/72/108/144 = 1x-4x FIFO's 36 bins) and Hybrid's own default
# (180 = 5x bins). For FIFO (36 bins), 200 (~5.6x) was validated
# across all reported experiments: large enough to show a complete,
# unambiguous plateau in the RF-only ablation (100 straight
# testcases with zero coverage gain), while never becoming a binding
# constraint for the full framework (RF+clustering+gap analyzers),
# which finished in 63-104 testcases in every run — well under this
# cap. There is no evidence in any run that a larger cap would change
# a result; it would only extend an already-flat plateau.
#
# For a different DUT, don't reuse 200 directly — recompute as
# ~5-6x that DUT's own TOTAL_BINS, matching this same convention.
TOTAL_BUDGET = 200

# ---------------------------------------------------------
# Clustering
# ---------------------------------------------------------
# If False, skip KMeans redundancy-reduction entirely — the RF still
# scores and sorts each batch, but ALL batch_budget candidates are
# executed as-is in predicted_gain order, none dropped. Useful for
# an ablation isolating "RF prioritization alone" from "RF +
# clustering", since with this off there's typically little/no
# budget left for the Budget-Completion Gap Analyzer (Role 1) —
# the whole batch gets consumed by RF-selected execution.
ENABLE_CLUSTERING = True

# Representatives are chosen as a ratio of the current batch size
# rather than a fixed count, so behavior stays consistent if
# BATCH_SIZE is changed later (e.g. 20 -> ~11 reps, 40 -> ~22 reps).
# Only used when ENABLE_CLUSTERING is True.
CLUSTER_RATIO = 0.55

# If set to an integer, overrides CLUSTER_RATIO with a fixed
# representative count (still clamped to the batch size internally
# by select_representatives). Leave as None to use the ratio.
CLUSTER_K_FIXED = None


def cluster_k(batch_budget):
    """
    Number of representatives to keep for a given batch_budget.
    Called once per iteration by OnlineFIFOSequence._select_batch().
    """
    if CLUSTER_K_FIXED is not None:
        return min(CLUSTER_K_FIXED, batch_budget)
    return max(1, min(batch_budget, round(batch_budget * CLUSTER_RATIO)))


# ---------------------------------------------------------
# Role 1 — Budget-Completion Gap Analyzer
# ---------------------------------------------------------
# Always fires (when True) on whatever slots clustering left unused
# after RF-selected execution finishes normally. Set False only for
# ablation runs to isolate the RF+clustering contribution alone.
ENABLE_BUDGET_GAP_ANALYZER = True

# ---------------------------------------------------------
# Role 2 — Emergency Gap Analyzer
# ---------------------------------------------------------
# Interrupts RF-selected execution mid-batch if it detects
# stagnation, handing the remaining slots to the Gap Analyzer early
# instead of letting the RF keep picking unproductive testcases.
ENABLE_EMERGENCY_GAP_ANALYZER = True

# Number of consecutive mode=="online_ml" executions inspected when
# checking for stagnation. Emergency detection never fires before
# this many online_ml executions have happened in total.
STAGNATION_WINDOW = 5

# Maximum number of coverage-gain hits allowed within the window
# before it counts as stagnant. 0 = strictest (any single gain
# resets the stagnation signal); raise this to require sustained
# near-zero productivity before intervening.
STAGNATION_THRESHOLD = 0

# ---------------------------------------------------------
# RF training
# ---------------------------------------------------------
# Minimum number of accumulated logged rows required before the RF
# is trained/used at all. Below this, _select_batch() falls back to
# unscored random candidates (always true for iteration 1, and for
# any early iteration if BATCH_SIZE is small relative to this).
MIN_TRAIN_ROWS = 20

# ---------------------------------------------------------
# Intra-batch state re-scoring
# ---------------------------------------------------------
# Measured directly on a real Online run (RF-only ablation): within
# a single batch, all candidates are scored once against a fifo_state
# frozen at batch-generation time, but earlier representatives in the
# same batch execute first and change self.count — so by the time
# later representatives actually run, ~13% of them face a DIFFERENT
# real fifo_state than the one the RF scored them against. Point-
# biserial correlation between predicted_gain and actual gain_label
# was r=0.274 (p=0.001) when the state assumption held, vs r=0.181
# once state-mismatched candidates were mixed back in — i.e. the RF
# genuinely learns a real signal from gain_label, and state drift
# measurably dilutes it.
#
# When True, every not-yet-executed representative is re-scored
# against the CURRENT tracked state immediately before each single
# execution, using the exact same predict_candidates() from
# ml/train_model.py — same model, same features, same training
# logic. This changes WHEN scoring happens relative to execution,
# not WHAT is being scored or how.
#
# Cost: one extra predict_candidates() call per RF-selected execution
# instead of one per batch. RF inference is cheap at this scale
# (single-digit ms for n_estimators=100 on <20 rows), so this is not
# expected to be a meaningful runtime concern.
ENABLE_STATE_RESCORING = True

# ---------------------------------------------------------
# CSV export for analysis
# ---------------------------------------------------------
# Dumps every RF-scored candidate (before clustering) and every
# post-clustering representative to disk across all iterations, each
# tagged with its iteration number. This is the online equivalent of
# the offline pipeline's prioritized_tests.csv / clustered_tests.csv
# — use it to inspect whether the RF is actually ranking candidates
# sensibly (e.g. is predicted_gain meaningfully separating good vs
# bad picks, or is it flat/noisy — which would point at gain_label
# alone being an insufficient training signal).
#
# Iteration 1 writes nothing to either file, since no RF model
# exists yet at that point (candidates are raw/unscored) — this is
# expected, not a bug.
ENABLE_CSV_EXPORT = True
PRIORITIZED_CSV_PATH = "results/online_prioritized_tests.csv"
CLUSTERED_CSV_PATH = "results/online_clustered_tests.csv"

# Per-execution log of what _rescore_remaining() actually picked, right
# before each RF-selected execution — this is what real-time decision-
# making looks like when ENABLE_STATE_RESCORING is True, as opposed to
# PRIORITIZED_CSV_PATH which only captures the stale batch-start scores.
# Rows here are in the exact order online_ml executions appear in
# results/fifo_coverage_log.csv, so they can be matched 1:1 against
# gain_label for a correct correlation analysis under re-scoring.
# Stays empty (header only) whenever ENABLE_STATE_RESCORING is False,
# since _rescore_remaining() is never called in that case.
RESCORED_LOG_CSV_PATH = "results/online_rescored_execution_log.csv"

# ---------------------------------------------------------
# Coverage-aware control
# ---------------------------------------------------------
# Stop the sequence as soon as all bins are covered, even if
# TOTAL_BUDGET has not been exhausted. Mirrors hybrid_config.py's
# ENABLE_EARLY_STOP for consistency across frameworks. Set False for
# an ablation run that keeps consuming the full TOTAL_BUDGET even
# after coverage completes (useful for measuring how much budget
# would otherwise be wasted post-saturation).
ENABLE_EARLY_STOP = True

# ---------------------------------------------------------
# Debug / logging
# ---------------------------------------------------------
DEBUG_PRINT = True
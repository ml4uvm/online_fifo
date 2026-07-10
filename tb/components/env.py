import os
import csv
from collections import deque
from pyuvm import (
    uvm_env, uvm_agent,
    uvm_sequencer
)
from pyuvm.s12_uvm_tlm_interfaces import (
    uvm_analysis_export
)
from tb.components.driver import FIFODriver
from tb.components.monitor import FIFOMonitor
from tb.components.scoreboard import FIFOScoreboard

# =========================================================
# FIFO COVERAGE HELPERS
# =========================================================
def get_fifo_state(full, empty):
    if empty:
        return "EMPTY"
    elif full:
        return "FULL"
    else:
        return "MID"


def classify_data(x):
    if x == 0:
        return "ZERO"
    elif 0 < x < 10:
        return "SMALL"
    else:
        return "LARGE"


def get_bin(write_en, read_en, state, data_type):
    return (
        write_en,
        read_en,
        state,
        data_type
    )


# =========================================================
# GLOBAL COVERAGE TRACKING
# =========================================================
TOTAL_BINS = 2 * 2 * 3 * 3  # 36
covered_bins = set()

# Hybrid support
last_gain_label = 0


def get_current_coverage():
    return len(covered_bins)


def get_last_gain_label():
    return last_gain_label


def is_coverage_complete():
    return len(covered_bins) >= TOTAL_BINS


# =========================================================
# ONLINE SUPPORT — framework-agnostic logging + stagnation API.
#
# Nothing in this module reads online_config.py or any other
# framework-specific config. Callers (e.g. OnlineFIFOSequence)
# are responsible for pulling their own config values and passing
# them in explicitly. This keeps env.py reusable by Offline,
# Hybrid, and Online without env.py knowing which one is running.
# =========================================================

# Full accumulated log, in memory, for the lifetime of the test.
# Mirrors what's written to results/fifo_coverage_log.csv row-for-row,
# but avoids re-parsing the CSV mid-simulation when the Online RF
# needs to retrain on accumulated data.
logged_rows = []


def get_logged_rows():
    """Return the full list of logged row-dicts accumulated so far."""
    return logged_rows


# Rolling window of gain_label values, scoped ONLY to mode=="online_ml"
# executions. Offline/Hybrid never produce this mode, so this stays
# empty (and is_rf_stagnant() stays False) for those frameworks.
recent_ml_gain = deque(maxlen=1)


def configure_stagnation_window(n):
    """
    Set the size of the rolling window used to detect RF stagnation.
    Must be called by the caller (e.g. OnlineFIFOSequence.__init__)
    with its own config value — env.py does not read config itself.
    Resets any previously accumulated window contents.
    """
    global recent_ml_gain
    recent_ml_gain = deque(maxlen=n)


def is_rf_stagnant(threshold=0):
    """
    Return True if the last `window` mode=="online_ml" executions
    produced at most `threshold` coverage-gain hits.
    Returns False until the window is fully populated, so this never
    fires prematurely on the first few executions of a batch.
    """
    if recent_ml_gain.maxlen is None or len(recent_ml_gain) < recent_ml_gain.maxlen:
        return False
    return sum(recent_ml_gain) <= threshold


# =========================================================
# COVERAGE LOGGER
# =========================================================
class CoverageExport(uvm_analysis_export):
    def build_phase(self):
        self.write = self.write

    def start_of_simulation_phase(self):
        os.makedirs(
            "results",
            exist_ok=True
        )
        self.log_file = open(
            "results/fifo_coverage_log.csv",
            "w",
            newline=""
        )
        self.writer = csv.writer(
            self.log_file
        )
        self.writer.writerow([
            "write_en",
            "read_en",
            "fifo_state",
            "data_type",
            "overflow",
            "underflow",
            "cov_gain",
            "gain_label",
            "mode"
        ])

    def write(self, item):
        global last_gain_label

        fifo_state = get_fifo_state(
            item.full, item.empty
        )
        data_type = classify_data(
            item.data_in
        )

        overflow = int(
            item.write_en == 1 and
            item.full == 1
        )
        underflow = int(
            item.read_en == 1 and
            item.empty == 1
        )

        current_bin = get_bin(
            item.write_en,
            item.read_en,
            fifo_state,
            data_type
        )

        old_cov = len(
            covered_bins
        )
        covered_bins.add(
            current_bin
        )
        new_cov = len(
            covered_bins
        )

        coverage_gain = (
            new_cov - old_cov
        )
        gain_label = (
            1 if coverage_gain > 0
            else 0
        )
        last_gain_label = gain_label

        mode = getattr(
            item,
            "mode",
            "random"
        )

        row = [
            item.write_en,
            item.read_en,
            fifo_state,
            data_type,
            overflow,
            underflow,
            coverage_gain,
            gain_label,
            mode
        ]
        self.writer.writerow(row)

        # ---- Online support: in-memory accumulation ----
        logged_rows.append({
            "write_en": item.write_en,
            "read_en": item.read_en,
            "fifo_state": fifo_state,
            "data_type": data_type,
            "overflow": overflow,
            "underflow": underflow,
            "cov_gain": coverage_gain,
            "gain_label": gain_label,
            "mode": mode,
        })

        # ---- Online support: stagnation tracking ----
        # Scoped to online_ml only, so budget-completion and emergency
        # gap-fill executions (which almost always produce gain by
        # construction) don't falsely reset the stagnation signal.
        if mode == "online_ml":
            recent_ml_gain.append(gain_label)

    def final_phase(self):
        self.log_file.close()
        print(
            f"Coverage: "
            f"{len(covered_bins)}/"
            f"{TOTAL_BINS} bins hit"
        )


# =========================================================
# AGENT
# =========================================================
class FIFOAgent(uvm_agent):
    def build_phase(self):
        self.seqr = uvm_sequencer("seqr", self)
        self.driver = FIFODriver("driver", self)

    def connect_phase(self):
        self.driver.seq_item_port.connect(self.seqr.seq_item_export)


class FIFOEnv(uvm_env):
    def build_phase(self):
        self.agent = FIFOAgent("agent", self)
        self.cov_export = CoverageExport("cov_export", self)
        self.scoreboard = FIFOScoreboard("scoreboard", self)

    def connect_phase(self):
        self.agent.driver.ap.connect(self.cov_export)  # Driver -> CoverageExport
        self.agent.driver.ap.connect(self.scoreboard.analysis_export)  # Driver -> Scoreboard
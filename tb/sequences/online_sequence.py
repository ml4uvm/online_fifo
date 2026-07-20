import csv
import os

import pandas as pd

from tb.sequences.sequence import FIFOSequence
from tb.sequences.sequence_item import FIFOSeqItem
from tb.components import env as env_mod

from ml.train_model import train_rf, predict_candidates
from ml.cluster_tests import select_representatives

from online import online_config as cfg


class OnlineFIFOSequence(FIFOSequence):
    """
    Online FIFO sequence — RF retrains every iteration on the full
    accumulated log instead of being trained once (Offline) or
    replayed from a static pool (Hybrid).

    Reused unchanged from FIFOSequence (base class):
        apply_count, state_of, transactions_to_reach, bin_cost,
        pick_cheapest_gap, drive_item, generate_value

    New in this class:
        _select_batch()            — random candidates -> RF score
                                      -> cluster -> representatives
        run_gap_filling_budgeted() — Gap Analyzer capped to a fixed
                                      slot count instead of the full
                                      remaining sequence budget, so it
                                      can be invoked twice per
                                      iteration under two different
                                      roles (see body()).
        body()                     — the iteration loop itself.

    All tunables (batch size, budget, cluster ratio, stagnation
    window/threshold, analyzer enable flags) come from
    online.online_config, never hardcoded here.
    """

    def __init__(self, name="OnlineFIFOSequence",
                 batch_size=None, total_budget=None, depth=8):
        batch_size = cfg.BATCH_SIZE if batch_size is None else batch_size
        total_budget = cfg.TOTAL_BUDGET if total_budget is None else total_budget

        super().__init__(name, total_budget=total_budget,
                          use_hybrid=True, depth=depth)
        self.batch_size = batch_size
        self.rf_model = None

        self._prioritized_file = None
        self._prioritized_writer = None
        self._clustered_file = None
        self._clustered_writer = None
        self._rescored_file = None
        self._rescored_writer = None

    # -----------------------------------------------------------------
    # CSV export — RF-scored candidates and post-clustering
    # representatives, accumulated across all iterations with an
    # `iteration` column. Purely observational: never affects
    # selection, execution, or coverage in any way.
    # -----------------------------------------------------------------
    def _open_csv_writers(self):
        if not cfg.ENABLE_CSV_EXPORT:
            return

        for path in (cfg.PRIORITIZED_CSV_PATH, cfg.CLUSTERED_CSV_PATH,
                     cfg.RESCORED_LOG_CSV_PATH):
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)

        self._prioritized_file = open(cfg.PRIORITIZED_CSV_PATH, "w", newline="")
        self._prioritized_writer = csv.writer(self._prioritized_file)
        self._prioritized_writer.writerow(
            ["iteration", "write_en", "read_en", "fifo_state",
             "data_type", "predicted_gain"]
        )

        self._clustered_file = open(cfg.CLUSTERED_CSV_PATH, "w", newline="")
        self._clustered_writer = csv.writer(self._clustered_file)
        self._clustered_writer.writerow(
            ["iteration", "write_en", "read_en", "fifo_state",
             "data_type", "predicted_gain"]
        )

        self._rescored_file = open(cfg.RESCORED_LOG_CSV_PATH, "w", newline="")
        self._rescored_writer = csv.writer(self._rescored_file)
        self._rescored_writer.writerow(
            ["iteration", "write_en", "read_en", "fifo_state",
             "data_type", "predicted_gain"]
        )

    def _close_csv_writers(self):
        if self._prioritized_file is not None:
            self._prioritized_file.close()
        if self._clustered_file is not None:
            self._clustered_file.close()
        if self._rescored_file is not None:
            self._rescored_file.close()

    def _write_prioritized_rows(self, iteration, df_scored):
        if self._prioritized_writer is None:
            return
        for _, row in df_scored.iterrows():
            self._prioritized_writer.writerow([
                iteration, row["write_en"], row["read_en"],
                row["fifo_state"], row["data_type"], row["predicted_gain"]
            ])

    def _write_clustered_rows(self, iteration, df_reps):
        if self._clustered_writer is None:
            return
        for _, row in df_reps.iterrows():
            self._clustered_writer.writerow([
                iteration, row["write_en"], row["read_en"],
                row["fifo_state"], row["data_type"], row["predicted_gain"]
            ])

    def _write_rescored_row(self, iteration, item):
        if self._rescored_writer is None:
            return
        self._rescored_writer.writerow([
            iteration, item["write_en"], item["read_en"],
            item["fifo_state"], item["data_type"], item["predicted_gain"]
        ])

    # -----------------------------------------------------------------
    # Intra-batch re-scoring — corrects the state-drift confound
    # measured on real runs (see online_config.ENABLE_STATE_RESCORING
    # docstring). Reuses predict_candidates() from ml/train_model.py
    # completely unchanged — this only changes WHEN the RF is asked
    # to score a given candidate, not the model, features, or
    # training logic itself.
    # -----------------------------------------------------------------
    def _rescore_remaining(self, remaining_items):
        """
        Re-score not-yet-executed representatives against the CURRENT
        tracked occupancy state, returning them re-sorted by fresh
        predicted_gain (descending). No-op if there's nothing to
        re-score or no RF model exists yet.
        """
        if not remaining_items or self.rf_model is None:
            return remaining_items

        cur_state = self.state_of(self.count)
        df = pd.DataFrame(remaining_items)
        df["fifo_state"] = cur_state

        df_scored = predict_candidates(self.rf_model, df)
        return df_scored[
            ["write_en", "read_en", "data_type", "fifo_state", "predicted_gain"]
        ].to_dict("records")

    # -----------------------------------------------------------------
    # Batch generation: random candidates -> (optionally) RF + cluster
    # -----------------------------------------------------------------
    def _select_batch(self, batch_budget, iteration):
        """
        Generate `batch_budget` random candidates. If an RF model
        exists yet (see MIN_TRAIN_ROWS gate in body()), score them
        via the shared ml/ pipeline, then cluster down to
        representatives (default) or, if cfg.ENABLE_CLUSTERING is
        False, return all scored candidates unreduced. Falls back to
        all raw candidates unscored when no model is trained yet
        (first iteration, or accumulated log too small).

        fifo_state for each candidate is stamped from the current
        software-tracked occupancy state, since unexecuted candidates
        have no monitor-observed state — this is the same
        approximation Hybrid's Phase 1 already makes implicitly by
        replaying a static pool regardless of true current state.

        Returns a list of plain dicts: {write_en, read_en, data_type},
        ready to be passed straight into drive_item().
        """
        candidates = []
        for _ in range(batch_budget):
            item = FIFOSeqItem("cand")
            item.randomize()
            candidates.append({
                "write_en": item.write_en,
                "read_en": item.read_en,
                "data_type": item.data_type,
            })

        if self.rf_model is None:
            return candidates

        cur_state = self.state_of(self.count)
        df = pd.DataFrame(candidates)
        df["fifo_state"] = cur_state

        df_scored = predict_candidates(self.rf_model, df)
        self._write_prioritized_rows(iteration, df_scored)

        if not cfg.ENABLE_CLUSTERING:
            # RF prioritization only — skip redundancy reduction,
            # execute every candidate in predicted_gain order.
            return df_scored[["write_en", "read_en", "data_type"]].to_dict("records")

        k = cfg.cluster_k(batch_budget)
        df_reps = select_representatives(df_scored, k)
        self._write_clustered_rows(iteration, df_reps)

        return df_reps[["write_en", "read_en", "data_type"]].to_dict("records")

    # -----------------------------------------------------------------
    # Gap Analyzer, budget-capped and mode-tagged.
    # Reuses pick_cheapest_gap / transactions_to_reach from the base
    # class unchanged — this is purely a slot-accounting wrapper so it
    # can be called twice per iteration (Role 1 and Role 2) with
    # distinct mode tags for later analysis.
    # -----------------------------------------------------------------
    async def run_gap_filling_budgeted(self, budget, mode):
        """
        Consume up to `budget` execution slots via the cheapest-gap-
        first strategy, tagging every produced transaction (preamble
        and target alike) with `mode`.

        Returns the number of slots actually consumed — may be less
        than `budget` if no uncovered bins remain, or if the cheapest
        remaining gap costs more than the slots left in this call.
        """
        consumed = 0
        while consumed < budget and not env_mod.is_coverage_complete():
            gap = self.pick_cheapest_gap()
            if gap is None:
                break

            write_en, read_en, state, data_type, preamble, cost = gap
            if cost > (budget - consumed):
                break

            for (p_we, p_re, p_dt) in preamble:
                await self.drive_item(p_we, p_re, p_dt, mode=mode)
                consumed += 1

            await self.drive_item(write_en, read_en, data_type, mode=mode)
            consumed += 1

        return consumed

    # -----------------------------------------------------------------
    # Retrain on everything accumulated so far (no CSV re-parse).
    # -----------------------------------------------------------------
    def _retrain(self):
        rows = env_mod.get_logged_rows()
        if len(rows) < cfg.MIN_TRAIN_ROWS:
            return
        df_log = pd.DataFrame(rows)[
            ["write_en", "read_en", "fifo_state", "data_type", "gain_label"]
        ]
        self.rf_model = train_rf(df_log)

    # -----------------------------------------------------------------
    # Loop-continuation check, honoring ENABLE_EARLY_STOP.
    # -----------------------------------------------------------------
    def _should_continue(self):
        if self.executed >= self.total_budget:
            return False
        if cfg.ENABLE_EARLY_STOP and env_mod.is_coverage_complete():
            return False
        return True

    # -----------------------------------------------------------------
    # Entry point — iteration loop
    # -----------------------------------------------------------------
    async def body(self):
        env_mod.configure_stagnation_window(cfg.STAGNATION_WINDOW)
        self._open_csv_writers()

        iteration = 0
        while self._should_continue():
            iteration += 1
            batch_budget = min(self.batch_size, self.total_budget - self.executed)
            if batch_budget <= 0:
                break

            selected = self._select_batch(batch_budget, iteration)

            slots_used = 0
            emergency_triggered = False

            # ---- RF-selected execution, one at a time, re-scoring
            #      whatever's left against the CURRENT state before
            #      each pick (see ENABLE_STATE_RESCORING), with a
            #      stagnation check after every transaction (Role 2) ----
            remaining = list(selected)
            while remaining and self._should_continue():
                if cfg.ENABLE_STATE_RESCORING:
                    remaining = self._rescore_remaining(remaining)

                item = remaining.pop(0)

                if cfg.ENABLE_STATE_RESCORING and "predicted_gain" in item:
                    self._write_rescored_row(iteration, item)

                await self.drive_item(
                    item["write_en"], item["read_en"], item["data_type"],
                    mode="online_ml"
                )
                slots_used += 1

                if (cfg.ENABLE_EMERGENCY_GAP_ANALYZER
                        and env_mod.is_rf_stagnant(cfg.STAGNATION_THRESHOLD)):
                    emergency_triggered = True
                    break

            remaining_slots = batch_budget - slots_used

            # ---- Role 2: Emergency Gap Analyzer ----
            # Only fires if stagnation was detected mid-batch AND
            # representatives remain unexecuted.
            if (emergency_triggered
                    and cfg.ENABLE_EMERGENCY_GAP_ANALYZER
                    and remaining_slots > 0):
                used = await self.run_gap_filling_budgeted(
                    remaining_slots, mode="online_gap_emergency"
                )
                slots_used += used
                remaining_slots = batch_budget - slots_used

            # ---- Role 1: Budget-Completion Gap Analyzer ----
            # Always runs (if enabled) on whatever slots are still
            # unused after the above — this is the "always executed"
            # path regardless of whether Role 2 fired.
            if cfg.ENABLE_BUDGET_GAP_ANALYZER and remaining_slots > 0:
                await self.run_gap_filling_budgeted(
                    remaining_slots, mode="online_gap_budget"
                )

            # ---- Retrain on the full accumulated log ----
            self._retrain()

            # ---- Always-on progress print (testcase usage) ----
            print(
                f"[Online FIFO] Iteration {iteration}: "
                f"{self.executed}/{self.total_budget} testcases executed "
                f"(this iteration: {slots_used}) | "
                f"Coverage: {env_mod.get_current_coverage()}/{env_mod.TOTAL_BINS} bins"
            )

            if cfg.DEBUG_PRINT:
                print(
                    f"[ONLINE] iter={iteration} "
                    f"executed={self.executed}/{self.total_budget} "
                    f"bins={env_mod.get_current_coverage()}/{env_mod.TOTAL_BINS} "
                    f"emergency={emergency_triggered}"
                )

        self._close_csv_writers()

        # ---- Final summary ----
        reached_full_coverage = env_mod.is_coverage_complete()
        print(
            f"[Online FIFO] DONE — "
            f"{self.executed} testcases used "
            f"(budget was {self.total_budget}) | "
            f"Final coverage: {env_mod.get_current_coverage()}/{env_mod.TOTAL_BINS} bins "
            f"({'100% reached' if reached_full_coverage else 'budget exhausted before 100%'})"
        )
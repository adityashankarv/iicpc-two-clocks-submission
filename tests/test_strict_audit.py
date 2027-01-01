"""Dependency-free regression tests against the stored practice evidence."""
import copy
import json
import unittest
from pathlib import Path

from scripts.audit_practice import EvidenceError, audit, unique_object

ROOT = Path(__file__).resolve().parents[1]
PATHS = ("results/practice.json", "data/public-inputs.json",
         "results/oracle_t4_fp16.json", "results/practice_counters.json")


class EvidenceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "data/public-inputs.json"
        if not path.is_file():
            from twoclocks.kit import missing_message
            raise unittest.SkipTest(missing_message(path))
        cls.original = [json.loads((ROOT / p).read_text()) for p in PATHS]

    def data(self):
        return copy.deepcopy(self.original)

    def test_existing_recorded_evidence(self):
        result = audit(*self.data())
        self.assertEqual(result["verified_trials"], 18)
        # Canonical results/practice.json = final T4 reproduce run of submitted commit a8a6a23 (README command, no env flags).
        # The previous canonical A_auto run is in results/historical_t4_A_auto_deb63d7/.
        self.assertAlmostEqual(result["workloads"]["burst"]["speedup"], 2.2679, places=3)
        self.assertAlmostEqual(result["workloads"]["pressure"]["speedup"], 1.6318, places=3)
        for row in result["workloads"].values():
            self.assertTrue(all(row["guards"].values()))

    def assert_rejected(self, edit, message):
        data = self.data()
        edit(data)
        with self.assertRaisesRegex(EvidenceError, message):
            audit(*data)

    def test_missing_request(self):
        def edit(d):
            t = d[0]["workloads"]["burst"]["optimized"]["trials"][0]
            for field in ("token_ids", "scheduled_arrival_ms", "commit_ms"):
                del t[field]["b0"]
        self.assert_rejected(edit, "request IDs differ")

    def test_missing_independent_oracle_request(self):
        self.assert_rejected(lambda d: d[2]["oracle"]["burst"].pop("b0"), "oracle request IDs differ")

    def test_wrong_token(self):
        def edit(d):
            d[0]["workloads"]["burst"]["optimized"]["trials"][0]["token_ids"]["b0"][0] += 1
        self.assert_rejected(edit, "tokens do not equal")

    def test_short_commit_budget(self):
        self.assert_rejected(lambda d: d[0]["workloads"]["burst"]["optimized"]["trials"][0]
                             ["commit_ms"]["b0"].pop(), "commit count")

    def test_non_finite_timestamp(self):
        def edit(d):
            d[0]["workloads"]["burst"]["optimized"]["trials"][0]["commit_ms"]["b0"][0] = float("nan")
        self.assert_rejected(edit, "timestamp invalid")

    def test_early_commit(self):
        def edit(d):
            d[0]["workloads"]["burst"]["optimized"]["trials"][0]["commit_ms"]["b4"][0] = 79
        self.assert_rejected(edit, "precedes scheduled arrival")

    def test_trial_missing(self):
        self.assert_rejected(lambda d: d[0]["workloads"]["burst"]["optimized"]["trials"].pop(),
                             "exactly three trials")

    def test_deadline_violation(self):
        def edit(d):
            d[3]["workloads"]["burst"]["optimized"]["trials"][0]["replay_ms"] = 90001
        self.assert_rejected(edit, "deadline exceeded")

    def test_pressure_trigger_violation(self):
        def edit(d):
            d[3]["workloads"]["pressure"]["optimized"]["trials"][0]["trigger_ms"] += 1
        self.assert_rejected(edit, "pressure trigger mismatch")

    def test_decode_counter_drift(self):
        def edit(d):
            d[3]["workloads"]["burst"]["optimized"]["trials"][0]["counters"]["decode_forwards"] += 1
        self.assert_rejected(edit, "decode-forward counter mismatch")

    def test_environment_mismatch(self):
        def edit(d):
            d[3]["environment"]["gpu"] = "Other GPU"
        self.assert_rejected(edit, "environment mismatch")

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(EvidenceError, "duplicate key"):
            json.loads('{"a":1,"a":2}', object_pairs_hook=unique_object)



    def test_exact_streams_accounting_accepted(self):
        d = self.data()
        ct = d[3]["workloads"]["pressure"]["optimized"]["trials"][0]
        # Convert trace to exact-stream + per-step rebuild_forwards accounting (0 rebuilds, up to 4 exact streams)
        total_ef = 0
        total_df = 0
        for s in ct["trace"]:
            ef = min(4, s["decode_batch"])
            bf = 1 if s["decode_batch"] > ef else 0
            s["exact_stream_forwards"] = ef
            s["rebuild_forwards"] = 0
            s["decode_forwards"] = bf + ef
            total_ef += ef
            total_df += s["decode_forwards"]
        ct["counters"]["exact_stream_forwards"] = total_ef
        ct["counters"]["decode_forwards"] = total_df
        ct["counters"]["hedge_extra_forwards"] = 0
        result = audit(*d)
        self.assertEqual(result["verified_trials"], 18)

    def test_exact_streams_mismatch_rejected(self):
        def edit(d):
            ct = d[3]["workloads"]["pressure"]["optimized"]["trials"][0]
            for s in ct["trace"]:
                ef = min(4, s["decode_batch"])
                bf = 1 if s["decode_batch"] > ef else 0
                s["exact_stream_forwards"] = ef
                s["rebuild_forwards"] = 0
                s["decode_forwards"] = bf + ef
            # Corrupt one step's decode_forwards without changing counter sum
            for s in ct["trace"]:
                if s["decode_batch"] >= 5:
                    s["decode_forwards"] += 1
                    break
            ct["counters"]["exact_stream_forwards"] = sum(s["exact_stream_forwards"] for s in ct["trace"])
            ct["counters"]["decode_forwards"] = sum(s["decode_forwards"] for s in ct["trace"])
            ct["counters"]["hedge_extra_forwards"] = 0
        self.assert_rejected(edit, "variant decode-forward accounting mismatch")

    def test_exact_streams_exceeds_batch_rejected(self):
        def edit(d):
            ct = d[3]["workloads"]["pressure"]["optimized"]["trials"][0]
            for s in ct["trace"]:
                if s["decode_batch"] > 0:
                    s["exact_stream_forwards"] = s["decode_batch"] + 1
                    break
        self.assert_rejected(edit, "invalid exact_stream_forwards")

    def test_exact_streams_in_ablation_rejected(self):
        def edit(d):
            ct = d[3]["workloads"]["pressure"]["ablation"]["trials"][0]
            for s in ct["trace"]:
                if s["decode_batch"] > 0:
                    s["exact_stream_forwards"] = 1
                    break
        self.assert_rejected(edit, "unexpected exact_stream_forwards")

    def test_exact_streams_counter_sum_mismatch_rejected(self):
        def edit(d):
            ct = d[3]["workloads"]["pressure"]["optimized"]["trials"][0]
            ct["counters"]["exact_stream_forwards"] = 1
        self.assert_rejected(edit, "exact-stream forward counter mismatch")
    def test_t4_rerun_hardened_artifacts_still_pass(self):
        """25 Dec T4 rerun of the hardened engine (legacy traces without per-step rebuild_forwards)."""
        base = ROOT / "results/t4_rerun_hardened"
        inputs = json.loads((ROOT / "data/public-inputs.json").read_text())
        oracle = json.loads((base / "oracle_t4_fp16.json").read_text())
        for cfg in ("A_auto", "B_none", "C_overlap"):
            practice = json.loads((base / cfg / "practice.json").read_text())
            counters = json.loads((base / cfg / "practice_counters.json").read_text())
            self.assertEqual(audit(practice, inputs, oracle, counters)["verified_trials"], 18, cfg)

    def _exact_stream_trial(self, d, rebuild_steps=0):
        """Rewrite pressure optimized trial 0 as exact streams (<=4 B=1) + one batched forward + rebuilds."""
        ct = d[3]["workloads"]["pressure"]["optimized"]["trials"][0]
        left = rebuild_steps
        for s in ct["trace"]:
            ef = min(4, s["decode_batch"])
            bf = 1 if s["decode_batch"] > ef else 0
            rb = 0
            if left and s["decode_batch"] > 0:
                rb, left = 2, left - 1
            s["exact_stream_forwards"] = ef
            s["rebuild_forwards"] = rb
            s["decode_forwards"] = bf + ef + rb
        ct["counters"]["exact_stream_forwards"] = sum(s["exact_stream_forwards"] for s in ct["trace"])
        ct["counters"]["decode_forwards"] = sum(s["decode_forwards"] for s in ct["trace"])
        ct["counters"]["hedge_extra_forwards"] = sum(s["rebuild_forwards"] for s in ct["trace"])
        return ct

    def test_exact_streams_plus_rebuilds_accepted(self):
        d = self.data()
        self._exact_stream_trial(d, rebuild_steps=3)
        self.assertEqual(audit(*d)["verified_trials"], 18)

    def test_rebuild_counter_mismatch_rejected(self):
        def edit(d):
            ct = self._exact_stream_trial(d, rebuild_steps=3)
            ct["counters"]["hedge_extra_forwards"] += 1
        self.assert_rejected(edit, "rebuild-forward counter mismatch")

    def test_unexplained_extra_forward_with_rebuild_field_rejected(self):
        def edit(d):
            ct = self._exact_stream_trial(d, rebuild_steps=0)
            ct["counters"]["hedge_extra_forwards"] = 5  # claims hedge extras, but no step records them
            s = next(s for s in ct["trace"] if s["decode_batch"] > 0)
            s["decode_forwards"] += 1
            ct["counters"]["decode_forwards"] += 1
        self.assert_rejected(edit, "variant decode-forward accounting mismatch")

    def test_negative_rebuild_forwards_rejected(self):
        def edit(d):
            ct = self._exact_stream_trial(d, rebuild_steps=0)
            s = next(s for s in ct["trace"] if s["decode_batch"] > 0)
            s["rebuild_forwards"] = -1
            s["decode_forwards"] -= 1
            ct["counters"]["decode_forwards"] -= 1
        self.assert_rejected(edit, "invalid rebuild_forwards")


if __name__ == "__main__":
    unittest.main()

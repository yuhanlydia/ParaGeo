"""Native analysis contracts; authored and statically parsed, not cloud-executed."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_attribute_audio_b.py"
SPEC = importlib.util.spec_from_file_location("attribute_audio_b_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)
from run_attribute_audio_b_judge import parse_detection, planned_tasks


def fixture():
    items = []
    for source in range(20):
        for repeat in (1, 2):
            for arm in analysis.ARMS:
                slug = arm.split("__", 1)[1] if arm != "N" else None
                pg = arm.startswith("PG__")
                duration = 1.2 if pg and slug == "slow_pace" else .8 if pg and slug == "fast_pace" else 1.
                row = {"item_id": f"s{source}:r{repeat}:{arm}", "pair_id": f"s{source}:r{repeat}",
                       "content_id": f"s{source}", "repeat": repeat, "arm": arm,
                       "seed": source * 10 + repeat, "decode_seed": source * 100 + repeat,
                       "source_audio_sha256": f"wav{source}", "input_audio_token_ids_sha256": f"tokens{source}",
                       "stage_status": {stage: "complete" for stage in analysis.STAGES},
                       "artifact_issues": [], "asr_complete": True, "wer": 0.,
                       "stop_trace": {"hit_token_limit": False}, "duration_s": duration,
                       "speech_span": {"valid": True, "active_span_s": duration, "silence_fraction": 0.},
                       "judge": {}}
                for trait in ("fearful", "sad"):
                    if arm == "N" or slug == trait:
                        row["judge"][trait] = {"status": "complete", "detected": pg}
                items.append(row)
    tasks = planned_tasks({"items": items})
    results = {task["task_id"]: {"status": "complete"} for task in tasks}
    return items, tasks, results


class AttributeAudioAnalysisTests(unittest.TestCase):
    def test_retained_history_overlap_changes_disclosure_not_denominator(self):
        items, tasks, results = fixture()
        summary = analysis.summarize(items, tasks, results)
        original_effects = copy.deepcopy(summary["attributes"])
        prep = {"protocol_revision": "attribute_audio_b_v2_source_recovery",
                "source_policy": {"actual_reference_history": "retain_and_disclose"},
                "source_novelty": {"source_count": 20, "history_overlap_count": 1,
                    "history_overlap_content_ids": ["s16"], "history_nonoverlap_count": 19,
                    "history_nonoverlap_content_ids": [f"s{i}" for i in range(20) if i != 16],
                    "all_actual_contents_unseen_within_audited_history": False,
                    "scope": "fixed_20_audio_inputs_not_all_unseen_contents",
                    "sources": [{"historical_sources": ["/private/history.json"],
                                 "reference_text": "Private reference text"}]}}
        analysis.attach_source_scope(summary, prep)
        self.assertEqual(summary["attributes"], original_effects)
        self.assertEqual(summary["independent_sources"], 20)
        self.assertEqual(summary["planned_outputs"], 360)
        self.assertNotIn("sources", summary["source_novelty"])
        report = analysis.report_markdown(summary)
        self.assertIn("Actual transcripts matching audited history | 1", report)
        self.assertIn("No exact normalized match found in audited history | 19", report)
        self.assertIn("all-unseen-content", report)
        self.assertNotIn("/private/history.json", report)

    def test_fixed_joint_grid_and_sentence_denominator(self):
        items, tasks, results = fixture()
        summary = analysis.summarize(items, tasks, results)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["independent_sources"], 20)
        self.assertEqual(summary["planned_outputs"], 360)
        self.assertEqual(summary["coverage"]["judge_planned"], 240)
        for row in summary["attributes"].values():
            self.assertEqual(row["methods"]["PG"]["joint_successes"], 40)
            self.assertEqual(row["methods"]["Random"]["joint_successes"], 0)
            self.assertEqual(len(row["source_results"]), 20)
            self.assertEqual(row["joint_difference"], 1.)

    def test_failed_baseline_retained_for_every_target(self):
        items, tasks, results = fixture()
        baseline = next(row for row in items if row["content_id"] == "s0" and row["repeat"] == 1 and row["arm"] == "N")
        baseline["wer"] = 1.2
        summary = analysis.summarize(items, tasks, results)
        for row in summary["attributes"].values():
            self.assertEqual(row["methods"]["PG"]["joint_successes"], 39)
            self.assertEqual(row["methods"]["PG"]["joint_rate"], 39 / 40)
            self.assertEqual(row["planned_pairs"], 40)
            source = next(value for value in row["source_results"] if value["content_id"] == "s0")
            self.assertEqual(source["PG_minus_Random"], .5)

    def test_infrastructure_gap_withholds_inference_without_dropping_rows(self):
        items, tasks, results = fixture()
        items[1]["stage_status"]["asr"] = "technical_failed"
        items[1]["asr_complete"] = False
        items[1]["wer"] = None
        summary = analysis.summarize(items, tasks, results)
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["coverage"]["asr_terminal"], 359)
        self.assertEqual(summary["attributes"]["slow_pace"]["planned_pairs"], 40)
        for row in summary["attributes"].values():
            self.assertIsNone(row["sentence_bootstrap_95_ci"])
            self.assertIsNone(row["holm_adjusted_p"])

    def test_token_limit_fails_content_even_with_zero_wer(self):
        items, _, _ = fixture()
        candidate = items[1]
        self.assertTrue(analysis.content_ok(candidate))
        candidate["stop_trace"]["hit_token_limit"] = True
        self.assertFalse(analysis.content_ok(candidate))

    def test_unpaired_seed_is_rejected(self):
        items, _, _ = fixture()
        items[1]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            analysis.paired_outcomes(items)

    def test_missing_arm_cannot_shrink_denominator(self):
        items, _, _ = fixture()
        with self.assertRaisesRegex(ValueError, "entire 360"):
            analysis.paired_outcomes(items[:-1])

    def test_energy_trim_removes_edges_but_keeps_internal_pause(self):
        import numpy as np
        samples = np.concatenate([np.zeros(100), np.full(200, .1), np.zeros(100), np.full(200, .1), np.zeros(100)])
        measured = analysis.energy_span(samples, 1000)
        self.assertTrue(measured["valid"])
        self.assertAlmostEqual(measured["active_span_s"], .5)
        self.assertAlmostEqual(measured["total_duration_s"], .7)
        self.assertAlmostEqual(measured["silence_fraction"], 3 / 7)
        self.assertTrue(measured["internal_pauses_retained"])

    def test_added_edge_silence_does_not_create_slow_success(self):
        import numpy as np
        baseline = {"speech_span": analysis.energy_span(np.full(1000, .1), 1000)}
        padded = {"speech_span": analysis.energy_span(np.concatenate([np.zeros(1000), np.full(1000, .1), np.zeros(1000)]), 1000)}
        target = analysis.target_measurement(padded, baseline, "slow_pace")
        self.assertTrue(target["available"])
        self.assertFalse(target["success"])
        self.assertAlmostEqual(target["duration_ratio"], 1.)

    def test_silence_and_nonfinite_waveforms_are_invalid(self):
        import numpy as np
        self.assertFalse(analysis.energy_span(np.zeros(100), 1000)["valid"])
        self.assertFalse(analysis.energy_span(np.array([float("nan")]), 1000)["valid"])

    def test_single_trait_questions_are_strict_and_finite(self):
        self.assertTrue(parse_detection(" YES. "))
        self.assertFalse(parse_detection("NO"))
        self.assertIsNone(parse_detection("Probably yes, but unclear."))
        items, tasks, _ = fixture()
        self.assertEqual(len(tasks), 240)
        self.assertEqual(sum(task["item_id"].endswith(":N") for task in tasks), 80)
        candidate = next(row for row in items if row["arm"] == "PG__fearful")
        baseline = next(row for row in items if row["arm"] == "N")
        candidate["judge"]["fearful"] = {"status": "parse_failed", "detected": None}
        target = analysis.target_measurement(candidate, baseline, "fearful")
        self.assertFalse(target["available"])
        self.assertFalse(target["success"])

    def test_unparseable_judge_response_withholds_inference(self):
        items, tasks, results = fixture()
        task = next(task for task in tasks if "PG__fearful" in task["item_id"])
        candidate = next(row for row in items if row["item_id"] == task["item_id"])
        candidate["judge"]["fearful"] = {"status": "parse_failed", "detected": None}
        results[task["task_id"]] = {"status": "parse_failed", "detected": None}
        summary = analysis.summarize(items, tasks, results)
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["coverage"]["judge_terminal"], 239)
        self.assertEqual(summary["coverage"]["judge_status_counts"]["parse_failed"], 1)
        for row in summary["attributes"].values():
            self.assertIsNone(row["sentence_bootstrap_95_ci"])
            self.assertIsNone(row["holm_adjusted_p"])
            self.assertFalse(row["evidence_of_advantage"])

    def test_existing_baseline_emotion_does_not_count_as_new_control(self):
        items, tasks, results = fixture()
        baseline = next(row for row in items if row["content_id"] == "s0" and row["repeat"] == 1 and row["arm"] == "N")
        baseline["judge"]["fearful"]["detected"] = True
        summary = analysis.summarize(items, tasks, results)
        fear = summary["attributes"]["fearful"]
        self.assertEqual(fear["planned_pairs"], 40)
        self.assertEqual(fear["N_target_detected"], 1)
        self.assertEqual(fear["methods"]["PG"]["joint_successes"], 39)
        self.assertEqual(fear["methods"]["PG"]["emotion_detection"]["candidate_YES"], 40)
        self.assertEqual(fear["methods"]["PG"]["emotion_detection"]["NO_to_YES"], 39)
        self.assertEqual(fear["methods"]["Random"]["emotion_detection"]["YES_to_NO"], 1)
        cell = next(row for row in summary["paired_outcomes"] if row["attribute_slug"] == "fearful"
                    and row["content_id"] == "s0" and row["repeat"] == 1)
        self.assertFalse(cell["methods"]["PG"]["joint_success"])
        self.assertFalse(cell["methods"]["Random"]["joint_success"])

    def test_exact_sign_flip_and_four_test_adjustment(self):
        self.assertAlmostEqual(analysis.exact_sign_flip([1.] * 20), 1 / (2 ** 20))
        self.assertEqual(analysis.exact_sign_flip([0.] * 20), 1.)
        self.assertEqual(analysis.exact_sign_flip([-1.] * 20), 1.)
        with self.assertRaisesRegex(ValueError, "twenty"):
            analysis.exact_sign_flip([1.] * 40)
        adjusted = analysis.holm_adjust({"a": .01, "b": .02, "c": .03, "d": .2})
        self.assertAlmostEqual(adjusted["a"], .04)
        self.assertAlmostEqual(adjusted["b"], .06)
        self.assertAlmostEqual(adjusted["c"], .06)
        self.assertAlmostEqual(adjusted["d"], .2)

    def test_stage_identity_uses_generation_seal_not_derived_row_seal(self):
        planned = {"item_id": "item", "arm": "N"}
        generation = {**planned, "audio_token_ids": [1, 2], "raw_token_ids": [152354, 152355]}
        generation["record_hash"] = analysis.canonical_hash(generation)
        stage = {**generation, "runtime_lock_sha256": "runtime", "measurement_stage": "decode",
                 "audio_id": analysis.stage_key(planned), "status": "complete", "duration_s": 1.}
        analysis.verify_record(generation)
        with self.assertRaises(ValueError):
            analysis.verify_record(stage)
        analysis.check_stage_row(stage, planned, generation, "runtime", "decoded")
        changed = copy.deepcopy(stage)
        changed["audio_token_ids"] = [999]
        with self.assertRaisesRegex(ValueError, "token identity"):
            analysis.check_stage_row(changed, planned, generation, "runtime", "decoded")


if __name__ == "__main__":
    unittest.main()

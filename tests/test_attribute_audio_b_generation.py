"""Native-host regression contracts; authored only, not executed by cloud authors."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]


def load_script(name):
    specification = importlib.util.spec_from_file_location(name + "_under_test", PROJECT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


runner = load_script("run_attribute_audio_b_generation")
pipeline = load_script("run_attribute_audio_b_pipeline")
SLUGS = ("slow_pace", "fearful", "sad", "fast_pace")
ARMS = ("N",) + tuple(f"{method}__{slug}" for slug in SLUGS for method in ("PG", "Random"))


def planned_rows():
    return [{"item_id": f"fresh:{source:02d}::r{repeat}::{arm}",
             "content_id": f"fresh:{source:02d}", "pair_id": f"fresh:{source:02d}::r{repeat}",
             "repeat": repeat, "arm": arm, "direction_key": None if arm == "N" else arm,
             "intervention_scale": 0.0 if arm == "N" else 0.5,
             "seed": source * 10 + repeat, "decode_seed": 1000 + source * 10 + repeat}
            for source in range(20) for repeat in (1, 2) for arm in ARMS]


def audit(row):
    zero = row["arm"] == "N"
    return {"complete": True, "scale": 0.0 if zero else 0.5, "prefill_forwards": 1,
            "decode_outputs_identical": True, "q_unchanged": True, "non_audio_positions_unchanged": True,
            "zero_strength_exact_noop": True if zero else None,
            "trace": [{"phase": "prefill", "k_delta_norm": 0.0 if zero else 1.0, "v_delta_norm": 0.0}]}


def record(row, status="complete"):
    return runner.seal_record({**row, "status": status, "runtime_lock_sha256": "runtime",
        "intervention_scope": runner.SCOPE, "source_audio_intervention": audit(row),
        "raw_token_ids": [4, 152353, 151336], "audio_token_ids": [0], "transcript": "output"})


class InterventionContracts(unittest.TestCase):
    def test_all_attributes_use_their_own_positive_direction(self):
        rows = planned_rows()
        self.assertEqual(len(rows), 360)
        for row in rows:
            self.assertEqual(runner.expected_scale(row), 0.0 if row["arm"] == "N" else 0.5)
            runner.checked_intervention_audit(audit(row), row)
        for slug in SLUGS:
            self.assertEqual(sum(r["direction_key"] == "PG__" + slug for r in rows), 40)
            self.assertEqual(sum(r["direction_key"] == "Random__" + slug for r in rows), 40)

    def test_zero_observation_and_nonzero_effect_are_both_checked(self):
        neutral, steered = planned_rows()[:2]
        cases = ((neutral, "zero_strength_exact_noop", False), (steered, "trace", []),
                 (steered, "decode_outputs_identical", False), (steered, "prefill_forwards", 2),
                 (steered, "non_audio_positions_unchanged", False), (steered, "scale", -0.5))
        for row, field, value in cases:
            altered = audit(row)
            altered[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.checked_intervention_audit(altered, row)

    def test_record_resume_preserves_identity_and_failure(self):
        row = planned_rows()[1]
        runner.checked_existing(record(row), row, "runtime")
        runner.checked_existing(record(row, "generation_failed"), row, "runtime")
        for field, value in (("direction_key", "PG__sad"), ("intervention_scale", -0.5),
                             ("runtime_lock_sha256", "other"), ("intervention_scope", "all_positions")):
            altered = runner.seal_record({**record(row), field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.checked_existing(altered, row, "runtime")
        altered = deepcopy(record(row))
        altered["audio_token_ids"] = [99]
        with self.assertRaises(ValueError):
            runner.checked_existing(altered, row, "runtime")

    def test_stop_metadata_retains_token_limit_and_eos(self):
        self.assertTrue(runner.stop_trace([1, 2], [], 2, 9, {9})["hit_token_limit"])
        self.assertTrue(runner.stop_trace([1, 9], [0], 8, 9, {9})["last_token_is_native_eos"])
        self.assertIsNone(runner.stop_trace([], [], 8, None, set())["first_parser_stop_index"])

    def test_complete_resume_does_not_load_or_import_models(self):
        rows = planned_rows()
        prep, lock = {"items": rows, "planned_outputs": 360}, {}
        runtime = types.SimpleNamespace(validate_runtime=lambda root: (prep, lock, "runtime"),
                                        validate_panel=lambda prep, lock: None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row in rows:
                runner.atomic_write_json(root / "generation" / runner.canonical_hash(row["item_id"]) / "record.json", record(row))
            with mock.patch.dict(sys.modules, {"attribute_audio_b_runtime": runtime, "torch": None,
                                               "numpy": None, "run_rebuttal_gpu": None}):
                runner.main(["--root", str(root)])
            saved = json.loads((root / "generation/complete.json").read_text())
            self.assertEqual(saved["count"], 360)

    def test_unknown_attempt_stops_before_model_loading(self):
        rows = planned_rows()
        prep, lock = {"items": rows, "planned_outputs": 360}, {}
        runtime = types.SimpleNamespace(validate_runtime=lambda root: (prep, lock, "runtime"),
                                        validate_panel=lambda prep, lock: None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "generation" / runner.canonical_hash(rows[0]["item_id"]) / "attempt.json"
            runner.atomic_write_json(path, {"unreconciled": True})
            with mock.patch.dict(sys.modules, {"attribute_audio_b_runtime": runtime, "torch": None,
                                               "numpy": None, "run_rebuttal_gpu": None}):
                with self.assertRaisesRegex(RuntimeError, "Interrupted attempt"):
                    runner.main(["--root", str(root)])
            self.assertTrue(json.loads(path.read_text())["unreconciled"])


class PipelineContracts(unittest.TestCase):
    def test_one_subprocess_per_whole_panel_stage_and_no_batch_filter(self):
        lock = {"environments": {"glm": {"executable": "/env/glm/python"},
                                  "asr": {"executable": "/env/asr/python"}},
                "owner": {"generation_launch_min_free_mib": 20000,
                          "evaluation_launch_min_free_mib": 12000,
                          "review_launch_min_free_mib": 14000}}
        stages = list(pipeline.commands(Path("/frozen/run"), lock))
        self.assertEqual([name for name, _, _ in stages],
                         ["generation", "decode", "asr", "acoustics", "judge", "analysis"])
        self.assertEqual(sum("run_attribute_audio_b_generation.py" in " ".join(command)
                             for _, command, _ in stages), 1)
        self.assertTrue(all("--content-id" not in command for _, command, _ in stages))
        self.assertIn("/frozen/run/generation/records.jsonl", stages[1][1])
        self.assertIn("/frozen/run/decoded/records.jsonl", stages[2][1])
        self.assertEqual(stages[-2][2], 14000)

    def test_completion_depends_on_measured_coverage_not_exit_code(self):
        coverage = {"planned_outputs": 360, "generation_terminal": 360, "decode_terminal": 360,
                    "asr_terminal": 360, "acoustics_terminal": 360, "judge_planned": 240,
                    "judge_terminal": 240, "complete": True}
        summary = {"runtime_lock_sha256": "runtime", "scope": runner.SCOPE,
                   "planned_outputs": 360, "status": "complete", "coverage": coverage}
        self.assertEqual(pipeline.completion_status(summary, 360, "runtime"), "execution_complete_read_report")
        altered = deepcopy(summary)
        altered["coverage"]["judge_terminal"] = 239
        with self.assertRaises(ValueError):
            pipeline.completion_status(altered, 360, "runtime")
        altered["status"] = "incomplete"
        self.assertEqual(pipeline.completion_status(altered, 360, "runtime"), "needs_debug")
        altered = deepcopy(summary)
        altered["runtime_lock_sha256"] = "foreign"
        with self.assertRaises(ValueError):
            pipeline.completion_status(altered, 360, "runtime")


if __name__ == "__main__":
    unittest.main()

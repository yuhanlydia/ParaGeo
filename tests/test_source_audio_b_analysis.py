"""Pure/temporary-file contracts; authored, not executed in the cloud delivery."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_source_audio_b.py"
SPEC = importlib.util.spec_from_file_location("source_audio_b_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def fixture(root):
    root = Path(root)
    prep = {"phase": "source_audio_prefill_exploratory", "planned_outputs": 3, "items": []}
    stages = {name: {} for name in analysis.STAGES}
    for index, arm in enumerate(analysis.ARMS):
        item_id = "source:00::r1::" + arm
        planned = {"item_id": item_id, "pair_id": "source:00::r1", "content_id": "source:00",
                   "repeat": 1, "arm": arm, "seed": 123, "decode_seed": 456,
                   "source_wav_path": "/source/not-opened.wav", "source_audio_sha256": "source_hash",
                   "target_text": "hello world", "input_audio_token_ids": [3, 4]}
        prep["items"].append(planned)
        generation = {**planned, "status": "complete", "runtime_lock_sha256": "runtime",
                      "audio_token_ids": [10, index], "raw_token_ids": [152363, 152353 + index],
                      "transcript": "hello world", "intervention_scope": analysis.SCOPE,
                      "intervention_scale": {"N": 0., "PG_plus": .5, "PG_minus": -.5}[arm]}
        generation["record_hash"] = analysis.canonical_hash(generation)
        stages["generation"][item_id] = generation
        # Bytes stand in only for an immutable artifact identity; no audio inference.
        path = root / (arm + ".wav")
        path.write_bytes(("fixture only " + arm).encode())
        decoded = {**generation, "measurement_stage": "decode", "audio_id": analysis.stage_key(planned),
                   "protocol_hash": "decoded_protocol", "wav_path": str(path),
                   "audio_sha256": analysis.file_sha256(path), "duration_s": 1.0}
        stages["decoded"][item_id] = decoded
        asr = {**decoded, "measurement_stage": "asr", "protocol_hash": "asr_protocol",
               "asr": {"transcript_raw": "hello world", "normalized_wer": {"wer": 0., "errors": 0, "reference_words": 2}}}
        stages["asr"][item_id] = asr
        stages["acoustics"][item_id] = {**asr, "measurement_stage": "acoustics", "protocol_hash": "acoustics_protocol",
                                       "praat_hz": {"N": 200., "PG_plus": 210., "PG_minus": 190.}[arm],
                                       "acoustic_valid": True, "tracker_resolved": True, "quality_flags": []}
    return prep, stages


class SourceAudioAnalysisTests(unittest.TestCase):
    def test_stage_inherited_generation_hash_is_not_reverified_as_a_new_seal(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            planned = prep["items"][0]
            generation = stages["generation"][planned["item_id"]]
            decoded = stages["decoded"][planned["item_id"]]
            analysis.verify_record(generation)
            with self.assertRaises(ValueError):
                analysis.verify_record(decoded)
            analysis.check_stage_row(decoded, planned, generation, "runtime", "decoded", "decoded_protocol")

    def test_changed_stage_tokens_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            planned = prep["items"][0]
            row = copy.deepcopy(stages["decoded"][planned["item_id"]])
            row["audio_token_ids"] = [999]
            with self.assertRaisesRegex(ValueError, "token identity"):
                analysis.check_stage_row(row, planned, stages["generation"][planned["item_id"]], "runtime", "decoded")

    def test_three_arms_have_baseline_relative_shifts_and_full_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            summary = analysis.summarize(analysis.join_items(prep, stages))
            pair = summary["pairs"][0]
            self.assertTrue(pair["content_and_bidirectional_joint_success"])
            self.assertGreater(pair["plus_vs_N_semitones"], 0)
            self.assertLess(pair["minus_vs_N_semitones"], 0)
            self.assertAlmostEqual(pair["gap_semitones"], pair["plus_vs_N_semitones"] - pair["minus_vs_N_semitones"])
            self.assertEqual(summary["planned_outputs"], 3)
            self.assertEqual(summary["counts"]["legacy_pair_joint_success"], {"successes": 1, "planned_pairs": 1})
            self.assertTrue(summary["exploratory"])
            self.assertNotIn("p_value", summary)
            self.assertNotIn("statistical_advantage", summary)

    def test_pair_separation_does_not_imply_both_baseline_relative_signs(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            stages["acoustics"][prep["items"][1]["item_id"]]["praat_hz"] = 220.
            stages["acoustics"][prep["items"][2]["item_id"]]["praat_hz"] = 210.
            pair = analysis.summarize(analysis.join_items(prep, stages))["pairs"][0]
            self.assertTrue(pair["legacy_pair_joint_success"])
            self.assertFalse(pair["bidirectional_sign_correct"])
            self.assertFalse(pair["content_and_bidirectional_joint_success"])

    def test_missing_output_is_null_and_joint_failure_not_dropped(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            missing = prep["items"][2]["item_id"]
            for table in stages.values():
                del table[missing]
            items = analysis.join_items(prep, stages)
            summary = analysis.summarize(items)
            self.assertEqual(len(items), 3)
            self.assertIsNone(items[2]["wer"])
            self.assertIsNone(items[2]["praat_hz"])
            self.assertIsNone(summary["pairs"][0]["gap_semitones"])
            self.assertEqual(summary["counts"]["legacy_pair_joint_success"], {"successes": 0, "planned_pairs": 1})
            self.assertFalse(summary["evaluation_complete"])
            self.assertFalse(summary["all_stage_records_terminal"])

    def test_actual_asr_is_required_even_when_emitted_model_text_is_correct(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            item_id = prep["items"][1]["item_id"]
            del stages["asr"][item_id]
            items = analysis.join_items(prep, stages)
            self.assertIsNone(items[1]["actual_wav_transcript"])
            self.assertIsNone(items[1]["wer"])
            pair = analysis.summarize(items)["pairs"][0]
            self.assertFalse(pair["legacy_pair_joint_success"])
            # Pitch is independently measurable when the actual WAV/acoustics exist.
            self.assertIsNotNone(pair["plus_vs_N_semitones"])

    def test_wer_above_one_is_preserved_and_fails_content(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            row = stages["asr"][prep["items"][2]["item_id"]]
            row["asr"]["normalized_wer"] = {"wer": 1.5, "errors": 3, "reference_words": 2}
            row["asr"]["transcript_raw"] = "many extra unrelated spoken words"
            items = analysis.join_items(prep, stages)
            self.assertEqual(items[2]["wer"], 1.5)
            self.assertFalse(analysis.summarize(items)["pairs"][0]["legacy_pair_joint_success"])

    def test_bad_N_content_does_not_change_legacy_rule_but_blocks_stronger_joint(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            row = stages["asr"][prep["items"][0]["item_id"]]
            row["asr"]["normalized_wer"] = {"wer": 1., "errors": 2, "reference_words": 2}
            pair = analysis.summarize(analysis.join_items(prep, stages))["pairs"][0]
            self.assertTrue(pair["legacy_pair_joint_success"])
            self.assertFalse(pair["content_and_bidirectional_joint_success"])

    def test_invalid_pitch_is_not_imputed_as_zero_response(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            stages["acoustics"][prep["items"][1]["item_id"]]["acoustic_valid"] = False
            summary = analysis.summarize(analysis.join_items(prep, stages))
            self.assertIsNone(summary["pairs"][0]["plus_vs_N_semitones"])
            self.assertEqual(summary["continuous"]["plus_vs_N_semitones"]["measured"], 0)
            self.assertEqual(summary["continuous"]["plus_vs_N_semitones"]["planned"], 1)

    def test_changed_wav_is_retained_as_artifact_issue_and_cannot_succeed(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            Path(stages["decoded"][prep["items"][1]["item_id"]]["wav_path"]).write_bytes(b"changed")
            items = analysis.join_items(prep, stages)
            self.assertIn("decoded_wav_hash_mismatch", items[1]["artifact_issues"])
            self.assertFalse(analysis.summarize(items)["pairs"][0]["legacy_pair_joint_success"])

    def test_generation_failures_are_terminal_but_not_measurement_successes(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            for table in stages.values():
                for row in table.values():
                    row["status"] = "generation_failed"
                    row["audio_token_ids"] = []
            summary = analysis.summarize(analysis.join_items(prep, stages))
            self.assertTrue(summary["all_stage_records_terminal"])
            self.assertFalse(summary["evaluation_complete"])
            self.assertEqual(summary["counts"]["legacy_pair_joint_success"]["successes"], 0)
            self.assertFalse(summary["pairs"][0]["plus_minus_tokens_identical"])

    def test_optional_stage_metadata_and_generation_seal_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            root = Path(temp)
            for name, table in stages.items():
                directory = root / name
                directory.mkdir()
                (directory / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in table.values()))
            loaded, _hashes, metadata = analysis.load_stages(root, prep, "runtime")
            self.assertEqual(loaded, stages)
            self.assertEqual(metadata["decoded"]["authoritative_source"], "jsonl_export")
            bad = copy.deepcopy(stages["generation"][prep["items"][0]["item_id"]])
            bad["record_hash"] = "changed"
            (root / "generation/records.jsonl").write_text(json.dumps(bad) + "\n")
            with self.assertRaises(ValueError):
                analysis.load_stages(root, prep, "runtime")

    def test_markdown_contains_actual_asr_and_missing_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            items = analysis.join_items(prep, stages)
            report = analysis.report_markdown(analysis.summarize(items), items)
            self.assertIn("hello world", report)
            self.assertIn("Actual WAV ASR", report)
            self.assertIn("no p-values", report)
            self.assertIn("0.5-semitone / WER <=0.20", report)

    def test_snapshot_is_idempotent_and_only_completes_identical_partial_files(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            items = analysis.join_items(prep, stages)
            summary = analysis.summarize(items)
            output = analysis.analysis_directory(temp)
            analysis.write_analysis(output, items, summary)
            original = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
            analysis.write_analysis(output, items, summary)
            self.assertEqual(original, {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()})
            (output / "REPORT.md").unlink()
            analysis.write_analysis(output, items, summary)
            for name in ("items.json", "summary.json"):
                path = output / name
                self.assertEqual(original[name], (path.read_bytes(), path.stat().st_mtime_ns))
            self.assertEqual((output / "REPORT.md").read_bytes(), original["REPORT.md"][0])

    def test_changed_snapshot_is_rejected_before_writing_and_output_is_confined(self):
        with tempfile.TemporaryDirectory() as temp:
            prep, stages = fixture(temp)
            items = analysis.join_items(prep, stages)
            summary = analysis.summarize(items)
            output = analysis.analysis_directory(temp)
            analysis.write_analysis(output, items, summary)
            original = (output / "summary.json").read_bytes()
            (output / "REPORT.md").unlink()
            changed = {**summary, "artifact_issue_outputs": 999}
            with self.assertRaisesRegex(ValueError, "snapshot differs"):
                analysis.write_analysis(output, items, changed)
            self.assertFalse((output / "REPORT.md").exists())
            self.assertEqual((output / "summary.json").read_bytes(), original)
            for invalid in (Path(temp), Path(temp).parent / "outside_analysis", Path(temp) / "generation"):
                with self.subTest(path=invalid), self.assertRaises(ValueError):
                    analysis.analysis_directory(temp, invalid)


if __name__ == "__main__":
    unittest.main()

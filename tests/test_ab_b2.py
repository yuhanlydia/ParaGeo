"""Contract tests for the no-target-style six-arm B2 generation protocol."""
import numpy as np
import pytest

from speech_negotiation_kv.ab_b2 import (
    ARMS, block_match_to_parageo, build_generation_row, development_gate,
    acoustic_axis, oriented_acoustic_delta, paired_generation_seed,
    selected_b2_attributes, select_development_alpha, sentence_bootstrap,
)
from speech_negotiation_kv.b2_assets import parent_asset_path


def test_all_six_arms_share_one_cell_seed_and_only_prompt_arm_has_target_style():
    source = {
        "branch_id": "parent-branch", "bank_id": "test", "content_id": "test:cal:00",
        "attribute": "Pace::fast pace", "dimension": "Pace", "control": "fast pace",
        "target_text": "The train is delayed.", "seed": 123,
    }
    cell_seed = paired_generation_seed(source["content_id"], source["attribute"])
    rows = {arm: build_generation_row(source, arm, cell_seed=cell_seed) for arm in ARMS}

    assert set(rows) == {"N", "N_parageo", "N_pca", "N_full", "N_random", "P"}
    assert {row["seed"] for row in rows.values()} == {cell_seed}
    assert {row["branch_id"] for row in rows.values()} == {rows["N"]["branch_id"]}
    assert "arm" not in rows["N"] and "variant" not in rows["N"]
    for arm in ARMS - {"P"}:
        assert rows[arm]["control"] == "ordinary natural reading"
    assert rows["P"]["control"] == "fast pace"


def test_selected_b2_panel_is_exactly_the_six_preregistered_acoustic_attributes():
    names = [
        "Emotion::happy emotion", "Pace::slow pace", "Volume::loudly volume",
        "Pitch::high pitch", "Pace::fast pace", "Volume::quietly volume",
        "Timbre::hoarse timbre", "Pitch::low pitch",
    ]
    assert selected_b2_attributes(names) == [
        "Pace::fast pace", "Pace::slow pace", "Pitch::high pitch",
        "Pitch::low pitch", "Volume::loudly volume", "Volume::quietly volume",
    ]


def test_block_matching_preserves_parageo_norm_for_each_layer_and_kv_half():
    shape = (2, 2, 3)
    target = np.asarray([[[3, 4, 0], [0, 0, 2]], [[1, 0, 0], [0, 5, 12]]], dtype=float)
    candidate = np.arange(1, 13, dtype=float).reshape(shape)
    matched, diagnostics = block_match_to_parageo(candidate, target, shape)
    assert np.allclose(np.linalg.norm(matched.reshape(shape), axis=-1), np.linalg.norm(target, axis=-1))
    assert diagnostics["status"] == "defined"
    assert diagnostics["matched_blocks"] == 4


def test_positive_parageo_block_and_zero_comparator_block_are_undefined():
    shape = (1, 2, 2)
    target = np.asarray([[[1, 0], [0, 2]]], dtype=float)
    candidate = np.asarray([[[0, 0], [1, 1]]], dtype=float)
    with pytest.raises(ValueError, match="zero candidate block"):
        block_match_to_parageo(candidate, target, shape)


def test_development_gate_checks_availability_pairing_and_content_preservation():
    baseline = [0.0] * 23 + [None]
    candidate = [0.0] * 23 + [None]
    result = development_gate(baseline, candidate)
    assert result["passed"] is True
    assert result["candidate_valid"] == 23
    assert result["baseline_valid"] == 23
    assert result["paired_valid"] == 23
    assert result["mean_normalized_wer_delta"] == pytest.approx(0.0)

    worse_content = development_gate(baseline, [0.03] * 24)
    assert worse_content["passed"] is False
    assert worse_content["mean_normalized_wer_delta"] == pytest.approx(0.03)

    fewer_candidates = development_gate([0.0] * 23 + [None], [0.0] * 22 + [None, None])
    assert fewer_candidates["passed"] is False
    assert fewer_candidates["candidate_valid"] < fewer_candidates["baseline_valid"]


def test_oriented_acoustic_delta_uses_family_metric_and_prespecified_sign():
    assert oriented_acoustic_delta("Pace::fast pace", 2.0, 1.0) == pytest.approx(np.log(2.0))
    assert oriented_acoustic_delta("Pace::slow pace", 2.0, 3.0) == pytest.approx(np.log(1.5))
    assert oriented_acoustic_delta("Pitch::high pitch", 100.0, 200.0) == pytest.approx(np.log(2.0))
    assert oriented_acoustic_delta("Volume::quietly volume", -20.0, -30.0) == pytest.approx(10.0)
    with pytest.raises(ValueError, match="unsupported B2 attribute"):
        oriented_acoustic_delta("Emotion::happy emotion", 1.0, 2.0)


def test_alpha_freezes_first_only_when_every_prespecified_kv_arm_passes():
    passing = {"passed": True}
    failing = {"passed": False}
    arms = ["N_parageo", "N_pca", "N_full", "N_random"]
    selection = select_development_alpha({
        0.5: {arm: passing for arm in arms},
        0.25: {arm: passing for arm in arms},
    })
    assert selection["alpha"] == 0.5
    assert not selection["diagnostic_only"]

    selection = select_development_alpha({
        0.5: {**{arm: passing for arm in arms[:-1]}, arms[-1]: failing},
        0.25: {arm: passing for arm in arms},
    })
    assert selection["alpha"] == 0.25
    assert not selection["diagnostic_only"]

    selection = select_development_alpha({
        0.5: {arm: failing for arm in arms},
        0.25: {arm: failing for arm in arms},
    })
    assert selection["alpha"] == 0.25
    assert selection["diagnostic_only"]


def test_objective_axes_and_intervals_use_source_sentence_as_unit():
    assert acoustic_axis("Pace::fast pace", 2.0) == pytest.approx(-np.log(2.0))
    assert acoustic_axis("Pitch::high pitch", 200.0) == pytest.approx(np.log(200.0))
    assert acoustic_axis("Volume::loudly volume", -18.0) == pytest.approx(-18.0)
    summary = sentence_bootstrap({"s1": [1.0, 3.0], "s2": [5.0, None], "s3": [None]},
                                 seed=77, repeats=50)
    assert summary["sentences"] == 2
    assert summary["mean"] == pytest.approx(3.5)
    assert summary["unit"] == "source sentence"


def test_shared_assets_resolve_from_parent_project_not_isolated_code_checkout(tmp_path):
    project = tmp_path / "future" / "projects" / "parageo-rebuttal"
    run = project / "runs" / "ab_20261203"
    run.mkdir(parents=True)
    shared_model = project / "assets" / "models" / "whisper-large-v3-turbo"
    shared_model.mkdir(parents=True)
    assert parent_asset_path(run, "assets/models/whisper-large-v3-turbo") == shared_model

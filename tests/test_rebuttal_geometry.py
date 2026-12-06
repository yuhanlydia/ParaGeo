"""Scientific-contract tests. Authored without execution during source delivery."""
from __future__ import annotations

import json

import numpy as np
import pytest

from speech_negotiation_kv.rebuttal_geometry import (
    FeatureBank, FoldScorer, ProbeSpec, assert_external_disjoint, fit_geometry, fit_many,
    fit_prototypes, load_feature_bank, load_frozen_artifact, permuted_labels,
    orthogonal_residual_basis, read_catalog, resume_frozen_summary, right_singular_basis, run_evaluation, save_frozen_artifact,
    signed_prototype_cosines, summarize_samples,
    _common_kv_cosine, descriptive_jackknife, direction_consistency_from_sum, run_direction_audit,
)


def toy_bank(contents=4, attributes=3, prefix="train", seed=7):
    rng = np.random.default_rng(seed)
    rows, features = [], []
    for content in range(contents):
        for label in range(attributes):
            vector = rng.normal(0, 0.01, 12)
            vector[:2] += [content, content * content]
            vector[4 + label] += 2
            features.append(vector)
            rows.append({"branch_id": f"{prefix}:{content}:{label}", "content_id": f"{prefix}:{content}",
                         "attribute": f"a{label}", "dimension": "Emotion", "target_text": f"{prefix} sentence {content}",
                         "matched_semantics": True, "audio_token_ids": [1, 2]})
    return FeatureBank(np.asarray(features), rows, list(rows), (16, 20), (2, 2, 3), {"fixture": prefix})


def catalog_for(bank):
    return {label: {"dimension": "Emotion", "control": label} for label in sorted(set(bank.attributes))}


def test_effective_rank_excludes_zero_variance_content_direction():
    means = np.asarray([[1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]])
    means -= means.mean(axis=0)
    effective, singular, tolerance = right_singular_basis(means, rank_cap=2)
    legacy, _, _ = right_singular_basis(means, rank=3, effective=False)
    assert effective.shape == (3, 2)
    assert legacy.shape == (3, 3)
    assert singular[-1] <= tolerance
    probe = np.asarray([0., 0., 1.])
    assert np.allclose(effective @ effective.T @ probe, 0)
    assert np.linalg.norm(legacy @ legacy.T @ probe) > .99


def test_strict_transform_does_not_depend_on_other_test_rows():
    bank = toy_bank()
    training = bank.take(np.flatnonzero(bank.contents != "train:3"))
    model = fit_geometry(training, ProbeSpec(rank=2))
    test = bank.features[bank.contents == "train:3"].copy()
    first = model.transform(test)[0].copy()
    test[1:] += 1e6
    assert np.array_equal(first, model.transform(test)[0])
    assert all("train:3:" not in row_id for row_id in model.training_ids)
    assert model.content_basis.shape[1] <= 2


def test_full_and_projected_use_same_training_reference():
    bank = toy_bank()
    full = fit_geometry(bank, ProbeSpec(method="full", rank=2))
    projected = fit_geometry(bank, ProbeSpec(rank=2))
    assert np.array_equal(full.mu_train, projected.mu_train)
    assert np.allclose(projected.transform(bank.features), full.transform(bank.features) @ projected.basis)


def test_k_v_selection_preserves_stored_layer_chunk_order():
    bank = toy_bank()
    assert bank.component_indices("k").tolist() == [0, 1, 2, 6, 7, 8]
    assert bank.component_indices("v").tolist() == [3, 4, 5, 9, 10, 11]
    assert bank.chunks() == [
        {"layer": 16, "component": "K", "offset": 0, "width": 3},
        {"layer": 16, "component": "V", "offset": 3, "width": 3},
        {"layer": 20, "component": "K", "offset": 6, "width": 3},
        {"layer": 20, "component": "V", "offset": 9, "width": 3},
    ]


def test_random_projection_matches_retained_not_requested_rank():
    bank = toy_bank()
    main = ProbeSpec(rank=12)
    control = ProbeSpec(method="random", rank=12, random_seed=13)
    fitted = fit_many(bank, [main, control])
    assert fitted[main.name].basis.shape[1] == fitted[control.name].basis.shape[1]


def test_content_residualization_does_not_promote_roundoff_to_a_direction():
    rng = np.random.default_rng(4)
    content, _ = np.linalg.qr(rng.normal(size=(12, 3)))
    residual = orthogonal_residual_basis(content, content)
    assert residual.shape == (12, 0)


def test_svd_is_uncentered_and_oriented_to_training_mean():
    samples = np.asarray([[3., .3], [2., -.2], [4., .1]])
    fitted = fit_prototypes(samples, np.zeros(3, dtype=int), 1)
    assert np.dot(fitted.svd[0], fitted.mean[0]) > 0
    assert np.isclose(np.linalg.norm(fitted.svd[0]), np.linalg.norm(fitted.mean[0]))
    assert fitted.svd[0, 0] > 2.9


def test_zero_mean_is_zero_intervention_not_arbitrary_svd_sign():
    samples = np.asarray([[1., 0.], [-1., 0.]])
    fitted = fit_prototypes(samples, np.zeros(2, dtype=int), 2)
    assert fitted.status.tolist() == ["zero_mean", "no_training_samples"]
    assert not np.any(fitted.mean)
    assert not np.any(fitted.svd)


def test_sign_indeterminate_axis_falls_back_to_mean():
    samples = np.asarray([[.1, 4.], [.1, -4.]])
    fitted = fit_prototypes(samples, np.zeros(2, dtype=int), 1)
    assert fitted.status[0] == "svd_sign_fallback"
    assert np.array_equal(fitted.svd, fitted.mean)


def test_missing_training_label_is_not_removed_from_accuracy():
    scorer = FoldScorer(np.asarray([[1., 0.], [.9, .1]]), np.asarray([[0., 1.]]), 2)
    scored = scorer.score(np.asarray([0, 0]), np.asarray([1]))
    assert scored["training_counts"].tolist() == [0]
    assert scored["correct"].tolist() == [False]


def test_kernel_classifier_matches_explicit_centroid_cosine():
    rng = np.random.default_rng(18)
    train = rng.normal(size=(12, 5))
    query = rng.normal(size=(7, 5))
    labels = np.arange(12) % 3
    expected_prototypes = np.stack([train[labels == label].mean(axis=0) for label in range(3)])
    expected_prototypes /= np.linalg.norm(expected_prototypes, axis=1, keepdims=True)
    expected = (query @ expected_prototypes.T).argmax(axis=1)
    actual = FoldScorer(train, query, 3).score(labels, np.arange(7) % 3)
    assert np.array_equal(actual["predictions"], expected)


def test_delta_align_uses_mean_other_valid_prototypes_not_best_other():
    train = np.asarray([[1., 0.], [0., 1.], [-1., 0.]])
    scored = FoldScorer(train, np.asarray([[1., 0.]]), 4).score(np.arange(3), np.asarray([0]))
    assert scored["valid_other_prototype_count"].tolist() == [2]
    assert scored["mean_other_prototype_cosine"].tolist() == [-.5]
    assert scored["delta_align"].tolist() == [1.5]
    assert scored["margin"].tolist() == [1.0]


def test_near_zero_query_is_unrecognized_and_has_no_alignment():
    scored = FoldScorer(np.eye(2), np.asarray([[1e-12, 0.]]), 2).score(np.arange(2), np.asarray([0]))
    assert scored["predictions"].tolist() == [-1]
    assert not scored["valid_query"][0]
    assert np.isnan(scored["delta_align"][0])


def test_delta_align_aggregates_equal_content_weights():
    samples = []
    for index, (content, delta) in enumerate((("a", 1.), ("a", 1.), ("b", 0.))):
        samples.append({"branch_id": str(index), "content_id": content, "attribute": "x", "prediction": "x",
                        "correct": True, "truth_similarity": 1., "class_margin": 0., "cosine_gap": 0.,
                        "delta_align": delta, "valid_query": True, "same_training_pairs": 1,
                        "different_training_pairs": 1, "same_cosine": 0., "different_cosine": 0.,
                        "training_count_for_truth": 1})
    summary = summarize_samples(samples, samples, ["x"], bootstrap=0)
    assert summary["macro_content_delta_align"] == .5
    assert summary["defined_delta_align_contents"] == 2
    assert summary["defined_delta_align_samples"] == 3


def test_prototype_cosines_remain_signed_and_mark_zero_axes_undefined():
    axes = np.asarray([[1., 0.], [-2., 0.], [0., 0.]])
    matrix = signed_prototype_cosines(axes, axes)
    assert matrix[0, 1] == -1.
    assert matrix[0, 0] == 1.
    assert np.isnan(matrix[2]).all()
    assert np.isnan(matrix[:, 2]).all()


def test_permutations_preserve_each_contents_label_counts():
    labels = np.asarray([0, 1, 2, 0, 0, 1, 2, 2])
    contents = np.asarray(["x"] * 4 + ["y"] * 4)
    shuffled = permuted_labels(labels, contents, 20, 17)
    assert np.array_equal(shuffled, permuted_labels(labels, contents, 20, 17))
    for row in shuffled:
        for content in ("x", "y"):
            mask = contents == content
            assert np.array_equal(np.sort(row[mask]), np.sort(labels[mask]))


def test_external_requires_disjoint_normalized_text():
    training = toy_bank()
    external = toy_bank(prefix="test")
    assert_external_disjoint(training, external)
    external.requests[0] = {**external.requests[0], "target_text": "TRAIN, sentence 0!"}
    with pytest.raises(ValueError, match="text overlaps"):
        assert_external_disjoint(training, external)


def test_loader_preserves_missing_feature_and_failed_request_denominators(tmp_path):
    source = toy_bank(contents=2)
    records = tmp_path / "records.jsonl"
    source.requests[0] = {**source.requests[0], "matched_semantics": False}
    records.write_text("".join(json.dumps(row) + "\n" for row in source.requests))
    cache = tmp_path / "kv.npz"
    np.savez(cache, memory=source.features[2:].reshape(-1, 2, 2, 3),
             branch_ids=np.asarray(source.ids[2:]), layers=np.asarray(source.layers))
    loaded = load_feature_bank(records, cache)
    assert len(loaded.requests) == 6
    assert len(loaded.rows) == 4
    assert {row["reason"] for row in loaded.exclusions} == {"text_match_failed_or_unconfirmed", "feature_missing"}


def test_frozen_artifact_contains_consumable_norm_matched_directions(tmp_path):
    bank = toy_bank()
    path = tmp_path / "frozen.npz"
    summary = save_frozen_artifact(bank, catalog_for(bank), path, rank=2, label_set="all")
    arrays = load_frozen_artifact(path)
    assert arrays["mean_directions"].shape == (3, 12)
    assert int(arrays["requested_rank"]) == 2
    assert set(arrays["training_ids"].tolist()) == set(bank.ids)
    assert np.allclose(np.linalg.norm(arrays["mean_directions"], axis=1),
                       np.linalg.norm(arrays["svd_directions"], axis=1))
    assert np.allclose(np.linalg.norm(arrays["mean_directions"], axis=1),
                       np.linalg.norm(arrays["full_space_directions"], axis=1))
    assert summary["content_rank"] <= 3
    assert arrays["mean_prototype_cosines"].shape == (3, 3)
    assert arrays["svd_prototype_cosines"].shape == (3, 3)
    assert arrays["training_coordinates"].shape == (len(bank.rows), arrays["basis"].shape[1])
    assert np.allclose(arrays["basis_gram"], arrays["basis"].T @ arrays["basis"])
    assert summary["prototype_cosine_metadata"]["source"] == "training_only_shared_space_prototypes"
    recovered = resume_frozen_summary(bank, catalog_for(bank), path, rank=2, label_set="all")
    assert recovered == summary
    with pytest.raises(ValueError, match="different source/configuration"):
        resume_frozen_summary(bank, catalog_for(bank), path, rank=3, label_set="all")
    with pytest.raises(FileExistsError):
        save_frozen_artifact(bank, catalog_for(bank), path, rank=2, label_set="all")


def test_strict_loco_fit_audits_never_include_test_ids(tmp_path):
    bank = toy_bank()
    result = run_evaluation(bank, catalog_for(bank), tmp_path / "evaluation",
                            specs=[ProbeSpec(rank=2)], permutations=3, permutation_all=True, bootstrap=3)
    audit = json.loads((tmp_path / "evaluation" / ProbeSpec(rank=2).name / "fit_audit.json").read_text())
    assert all(not (set(fold["fitting_ids"]) & set(fold["test_ids"])) for fold in audit)
    metric = result["methods"][ProbeSpec(rank=2).name]
    assert metric["requested"] == len(bank.requests)
    assert metric["accuracy_permutation"]["valid_draws"] == 3
    assert metric["delta_align_permutation"]["valid_draws"] == 3


def test_legacy_is_explicit_and_forbidden_for_external(tmp_path):
    training, external = toy_bank(), toy_bank(prefix="test")
    with pytest.raises(ValueError, match="not an independent"):
        run_evaluation(training, catalog_for(training), tmp_path / "legacy", test=external,
                       protocol="legacy_fixed_basis_8_columns", permutations=0, bootstrap=0)


def test_catalog65_excludes_only_prespecified_local_families(tmp_path):
    catalog = {f"a{i:02d}": {"dimension": "Emotion"} for i in range(65)}
    catalog.update({f"p{i}": {"dimension": "Pause"} for i in range(3)})
    catalog.update({f"s{i}": {"dimension": "Stress"} for i in range(12)})
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    assert len(read_catalog(path, "80")) == 80
    assert len(read_catalog(path, "65")) == 65
    assert all(row["dimension"] == "Emotion" for row in read_catalog(path, "65").values())


def test_direction_sum_identity_is_signed_and_requires_two_contents():
    # Unit directions e1, e1, -e1 have pair cosines +1, -1, -1.
    assert direction_consistency_from_sum(np.asarray([1., 0.]), 3) == pytest.approx(-1 / 3)
    assert direction_consistency_from_sum(np.asarray([0., 0.]), 2) == -1.
    assert direction_consistency_from_sum(np.asarray([2., 0.]), 2) == 1.
    assert direction_consistency_from_sum(np.asarray([1., 0.]), 1) is None


def test_jackknife_is_content_based_and_not_computed_from_partial_replicates():
    summary = descriptive_jackknife(.5, [.25, .5, .75])
    assert summary["standard_error_descriptive"] == pytest.approx(np.sqrt(1 / 12))
    assert summary["defined_replicates"] == 3
    assert descriptive_jackknife(.5, [.25, None, .75])["standard_error_descriptive"] is None


def test_half_direction_comparison_uses_common_ambient_metric():
    # B stretches coordinate 0 by two. The ambient cosine differs from the
    # ordinary coordinate cosine, making a mistaken identity metric visible.
    basis = np.asarray([[2., 0.], [0., 1.], [0., 0.]])
    cosine = _common_kv_cosine(np.asarray([1., 1.]), np.asarray([1., 0.]), basis.T @ basis)
    assert cosine == pytest.approx(2 / np.sqrt(5))
    assert _common_kv_cosine(np.zeros(2), np.ones(2), basis.T @ basis) is None


def test_direction_audit_enumerates_only_frozen_within_family_pairs(tmp_path):
    bank = toy_bank(contents=3)
    catalog = catalog_for(bank)
    catalog["a2"]["dimension"] = "Pitch"
    artifact = tmp_path / "frozen.npz"
    save_frozen_artifact(bank, catalog, artifact, rank=2, label_set="all")
    result = run_direction_audit(bank, catalog, artifact, tmp_path / "audit", label_set="all")
    pairs = [json.loads(line) for line in (tmp_path / "audit/within_family_pairs.jsonl").read_text().splitlines()]
    assert [(row["attribute_a"], row["attribute_b"]) for row in pairs] == [("a0", "a1")]
    assert result["summary"]["manifest"]["pair_count"] == 1
    assert result["summary"]["all_within_family_pairs"]["requested_content_pair_cells"] == 3
    assert len((tmp_path / "audit/per_content_differences.jsonl").read_text().splitlines()) == 3
    assert result["summary"]["manifest"]["no_null_or_pvalue"]


def test_direction_audit_preserves_missing_cells_and_fixed_jackknife_scope(tmp_path):
    source = toy_bank(contents=3)
    bank = source.take(np.arange(1, len(source.rows)))  # Omit a0 in the first content; retain all request rows.
    catalog = catalog_for(source)
    catalog["a2"]["dimension"] = "Pitch"
    artifact = tmp_path / "frozen.npz"
    save_frozen_artifact(bank, catalog, artifact, rank=2, label_set="all")
    result = run_direction_audit(bank, catalog, artifact, tmp_path / "audit", label_set="all")
    coverage = result["summary"]["all_within_family_pairs"]
    assert coverage["requested_content_pair_cells"] == 3
    assert coverage["complete_feature_pair_cells"] == 2
    assert result["summary"]["jackknife_fixed_pair_count"] == 0
    rows = [json.loads(line) for line in (tmp_path / "audit/per_content_differences.jsonl").read_text().splitlines()]
    missing = next(row for row in rows if row["content_id"] == "train:0")
    assert missing["missing_feature_attributes"] == ["a0"]
    assert missing["mean_signed_cosine_to_other_contents"] is None


def test_half_audit_keeps_four_disjoint_training_contents_and_marks_shared_basis(tmp_path):
    bank = toy_bank(contents=8)
    catalog = catalog_for(bank)
    artifact = tmp_path / "frozen.npz"
    save_frozen_artifact(bank, catalog, artifact, rank=2, label_set="all")
    result = run_direction_audit(bank, catalog, artifact, tmp_path / "audit", label_set="all", disjoint_halves=True)
    summary = result["summary"]["disjoint_half_audit"]
    first, second = set(summary["half_a_contents"]), set(summary["half_b_contents"])
    assert len(first) == len(second) == 4
    assert not first & second
    assert first | second == set(bank.contents)
    assert summary["basis_scope"] == "shared_full_training_frozen_basis_and_reference"
    assert summary["comparison_space"] == "common_full_KV_via_B_transpose_B"
    assert summary["descriptive_only"]


def test_direction_audit_rejects_a_different_training_bank(tmp_path):
    bank = toy_bank(contents=3)
    artifact = tmp_path / "frozen.npz"
    catalog = catalog_for(bank)
    save_frozen_artifact(bank, catalog, artifact, rank=2, label_set="all")
    with pytest.raises(ValueError, match="exact selected training bank"):
        run_direction_audit(toy_bank(contents=3, prefix="new"), catalog, artifact, tmp_path / "audit", label_set="all")


def test_failed_frozen_serialization_never_publishes_partial_final_npz(tmp_path, monkeypatch):
    bank = toy_bank(contents=3)
    output = tmp_path / "frozen.npz"
    def interrupted_write(handle, **arrays):
        handle.write(b"incomplete ZIP fixture")
        raise OSError("injected write interruption")
    monkeypatch.setattr(np, "savez_compressed", interrupted_write)
    with pytest.raises(OSError, match="injected write interruption"):
        save_frozen_artifact(bank, catalog_for(bank), output, rank=2, label_set="all")
    assert not output.exists()
    assert not list(tmp_path.glob(".frozen.npz.*.tmp"))

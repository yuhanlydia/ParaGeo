"""C3 numerical/software contracts using synthetic data, not paper evidence."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'cpu_content_rank_test_target', PROJECT / 'scripts/analyze_cpu_content_rank.py')
C3 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = C3
SPEC.loader.exec_module(C3)
from speech_negotiation_kv.rebuttal_geometry import FeatureBank, right_singular_basis

NAMES = [C3.c1.REFERENCE, 'Pitch::high pitch', 'Pitch::low pitch']


def bank(prefix='train', count=24, width=64, seed=18):
    rng = np.random.default_rng(seed)
    style = rng.normal(size=width)
    vectors, rows = [], []
    for i in range(count):
        content = rng.normal(size=width)
        for j, attribute in enumerate(NAMES):
            rows.append({'branch_id': f'{prefix}_{i}_{j}', 'content_id': f'{prefix}_{i:02}',
                         'attribute': attribute, 'target_text': f'{prefix} content {i}',
                         'matched_semantics': True, 'audio_token_ids': [i + 1, j + 1]})
            vectors.append(content + (0., 1., -1.)[j] * style + .07 * rng.normal(size=width))
    return FeatureBank(np.array(vectors), rows, [dict(row) for row in rows],
                       (16, 20), (2, 2, width // 4))


def three_subsets():
    return {f'subset_{i}': [f'train_{j:02}' for j in range(i * 8, (i + 1) * 8)]
            for i in range(3)}


def test_fixed_subsets_depend_only_on_planned_ids_and_are_disjoint():
    ids = [f'train_{i:02}' for i in range(60)]
    first = C3.fixed_subsets(ids)
    assert first == C3.fixed_subsets(ids[::-1])
    assert len(first) == 3
    assert all(len(row) == 8 for row in first.values())
    assert len({value for row in first.values() for value in row}) == 24
    with pytest.raises(ValueError, match='60-content'):
        C3.fixed_subsets(ids[:-1])
    with pytest.raises(ValueError, match='60-content'):
        C3.fixed_subsets(ids[:-1] + ids[:1])


@pytest.mark.parametrize('count, bound', [(8, 7), (7, 6)])
def test_centered_means_rank_bound_and_legacy_extra_column(count, bound):
    means = np.eye(count, 24)
    result = C3.audit_means(means)
    assert result['effective_content_rank'] == bound
    assert result['rank_cap'] == bound
    assert result['legacy_content_columns'] == count
    assert result['extra_columns'] == 1
    assert result['extra_mean_energy_fraction'] < 1e-25
    assert result['content_projector_distance_frobenius'] == pytest.approx(1.)


def test_lower_rank_reports_all_extra_columns_instead_of_assuming_one():
    coefficients = np.arange(8, dtype=float)
    means = coefficients[:, None] * np.arange(24, dtype=float)[None, :]
    result = C3.audit_means(means)
    assert result['effective_content_rank'] == 1
    assert result['extra_columns'] == 7
    assert result['extra_mean_energy_fraction'] < 1e-25


def test_zero_mean_variance_is_undefined_retention_not_zero():
    result = C3.audit_means(np.ones((8, 24)))
    assert result['effective_content_rank'] == 0
    assert result['extra_columns'] == 8
    assert result['extra_mean_energy_fraction'] is None
    assert result['extra_raw_basis_overlap_fraction'] is None


def test_null_content_axis_can_overlap_raw_style_direction():
    means = np.eye(8, 24)
    legacy, _, _ = right_singular_basis(means - means.mean(axis=0), 8, effective=False)
    result = C3.audit_means(means, legacy[:, 7:8])
    assert result['extra_mean_energy_fraction'] < 1e-25
    assert result['extra_raw_basis_overlap_fraction'] == pytest.approx(1.)


def test_projector_distance_does_not_depend_on_sign_or_rotation():
    rng = np.random.default_rng(3)
    basis, _ = np.linalg.qr(rng.normal(size=(24, 7)))
    rotation, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    assert C3.projector_distance(basis, basis @ rotation) < 1e-6
    assert C3.projector_distance(basis, -basis) < 1e-6


def test_missing_fixed_training_content_is_not_replaced():
    available = bank(count=7)
    with pytest.raises(ValueError, match='do not replace'):
        C3.select_contents(available, [f'train_{i:02}' for i in range(8)])


def test_pair_changes_only_semantic_rank_choice():
    fits = C3.fit_pair(bank(count=8), rank=4)
    strict, legacy = fits['effective'], fits['legacy_svd8']
    assert strict.content_basis.shape[1] == 7
    assert legacy.content_basis.shape[1] == 8
    assert np.array_equal(strict.mu_train, legacy.mu_train)
    assert np.array_equal(strict.raw_basis, legacy.raw_basis)
    assert strict.training_ids == legacy.training_ids
    assert np.allclose(strict.basis.T @ strict.basis, np.eye(strict.basis.shape[1]))
    assert np.allclose(legacy.basis.T @ legacy.basis, np.eye(legacy.basis.shape[1]))


def test_all_training_fits_and_rank_audits_are_saved_before_evaluation(tmp_path):
    prepared, audits, diagnostics = C3.fit_training_subsets(
        bank(), three_subsets(), NAMES, output=tmp_path, rank=4)
    assert len(prepared) == 3
    assert len(audits) == 27
    assert len(diagnostics) == 3
    seven = [row for row in audits if row['scope'] == 'seven_content_loco_rank_only']
    assert len(seven) == 24 and all(row['effective_content_rank'] <= 6 for row in seven)
    receipt = json.loads((tmp_path / 'TRAIN_FIT_RECEIPT.private.json').read_text())
    assert receipt['all_fits_and_templates_saved_before_test_feature_read'] is True
    for relative, expected in receipt['fit_artifacts'].items():
        assert C3.c1.digest(tmp_path / relative) == expected
    assert len(list((tmp_path / 'training_subsets_private').glob('*/training_fit_private/*.npz'))) == 6


def paired_values(offsets):
    base = np.array([.2, .4, .6, .8])
    return [{'effective': {'margin': base + value, 'cosine': base + value},
             'legacy_svd8': {'margin': base.copy(), 'cosine': base.copy()}}
            for value in offsets]


def test_three_fits_are_averaged_before_sentence_bootstrap():
    draws = np.array([[0, 1, 2, 3], [0, 0, 1, 1], [3, 2, 3, 2]])
    result, private = C3.aggregate_pair(paired_values([.1, .2, .3]), draws)
    assert result['margin']['difference'] == pytest.approx(.2)
    assert result['margin']['ci95'] == pytest.approx([.2, .2])
    assert result['margin']['planned_panel_sentences'] == 4  # Never 3*4.
    assert result['margin']['paired_defined_sentences'] == 4
    assert np.allclose(private['margin']['effective_by_sentence'], [.4, .6, .8, 1.])
    assert result['cosine']['ci95'] is None
    with pytest.raises(ValueError, match='three'):
        C3.aggregate_pair(paired_values([.1, .2]), draws)


def test_an_undefined_subset_is_not_silently_dropped():
    draws = np.array([[0, 1, 2, 3], [0, 0, 1, 1], [3, 2, 3, 2]])
    data = paired_values([.1, .2, .3])
    data[0]['effective']['margin'][0] = np.nan
    result, private = C3.aggregate_pair(data, draws)
    assert np.isnan(private['margin']['effective_by_sentence'][0])
    assert result['margin']['planned_panel_sentences'] == 4
    assert result['margin']['paired_defined_sentences'] == 3
    assert result['margin']['ci95'] is None
    assert result['margin']['point_scope'] == 'defined_pairs_descriptive_only'


def test_frozen_subset_or_input_mutation_is_rejected(tmp_path):
    source = tmp_path / 'source.py'
    source.write_text('fixed source')
    ids = [f'train_{i:02}' for i in range(60)]
    protocol = {'schema': C3.SCHEMA, 'rank': C3.RANK, 'methods': list(C3.METHODS),
        'subset_seed': C3.SUBSET_SEED, 'bootstrap_seed': C3.BOOTSTRAP_SEED,
        'bootstrap_repeats': C3.BOOTSTRAP_REPEATS,
        'expected_complete_test_sentences': C3.EXPECTED_COMPLETE_TEST,
        'subsets': C3.fixed_subsets(ids), 'train_sentence_ids': ids,
        'sources': {str(source): C3.c1.digest(source)}, 'inputs': {},
        'environment': C3.c1.environment(), 'budget': {'deadline_epoch': C3.time.time() + 60}}
    C3.verify(protocol)
    source.write_text('changed source')
    with pytest.raises(ValueError, match='identity changed'):
        C3.verify(protocol)

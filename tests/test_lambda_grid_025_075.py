"""Synthetic-contract tests only; never a substitute for original A acoustic recordings."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import analyze_lambda_grid_025_075 as L
from speech_negotiation_kv.rebuttal_geometry import FeatureBank, fit_geometry, ProbeSpec
from speech_negotiation_kv.representation_metrics import energy_components

NAMES = [L.c1.REFERENCE] + [f'Family{k}::{tag}' for k in range(6) for tag in ('x','y')]


def bank(tag, n=5, seed=1):
    rng = np.random.default_rng(seed)
    style = rng.normal(size=(len(NAMES), 32))
    rows, array = [], []
    for i in range(n):
        content = rng.normal(size=32)
        for j, name in enumerate(NAMES):
            rows.append({'branch_id': f'{tag}:{i}:{j}', 'content_id': f'{tag}:{i}',
                         'attribute': name, 'target_text': f'{tag} unique text {i}',
                         'matched_semantics': True, 'audio_token_ids': [i+1,j+1]})
            array.append(content + 0.7*style[j] + 0.04*rng.normal(size=32))
    return FeatureBank(np.asarray(array), rows, [dict(r) for r in rows],
                       (16,20), (2,2,8))


def test_endpoints_are_rank_matched_and_lambda_ends_equal_original():
    train = bank('train')
    fit = L.build_fits(train)
    assert L.LAMBDA_METHODS == ('pca16','lambda025','lambda05','lambda075','parageo16')
    assert all(fit[k].basis.shape[1] == 16 for k in L.LAMBDA_METHODS)
    for value, name in ((.25,'lambda025'),(.75,'lambda075')):
        expected = fit_geometry(train, ProbeSpec(method='parageo', rank=16, content_orth_lambda=value))
        assert np.allclose(expected.basis @ expected.basis.T,
                           fit[name].basis @ fit[name].basis.T, atol=1e-10)
    from_original = fit_geometry(train, ProbeSpec(method='parageo', rank=16, content_orth_lambda=.5))
    for first, second in ((from_original.basis, fit['lambda05'].basis),):
        assert np.allclose(first @ first.T, second @ second.T, atol=1e-10)
    assert np.array_equal(fit['pca16'].basis, fit['parageo16'].raw_basis)


def test_gram_energy_matches_exact_repeated_sample_decomposition():
    rng = np.random.default_rng(33)
    data = rng.normal(size=(5, 7, 13))
    draws = rng.integers(0, 5, (32,5))
    weights = np.eye(5)[draws].sum(axis=1)
    got = L.gram_energy_components(data, weights)
    for i, idx in enumerate(draws):
        expected = energy_components(data[idx])
        for k in ('sentence','reading','residual','total'):
            assert got[k][i] == pytest.approx(expected[k], abs=1e-10)


def test_paired_acoustic_uses_same_sentence_blocks_and_reports_both_scopes():
    rng = np.random.default_rng(48)
    ids = np.repeat(np.arange(5), 7)
    baseline = rng.normal(size=len(ids))
    y = baseline + rng.normal(scale=.2, size=len(ids))
    scores = {'pca16': baseline + rng.normal(scale=.1, size=len(ids)),
              'lambda05': baseline + rng.normal(scale=.07, size=len(ids))}
    draws = rng.integers(0, 5, (96,5))
    full = L.lambda_paired_acoustic(scores,y,ids,np.ones(len(ids),bool),
                                   draws=draws,order=list(range(5)),
                                   first='lambda05',second='pca16')
    mask = np.ones(len(ids),bool); mask[0] = False
    part = L.lambda_paired_acoustic(scores,y,ids,mask,
                                   draws=draws,order=list(range(5)),
                                   first='lambda05',second='pca16')
    assert full['shared_audio_cells'] == len(ids)
    assert part['shared_audio_cells'] == len(ids)-1
    assert full['interval95']['requested_resamples'] == 96
    assert full['interval_bonferroni_grid']['confidence_level'] == pytest.approx(1-.05/L.ACOUSTIC_FAMILY_SIZE)


def test_full_lambda_panel_has_original_a_a1_and_energy_on_same_test_cells():
    train, test = bank('train'), bank('test', n=5, seed=123)
    fits = L.build_fits(train)
    lookup = {(r['content_id'],r['attribute']):i for i,r in enumerate(test.rows)}
    ids = sorted(set(test.contents.tolist()))
    panel = np.asarray([[lookup[s,name] for name in NAMES] for s in ids])
    rep = L.lambda_representation_evaluation(train,test,NAMES,panel,fits,repeats=64)
    assert list(rep['methods']) == list(L.LAMBDA_METHODS)
    assert rep['comparison_family_size'] == len(L.LAMBDA_PAIR_NAMES)
    assert rep['lambda_grid'] == [0., .25, .5, .75, 1.]
    assert [rep['methods'][k]['lambda'] for k in L.LAMBDA_METHODS] == [0., .25, .5, .75, 1.]
    assert len(rep['comparisons']) == len(L.LAMBDA_PAIR_NAMES)*8
    assert all(m['a_original_planned'] == 5*12 for m in rep['methods'].values())
    assert all(m['a1_complete_sentences'] == 5 for m in rep['methods'].values())
    assert {'a_original_margin','a_original_cosine','a1_alignment','a1_margin',
            'sentence_energy_retention','reading_energy_retention',
            'residual_energy_retention','total_energy_retention'} == {
                c['metric'] for c in rep['comparisons']}
    for r in rep['comparisons']:
        assert r['bootstrap_repeats'] == 64


@pytest.mark.parametrize('shape', [(5,7), (3,1,7)])
def test_gram_energy_rejects_nonbalanced_panel(shape):
    with pytest.raises(ValueError):
        L.gram_energy_components(np.zeros(shape), np.ones((2,3)))


def test_fixed_pca_deltas_have_honest_nonzero_coverage():
    train, test = bank('train'), bank('test', n=5, seed=66)
    fits = L.build_fits(train)
    original = L.evaluate_original_a_grid(test, NAMES, fits, repeats=40)
    assert len(original['methods']) == 5
    assert original['methods']['pca_within_kv']['lambda'] == 0.0
    assert original['methods']['pg_lambda025_within_kv']['lambda'] == .25
    assert original['methods']['pg_lambda075_within_kv']['lambda'] == .75
    assert len(original['comparisons']) == 8
    assert all(c['bootstrap']['requested_replicates'] == 40
               for c in original['comparisons'].values())


def test_acoustic_ci_families_count_all_prelisted_pairs():
    assert L.ACOUSTIC_FAMILY_SIZE == 24
    assert len(L.LAMBDA_PAIR_NAMES) == 8
    assert any(a == 'quarter_minus_pca' for a,_,_ in L.LAMBDA_PAIR_NAMES)
    assert any(a == 'threequarter_minus_pca' for a,_,_ in L.LAMBDA_PAIR_NAMES)
    assert any(a == 'full_minus_pca' for a,_,_ in L.LAMBDA_PAIR_NAMES)

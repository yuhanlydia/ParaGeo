"""Authored native C2 contract tests. Not executed during cloud delivery."""
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/analyze_cpu_acoustic_correspondence.py'
SPEC = importlib.util.spec_from_file_location('cpu_acoustic_correspondence_test_target', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
from speech_negotiation_kv.representation_metrics import correlations


def test_sufficient_statistics_match_legacy_correlations_with_missing_cells():
    x = np.array([1001., 1002., np.nan, 1004., 1007., 1003., 1008., 1009.])
    y = np.array([2., 3., 4., 1., 7., 8., 5., 6.])
    ids = np.repeat(['a', 'b', 'c', 'd'], 2)
    stats = MODULE.sentence_statistics(x, y, ids)
    actual = MODULE.point_from_stats(stats)
    expected = correlations(x, y, ids)
    assert actual['audio_cells'] == expected['overall']['n']
    assert actual['sentences'] == expected['sentences']
    assert actual['overall_r'] == pytest.approx(expected['overall']['r'], abs=1e-12)
    assert actual['within_sentence_r'] == pytest.approx(expected['within_sentence']['r'], abs=1e-12)


def test_duplicate_sentence_blocks_equal_explicit_resampled_rows():
    x = np.array([1., 4., 2., 3., 7., 5.])
    y = np.array([3., 1., 6., 5., 2., 7.])
    ids = np.repeat(['a', 'b', 'c'], 2)
    stats = MODULE.sentence_statistics(x, y, ids, sentence_order=['a', 'b', 'c'])
    picked = np.array([2, 0, 2])
    raw_indices = np.concatenate([np.arange(i * 2, i * 2 + 2) for i in picked])
    explicit = correlations(x[raw_indices], y[raw_indices], np.repeat([0, 1, 2], 2))
    sums = stats[picked].sum(axis=0)
    assert MODULE.r_from_sums(sums) == pytest.approx(explicit['overall']['r'])
    assert MODULE.r_from_sums(sums, True) == pytest.approx(explicit['within_sentence']['r'])


def test_paired_comparison_uses_identical_finite_cells():
    ids = np.repeat(['a', 'b', 'c'], 3)
    y = np.array([1., 4., 2., 2., 6., 4., 3., 2., 7.])
    pg = np.array([2., 5., 1., 3., 7., 4., 4., 1., 6.])
    pc = np.array([1., np.nan, 3., 4., 3., 6., 2., 5., 8.])
    draws = np.array([[0, 1, 2], [2, 0, 2], [1, 1, 0]])
    _, paired = MODULE.bootstrap_scope({'parageo16': pg, 'pca16': pc}, y, ids,
                                       np.ones(9, bool), draws=draws, order=['a', 'b', 'c'])
    shared = np.isfinite(pg) & np.isfinite(pc)
    expected_pg = correlations(pg[shared], y[shared], ids[shared])['within_sentence']['r']
    expected_pc = correlations(pc[shared], y[shared], ids[shared])['within_sentence']['r']
    assert paired['shared_audio_cells'] == 8
    assert paired['shared_sentences'] == 3
    assert paired['difference'] == pytest.approx(expected_pg - expected_pc)


def test_degenerate_scores_are_undefined_not_zero():
    stats = MODULE.sentence_statistics([4., 4., 4., 4.], [1., 2., 3., 4.], ['a', 'a', 'b', 'b'])
    point = MODULE.point_from_stats(stats)
    assert point['overall_r'] is None
    assert point['within_sentence_r'] is None
    result = MODULE.interval([None, None], None, 2)
    assert result['ci'] is None
    assert result['status'] == 'point_undefined'


def test_no_replacement_of_undefined_bootstrap_draws():
    result = MODULE.interval([.1, None, .3], .2, 3)
    assert result['ci'] is None
    assert result['defined_resamples'] == 2
    assert result['requested_resamples'] == 3
    assert result['status'] == 'undefined_resamples_interval_withheld'


def test_bonferroni_intervals_use_three_predeclared_comparisons():
    samples = np.linspace(-.2, .4, 1000).tolist()
    pointwise = MODULE.interval(samples, .1, 16)
    adjusted = MODULE.interval(samples, .1, 16, 3)
    assert adjusted['confidence_level'] == pytest.approx(1 - .05 / 3)
    assert adjusted['ci'][0] <= pointwise['ci'][0]
    assert adjusted['ci'][1] >= pointwise['ci'][1]


def test_one_sentence_cannot_produce_sentence_population_interval():
    result = MODULE.interval([.1, .2], .15, 1)
    assert result['ci'] is None
    assert result['status'] == 'fewer_than_two_contributing_sentences'


def test_effective_deadline_reserve_is_not_subtracted_twice():
    f0 = {'absolute_deadline': 100000.}
    value, _ = MODULE.deadline_from(f0)
    assert value == 78400.
    value, origin = MODULE.deadline_from(f0, {'deadline_epoch': 78400.})
    assert value == 78400.
    assert 'without_new_reserve' in origin
    with pytest.raises(ValueError, match='extend'):
        MODULE.deadline_from(f0, {'deadline_epoch': 90000.})


@pytest.mark.parametrize('key', ['effective_deadline', 'effective_deadline_epoch'])
def test_explicit_effective_deadline_aliases_are_copied(key):
    value, origin = MODULE.deadline_from({key: 78400.})
    assert value == 78400.
    assert 'without_new_reserve' in origin


def test_absolute_deadline_with_original_reserve_already_deducted_is_copied():
    f0 = {'absolute_deadline': 78400., 'reserve_seconds_already_deducted': 21600}
    value, origin = MODULE.deadline_from(f0)
    assert value == 78400.
    assert 'without_new_reserve' in origin


@pytest.mark.parametrize('previous', [
    {'deadline_epoch': 70000.},
    {'effective_deadline': 70000.},
    {'budget': {'deadline_epoch': 70000., 'reserve_seconds_already_deducted': 21600}},
])
def test_earlier_existing_effective_deadline_is_never_extended(previous):
    value, _ = MODULE.deadline_from({'effective_deadline': 78400.}, previous)
    assert value == 70000.


def test_ambiguous_deadline_aliases_and_unknown_reserve_are_rejected():
    with pytest.raises(ValueError, match='Conflicting'):
        MODULE.deadline_from({'effective_deadline': 78400., 'effective_deadline_epoch': 79000.})
    with pytest.raises(ValueError, match='reserve'):
        MODULE.deadline_from({'absolute_deadline': 100000., 'reserve_seconds_already_deducted': 3600})
    with pytest.raises(ValueError, match='Conflicting'):
        MODULE.deadline_from({'effective_deadline': 78400.},
                             {'deadline_epoch': 70000., 'budget': {'deadline_epoch': 71000.}})


def test_audio_panel_joins_exact_identities_and_rejects_conflicting_waveform_hash(tmp_path):
    wav = tmp_path / 'fixture.wav'
    with wave.open(str(wav), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b'\x00\x00' * 8)
    request = {'branch_id': 'b1', 'bank_id': 'bank1', 'audio_token_ids': [11, 12],
               'content_id': 's1', 'attribute': 'pitch::high'}
    common = dict(request, audio_sha256=MODULE.sha(wav), status='complete')
    asr = dict(common, measurement_stage='asr', asr={'normalized_wer': {'wer': .1}})
    acoustic = dict(common, measurement_stage='acoustics', acoustics={'f0_hz_median': 180.})
    paths = {key: tmp_path / (key + '.jsonl') for key in ('asr', 'acoustics')}
    protocol = {'inputs': {key: {'path': str(path)} for key, path in paths.items()}}
    bank = SimpleNamespace(rows=[request], requests=[request], ids=['b1'], exclusions=[])
    paths['asr'].write_text(json.dumps(asr) + '\n')
    paths['acoustics'].write_text(json.dumps(acoustic) + '\n')
    ledger, data = MODULE.audio_panel(bank, np.array([[0]]), protocol)
    assert ledger[0]['asr_issue'] is None
    assert ledger[0]['acoustic_issue'] is None
    assert data[0]['acoustics']['f0_hz_median'] == 180.
    assert data[0]['audio_sha256'] == common['audio_sha256']

    paths['acoustics'].write_text(json.dumps(dict(acoustic, audio_sha256='0' * 64)) + '\n')
    ledger, data = MODULE.audio_panel(bank, np.array([[0]]), protocol)
    assert ledger[0]['acoustic_issue'] == 'ASR_acoustics_waveform_mismatch'
    assert data[0]['acoustics'] == {}
    assert data[0]['audio_sha256'] is None
    for key, replacement in [('branch_id', 'wrong'), ('bank_id', 'wrong'), ('audio_token_ids', [99])]:
        paths['acoustics'].write_text(json.dumps(dict(acoustic, **{key: replacement})) + '\n')
        ledger, data = MODULE.audio_panel(bank, np.array([[0]]), protocol)
        assert ledger[0]['acoustic_issue'] == 'measurement_missing'
        assert data[0]['acoustics'] == {}


def test_changed_input_is_rejected(tmp_path):
    path = tmp_path / 'record.json'
    path.write_text('{}')
    entries = {'test_records': {'path': str(path), 'sha256': MODULE.sha(path)}}
    MODULE.verify_files(entries)
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='changed'):
        MODULE.verify_files(entries)


def test_prior_csv_cannot_substitute_for_paired_observations(tmp_path):
    path = tmp_path / 'acoustic_correspondence.csv'
    path.write_text('job,method,family,overall_r\na3_all60,parageo16,pitch,0.8\n')
    with pytest.raises(ValueError, match='exactly one'):
        MODULE.check_prior_csv(path, {})


def test_asr_mask_is_sensitivity_only_and_preserves_sentence_blocks():
    ids = np.repeat(['a', 'b', 'c'], 3)
    y = np.array([1., 3., 2., 4., 2., 6., 5., 7., 4.])
    scores = {'parageo16': y + np.tile([.1, -.2, .3], 3), 'pca16': y[::-1].copy()}
    draws = np.array([[0, 1, 2], [1, 2, 0]])
    primary, _ = MODULE.bootstrap_scope(scores, y, ids, np.ones(9, bool), draws=draws, order=['a', 'b', 'c'])
    sensitivity, _ = MODULE.bootstrap_scope(scores, y, ids, np.array([True] * 6 + [False] * 3),
                                            draws=draws, order=['a', 'b', 'c'])
    assert primary['parageo16']['audio_cells'] == 9
    assert primary['parageo16']['sentences'] == 3
    assert sensitivity['parageo16']['audio_cells'] == 6
    assert sensitivity['parageo16']['sentences'] == 2


def test_requested_grid_rejects_duplicate_or_missing_readings():
    records = [{'content_id': 'a', 'attribute': str(i)} for i in range(13)]
    assert MODULE.requested_grid(records, 1)[0] == ['a']
    with pytest.raises(ValueError, match='incomplete|dimensions'):
        MODULE.requested_grid(records[:-1], 1)
    with pytest.raises(ValueError, match='duplicate'):
        MODULE.requested_grid(records + [records[0]], 1)


def test_zero_or_bad_cluster_draws_are_rejected():
    scores = {'parageo16': np.arange(4.), 'pca16': np.arange(4.)}
    y = np.arange(4.)
    for draws in (np.empty((0, 2), int), np.array([[0, 2]])):
        with pytest.raises(ValueError, match='whole valid'):
            MODULE.bootstrap_scope(scores, y, ['a', 'a', 'b', 'b'], np.ones(4, bool),
                                   draws=draws, order=['a', 'b'])

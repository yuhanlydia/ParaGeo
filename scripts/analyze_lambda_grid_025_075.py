"""Five-point lambda=0/.25/.5/.75/1 exploratory representation/acoustic sweep.

Derived as a new, separate native-CPU child from C2. Historical C2 is immutable.

Source delivery is generated_unexecuted. Run only on the authorized native CPU
host with the original immutable bank and actual-waveform measurement records.
No model, inference, classifier, new audio, or test-selected setting is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '4'
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
import numpy as np
import analyze_representation_tradeoff as a3
import analyze_cpu_component_ablation as c1
from speech_negotiation_kv.rebuttal_geometry import (
    ProbeSpec, assert_external_disjoint, fit_geometry, load_feature_bank,
    partial_content_residual_basis,
)
from speech_negotiation_kv.ab_protocol import (
    matched_differences, unit_differences, pair_statistics, weighted_macro, cluster_bootstrap,
)
from speech_negotiation_kv.representation_metrics import energy_components, ratio

SCHEMA = 'parageo_lambda_grid_025_075_v1'
METHODS = ('full', 'pca16', 'lambda025', 'lambda05', 'lambda075', 'parageo16', 'random16')
LEGACY_METHODS = ('full', 'pca16', 'parageo16', 'random16')
PREVIOUS_LAMBDA_METHODS = ('pca16', 'lambda05', 'parageo16')
LAMBDA_METHODS = ('pca16', 'lambda025', 'lambda05', 'lambda075', 'parageo16')
LAMBDA_VALUE = {'pca16': 0., 'lambda025': .25, 'lambda05': .5,
                'lambda075': .75, 'parageo16': 1.}
LAMBDA_PAIR_NAMES = (
    ('quarter_minus_pca', 'lambda025', 'pca16'),
    ('half_minus_pca', 'lambda05', 'pca16'),
    ('threequarter_minus_pca', 'lambda075', 'pca16'),
    ('full_minus_pca', 'parageo16', 'pca16'),
    ('half_minus_quarter', 'lambda05', 'lambda025'),
    ('threequarter_minus_half', 'lambda075', 'lambda05'),
    ('full_minus_threequarter', 'parageo16', 'lambda075'),
    ('full_minus_half', 'parageo16', 'lambda05'),
)
C1_METHOD_MAP = {'pca16': 'pca_within_kv', 'lambda025': 'pg_lambda025_within_kv',
                 'lambda05': 'pg_lambda05_within_kv', 'lambda075': 'pg_lambda075_within_kv',
                 'parageo16': 'pg_within_kv'}
PUBLISHED_C1 = PROJECT / 'rounds/20261206_components_lambda/results/C1/RESULTS.json'
PUBLISHED_C2 = PROJECT / 'rounds/20261206_components_lambda/results/C2/SUMMARY.json'
PUBLISHED_HALF = PROJECT / 'rounds/20261206_lambda_pca_complete/results/SUMMARY.json'
ACOUSTIC_FAMILY_SIZE = len(LAMBDA_PAIR_NAMES) * len(a3.FAMILIES)
REPEATS = 10000
BOOTSTRAP_SEED = 2026120502
RANDOM_SEED = 2026120400
EXPECTED_TRAIN = 60
EXPECTED_TEST = 20
EXPECTED_READINGS = 13


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def sha(path):
    return a3.digest(path)


def deadline_from(f0, previous=None):
    """Inherit C1/A3 effective deadlines; never deduct the same reserve twice."""
    def parse(record):
        if not isinstance(record, dict):
            raise ValueError('An inherited deadline must be an object')
        reserve = record.get('reserve_seconds_already_deducted', 0)
        if isinstance(reserve, bool) or reserve not in (0, 21600):
            raise ValueError('Unknown pre-deducted reserve; reconcile the original budget')

        def finite(value):
            if isinstance(value, bool):
                raise ValueError('A positive finite inherited effective deadline is required')
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError('A positive finite inherited effective deadline is required') from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError('A positive finite inherited effective deadline is required')
            return value

        explicit = [(key, finite(record[key])) for key in
                    ('effective_deadline', 'effective_deadline_epoch', 'deadline_epoch') if key in record]
        if explicit:
            if any(abs(value - explicit[0][1]) > 1e-6 for _, value in explicit[1:]):
                raise ValueError('Conflicting effective deadline aliases; reconcile the original budget')
            # As in C1, an explicit effective deadline takes precedence over raw metadata.
            return explicit[0][1], 'effective_deadline_copied_without_new_reserve'
        if 'absolute_deadline' in record:
            deduction = 0 if reserve == 21600 else 21600
            value = finite(finite(record['absolute_deadline']) - deduction)
            origin = ('effective_deadline_copied_without_new_reserve' if deduction == 0
                      else 'absolute_deadline_minus_original_six_hour_reserve')
            return value, origin
        if 'deadline' in record and reserve == 21600:
            return finite(record['deadline']), 'effective_deadline_copied_without_new_reserve'
        raise ValueError('No interpretable finite inherited effective deadline')

    ceiling, f0_origin = parse(f0)
    if previous is not None:
        if not isinstance(previous, dict):
            raise ValueError('An inherited deadline protocol must be an object')
        value, _ = parse(previous['budget'] if 'budget' in previous else previous)
        if 'budget' in previous and any(key in previous for key in
                                       ('effective_deadline', 'effective_deadline_epoch', 'deadline_epoch')):
            outer, _ = parse(previous)
            if abs(outer - value) > 1e-6:
                raise ValueError('Conflicting nested and top-level effective deadlines')
        origin = 'previous_effective_deadline_copied_without_new_reserve'
    else:
        value, origin = ceiling, 'F0_' + f0_origin
    if value > ceiling + 1e-6:
        raise ValueError('Previous protocol would extend the original effective deadline')
    return float(value), origin


def check_deadline(protocol):
    if time.time() >= protocol['deadline_epoch']:
        raise RuntimeError('Inherited effective deadline reached; no reset or extension')


def environment():
    import threadpoolctl
    return {'python': sys.version.split()[0], 'numpy': np.__version__,
            'threadpoolctl': threadpoolctl.__version__}


def verify_files(entries):
    for logical, item in entries.items():
        if not Path(item['path']).is_file() or sha(item['path']) != item['sha256']:
            raise ValueError(f'Frozen file changed or missing: {logical}')


def requested_grid(records, expected_sentences, names=None):
    cells = [(r['content_id'], r['attribute']) for r in records]
    contents = sorted({c for c, _ in cells})
    actual_names = sorted({n for _, n in cells})
    if names is not None and actual_names != list(names):
        raise ValueError('Requested readings differ from frozen training readings')
    if len(contents) != expected_sentences or len(actual_names) != EXPECTED_READINGS:
        raise ValueError('Unexpected planned sentence/reading dimensions')
    if len(cells) != expected_sentences * EXPECTED_READINGS or len(set(cells)) != len(cells):
        raise ValueError('Requested grid is incomplete or contains duplicate cells')
    if any((c, n) not in set(cells) for c in contents for n in actual_names):
        raise ValueError('Requested grid is not rectangular')
    return contents, actual_names


def freeze(args):
    parent, output = args.parent.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Use a fresh output; frozen and partial attempts are retained')
    if output == parent or parent in output.parents or output in parent.parents:
        raise ValueError('Output must be separate from, and outside, the parent bank')
    paths = {f'{split}_{name.split(".")[0]}': parent / split / name
             for split in ('train', 'test') for name in ('records.jsonl', 'memory.npz')}
    paths.update(F0=parent / 'F0.json', asr=args.asr.resolve(), acoustics=args.acoustics.resolve(),
                 published_C1=PUBLISHED_C1.resolve(), published_C2=PUBLISHED_C2.resolve(),
                 published_half=PUBLISHED_HALF.resolve())
    if args.prior_export is not None:
        paths['prior_export'] = args.prior_export.resolve()
    if args.deadline_protocol is not None:
        paths['deadline_protocol'] = args.deadline_protocol.resolve()
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    train_records = a3.rows(paths['train_records'])
    train_ids, names = requested_grid(train_records, EXPECTED_TRAIN)
    if a3.REFERENCE not in names or any(x not in names for v in a3.FAMILIES.values() for x in v[:2]):
        raise ValueError('Required ordinary reading and physical-family readings are missing')
    test_ids, _ = requested_grid(a3.rows(paths['test_records']), EXPECTED_TEST, names)
    if set(train_ids) & set(test_ids):
        raise ValueError('Training and test sentence identities overlap')
    prior = read_json(paths['deadline_protocol']) if 'deadline_protocol' in paths else None
    if args.fresh_cpu_hours is None:
        inherited, origin = deadline_from(read_json(paths['F0']), prior)
    else:
        if not math.isfinite(args.fresh_cpu_hours) or not 0 < args.fresh_cpu_hours <= 24:
            raise ValueError('Fresh CPU-only follow-up must be in (0,24] hours')
        inherited, origin = time.time() + args.fresh_cpu_hours * 3600, 'new_user_authorized_cpu_followup'
    sources = [Path(__file__), Path(a3.__file__), Path(c1.__file__),
               PROJECT / 'src/speech_negotiation_kv/rebuttal_geometry.py',
               PROJECT / 'src/speech_negotiation_kv/representation_metrics.py',
               PROJECT / 'src/speech_negotiation_kv/ab_direction_transfer.py',
               PROJECT / 'src/speech_negotiation_kv/ab_protocol.py']
    protocol = {
        'schema': SCHEMA, 'status': 'frozen_not_run', 'exposure': 'supplementary_exploratory_previously_seen_test',
        'parent': str(parent), 'environment': environment(), 'names': names,
        'training_sentence_ids': train_ids, 'planned_test_sentence_ids': test_ids,
        'inputs': {key: {'path': str(path), 'sha256': sha(path)} for key, path in paths.items()},
        'sources': {str(path.relative_to(PROJECT)): {'path': str(path), 'sha256': sha(path)} for path in sources},
        'rank': 16, 'random_seed': RANDOM_SEED, 'bootstrap_seed': BOOTSTRAP_SEED,
        'expected_complete_test_sentences': 16,
        'bootstrap_repeats': REPEATS, 'threads': 4, 'max_memory_gib': 12, 'gpu_count': 0,
        'deadline_epoch': inherited, 'deadline_origin': origin,
        'selection': 'common complete 13-reading feature panel; no primary ASR quality selection',
        'asr_sensitivity_limit': 0.2, 'families': a3.FAMILIES,
        'primary_comparisons': [f'{tag}_within_sentence_r_{family}'
                                for tag, _, _ in LAMBDA_PAIR_NAMES
                                for family in a3.FAMILIES],
        'multiplicity': f'{ACOUSTIC_FAMILY_SIZE} prelisted exploratory lambda comparisons (8 pairs x 3 acoustic families), with Bonferroni correction; old PG-PCA C2 values unchanged',
        'lambda_values': [0.0, 0.25, 0.5, 0.75, 1.0],
        'original_a_pairs': [list(x) for x in LAMBDA_PAIR_NAMES],
        'already_seen_test_data': True,
        'test_feature_values_read_during_freeze': False,
        'interval_policy': 'at least2 contributing sentences and every bootstrap draw defined; otherwise withhold CI',
    }
    check_deadline(protocol)
    write_json(output / 'PROTOCOL.json', protocol)
    write_json(output / 'FREEZE_RECEIPT.json', {'protocol_sha256': sha(output / 'PROTOCOL.json'),
                                               'status': 'frozen_not_run', 'created_epoch': time.time()})
    print(json.dumps({'status': 'frozen_not_run', 'planned_test_requests': 260, 'gpu_count': 0}))


def sentence_statistics(x, y, sentence_ids, mask=None, sentence_order=None):
    """Per-cluster sufficient statistics, exactly matching legacy Pearson rules."""
    x, y, ids = np.asarray(x, float), np.asarray(y, float), np.asarray(sentence_ids)
    if x.ndim != 1 or x.shape != y.shape or x.shape != ids.shape:
        raise ValueError('Scores, measurements, and sentence IDs must align')
    allowed = np.ones(len(x), bool) if mask is None else np.asarray(mask, bool)
    if allowed.shape != x.shape:
        raise ValueError('Selection mask does not match the paired rows')
    order = list(dict.fromkeys(ids.tolist())) if sentence_order is None else list(sentence_order)
    if len(set(order)) != len(order) or not set(ids.tolist()) <= set(order):
        raise ValueError('Sentence order must contain each input cluster exactly once')
    keep = allowed & np.isfinite(x) & np.isfinite(y)
    # A fixed shift preserves every point/bootstrap correlation while avoiding
    # cancellation when raw scores or log-acoustic levels have a large offset.
    if keep.any():
        x = x - x[keep].mean()
        y = y - y[keep].mean()
    stats = []
    for sid in order:
        at = keep & (ids == sid)
        a, b = x[at], y[at]
        if not len(a):
            stats.append([0.] * 9)
            continue
        # Direct per-sentence centering agrees with representation_metrics.correlations.
        ac, bc = a - a.mean(), b - b.mean()
        stats.append([len(a), a.sum(), b.sum(), a @ a, b @ b, a @ b,
                      ac @ ac, bc @ bc, ac @ bc])
    return np.asarray(stats, float)


def r_from_sums(total, within=False):
    if total[0] < 3:
        return None
    if within:
        xx, yy, xy = total[6:9]
    else:
        xx = total[3] - total[1] * total[1] / total[0]
        yy = total[4] - total[2] * total[2] / total[0]
        xy = total[5] - total[1] * total[2] / total[0]
    if not np.isfinite([xx, yy, xy]).all() or xx <= 0 or yy <= 0:
        return None
    return float(np.clip(xy / np.sqrt(xx * yy), -1., 1.))


def point_from_stats(stats):
    total = np.asarray(stats, float).sum(axis=0)
    return {'audio_cells': int(total[0]), 'sentences': int(np.count_nonzero(stats[:, 0])),
            'overall_r': r_from_sums(total), 'within_sentence_r': r_from_sums(total, True)}


def interval(values, point, clusters, family_size=1):
    finite = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    reason = None
    if point is None:
        reason = 'point_undefined'
    elif clusters < 2:
        reason = 'fewer_than_two_contributing_sentences'
    elif len(finite) != len(values):
        reason = 'undefined_resamples_interval_withheld'
    q = .05 / (2 * family_size)
    return {'point': point, 'ci': np.quantile(finite, [q, 1-q]).tolist() if reason is None else None,
            'confidence_level': 1 - .05/family_size, 'defined_resamples': len(finite),
            'requested_resamples': len(values), 'status': reason or 'defined'}


def bootstrap_scope(scores, y, ids, mask, *, draws, order, deadline_epoch=None):
    """All methods share the same sampled sentence blocks; no row resampling."""
    draws = np.asarray(draws, int)
    if draws.ndim != 2 or draws.shape[1] != len(order) or not len(draws) or (draws < 0).any() or (draws >= len(order)).any():
        raise ValueError('Bootstrap draws must contain whole valid sentence blocks')
    stats = {key: sentence_statistics(value, y, ids, mask, order) for key, value in scores.items()}
    points = {key: point_from_stats(value) for key, value in stats.items()}
    samples = {key: {'overall_r': [], 'within_sentence_r': []} for key in stats}
    shared = np.asarray(mask, bool) & np.isfinite(scores['parageo16']) & np.isfinite(scores['pca16']) & np.isfinite(y)
    paired = {key: sentence_statistics(scores[key], y, ids, shared, order) for key in ('parageo16', 'pca16')}
    paired_points = {key: point_from_stats(value) for key, value in paired.items()}
    pg, pc = paired_points['parageo16']['within_sentence_r'], paired_points['pca16']['within_sentence_r']
    delta = pg-pc if pg is not None and pc is not None else None
    diffs = []
    for iteration, picked in enumerate(draws):
        if iteration % 128 == 0 and deadline_epoch is not None and time.time() >= deadline_epoch:
            raise RuntimeError('Inherited effective deadline reached during bootstrap')
        for key, value in stats.items():
            total = value[picked].sum(axis=0)
            samples[key]['overall_r'].append(r_from_sums(total))
            samples[key]['within_sentence_r'].append(r_from_sums(total, True))
        pa = r_from_sums(paired['parageo16'][picked].sum(axis=0), True)
        pb = r_from_sums(paired['pca16'][picked].sum(axis=0), True)
        diffs.append(pa-pb if pa is not None and pb is not None else None)
    result = {}
    for key, p in points.items():
        result[key] = dict(p)
        for metric in ('overall_r', 'within_sentence_r'):
            result[key][metric + '_interval'] = interval(samples[key][metric], p[metric], p['sentences'])
    n = paired_points['parageo16']['sentences']
    comparison = {'pg': 'parageo16', 'pca': 'pca16', 'metric': 'within_sentence_r',
                  'shared_audio_cells': paired_points['parageo16']['audio_cells'], 'shared_sentences': n,
                  'paired_pg_r': pg, 'paired_pca_r': pc, 'difference': delta,
                  'interval95': interval(diffs, delta, n),
                  'interval_bonferroni3': interval(diffs, delta, n, 3)}
    return result, comparison



def lambda_paired_acoustic(scores, y, ids, mask, *, draws, order, first, second, deadline_epoch=None):
    """Within-sentence correlation difference on shared audio cells/sentence draws."""
    shared = (np.asarray(mask, bool) & np.isfinite(y) &
              np.isfinite(scores[first]) & np.isfinite(scores[second]))
    pa = sentence_statistics(scores[first], y, ids, shared, order)
    pb = sentence_statistics(scores[second], y, ids, shared, order)
    oa, ob = point_from_stats(pa), point_from_stats(pb)
    if oa['audio_cells'] != ob['audio_cells'] or oa['sentences'] != ob['sentences']:
        raise AssertionError('Mismatch in paired audio coverage')
    ra, rb = oa['within_sentence_r'], ob['within_sentence_r']
    delta = None if ra is None or rb is None else ra - rb
    samples = []
    for index, picked in enumerate(draws):
        if index % 128 == 0 and deadline_epoch is not None and time.time() >= deadline_epoch:
            raise RuntimeError('CPU follow-up deadline reached during paired acoustic bootstrap')
        a = r_from_sums(pa[picked].sum(axis=0), True)
        b = r_from_sums(pb[picked].sum(axis=0), True)
        samples.append(None if a is None or b is None else a - b)
    n = oa['sentences']
    return {'first': first, 'second': second, 'shared_audio_cells': oa['audio_cells'],
            'shared_sentences': n, 'paired_first_r': ra, 'paired_second_r': rb,
            'difference': delta, 'interval95': interval(samples, delta, n),
            'interval_bonferroni_grid': interval(samples, delta, n, ACOUSTIC_FAMILY_SIZE)}


def gram_energy_components(panel, counts):
    """Exact balanced ANOVA energy for bootstrap-resampled sentence clusters.

    For G_st = mean_reading <z_sa,z_ta>, H_st = <mean_a z_sa,mean_a z_ta>,
    weighted components follow from quadratic forms in resampling counts.
    """
    x = np.asarray(panel, np.float64)
    w = np.asarray(counts, np.float64)
    if x.ndim != 3 or min(x.shape[:2]) < 2 or not np.isfinite(x).all():
        raise ValueError('Balanced finite sentence/reading panel required')
    if w.ndim != 2 or w.shape[1] != len(x) or np.any(w < 0):
        raise ValueError('Whole-sentence nonnegative bootstrap weights required')
    n = w.sum(axis=1)
    if np.any(n <= 1):
        raise ValueError('Empty or singleton resample not allowed')
    ns, nr, d = x.shape
    g = (x.reshape(ns, nr*d) @ x.reshape(ns, nr*d).T) / nr
    means = x.mean(axis=1)
    h = means @ means.T
    total0 = w @ np.diag(g) / n
    sentence0 = w @ np.diag(h) / n
    grand2 = np.einsum('bi,bi->b', w @ h, w) / n**2
    reading2 = np.einsum('bi,bi->b', w @ g, w) / n**2
    result = {'sentence': sentence0 - grand2,
              'reading': reading2 - grand2,
              'total': total0 - grand2}
    result['residual'] = result['total'] - result['sentence'] - result['reading']
    return result


def evaluate_original_a_grid(test, names, fits, *, repeats=10000, seed=2026120601):
    """Original A TEST-to-TEST contrasts at every fixed lambda value."""
    selected_names = [name for name in names if name != c1.REFERENCE]
    families = [name.split('::', 1)[0] for name in selected_names]
    diffs, contents = matched_differences(test, selected_names)
    methods, matrices = {}, {}
    for name in LAMBDA_METHODS:
        fit = fits[name]
        if fit.spec.component != 'kv' or fit.basis.shape[1] != 16:
            raise ValueError(f'Rank/component mismatch for lambda grid: {name}')
        units, valid = unit_differences(diffs @ fit.basis)
        same, gap = pair_statistics(units, valid, families)
        c1_key = C1_METHOD_MAP[name]
        matrices[c1_key] = gap
        methods[c1_key] = {
            'lambda': LAMBDA_VALUE[name],
            'same_attribute_cosine': weighted_macro(same)[0],
            'within_family_gap': weighted_macro(gap)[0],
            'valid_contrasts': int(valid.sum()),
            'planned_contrasts': int(valid.size),
            'actual_rank': int(fit.basis.shape[1]),
        }
    comparisons = {}
    for tag, first, second in LAMBDA_PAIR_NAMES:
        diff = matrices[C1_METHOD_MAP[first]] - matrices[C1_METHOD_MAP[second]]
        comparisons[tag] = {
            'first': C1_METHOD_MAP[first], 'second': C1_METHOD_MAP[second],
            'margin_difference': weighted_macro(diff)[0],
            'bootstrap': cluster_bootstrap(diff, repeats=repeats, seed=seed)}
    return {'methods': methods, 'comparisons': comparisons, 'content_ids': contents,
            'metric': 'original_test_to_test_within_family_margin',
            'bootstrap_seed': seed, 'bootstrap_repeats': repeats,
            'status': 'exploratory_previously_inspected_test_data_not_hyperparameter_selection'}


def lambda_representation_evaluation(train, test, names, panel, fits, *, repeats=10000, seed=2026120601):
    """Frozen cross-content metrics for all lambda endpoints and paired controls."""
    index = {C1_METHOD_MAP[k]: fits[k] for k in LAMBDA_METHODS}
    prepared = c1.prepare_templates(train, names, index)
    # All methods share identical 16 complete test sentences, never select by outcome.
    c1_methods, endpoints, _ = c1.evaluate_methods(train, test, panel, names, index, prepared)
    original = evaluate_original_a_grid(test, names, fits, repeats=repeats, seed=seed)
    n = len(panel)
    draws = np.random.default_rng(seed + 1).integers(0, n, size=(repeats, n))
    weight = np.eye(n, dtype=np.float64)[draws].sum(axis=1)
    point_weight = np.ones((1, n), np.float64)
    raw = test.features[panel]
    panels = {'full': raw}
    for name in LAMBDA_METHODS:
        fit = fits[name]
        panels[name] = fit.transform(raw.reshape(-1, raw.shape[-1])).reshape(n, len(names), -1)
    full_boot = gram_energy_components(panels['full'], weight)
    full_point = gram_energy_components(panels['full'], point_weight)
    energy_boot = {name: gram_energy_components(panels[name], weight) for name in LAMBDA_METHODS}
    energy_point = {name: gram_energy_components(panels[name], point_weight)
                    for name in LAMBDA_METHODS}
    for name, x in panels.items():
        one = gram_energy_components(x, point_weight)
        direct = energy_components(x)
        for key in ('sentence', 'reading', 'residual', 'total'):
            if not np.isclose(one[key][0], direct[key], rtol=1e-9, atol=1e-8):
                raise ArithmeticError(f'ANOVA Gram energy disagrees with direct computation: {name}/{key}')
    methods = {}
    for key in LAMBDA_METHODS:
        label = C1_METHOD_MAP[key]
        m = c1_methods[label]
        a = original['methods'][label]
        methods[key] = {'lambda': a['lambda'], 'rank': m['actual_rank'],
                        'a_original_cosine': a['same_attribute_cosine'],
                        'a_original_margin': a['within_family_gap'],
                        'a_original_defined': a['valid_contrasts'],
                        'a_original_planned': a['planned_contrasts'],
                        'a1_alignment': m['mean_cosine'],
                        'a1_margin': m['mean_margin'],
                        'a1_complete_sentences': m['complete_margin_sentences'],
                        'energy': {k: float(energy_point[key][k][0] / full_point[k][0])
                                   for k in ('sentence', 'reading', 'residual', 'total')}}
    comparisons = []
    target_names = [name for name in names if name != c1.REFERENCE]
    families = [name.split('::', 1)[0] for name in target_names]
    diffs, _ = matched_differences(test, target_names)
    original_same = {}
    for name in LAMBDA_METHODS:
        unit, valid = unit_differences(diffs @ fits[name].basis)
        same, gap = pair_statistics(unit, valid, families)
        original_same[name] = same
        if not np.isclose(weighted_macro(same)[0], methods[name]['a_original_cosine'], atol=1e-8):
            raise AssertionError('Original A same-attribute cosine mismatch')
    for tag, first, second in LAMBDA_PAIR_NAMES:
        f, g = C1_METHOD_MAP[first], C1_METHOD_MAP[second]
        # Retain original A paired margin and its source-sentence bootstrap.
        primary = original['comparisons'][tag]
        comparisons.append({'comparison': tag, 'metric': 'a_original_margin',
            'difference': primary['margin_difference'],
            'ci95': primary['bootstrap']['ci95'], 'defined_sentences': 20,
            'bootstrap_repeats': repeats})
        same_diff = original_same[first] - original_same[second]
        sb = cluster_bootstrap(same_diff, repeats=repeats, seed=seed)
        comparisons.append({'comparison': tag, 'metric': 'a_original_cosine',
            'difference': weighted_macro(same_diff)[0],
            'ci95': sb['ci95'], 'defined_sentences': 20, 'bootstrap_repeats': repeats})
        for metric, field in (('a1_alignment', 'cosine'), ('a1_margin', 'margin')):
            q = c1.paired_interval(endpoints[f][field], endpoints[g][field], draws,
                                   family_size=len(LAMBDA_PAIR_NAMES))
            comparisons.append({'comparison': tag, 'metric': metric,
                'difference': q['difference'], 'ci95': q['ci95'],
                'bonferroni_grid': q['ci_bonferroni'],
                'defined_sentences': q['paired_defined_sentences'],
                'bootstrap_repeats': repeats})
        for metric in ('sentence', 'reading', 'residual', 'total'):
            denominator = full_boot[metric]
            point = (energy_point[first][metric][0] - energy_point[second][metric][0]) / full_point[metric][0]
            values = np.divide(energy_boot[first][metric] - energy_boot[second][metric],
                               denominator, out=np.full_like(denominator, np.nan),
                               where=denominator > 0)
            iv = interval([float(v) if np.isfinite(v) else None for v in values],
                          float(point), n)
            comparisons.append({'comparison': tag, 'metric': metric + '_energy_retention',
                'difference': float(point), 'ci95': iv['ci'], 'defined_sentences': n,
                'bootstrap_repeats': repeats, 'status': iv['status']})
    return {'methods': methods, 'comparisons': comparisons, 'lambda_grid': [LAMBDA_VALUE[k] for k in LAMBDA_METHODS],
            'comparison_family_size': len(LAMBDA_PAIR_NAMES), 'original_a_metric':
            'test-to-test held-out contrast similarity, 214/240 defined',
            'a1_metric': 'train-template to held-out paired differences, 16 complete contents',
            'energy_metric': 'balanced ANOVA energy retained against Full KV (descriptive)',
            'inference': 'exploratory_on_previously_seen_data',
            'bootstrap_source_sentence_repeats': repeats}


def check_published_endpoints(rep, families, pinned):
    """Fail if existing lambda0/1 or C2 baselines drift from audited evidence."""
    published_c1 = read_json(pinned['published_C1']['path'])
    published_c2 = read_json(pinned['published_C2']['path'])
    for name in PREVIOUS_LAMBDA_METHODS:
        c1_key = C1_METHOD_MAP[name]
        actual = rep['methods'][name]
        old = published_c1['methods'][c1_key]
        orig = published_c1['original_a_lambda']['methods'][c1_key]
        for metric, previous in (
            ('a_original_cosine', orig['same_attribute_cosine']),
            ('a_original_margin', orig['within_family_gap']),
            ('a1_alignment', old['mean_cosine']),
            ('a1_margin', old['mean_margin']),
        ):
            if not np.isclose(actual[metric], previous, rtol=1e-8, atol=1e-8):
                raise ValueError(f'Published C1 endpoint mismatch: {name}/{metric}')
        for key in ('sentence', 'reading', 'residual', 'total'):
            previous = old['retention_relative_to_corresponding_full'][key]
            if not np.isclose(actual['energy'][key], previous, rtol=1e-8, atol=1e-8):
                raise ValueError(f'Published C1 energy mismatch: {name}/{key}')
    for family in a3.FAMILIES:
        for scope in ('all_panel', 'ASR_le_0_20'):
            current = families[family][scope]['methods']
            original = published_c2['families'][family][scope]['methods']
            for method in LEGACY_METHODS:
                for k in ('audio_cells','sentences','overall_r','within_sentence_r'):
                    x, y = current[method][k], original[method][k]
                    if not np.isclose(x, y, rtol=1e-8, atol=1e-8):
                        raise ValueError(f'Published C2 endpoint mismatch: {family}/{scope}/{method}/{k}')
    half = read_json(pinned['published_half']['path'])
    for family in a3.FAMILIES:
        for scope in ('all_panel', 'ASR_le_0_20'):
            source = half['families'][family][scope]['methods']['lambda05']
            current = families[family][scope]['methods']['lambda05']
            for metric in ('audio_cells', 'sentences', 'overall_r', 'within_sentence_r'):
                if not np.isclose(source[metric], current[metric], rtol=1e-8, atol=1e-8):
                    raise ValueError(f'Previously verified half-lambda drift: {family}/{scope}/{metric}')
    return {'status': 'published_C1_C2_half_lambda_endpoints_matched',
            'matched_C1_methods': len(PREVIOUS_LAMBDA_METHODS),
            'matched_C2_legacy_cells': len(a3.FAMILIES)*2*len(LEGACY_METHODS)*4,
            'matched_half_acoustic_cells': len(a3.FAMILIES)*2*4}


def build_fits(train):
    """The construction and random basis reproduce execute_job in the A3 runner."""
    pg = fit_geometry(train, ProbeSpec(method='parageo', rank=16))
    pca = replace(pg, spec=ProbeSpec(method='pca', rank=16), basis=pg.raw_basis)
    full = replace(pg, spec=ProbeSpec(method='full', rank=16), basis=None)
    rng = np.random.default_rng(RANDOM_SEED)
    q, _ = np.linalg.qr(rng.standard_normal((train.features.shape[1], min(16, train.features.shape[1]))))
    random = replace(pg, basis=q, spec=ProbeSpec(method='random', rank=16, random_seed=RANDOM_SEED))
    variants = {}
    for value, name in ((.25, 'lambda025'), (.5, 'lambda05'), (.75, 'lambda075')):
        variants[name] = replace(
            pg, spec=ProbeSpec(method='parageo', rank=16, content_orth_lambda=value),
            basis=partial_content_residual_basis(pg.raw_basis, pg.content_basis, value))
    if not all(f.basis.shape[1] == 16 for f in [pg, pca, *variants.values()]):
        raise ValueError('All five lambda bases must have identical actual rank 16')
    return {'full': full, 'pca16': pca, 'lambda025': variants['lambda025'],
            'lambda05': variants['lambda05'], 'lambda075': variants['lambda075'],
            'parageo16': pg, 'random16': random}


def build_panel(train, test, protocol):
    assert_external_disjoint(train, test)
    _, names = requested_grid(train.requests, EXPECTED_TRAIN, protocol['names'])
    all_ids, _ = requested_grid(test.requests, EXPECTED_TEST, names)
    if sorted(set(train.contents.tolist())) != protocol['training_sentence_ids']:
        raise ValueError('Some requested training sentences have no eligible features')
    cells = {(r['content_id'], r['attribute']): i for i, r in enumerate(test.rows)}
    if len(cells) != len(test.rows):
        raise ValueError('Duplicate eligible test cell')
    contents = [sid for sid in all_ids if all((sid, name) in cells for name in names)]
    if len(contents) != protocol['expected_complete_test_sentences']:
        raise ValueError('Complete-panel coverage differs from the published16-sentence A3 panel; reconcile inputs')
    panel = np.asarray([[cells[sid, name] for name in names] for sid in contents], int)
    return names, contents, panel


def audio_panel(test, panel, protocol):
    asr = a3.index_records(protocol['inputs']['asr']['path'])
    acoustics = a3.index_records(protocol['inputs']['acoustics']['path'])
    selected = set(panel.reshape(-1).tolist())
    selected_ids = {test.rows[i]['branch_id'] for i in selected}
    eligible = set(test.ids)
    exclusions = {r['branch_id']: r['reason'] for r in test.exclusions}
    ledger, matched = [], {}
    for row in test.requests:
        ar, ar_issue = a3.matched_audio(asr, row, 'asr')
        ac, ac_issue = a3.matched_audio(acoustics, row, 'acoustics')
        if ar is not None and ac is not None and ar['audio_sha256'] != ac['audio_sha256']:
            ac, ac_issue = None, 'ASR_acoustics_waveform_mismatch'
        wer = ar['asr']['normalized_wer']['wer'] if ar is not None else None
        matched[row['branch_id']] = {'wer': wer, 'acoustics': ac['acoustics'] if ac is not None else {},
                                     'audio_sha256': ac['audio_sha256'] if ac is not None else None}
        ledger.append({'branch_id': row['branch_id'], 'sentence_id': row['content_id'],
                       'attribute': row['attribute'], 'eligible_feature': row['branch_id'] in eligible,
                       'feature_exclusion': exclusions.get(row['branch_id']),
                       'in_complete_panel': row['branch_id'] in selected_ids,
                       'asr_issue': ar_issue, 'acoustic_issue': ac_issue, 'wer': wer,
                       'audio_sha256': matched[row['branch_id']]['audio_sha256']})
    data = [matched[test.rows[int(i)]['branch_id']] for i in panel.reshape(-1)]
    return ledger, data


def check_prior_csv(path, family_results):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = [r for r in csv.DictReader(stream) if r.get('job') == 'a3_all60' and r.get('method') in LEGACY_METHODS]
    indexed = {(r['method'], r['family']): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != {(m, f) for m in LEGACY_METHODS for f in a3.FAMILIES}:
        raise ValueError('Prior export lacks exactly one A3 row per method/family')
    checked = 0
    for (method, family), row in indexed.items():
        all_panel = family_results[family]['all_panel']['methods'][method]
        sens = family_results[family]['ASR_le_0_20']['methods'][method]
        for column, value in [('overall_r', all_panel['overall_r']),
                              ('within_sentence_r', all_panel['within_sentence_r']),
                              ('common_ASR_sensitivity_r', sens['overall_r'])]:
            prior = None if row.get(column) in ('', None) else float(row[column])
            if (prior is None) != (value is None) or (prior is not None and not np.isclose(prior, value, atol=1e-8, rtol=1e-7)):
                raise ValueError(f'Prior A3 correspondence differs: {method}/{family}/{column}')
            checked += 1
        for column, value in [('overall_n', all_panel['audio_cells']), ('common_ASR_sensitivity_n', sens['audio_cells'])]:
            if int(row[column]) != value:
                raise ValueError(f'Prior A3 cell count differs: {method}/{family}/{column}')
    return {'status': 'matched', 'checked_correlations': checked, 'tolerance_atol': 1e-8, 'tolerance_rtol': 1e-7}


def csv_write(path, records):
    with Path(path).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def number(value):
    return 'undefined' if value is None else f'{value:.6f}'


def ci_text(value):
    return 'withheld: ' + value['status'] if value['ci'] is None else '[' + ', '.join(number(x) for x in value['ci']) + ']'


def export_results(folder, summary):
    correlations, comparisons = [], []
    lines = ['# C2: geometry–actual-acoustics correspondence', '',
             'Status: completed native CPU analysis; exploratory, previously inspected test bank.', '',
             f"Computed at {summary['computed_at_utc']}.", '',
             'Completion is valid only with a matching ../COMPLETE.json and all sealed artifact hashes.', '',
             f"Training contents: {summary['training_sentences']}; planned test contents: 20; complete feature-panel contents: {summary['complete_test_sentences']}.", '',
             'All methods use training-only transforms and axes. Primary samples are not selected by ASR WER. The ASR≤0.20 rows are separately labelled sensitivity analyses.', '',
             'Intervals condition on the frozen fit and available complete panel. Audio cells and frames are not independent sentence units. No new speech was generated.', '']
    lines += ['## Actual representation ranks', '', '| Method | Actual rank |', '|---|---:|']
    lines += [f"| {method} | {summary['actual_ranks'][method]} |" for method in METHODS]
    lines += ['', 'PG/PCA actual ranks match: ' + str(summary['pg_pca_actual_rank_matched']) +
              '. If false, differences are not a matched-rank comparison.', '']
    for scope in ('all_panel', 'ASR_le_0_20'):
        lines += [f'## {scope}', '', '| Family | Method | Cells | Sentences | Overall r | 95% interval | Within-sentence r | 95% interval |',
                  '|---|---|---:|---:|---:|---|---:|---|']
        for family, item in summary['families'].items():
            for method in METHODS:
                row = item[scope]['methods'][method]
                lines.append(f"| {family} | {method} | {row['audio_cells']} | {row['sentences']} | {number(row['overall_r'])} | {ci_text(row['overall_r_interval'])} | {number(row['within_sentence_r'])} | {ci_text(row['within_sentence_r_interval'])} |")
                record = {'family': family, 'method': method, 'scope': scope,
                          'metric': item['acoustic_metric'], 'log_scale': item['log_scale'],
                          'training_pairs': item['training_pairs'], 'cells': row['audio_cells'], 'sentences': row['sentences']}
                for metric in ('overall_r', 'within_sentence_r'):
                    iv = row[metric + '_interval']
                    record.update({metric: row[metric], metric + '_ci_low': iv['ci'][0] if iv['ci'] else None,
                                   metric + '_ci_high': iv['ci'][1] if iv['ci'] else None,
                                   metric + '_defined_resamples': iv['defined_resamples'], metric + '_status': iv['status']})
                correlations.append(record)
            comp = item[scope]['pg_minus_pca']
            comparisons.append({'family': family, 'scope': scope, 'primary': scope == 'all_panel',
                                'shared_cells': comp['shared_audio_cells'], 'shared_sentences': comp['shared_sentences'],
                                'difference': comp['difference'],
                                'ci95': json.dumps(comp['interval95']['ci']),
                                'bonferroni3_interval': json.dumps(comp['interval_bonferroni3']['ci']),
                                'defined_resamples': comp['interval95']['defined_resamples'],
                                'status': comp['interval95']['status']})
        lines += ['']
    lines += ['## Primary paired PG−PCA comparisons', '',
              '| Family | Shared cells | Sentences | Δ within-sentence r | 95% interval | Bonferroni interval for 3 comparisons |',
              '|---|---:|---:|---:|---|---|']
    for family, item in summary['families'].items():
        row = item['all_panel']['pg_minus_pca']
        lines.append(f"| {family} | {row['shared_audio_cells']} | {row['shared_sentences']} | {number(row['difference'])} | {ci_text(row['interval95'])} | {ci_text(row['interval_bonferroni3'])} |")
    lines += ['', f'Percentile intervals use 10,000 paired sentence resamples; historical PG−PCA C2 uses 3-way Bonferroni, while the {ACOUSTIC_FAMILY_SIZE} lambda/acoustic comparisons use family-wide Bonferroni coverage. These are exploratory on previously inspected sentences, not confirmation. No p-value is fabricated.', '',
              'If any bootstrap draw is undefined or fewer than two sentence clusters contribute, the interval is withheld and the reason is retained. No replacement draws are sampled.', '',
              'Pace is log ASR words per total second, pitch is log median voiced F0, and volume is RMS dBFS. These retain the old A3 definitions. The high−low family axis is an acoustic probe, not a claim that the independent B interventions are opposite directions.', '',
              'The prior A3 CSV, when supplied, is checked against recomputed point values and counts. It is never used to manufacture uncertainty without paired observations.', '',
              'Only REPORT.md, SUMMARY.json, CORRELATIONS.csv and COMPARISONS.csv are aggregate publication candidates. Keep the protocol, pair arrays, ledgers and native paths private.', '']

    # The new six-acoustic-comparison family is separate from historical
    # 3-way PG-PCA reporting, which retains the old audit/interval definition.
    lambda_c2 = []
    lines += ['', '## Five-point λ grid acoustic comparisons (exploratory)', '',
              '| Scope | Family | Comparison | Δ within-sentence r | 95% CI | Bonferroni CI (24 comparisons) |',
              '|---|---|---|---:|---|---|']
    for scope in ('all_panel', 'ASR_le_0_20'):
        for family in a3.FAMILIES:
            for key, row in summary['families'][family][scope]['lambda_pairs'].items():
                lambda_c2.append({'scope': scope, 'family': family, 'comparison': key,
                    'first': row['first'], 'second': row['second'],
                    'shared_cells': row['shared_audio_cells'], 'shared_sentences': row['shared_sentences'],
                    'difference': row['difference'],
                    'ci95': json.dumps(row['interval95']['ci']),
                    'ci_bonferroni_grid': json.dumps(row['interval_bonferroni_grid']['ci']),
                    'status': row['interval95']['status']})
                lines.append(f"| {scope} | {family} | {key} | {number(row['difference'])} | "
                             f"{ci_text(row['interval95'])} | {ci_text(row['interval_bonferroni_grid'])} |")
    csv_write(folder / 'LAMBDA_C2_COMPARISONS.csv', lambda_c2)
    rep = summary['lambda_representation']
    methods = []
    lines += ['', '## Same-PCA-endpoint comparison for λ=0, 0.25, 0.5, 0.75, 1', '',
              '| λ | Original A cosine | Original A margin | A1 alignment | A1 margin | Sentence energy retained | Reading energy retained |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for method in LAMBDA_METHODS:
        row = rep['methods'][method]
        methods.append({'method': method, 'lambda': row['lambda'], 'rank': row['rank'],
                        'a_original_cosine': row['a_original_cosine'],
                        'a_original_margin': row['a_original_margin'],
                        'a_original_defined': row['a_original_defined'],
                        'a_original_planned': row['a_original_planned'],
                        'a1_alignment': row['a1_alignment'], 'a1_margin': row['a1_margin'],
                        'a1_complete_sentences': row['a1_complete_sentences'],
                        **{f'{key}_energy_retention': value for key, value in row['energy'].items()}})
        lines.append(f"| {row['lambda']:g} | {number(row['a_original_cosine'])} | "
                     f"{number(row['a_original_margin'])} | {number(row['a1_alignment'])} | "
                     f"{number(row['a1_margin'])} | {number(row['energy']['sentence'])} | "
                     f"{number(row['energy']['reading'])} |")
    csv_write(folder / 'LAMBDA_REPRESENTATION_METHODS.csv', methods)
    comp = []
    lines += ['', '## Paired λ comparison across original A, A1 alignment/margin, energy', '',
              '| Comparison | Endpoint | Difference | Source-bootstrap 95% CI |',
              '|---|---|---:|---|']
    for record in rep['comparisons']:
        comp.append({'comparison': record['comparison'], 'metric': record['metric'],
                     'difference': record['difference'],
                     'ci95': json.dumps(record.get('ci95')),
                     'bonferroni_grid': json.dumps(record.get('bonferroni_grid')),
                     'defined_sentences': record.get('defined_sentences'),
                     'bootstrap_repeats': record.get('bootstrap_repeats'),
                     'status': record.get('status', 'exploratory')})
        lines.append(f"| {record['comparison']} | {record['metric']} | {number(record['difference'])} | "
                     f"{record.get('ci95')} |")
    csv_write(folder / 'LAMBDA_REPRESENTATION_COMPARISONS.csv', comp)
    lines += ['', 'The original A metric pairs previously unseen TEST sentences; A1 uses TRAIN templates '
              'to score the 16 complete TEST sentences. C2 Pearson r uses actual measured F0/pace/RMS '
              'on 208 feature-panel cells; 198-cell ASR filtering is sensitivity only.',
              'Energy fractions are relative to the same Full KV baseline for all λ values. '
              'Bootstrap intervals are exploratory and cluster by source sentence, not audio cell. '
              'Reading-energy retention is not an independently verified pure paralinguistic signal.',
              'Comparisons are not pre-registered confirmation: lambda 0.25/0.75 were added after viewing existing results; do not choose an optimum from this test panel.',
              'The original 80-way experiment used a different eight-sentence protocol and had no matched '
              'PCA/half-λ evaluation; it is NOT reconstructed from these 12-attribute records.',
              'No claim of improved free-generation control follows from these analyses.',
              '', 'Published baseline checks: ' + str(summary['published_endpoint_audit']), '']
    write_json(folder / 'SUMMARY.json', summary)
    csv_write(folder / 'CORRELATIONS.csv', correlations)
    csv_write(folder / 'COMPARISONS.csv', comparisons)
    with (folder / 'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))


def run(args):
    output = args.output.resolve()
    protocol_path = output / 'PROTOCOL.json'
    protocol = read_json(protocol_path)
    if protocol.get('schema') != SCHEMA or read_json(output / 'FREEZE_RECEIPT.json')['protocol_sha256'] != sha(protocol_path):
        raise ValueError('Unknown or changed frozen protocol')
    verify_files(protocol['inputs']); verify_files(protocol['sources'])
    if environment() != protocol['environment']:
        raise ValueError('Frozen numerical environment changed')
    complete = output / 'COMPLETE.json'
    if complete.exists():
        receipt = read_json(complete)
        if receipt['protocol_sha256'] != sha(protocol_path):
            raise ValueError('Completion protocol differs')
        for name, expected in receipt['artifacts'].items():
            if sha(output / name) != expected:
                raise ValueError('Sealed artifact changed: ' + name)
        print(json.dumps({'status': 'verified_existing_completion'}))
        return
    check_deadline(protocol)
    folder = output / 'run'
    if folder.exists():
        raise FileExistsError('Incomplete run retained; reconcile the attempt before preparing a fresh output')
    folder.mkdir()
    write_json(folder / 'STARTED.json', {'protocol_sha256': sha(protocol_path), 'started_epoch': time.time()})
    if sys.platform.startswith('linux'):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = int(protocol['max_memory_gib'] * 1024**3)
        for inherited_limit in (soft, hard):
            if inherited_limit != resource.RLIM_INFINITY:
                cap = min(cap, inherited_limit)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=protocol['threads']):
        parent = Path(protocol['parent'])
        train = load_feature_bank(parent / 'train/records.jsonl', parent / 'train/memory.npz')
        requested_grid(train.requests, EXPECTED_TRAIN, protocol['names'])
        if sorted(set(train.contents.tolist())) != protocol['training_sentence_ids']:
            raise ValueError('Some requested training contents have no eligible features')
        # Fit and seal every transform and family axis before reading test KV.
        fits = build_fits(train)
        frozen_axes = {family: a3.paired_mean(train, values[0], values[1])
                       for family, values in a3.FAMILIES.items()}
        training_arrays = {}
        for method, fit in fits.items():
            training_arrays[method + '_mu_train'] = fit.mu_train
            training_arrays[method + '_basis'] = (np.empty((train.features.shape[1], 0))
                                                    if fit.basis is None else fit.basis)
            training_arrays[method + '_full_identity'] = np.asarray(fit.basis is None)
        for family, (axis, pair_count) in frozen_axes.items():
            training_arrays[family + '_raw_axis'] = axis
            training_arrays[family + '_training_pairs'] = np.asarray(pair_count)
        fit_path = folder / 'FROZEN_TRAINING_PRIVATE.npz'
        np.savez_compressed(fit_path, **training_arrays)
        write_json(folder / 'TRAIN_FIT_RECEIPT_PRIVATE.json', {
            'protocol_sha256': sha(protocol_path), 'training_artifact_sha256': sha(fit_path),
            'test_feature_values_read_before_fit': False, 'fitted_epoch': time.time(),
            'train_records_sha256': protocol['inputs']['train_records']['sha256'],
            'train_memory_sha256': protocol['inputs']['train_memory']['sha256'],
            'training_sentence_ids': protocol['training_sentence_ids']})
        check_deadline(protocol)
        test = load_feature_bank(parent / 'test/records.jsonl', parent / 'test/memory.npz')
        names, contents, panel = build_panel(train, test, protocol)
        ledger, audio = audio_panel(test, panel, protocol)
        write_json(folder / 'TEST_LEDGER_PRIVATE.json', ledger)
        write_json(folder / 'TRAIN_LEDGER_PRIVATE.json', {
            'planned_requests': len(train.requests), 'eligible_features': len(train.rows),
            'training_ids': train.ids, 'exclusions': train.exclusions})
        flat = test.features[panel.reshape(-1)]
        transformed = {key: fit.transform(flat) for key, fit in fits.items()}
        ids = np.repeat(contents, len(names))
        asr_mask = np.asarray([m['wer'] is not None and m['wer'] <= .2 for m in audio])
        rng = np.random.default_rng(protocol['bootstrap_seed'])
        # A single frozen sentence-resampling sequence is shared across methods and families.
        draws = rng.integers(0, len(contents), size=(protocol['bootstrap_repeats'], len(contents)))
        families, private = {}, {'sentence_ids': ids, 'reading_names': np.tile(names, len(contents)),
                                  'asr_mask': asr_mask, 'bootstrap_sentence_indices': draws}
        for family, (positive, negative, metric, log_scale) in a3.FAMILIES.items():
            check_deadline(protocol)
            raw_axis, training_pairs = frozen_axes[family]
            scores = {}
            for method, fit in fits.items():
                axis = raw_axis if fit.basis is None else raw_axis @ fit.basis
                norm = np.linalg.norm(axis)
                scores[method] = (transformed[method] @ axis / norm if np.isfinite(norm) and norm > 0
                                  else np.full(len(flat), np.nan))
                private[family + '_' + method + '_score'] = scores[method]
            values = []
            for item in audio:
                value = item['acoustics'].get(metric)
                if not isinstance(value, (int, float)) or not np.isfinite(value) or (log_scale and value <= 0):
                    value = np.nan
                elif log_scale:
                    value = np.log(value)
                values.append(value)
            y = np.asarray(values, float)
            private[family + '_acoustic'] = y
            families[family] = {'acoustic_metric': metric, 'log_scale': log_scale,
                                'training_pairs': training_pairs, 'planned_audio_cells': len(y),
                                'acoustic_defined': int(np.isfinite(y).sum())}
            for scope, mask in [('all_panel', np.ones(len(y), bool)), ('ASR_le_0_20', asr_mask)]:
                check_deadline(protocol)
                methods, comparison = bootstrap_scope(scores, y, ids, mask, draws=draws, order=contents,
                                                       deadline_epoch=protocol['deadline_epoch'])
                lambda_pairs = {}
                for key, first, second in LAMBDA_PAIR_NAMES:
                    lambda_pairs[key] = lambda_paired_acoustic(
                        scores, y, ids, mask, draws=draws, order=contents, first=first, second=second,
                        deadline_epoch=protocol['deadline_epoch'])
                families[family][scope] = {'methods': methods, 'pg_minus_pca': comparison,
                                          'lambda_pairs': lambda_pairs,
                                          'scope': 'primary' if scope == 'all_panel' else 'descriptive_sensitivity'}
        np.savez_compressed(folder / 'PAIRED_ROWS_PRIVATE.npz', **private)
        lambda_rep = lambda_representation_evaluation(train, test, names, panel, fits)
        consistency = check_published_endpoints(lambda_rep, families, protocol['inputs'])
        prior = (check_prior_csv(protocol['inputs']['prior_export']['path'], families)
                 if 'prior_export' in protocol['inputs'] else {'status': 'prior_export_not_supplied'})
        summary = {
            'schema': SCHEMA, 'status': 'completed_native_cpu_analysis', 'exploratory': True,
            'computed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'completion_requires': 'matching root COMPLETE.json and artifact hashes',
            'exposure': protocol['exposure'], 'gpu_count': 0, 'new_audio_count': 0,
            'training_sentences': len(set(train.contents.tolist())), 'planned_train_requests': len(train.requests),
            'eligible_train_features': len(train.rows), 'planned_test_sentences': EXPECTED_TEST,
            'planned_test_requests': len(test.requests), 'eligible_test_features': len(test.rows),
            'complete_test_sentences': len(contents), 'complete_panel_cells': len(flat),
            'coverage': {key: dict(Counter(row[key] for row in ledger if row[key] is not None))
                         for key in ('feature_exclusion', 'asr_issue', 'acoustic_issue')},
            'actual_ranks': {key: len(fit.feature_indices) if fit.basis is None else fit.basis.shape[1]
                             for key, fit in fits.items()},
            'pg_pca_actual_rank_matched': fits['parageo16'].basis.shape[1] == fits['pca16'].basis.shape[1],
            'families': families, 'lambda_representation': lambda_rep,
            'published_endpoint_audit': consistency,
            'prior_export_audit': prior,
            'bootstrap_repeats': protocol['bootstrap_repeats'], 'bootstrap_seed': protocol['bootstrap_seed'],
            'inference_unit': 'source sentence; all available readings stay in their sampled block',
            'interval_policy': protocol['interval_policy'], 'multiplicity': protocol['multiplicity'],
            'protocol_sha256': sha(protocol_path),
            'train_fit_before_test_features': True,
            'input_hashes': {key: value['sha256'] for key, value in protocol['inputs'].items()},
            'source_hashes': {key: value['sha256'] for key, value in protocol['sources'].items()},
            'limits': ['fixed trained transforms; no training-fit uncertainty',
                       'previously inspected complete feature panel; no new confirmation',
                       'correlation is not causal disentanglement or generation control',
                       'ASR sensitivity is not verified semantic-content admission'],
        }
        check_deadline(protocol)
        verify_files(protocol['inputs']); verify_files(protocol['sources'])
        export_results(folder, summary)
    check_deadline(protocol)
    artifacts = {str(path.relative_to(output)): sha(path) for path in folder.iterdir() if path.is_file()}
    write_json(complete, {'status': 'completed_native_cpu_analysis', 'protocol_sha256': sha(protocol_path),
                          'finished_epoch': time.time(), 'artifacts': artifacts})
    print(json.dumps({'status': 'completed_native_cpu_analysis', 'complete_test_sentences': len(contents),
                      'gpu_count': 0, 'new_audio_count': 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze_parser = sub.add_parser('freeze')
    for flag in ('parent', 'asr', 'acoustics', 'output'):
        freeze_parser.add_argument('--' + flag, type=Path, required=True)
    freeze_parser.add_argument('--prior-export', type=Path)
    freeze_parser.add_argument('--deadline-protocol', type=Path,
                               help='Copy an already effective A3 deadline; do not subtract its reserve again')
    freeze_parser.add_argument('--fresh-cpu-hours', type=float, default=None,
                               help='Separate user-authorized CPU-only follow-up budget; does not modify original F0')
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args) if args.command == 'freeze' else run(args)


if __name__ == '__main__':
    main()

"""C2: recover A3 acoustic correspondences and add paired sentence uncertainty.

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
from speech_negotiation_kv.rebuttal_geometry import (
    ProbeSpec, assert_external_disjoint, fit_geometry, load_feature_bank,
)

SCHEMA = 'parageo_cpu_acoustic_correspondence_v1'
METHODS = ('full', 'pca16', 'parageo16', 'random16')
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
    paths.update(F0=parent / 'F0.json', asr=args.asr.resolve(), acoustics=args.acoustics.resolve())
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
    inherited, origin = deadline_from(read_json(paths['F0']), prior)
    sources = [Path(__file__), Path(a3.__file__),
               PROJECT / 'src/speech_negotiation_kv/rebuttal_geometry.py',
               PROJECT / 'src/speech_negotiation_kv/representation_metrics.py']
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
        'primary_comparisons': ['parageo16_minus_pca16_within_sentence_r_' + k for k in a3.FAMILIES],
        'multiplicity': 'three primary PG-PCA differences; pointwise95 and Bonferroni98.3333 percentile intervals',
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


def build_fits(train):
    """The construction and random basis reproduce execute_job in the A3 runner."""
    pg = fit_geometry(train, ProbeSpec(method='parageo', rank=16))
    pca = replace(pg, spec=ProbeSpec(method='pca', rank=16), basis=pg.raw_basis)
    full = replace(pg, spec=ProbeSpec(method='full', rank=16), basis=None)
    rng = np.random.default_rng(RANDOM_SEED)
    q, _ = np.linalg.qr(rng.standard_normal((train.features.shape[1], min(16, train.features.shape[1]))))
    random = replace(pg, basis=q, spec=ProbeSpec(method='random', rank=16, random_seed=RANDOM_SEED))
    return {'full': full, 'pca16': pca, 'parageo16': pg, 'random16': random}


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
        rows = [r for r in csv.DictReader(stream) if r.get('job') == 'a3_all60' and r.get('method') in METHODS]
    indexed = {(r['method'], r['family']): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != {(m, f) for m in METHODS for f in a3.FAMILIES}:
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
    lines += ['', 'Percentile intervals use 10,000 paired sentence resamples; the Bonferroni confidence level is 98.3333% per primary comparison. They are exploratory intervals, not a fresh confirmatory claim. No p-value is fabricated.', '',
              'If any bootstrap draw is undefined or fewer than two sentence clusters contribute, the interval is withheld and the reason is retained. No replacement draws are sampled.', '',
              'Pace is log ASR words per total second, pitch is log median voiced F0, and volume is RMS dBFS. These retain the old A3 definitions. The high−low family axis is an acoustic probe, not a claim that the independent B interventions are opposite directions.', '',
              'The prior A3 CSV, when supplied, is checked against recomputed point values and counts. It is never used to manufacture uncertainty without paired observations.', '',
              'Only REPORT.md, SUMMARY.json, CORRELATIONS.csv and COMPARISONS.csv are aggregate publication candidates. Keep the protocol, pair arrays, ledgers and native paths private.', '']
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
                families[family][scope] = {'methods': methods, 'pg_minus_pca': comparison,
                                          'scope': 'primary' if scope == 'all_panel' else 'descriptive_sensitivity'}
        np.savez_compressed(folder / 'PAIRED_ROWS_PRIVATE.npz', **private)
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
            'families': families, 'prior_export_audit': prior,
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
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args) if args.command == 'freeze' else run(args)


if __name__ == '__main__':
    main()

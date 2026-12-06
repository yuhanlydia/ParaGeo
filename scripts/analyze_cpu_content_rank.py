"""C3: finite content-rank / legacy SVD-column sensitivity on the existing A bank.

The original legacy path takes up to eight right singular vectors of centered
sentence means without numerical-rank truncation. This child compares that path
with effective rank on three fixed eight-content training subsets. It does not
reproduce the unavailable original 590-row calibration or its 80-way accuracy.
No model, classifier, new audio, or GPU is used. Synthetic tests are not evidence.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '4'
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'scripts'))
import analyze_cpu_component_ablation as c1
import numpy as np
from speech_negotiation_kv.rebuttal_geometry import (
    ProbeSpec, assert_external_disjoint, center_within_content, fit_geometry,
    load_feature_bank, right_singular_basis,
)

SCHEMA = 'parageo_cpu_content_rank_v1'
RANK = 16
SUBSET_SIZE = 8
SUBSET_COUNT = 3
SUBSET_SEED = 2026120503
BOOTSTRAP_SEED = 2026120504
BOOTSTRAP_REPEATS = 10000
EXPECTED_COMPLETE_TEST = 16
METHODS = ('effective', 'legacy_svd8')
UPSTREAM = 'yuhanlydia/ParaGeo@dd78b42cfa84060c23311a41156a730f6a439f9b'


def fixed_subsets(content_ids):
    ids = sorted(str(x) for x in content_ids)
    if len(ids) != len(set(ids)) or len(ids) != 60:
        raise ValueError('C3 requires the complete 60-content planned training inventory')
    order = np.random.default_rng(SUBSET_SEED).permutation(ids).tolist()
    return {f'subset_{i}': order[i * SUBSET_SIZE:(i + 1) * SUBSET_SIZE]
            for i in range(SUBSET_COUNT)}


def select_contents(bank, content_ids):
    wanted = set(content_ids)
    if len(wanted) != len(content_ids):
        raise ValueError('Repeated content in a fixed subset')
    chosen = np.flatnonzero(np.isin(bank.contents, list(wanted)))
    if set(bank.contents[chosen].tolist()) != wanted:
        raise ValueError('A fixed training content has no eligible features; do not replace it')
    return bank.take(chosen)


def projector_distance(first, second):
    """Frobenius distance of orthogonal projectors without allocating D by D."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError('Aligned column bases are required')
    return float(np.sqrt(max(0., a.shape[1] + b.shape[1]
                             - 2 * float(np.square(a.T @ b).sum()))))


def audit_means(means, raw_basis=None):
    means = np.asarray(means, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] < 2 or not np.isfinite(means).all():
        raise ValueError('At least two finite sentence means are required')
    matrix = means - means.mean(axis=0)
    effective, values, tolerance = right_singular_basis(
        matrix, effective=True, rank_cap=len(means) - 1)
    legacy, _, _ = right_singular_basis(matrix, 8, effective=False)
    extra = legacy[:, effective.shape[1]:]
    total = float(np.square(matrix).sum())
    extra_energy = float(np.square(matrix @ extra).sum())
    overlap = None
    if raw_basis is not None:
        raw_basis = np.asarray(raw_basis, float)
        if raw_basis.ndim != 2 or raw_basis.shape[0] != matrix.shape[1]:
            raise ValueError('Raw basis does not match centered means')
        if raw_basis.shape[1]:
            overlap = float(np.square(extra.T @ raw_basis).sum() / raw_basis.shape[1])
    return {'training_contents': len(means), 'rank_cap': len(means) - 1,
            'effective_content_rank': effective.shape[1],
            'numerical_rank_before_cap': int(np.sum(values > tolerance)),
            'legacy_content_columns': legacy.shape[1],
            'extra_columns': extra.shape[1], 'tolerance': tolerance,
            'singular_values': values.tolist(),
            'smallest_singular_value': float(values[-1]) if len(values) else None,
            'extra_mean_energy_fraction': extra_energy / total if total > 0 else None,
            'extra_raw_basis_overlap_fraction': overlap,
            'content_projector_distance_frobenius': projector_distance(effective, legacy),
            'rank_bound_satisfied': effective.shape[1] <= len(means) - 1}


def fit_pair(train, rank=RANK):
    spec = ProbeSpec(method='parageo', rank=rank)
    fits = {'effective': fit_geometry(train, spec),
            'legacy_svd8': fit_geometry(train, spec, legacy_content_columns=True)}
    if not np.allclose(fits['effective'].raw_basis, fits['legacy_svd8'].raw_basis,
                       atol=1e-12, rtol=1e-12):
        raise ValueError('Paired fits did not preserve the same raw paralinguistic basis')
    return fits


def fit_training_subsets(train, subsets, names, output=None, check=None, rank=RANK):
    prepared, audits, public_fit_rows = {}, [], []
    for label, ids in subsets.items():
        if check: check()
        subset = select_contents(train, ids)
        fits = fit_pair(subset, rank=rank)
        templates = c1.prepare_templates(subset, names, fits)
        strict, legacy = fits['effective'], fits['legacy_svd8']
        base = {'subset': label, 'scope': 'eight_content_fit', 'omitted_slot': None,
                **audit_means(strict.content_means, strict.raw_basis)}
        audits.append(base)
        public_fit_rows.append({'subset': label, 'training_requested_rows': len(subset.requests),
            'training_eligible_rows': len(subset.rows),
            'strict_actual_rank': strict.basis.shape[1],
            'legacy_actual_rank': legacy.basis.shape[1],
            'actual_rank_matched': strict.basis.shape[1] == legacy.basis.shape[1],
            'pg_projector_distance_frobenius': projector_distance(strict.basis, legacy.basis),
            **{k: v for k, v in base.items() if k not in ('subset', 'scope', 'omitted_slot')}})
        # These 24 omissions audit training means only; no held-out evaluation or
        # claim of reproducing the original 80-way LOCO classification follows.
        for slot in range(len(ids)):
            folded = select_contents(subset, [value for j, value in enumerate(ids) if j != slot])
            _, means, _ = center_within_content(folded.features, folded.contents)
            audits.append({'subset': label, 'scope': 'seven_content_loco_rank_only',
                           'omitted_slot': slot, **audit_means(means)})
        if output is not None:
            folder = output / 'training_subsets_private' / label
            folder.mkdir(parents=True)
            c1.preserve_training_fit(folder, fits, templates, subset)
        prepared[label] = {'train': subset, 'fits': fits, 'templates': templates}
    if output is not None:
        identities = {str(p.relative_to(output)): c1.digest(p)
                      for p in (output / 'training_subsets_private').rglob('*') if p.is_file()}
        c1.write_json(output / 'TRAIN_FIT_RECEIPT.private.json', {
            'all_fits_and_templates_saved_before_test_feature_read': True,
            'subset_content_ids': subsets, 'fit_artifacts': identities,
            'training_source_hashes': train.source_hashes})
    return prepared, audits, public_fit_rows


def aggregate_pair(subset_endpoints, draws):
    """Average the fixed fits per test sentence, never count fits as replicates."""
    if len(subset_endpoints) != SUBSET_COUNT:
        raise ValueError('All three frozen training subsets must be retained')
    result, private = {}, {}
    for metric in ('margin', 'cosine'):
        a = np.stack([row['effective'][metric] for row in subset_endpoints])
        b = np.stack([row['legacy_svd8'][metric] for row in subset_endpoints])
        # np.mean intentionally preserves undefined subsets; no nanmean or
        # successful-subset selection may silently change the fixed estimator.
        first, second = a.mean(axis=0), b.mean(axis=0)
        result[metric] = c1.paired_interval(first, second, draws, family_size=1)
        result[metric]['role'] = 'primary' if metric == 'margin' else 'secondary_descriptive'
        if metric != 'margin':
            result[metric]['ci95'] = None
            result[metric]['ci_bonferroni'] = None
            result[metric]['status'] = 'secondary_point_estimate_only'
        private[metric] = {'effective_by_sentence': first, 'legacy_by_sentence': second}
    return result, private


def source_paths():
    return [Path(__file__), Path(c1.__file__), *c1.source_paths()[1:]]


def freeze(args):
    parent, output = args.parent.resolve(), args.output.resolve()
    if output.exists(): raise FileExistsError('Use a fresh child directory')
    if parent == output or parent in output.parents:
        raise ValueError('Output must be outside the immutable parent')
    inputs = [parent / split / name for split in ('train', 'test')
              for name in ('records.jsonl', 'memory.npz')] + [parent / 'F0.json']
    for path in inputs:
        if not path.is_file(): raise FileNotFoundError(path)
    train_ids, names = c1.inventory(c1.read_rows(parent / 'train/records.jsonl'), 60)
    test_ids, _ = c1.inventory(c1.read_rows(parent / 'test/records.jsonl'), 20, names)
    if set(train_ids) & set(test_ids): raise ValueError('Train/test requested content overlap')
    protocol = {'schema': SCHEMA, 'status': 'frozen_exploratory_not_run', 'parent': str(parent),
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'inputs': {str(p): c1.digest(p) for p in inputs},
        'sources': {str(p): c1.digest(p) for p in source_paths()}, 'environment': c1.environment(),
        'train_sentence_ids': train_ids, 'test_sentence_ids': test_ids, 'reading_names': names,
        'subsets': fixed_subsets(train_ids), 'subset_seed': SUBSET_SEED,
        'rank': RANK, 'methods': list(METHODS), 'expected_complete_test_sentences': EXPECTED_COMPLETE_TEST,
        'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_repeats': BOOTSTRAP_REPEATS,
        'primary_endpoint': 'effective_minus_legacy_margin_after_equal_subset_average_per_sentence',
        'budget': c1.inherited_deadline(json.loads((parent / 'F0.json').read_text())),
        'resources': {'gpus': 0, 'blas_threads': 4, 'max_memory_gib': 12},
        'legacy_definition': {'source': UPSTREAM, 'function': 'parageo.py::semantic_subspace',
            'rule': 'first up to eight right singular vectors of centered means, no effective-rank cutoff',
            'caveat': 'same semantic-column choice in current stable fitter; not full original-pipeline reproduction'},
        'scope': 'exploratory on fixed new-bank subsets; original 590-row sensitivity remains unmeasured',
        'subset_inference': 'three fixed fits, not independent replications; source sentence is bootstrap unit',
        'loco_scope': '24 seven-content training-rank audits only, no original 80-way accuracy',
        'test_features_read_during_freeze': False}
    c1.check_deadline(protocol)
    c1.write_json(output / 'PROTOCOL.json', protocol)
    print(json.dumps({'status': 'frozen_not_run', 'output': str(output), 'gpus': 0}))


def verify(protocol):
    expected = {'schema': SCHEMA, 'rank': RANK, 'methods': list(METHODS), 'subset_seed': SUBSET_SEED,
                'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_repeats': BOOTSTRAP_REPEATS,
                'expected_complete_test_sentences': EXPECTED_COMPLETE_TEST}
    for key, value in expected.items():
        if protocol.get(key) != value: raise ValueError(f'Frozen {key} changed')
    if protocol['subsets'] != fixed_subsets(protocol['train_sentence_ids']):
        raise ValueError('Frozen training subsets changed')
    for section in ('sources', 'inputs'):
        for path, value in protocol[section].items():
            if c1.digest(path) != value: raise ValueError(f'Frozen {section} identity changed: {path}')
    if protocol['environment'] != c1.environment(): raise ValueError('Numerical environment changed')
    c1.check_deadline(protocol)


def report(result):
    lines = ['# C3 content-rank sensitivity: CPU result', '',
        'Status: completed exploratory analysis of the new A bank. This is not a recovery of the original 590-row experiment.', '',
        f"Three fixed disjoint eight-content training subsets; common test panel: {result['complete_test_sentences']} sentences × 13 readings.", '',
        '## Training-rank and null-column diagnostics', '',
        '| Subset | Effective content rank | Legacy columns | Extra columns | Extra mean-energy fraction | Extra raw-basis overlap | PG projector distance | Strict/legacy PG rank |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for row in result['fit_diagnostics']:
        lines.append(f"| {row['subset']} | {row['effective_content_rank']} | {row['legacy_content_columns']} | {row['extra_columns']} | "
                     f"{c1.fmt(row['extra_mean_energy_fraction'])} | {c1.fmt(row['extra_raw_basis_overlap_fraction'])} | "
                     f"{c1.fmt(row['pg_projector_distance_frobenius'])} | {row['strict_actual_rank']}/{row['legacy_actual_rank']} |")
    lines += ['', '## Method table', '',
        '| Subset | Method | Cosine | Same-family margin | Sentence / Full | Reading / Full | Residual / Full |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in result['method_rows']:
        lines.append('| ' + ' | '.join(str(row[k]) if k in ('subset', 'method') else c1.fmt(row[k])
                      for k in ('subset', 'method', 'cosine', 'margin', 'sentence_retention', 'reading_retention', 'residual_retention')) + ' |')
    primary = result['comparisons']['margin']
    lines += ['', '## One fixed primary comparison', '',
        f"Effective − legacy margin: **{c1.fmt(primary['difference'])}**, exploratory 95% interval **{c1.interval_text(primary['ci95'])}**.",
        f"Defined paired sentences: {primary['paired_defined_sentences']}/{primary['planned_panel_sentences']}.", '',
        '- Each test sentence is averaged equally across the three fixed fits before 10,000 sentence bootstrap draws. Fits are not independent samples.',
        '- Missing subset/attribute endpoints remain undefined; an incomplete primary panel withholds its interval.',
        '- The extra SVD columns have no resolved centered-mean variance; their effect on the raw style basis is measured, not assumed harmless.',
        '- Extra column count may exceed one when effective rank is below seven. Null-space vectors and any observed sensitivity depend on numerical basis choices.',
        '- Twenty-four seven-content omissions audit rank ≤6 only; they are not original 80-way LOCO classification results.',
        '- All 20 planned test contents and 260 requests are retained in the private panel ledger. No ASR gate or outcome-selected subset is used.',
        '- Rank mismatch is reported; no arbitrary columns are added to equalize PG ranks.',
        '- Scientific inference is conditional on fixed training fits and previously inspected generated data. No generation-control claim follows.', '']
    return '\n'.join(lines)


def run(args):
    output = args.output.resolve()
    protocol = json.loads((output / 'PROTOCOL.json').read_text())
    if sorted(p.name for p in output.iterdir()) != ['PROTOCOL.json']:
        raise FileExistsError('A prior attempt exists; preserve and reconcile it')
    verify(protocol)
    c1.write_json(output / 'ATTEMPT.json', {'status': 'started', 'pid': os.getpid(),
        'protocol_sha256': c1.digest(output / 'PROTOCOL.json')})
    if sys.platform.startswith('linux'):
        import resource
        c1.cap_address_space(resource)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        parent = Path(protocol['parent'])
        train = load_feature_bank(parent / 'train/records.jsonl', parent / 'train/memory.npz')
        train_ids, names = c1.inventory(train.requests, 60, protocol['reading_names'])
        if train_ids != protocol['train_sentence_ids']:
            raise ValueError('Training requested content identities changed')
        prepared, audits, diagnostics = fit_training_subsets(train, protocol['subsets'], names,
            output=output, check=lambda: c1.check_deadline(protocol))
        # All three fits, templates and identities are sealed before held-out KV.
        test = load_feature_bank(parent / 'test/records.jsonl', parent / 'test/memory.npz')
        test_ids, _ = c1.inventory(test.requests, 20, names)
        if test_ids != protocol['test_sentence_ids']: raise ValueError('Test identity changed')
        assert_external_disjoint(train, test)
        contents, indices, ledger = c1.complete_panel(test, names)
        if len(contents) != EXPECTED_COMPLETE_TEST:
            raise ValueError('Original A3 common 16×13 panel not recovered; reconcile inputs')
        c1.write_json(output / 'PANEL.private.json', {'content_ids': contents, 'ledger': ledger,
            'training_exclusions': train.exclusions, 'test_exclusions': test.exclusions})
        method_rows, detailed, endpoints = [], {}, []
        for label, saved in prepared.items():
            c1.check_deadline(protocol)
            methods, values, _ = c1.evaluate_methods(saved['train'], test, indices, names,
                                                     saved['fits'], saved['templates'])
            detailed[label] = methods
            endpoints.append(values)
            for method, value in methods.items():
                method_rows.append({'subset': label, 'method': method,
                    'actual_rank': value['actual_rank'], 'cosine': value['mean_cosine'],
                    'margin': value['mean_margin'],
                    **{f'{k}_retention': v for k, v in value['retention_relative_to_corresponding_full'].items()},
                    'complete_margin_sentences': value['complete_margin_sentences']})
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, len(contents), size=(BOOTSTRAP_REPEATS, len(contents)))
        comparisons, average = aggregate_pair(endpoints, draws)
        result = c1.json_safe({'schema': SCHEMA, 'status': 'native_computation_complete_exploratory',
            'planned_test_sentences': 20, 'planned_test_requests': len(test.requests),
            'complete_test_sentences': len(contents), 'training_subsets': SUBSET_COUNT,
            'training_contents_per_subset': SUBSET_SIZE, 'fit_diagnostics': diagnostics,
            'rank_audits': audits, 'methods': detailed, 'method_rows': method_rows,
            'comparisons': comparisons, 'scope': protocol['scope'],
            'bootstrap': {'unit': 'test source sentence after equal fixed-subset averaging',
                'repeats': BOOTSTRAP_REPEATS, 'seed': BOOTSTRAP_SEED, 'primary_comparisons': 1},
            'protocol_sha256': c1.digest(output / 'PROTOCOL.json')})
        verify(protocol)
        c1.write_json(output / 'RESULTS.json', result)
        c1.write_json(output / 'SENTENCE_ENDPOINTS.private.json', c1.json_safe({
            'content_ids': contents, 'subset_endpoints': endpoints, 'averaged': average}))
        c1.write_csv(output / 'METHODS.csv', method_rows)
        c1.write_csv(output / 'RANK_AUDIT.csv', [{**row, 'singular_values': json.dumps(row['singular_values'])}
                                                for row in audits])
        c1.write_csv(output / 'CONTRASTS.csv', [{'metric': name, 'difference': row['difference'],
            'ci95': json.dumps(row['ci95']), 'role': row['role'], 'status': row['status'],
            'defined_sentences': row['paired_defined_sentences']} for name, row in comparisons.items()])
        with (output / 'REPORT.md').open('x', encoding='utf-8') as stream:
            stream.write(report(result))
        c1.check_deadline(protocol)
        c1.write_json(output / 'RECEIPT.json', {'status': 'native_computation_complete_exploratory',
            'protocol_sha256': c1.digest(output / 'PROTOCOL.json'), 'gpu_used': False,
            'environment': c1.environment(),
            'artifacts': {str(p.relative_to(output)): c1.digest(p) for p in output.rglob('*') if p.is_file()}})
    print(json.dumps({'status': 'native_computation_complete_exploratory', 'output': str(output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('freeze')
    prep.add_argument('--parent', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    execute = sub.add_parser('run')
    execute.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args) if args.command == 'freeze' else run(args)

"""A3/A4 CPU-only, train-only fitting, exposed-data exploratory analysis.

freeze writes an immutable source/selection protocol; run consumes that protocol.
No generation, model download, supervised classifier or test-based selection.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'src'))
import numpy as np
from speech_negotiation_kv.rebuttal_geometry import (
    ProbeSpec, fit_geometry, load_feature_bank, assert_external_disjoint)
from speech_negotiation_kv.representation_metrics import (
    COMPONENTS, alignment, correlations, energy_components, paired_bootstrap, paired_alignment_summary, ratio)

SEEDS = (2026120401, 2026120402, 2026120403)
SIZES = (8, 16, 32, 60)
REFERENCE = 'Reference::ordinary natural reading'
FAMILIES = {
    'pace': ('Pace::fast pace', 'Pace::slow pace', 'asr_words_per_total_second', True),
    'pitch': ('Pitch::high pitch', 'Pitch::low pitch', 'f0_hz_median', True),
    'volume': ('Volume::loudly volume', 'Volume::quietly volume', 'rms_dbfs', False),
}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f: json.dump(value, f, indent=2, allow_nan=False)

def check_deadline(protocol):
    if time.time() >= protocol['deadline_epoch']:
        raise RuntimeError('Original cumulative execution deadline reached')

def finite_mean(x):
    a = np.asarray(x, float); a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else None

def freeze(a):
    if a.output.exists(): raise FileExistsError('Choose a fresh analysis output; never overwrite')
    parent = a.parent.resolve(); output = a.output.resolve()
    if output == parent or parent in output.parents:
        raise ValueError('Analysis output must be outside immutable parent run')
    inputs = [parent/f'{split}/{name}' for split in ('train', 'test')
              for name in ('records.jsonl', 'memory.npz')]
    inputs += [parent/'F0.json', a.asr.resolve(), a.acoustics.resolve()]
    for p in inputs:
        if not p.is_file(): raise FileNotFoundError(p)
    train = rows(parent/'train/records.jsonl')
    ids = sorted({r['content_id'] for r in train})
    names = sorted({r['attribute'] for r in train})
    if len(ids) != 60 or REFERENCE not in names:
        raise ValueError('This protocol requires the original60 training sentences and ordinary reference')
    jobs = [{'id': 'a3_all60', 'stage': 'a3', 'n': 60, 'sentence_ids': ids, 'permutation_seed': None}]
    for seed in SEEDS:
        permutation = np.random.default_rng(seed).permutation(ids).tolist()
        for n in SIZES:
            jobs.append({'id': f'a4_s{seed}_n{n}', 'stage': 'a4', 'n': n,
                         'sentence_ids': sorted(permutation[:n]), 'permutation_seed': seed})
    sources = [Path(__file__), PROJECT/'src/speech_negotiation_kv/rebuttal_geometry.py',
               PROJECT/'src/speech_negotiation_kv/representation_metrics.py']
    import threadpoolctl
    protocol = {'environment': {'python': sys.version.split()[0], 'numpy': np.__version__, 'threadpoolctl': threadpoolctl.__version__}, 'schema': 'representation_tradeoff_v1', 'status': 'frozen_exploratory',
                'parent': str(parent), 'asr': str(a.asr.resolve()), 'acoustics': str(a.acoustics.resolve()),
                'inputs': {str(p): digest(p) for p in inputs},
                'sources': {str(p): digest(p) for p in sources}, 'names': names, 'jobs': jobs,
                'rank': 16, 'random_seed': 2026120400, 'bootstrap_seed': 2026120410,
                'bootstrap_repeats': 2000, 'threads': 4, 'max_memory_gib': 12,
                'deadline_epoch': float(json.loads((parent/'F0.json').read_text())['absolute_deadline'])-21600,
                'exposure': 'Previously inspected development/test data; exploratory only',
                'selection': 'All requested train sentence IDs; test panel common complete eligible features; no ASR filtering in primary panel',
                'asr_sensitivity_limit': .2, 'style_noninferiority_margin': None,
                'test_feature_values_read_during_freeze': False}
    check_deadline(protocol); save(output/'PROTOCOL.json', protocol)
    print(json.dumps({'status': 'frozen_not_run', 'jobs': len(jobs), 'output': str(output)}))

def matched_audio(records, request, measurement):
    """Join on branch AND actual discrete audio; reject ambiguous waveform identity."""
    found = [r for r in records.get(request['branch_id'], [])
             if r.get('audio_token_ids') == request.get('audio_token_ids')
             and r.get('bank_id') == request.get('bank_id')]
    identities = {r.get('audio_sha256') for r in found}
    if not found: return None, 'measurement_missing'
    for r in found:
        if r.get('status') != 'complete': return None, 'measurement_not_complete'
        if r.get('measurement_stage') != measurement: return None, 'measurement_stage_mismatch'
        payload = r.get(measurement)
        if not isinstance(payload, dict) or not payload: return None, 'measurement_payload_missing'
        if measurement == 'asr':
            value = payload.get('normalized_wer', {}).get('wer')
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                return None, 'invalid_normalized_wer'
        else:
            values = [payload.get(v[2]) for v in FAMILIES.values()]
            if not any(isinstance(v, (int, float)) and np.isfinite(v) for v in values):
                return None, 'acoustic_payload_unusable'
    if None in identities or len(identities) != 1: return None, 'ambiguous_waveform_identity'
    signatures = {json.dumps(r.get(measurement), sort_keys=True) for r in found}
    if len(signatures) != 1: return None, 'conflicting_measurements'
    return found[0], None

def index_records(path):
    result = {}
    for r in rows(path): result.setdefault(r['branch_id'], []).append(r)
    return result

def paired_mean(bank, positive, negative):
    indexed = {(r['content_id'], r['attribute']): x for r, x in zip(bank.rows, bank.features)}
    if len(indexed) != len(bank.rows): raise ValueError('Duplicate training sentence/reading cell')
    diffs = [indexed[c, positive]-indexed[c, negative] for c in sorted(set(bank.contents.tolist()))
             if (c, positive) in indexed and (c, negative) in indexed]
    return (np.mean(diffs, axis=0), len(diffs)) if diffs else (np.full(bank.features.shape[1], np.nan), 0)

def execute_job(bank, test, panel_indices, contents, names, audio_measurements, protocol, folder):
    pg = fit_geometry(bank, ProbeSpec(method='parageo', rank=16))
    pca = replace(pg, spec=ProbeSpec(method='pca', rank=16), basis=pg.raw_basis)
    full = replace(pg, spec=ProbeSpec(method='full', rank=16), basis=None)
    rng = np.random.default_rng(protocol['random_seed'])
    random_basis, _ = np.linalg.qr(rng.standard_normal((bank.features.shape[1], min(16, bank.features.shape[1]))))
    fits = {'parageo16': pg, 'pca16': pca, 'random16': replace(pg, basis=random_basis,
            spec=ProbeSpec(method='random', rank=16, random_seed=protocol['random_seed'])), 'full': full}
    rank = pg.basis.shape[1]
    pca_compare = 'pca16'
    if rank != pca.basis.shape[1] or rank != 16:
        pca_compare = f'pca_actual{rank}'
        fits[pca_compare] = replace(pca, basis=pg.raw_basis[:, :rank])
        fits[f'random_actual{rank}'] = replace(fits['random16'], basis=random_basis[:, :rank])
    x = test.features[panel_indices]
    panels = {key: fit.transform(x.reshape(-1, x.shape[-1])).reshape(len(contents), len(names), -1)
              for key, fit in fits.items()}
    energy = {key: energy_components(z) for key, z in panels.items()}
    full_energy = energy['full']; ref = names.index(REFERENCE)
    prototypes = []; counts = {}
    for name in names:
        direction, n = paired_mean(bank, name, REFERENCE); prototypes.append(direction); counts[name] = n
    prototypes = np.asarray(prototypes)
    result = {'training_sentences': len(set(bank.contents.tolist())), 'training_audio_rows': len(bank.rows),
              'training_ids': bank.ids, 'train_exclusions': bank.exclusions,
              'test_sentences': contents, 'reading_conditions': names, 'methods': {},
              'primary_pg_pca_comparison': ['parageo16', pca_compare], 'prototype_pair_counts': counts}
    alignment_cells = {}
    for key, fit in fits.items():
        check_deadline(protocol)
        basis = fit.basis
        if basis is not None and not np.allclose(basis.T@basis, np.eye(basis.shape[1]), atol=1e-8):
            raise ArithmeticError('Basis is not orthonormal')
        proto = prototypes if basis is None else prototypes@basis
        cos = alignment(panels[key], proto, ref)
        alignment_cells[key] = cos
        functional = {}
        for family, (pos, neg, metric, log_scale) in FAMILIES.items():
            axis, pair_count = paired_mean(bank, pos, neg)
            if basis is not None: axis = axis@basis
            norm = np.linalg.norm(axis)
            score = (panels[key].reshape(len(contents)*len(names), panels[key].shape[-1])@axis/norm
                     if np.isfinite(norm) and norm > 0 else np.full(len(contents)*len(names), np.nan))
            q = []; valid_content = []
            for idx in panel_indices.reshape(-1):
                m = audio_measurements[int(idx)]; v = (m['acoustics'] or {}).get(metric)
                if not isinstance(v, (int, float)) or not np.isfinite(v) or (log_scale and v <= 0): v = np.nan
                elif log_scale: v = np.log(v)
                q.append(v); valid_content.append(m['wer'] is not None and m['wer'] <= .2)
            ids = np.repeat(contents, len(names)); mask = np.asarray(valid_content)
            functional[family] = {'training_pairs': pair_count, 'planned_audio_cells': len(score),
                'acoustic_defined': int(np.isfinite(q).sum()), 'ASR_sensitivity_cells': int(mask.sum()), 'acoustic_metric': metric,
                'acoustic_log_scale': log_scale, 'all_panel': correlations(score, q, ids),
                'common_ASR_threshold_sensitivity': correlations(score[mask], np.asarray(q)[mask], ids[mask]),
                'sensitivity_note': 'Same ASR mask across methods; not semantic-content admission'}
        result['methods'][key] = {'actual_rank': x.shape[-1] if basis is None else basis.shape[1],
            'energy': energy[key], 'retention_relative_to_full': {k: ratio(energy[key][k], full_energy[k]) for k in COMPONENTS},
            'alignment_mean': finite_mean(cos), 'alignment_defined_cells': int(np.isfinite(cos).sum()),
            'alignment_by_sentence': [finite_mean(row) for row in cos], 'functional': functional}
        np.savez_compressed(folder/f'{key}_fit.npz', mu_train=fit.mu_train,
            basis=np.empty((bank.features.shape[1], 0)) if basis is None else basis,
            full_identity=np.asarray(basis is None), content_basis=fit.content_basis,
            train_prototypes_full=prototypes)
    check_deadline(protocol)
    result['bootstrap'] = paired_bootstrap(panels, pg='parageo16', pca=pca_compare,
        repeats=protocol['bootstrap_repeats'], seed=protocol['bootstrap_seed'], deadline_epoch=protocol['deadline_epoch'])
    result['paired_alignment'] = paired_alignment_summary(alignment_cells['parageo16'], alignment_cells[pca_compare],
        repeats=protocol['bootstrap_repeats'], seed=protocol['bootstrap_seed'], deadline_epoch=protocol['deadline_epoch'])
    return result

def run(a):
    protocol_path = a.output/'PROTOCOL.json'; protocol = json.loads(protocol_path.read_text())
    if protocol.get('schema') != 'representation_tradeoff_v1': raise ValueError('Unknown protocol')
    for section in ('sources', 'inputs'):
        for path, expected in protocol[section].items():
            if digest(path) != expected: raise ValueError(f'Frozen source/input changed: {path}')
    check_deadline(protocol)
    import threadpoolctl
    current_environment = {'python': sys.version.split()[0], 'numpy': np.__version__, 'threadpoolctl': threadpoolctl.__version__}
    if protocol['environment'] != current_environment: raise ValueError('Frozen numerical environment changed')
    # Linux native resource ceiling; macOS synthetic tests remain small.
    if sys.platform.startswith('linux'):
        import resource
        cap = int(protocol['max_memory_gib'] * 1024**3)
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY: cap = min(cap, hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    # No GPU library is imported by this runner.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=protocol['threads']):
        parent = Path(protocol['parent'])
        train = load_feature_bank(parent/'train/records.jsonl', parent/'train/memory.npz')
        test = load_feature_bank(parent/'test/records.jsonl', parent/'test/memory.npz')
        assert_external_disjoint(train, test)
        for bank in (train, test):
            cells = [(r['content_id'], r['attribute']) for r in bank.requests]
            if len(set(cells)) != len(cells): raise ValueError('Duplicate requested sentence/reading cell')
        names = protocol['names']; all_contents = sorted({r['content_id'] for r in test.requests})
        if {r['attribute'] for r in test.requests} != set(names):
            raise ValueError('Test requested conditions differ from frozen training conditions')
        ix = {}
        for i, r in enumerate(test.rows):
            key = r['content_id'], r['attribute']
            if key in ix: raise ValueError('Duplicate eligible sentence/reading cell')
            if r['attribute'] not in names: raise ValueError('Unfrozen test reading condition')
            ix[key] = i
        contents = [c for c in all_contents if all((c, n) in ix for n in names)]
        if len(contents) < 2: raise ValueError('Insufficient common balanced test sentences')
        panel_indices = np.asarray([[ix[c, n] for n in names] for c in contents])
        asr, acoustics = index_records(protocol['asr']), index_records(protocol['acoustics'])
        train_ledger = []
        train_eligible = set(train.ids)
        train_exclusions = {r['branch_id']: r['reason'] for r in train.exclusions}
        for request in train.requests:
            ar, issue = matched_audio(asr, request, 'asr')
            wer = ar['asr']['normalized_wer']['wer'] if ar else None
            train_ledger.append({'branch_id': request['branch_id'], 'sentence_id': request['content_id'],
                'attribute': request['attribute'], 'eligible_feature': request['branch_id'] in train_eligible,
                'feature_exclusion': train_exclusions.get(request['branch_id']), 'wer': wer,
                'ASR_above_0_20': None if wer is None else wer > .2, 'asr_issue': issue})
        train_ledger_path = a.output/'TRAIN_LEDGER.json'
        if train_ledger_path.exists():
            if json.loads(train_ledger_path.read_text()) != train_ledger: raise ValueError('Training ledger changed')
        else: save(train_ledger_path, train_ledger)
        measurements = []; ledger = []; eligible = {r['branch_id'] for r in test.rows}
        exclusions = {r['branch_id']: r['reason'] for r in test.exclusions}
        for request in test.requests:
            ar, ar_error = matched_audio(asr, request, 'asr'); ac, ac_error = matched_audio(acoustics, request, 'acoustics')
            if ar and ac and ar['audio_sha256'] != ac['audio_sha256']:
                ac = None; ac_error = 'ASR_acoustics_waveform_mismatch'
            wer = ar.get('asr', {}).get('normalized_wer', {}).get('wer') if ar else None
            ledger.append({'branch_id': request['branch_id'], 'sentence_id': request['content_id'],
                'attribute': request['attribute'], 'eligible_feature': request['branch_id'] in eligible,
                'feature_exclusion': exclusions.get(request['branch_id']),
                'in_common_panel': request['content_id'] in contents and request['branch_id'] in eligible,
                'panel_exclusion': None if request['content_id'] in contents else 'incomplete_sentence_panel',
                'wer': wer, 'ASR_above_0_20': None if wer is None else wer > .2,
                'asr_issue': ar_error, 'acoustics_issue': ac_error})
        for r in test.rows:
            ar, _ = matched_audio(asr, r, 'asr'); ac, _ = matched_audio(acoustics, r, 'acoustics')
            if ar and ac and ar['audio_sha256'] != ac['audio_sha256']: ac = None
            measurements.append({'wer': ar.get('asr', {}).get('normalized_wer', {}).get('wer') if ar else None,
                                 'acoustics': ac.get('acoustics') if ac else None})
        inventory = {'all_planned_test': len(test.requests), 'eligible_test': len(test.rows),
            'balanced_sentences': contents, 'all_requested_sentences': all_contents, 'ledger': ledger}
        inventory_path = a.output/'PANEL.json'
        if inventory_path.exists():
            if json.loads(inventory_path.read_text()) != inventory: raise ValueError('Frozen panel changed')
        else: save(inventory_path, inventory)
        for job in protocol['jobs']:
            if job['stage'] != a.stage: continue
            check_deadline(protocol)
            key = hashlib.sha256(json.dumps(job['sentence_ids']).encode()).hexdigest()[:16]
            folder = a.output/'fits'/key; complete = folder/'COMPLETE.json'
            if complete.exists():
                receipt = json.loads(complete.read_text())
                if receipt['protocol_sha256'] != digest(protocol_path): raise ValueError('Protocol changed')
                for name, expected in receipt['artifacts'].items():
                    if digest(folder/name) != expected: raise ValueError('Completed artifact changed')
            else:
                if folder.exists(): raise FileExistsError(f'Incomplete attempt retained at {folder}; diagnose, do not overwrite')
                folder.mkdir(parents=True)
                save(folder/'STARTED.json', {'job': job, 'protocol_sha256': digest(protocol_path), 'started': time.time()})
                indices = [i for i, r in enumerate(train.rows) if r['content_id'] in job['sentence_ids']]
                subset = train.take(indices)
                if len(set(subset.contents.tolist())) != job['n']:
                    raise ValueError('A requested training sentence has no eligible features; cannot claim nominal n')
                result = execute_job(subset, test, panel_indices, contents, names, measurements, protocol, folder)
                result.update(requested_n=job['n'], subset_sentence_ids=job['sentence_ids'], inferential_status='exploratory_exposed_test')
                save(folder/'RESULT.json', result)
                save(complete, {'protocol_sha256': digest(protocol_path), 'finished': time.time(),
                    'artifacts': {p.name: digest(p) for p in folder.iterdir() if p.is_file()}})
            mapping = a.output/'jobs'/f"{job['id']}.json"
            mapped = {'job': job, 'fit_key': key, 'result_sha256': digest(folder/'RESULT.json'),
                      'note': 'Identical sentence sets share one fit; n60 permutations are not independent'}
            if mapping.exists():
                if json.loads(mapping.read_text()) != mapped: raise ValueError('Completed job mapping changed')
            else: save(mapping, mapped)
            print(json.dumps({'job': job['id'], 'fit_key': key, 'status': 'verified_complete'}), flush=True)
    receipt = a.output/f'{a.stage}_COMPLETE.json'
    if receipt.exists():
        if json.loads(receipt.read_text())['protocol_sha256'] != digest(protocol_path):
            raise ValueError('Stage receipt protocol mismatch')
    else: save(receipt, {'stage': a.stage, 'finished': time.time(), 'protocol_sha256': digest(protocol_path),
        'panel_sha256': digest(a.output/'PANEL.json'), 'train_ledger_sha256': digest(a.output/'TRAIN_LEDGER.json')})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('freeze'); f.add_argument('--parent', type=Path, required=True)
    f.add_argument('--asr', type=Path, required=True); f.add_argument('--acoustics', type=Path, required=True)
    f.add_argument('--output', type=Path, required=True)
    r = sub.add_parser('run'); r.add_argument('--output', type=Path, required=True)
    r.add_argument('--stage', choices=['a3', 'a4'], required=True)
    args = parser.parse_args()
    freeze(args) if args.command == 'freeze' else run(args)

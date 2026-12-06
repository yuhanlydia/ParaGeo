#!/usr/bin/env python
"""Train-only fits and held-out contrast evaluation for A/B v1."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'src'))
from speech_negotiation_kv.ab_protocol import (
    REFERENCE, matched_differences, contrast_directions, unit_differences,
    pair_statistics, weighted_macro, cluster_bootstrap, family_permutation,
)
from speech_negotiation_kv.rebuttal_geometry import load_feature_bank, fit_geometry, ProbeSpec, assert_external_disjoint
from speech_negotiation_kv.rebuttal_pipeline import atomic_json, file_hash


def fit(run):
    output = run/'frozen/ab_contrasts.npz'
    receipt = run/'frozen/ab_contrasts.json'
    inputs = {f: file_hash(run/f) for f in ['F0.json', 'train/records.jsonl', 'train/memory.npz']}
    sources = {f: file_hash(PROJECT/f) for f in ['scripts/run_ab_geometry.py', 'src/speech_negotiation_kv/ab_protocol.py', 'src/speech_negotiation_kv/rebuttal_geometry.py']}
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior['inputs'] != inputs or prior['sources'] != sources or file_hash(output) != prior['artifact_sha256']:
            raise ValueError('Frozen fit identity changed')
        return
    bank = load_feature_bank(run/'train/records.jsonl', run/'train/memory.npz')
    f0 = json.loads((run/'F0.json').read_text())
    names = sorted(set(f0['catalog']) - {REFERENCE})
    differences, contents = matched_differences(bank, names)
    arrays = {'names': np.asarray(names), 'layers': np.asarray(bank.layers),
              'feature_shape': np.asarray(bank.feature_shape), 'training_content_ids': np.asarray(contents)}
    fits = {}
    for method in ('pca', 'parageo', 'random'):
        ranks = [16, 4, 8, 32] if method == 'parageo' else [16]
        for rank in ranks:
            # The existing algorithm is within-content PCA then content-space removal.
            spec = ProbeSpec(method=method, rank=rank, random_seed=20261203)
            geometry = fit_geometry(bank, spec)
            key = f'{method}_r{rank}'
            arrays[key] = geometry.basis
            fits[key] = {'requested_rank': rank, 'actual_rank': geometry.basis.shape[1],
                         'projected_variance': geometry.projected_variance,
                         'content_rank': geometry.content_basis.shape[1]}
    arrays.update(contrast_directions(differences, arrays['parageo_r16']))
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(output)
    atomic_json(receipt, {'schema': 'ab_train_only_contrasts_v1', 'inputs': inputs, 'sources': sources,
        'artifact_sha256': file_hash(output), 'fits': fits, 'training_requests': len(bank.requests),
        'valid_features': len(bank.rows), 'exclusions': bank.exclusions,
        'matched_training_counts': dict(zip(names, arrays['counts'].tolist())),
        'basis_uses_style_labels': False, 'directions_use_training_attribute_reference_pairs': True,
        'primary_comparison': 'parageo_r16 minus pca_r16 held-out within-family gap',
        'ordinary_pca_definition': 'within-content-centered PCA, shared with ParaGeo before content projection'})
    print(json.dumps({'stage':'fit', 'artifact':str(output), 'training_features':len(bank.rows)}), flush=True)


def evaluate(run):
    fit_receipt = json.loads((run/'frozen/ab_contrasts.json').read_text())
    path = run/'frozen/ab_contrasts.npz'
    if file_hash(path) != fit_receipt['artifact_sha256']:
        raise ValueError('Frozen artifact changed')
    train = load_feature_bank(run/'train/records.jsonl', run/'train/memory.npz')
    test = load_feature_bank(run/'test/records.jsonl', run/'test/memory.npz')
    assert_external_disjoint(train, test)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    names = arrays['names'].tolist()
    families = [name.split('::')[0] for name in names]
    differences, contents = matched_differences(test, names)
    matrices, summaries = {}, {}
    for method in ['full', 'pca_r16', 'parageo_r16', 'random_r16', 'parageo_r4', 'parageo_r8', 'parageo_r32']:
        projected = differences if method == 'full' else differences @ arrays[method]
        units, valid = unit_differences(projected)
        same, gap = pair_statistics(units, valid, families)
        matrices[method] = gap
        m_same, per_same = weighted_macro(same)
        m_gap, per_gap = weighted_macro(gap)
        summaries[method] = {'requested_contrasts': len(contents)*len(names), 'defined_contrasts':int(valid.sum()),
            'same_attribute_cosine': m_same, 'within_family_gap': m_gap,
            'same_cosine_bootstrap': cluster_bootstrap(same), 'gap_bootstrap': cluster_bootstrap(gap),
            'per_attribute': {name: {'defined_contents':int(valid[:,i].sum()),
                                    'same_cosine':float(per_same[i]) if np.isfinite(per_same[i]) else None,
                                    'gap':float(per_gap[i]) if np.isfinite(per_gap[i]) else None}
                              for i,name in enumerate(names)}}
        if method in ('pca_r16','parageo_r16'):
            summaries[method]['permutation'] = family_permutation(units, valid, families)
        print(json.dumps({'method':method,'cosine':m_same,'gap':m_gap,'valid':int(valid.sum())}), flush=True)
    comparisons = {}
    for comparator in ('pca_r16','full','random_r16'):
        delta = matrices['parageo_r16'] - matrices[comparator]
        comparisons[comparator] = {'paired_gap_delta':weighted_macro(delta)[0],
                                    'bootstrap':cluster_bootstrap(delta),
                                    'scope':'common defined sentence/attribute pairs'}
    atomic_json(run/'geometry/ab_summary.json', {'inputs':{'fit':file_hash(run/'frozen/ab_contrasts.json'),
        'test_records':file_hash(run/'test/records.jsonl'),'test_memory':file_hash(run/'test/memory.npz')},
        'methods':summaries,'parageo_minus_comparator':comparisons,'test_content_ids':contents,
        'test_feature_coverage':{'requested':len(test.requests),'valid':len(test.rows),'exclusions':test.exclusions},
        'primary':'parageo_r16 minus pca_r16 within-family gap',
        'coverage_note':'conditional on emitted-text match and finite replay; missing reference invalidates matched contrasts',
        'statistical_unit':'20 source sentences; pairwise similarities are not independent samples'})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','evaluate'])
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    (fit if args.stage=='fit' else evaluate)(args.run.resolve())

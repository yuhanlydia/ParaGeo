#!/usr/bin/env python
"""Fixed six paired family contrasts; additive to the original B2 summary."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from speech_negotiation_kv.ab_b2 import acoustic_axis
from speech_negotiation_kv.rebuttal_identity import file_sha256
from speech_negotiation_kv.rebuttal_pipeline import atomic_json, read_jsonl

FAMILIES = {
    'Pace': ('duration_s', [('Pace::fast pace', 1), ('Pace::slow pace', -1)]),
    'Pitch': ('f0_hz_median', [('Pitch::high pitch', 1), ('Pitch::low pitch', -1)]),
    'Volume': ('rms_dbfs', [('Volume::loudly volume', 1), ('Volume::quietly volume', -1)]),
}


def paired_family(rows, contents, family, comparator):
    metric, attrs = FAMILIES[family]
    values, excluded = {}, {}
    for content in contents:
        deltas, reasons = [], []
        for attr, sign in attrs:
            axes = {}
            for arm in ('N', 'N_parageo', comparator):
                row = rows.get((arm, content, attr))
                if row is None or row.get('status') != 'complete':
                    reasons.append(f'{attr}/{arm}: missing or unsuccessful measurement')
                    continue
                try:
                    axes[arm] = acoustic_axis(attr, row.get('acoustics', {}).get(metric))
                except (ValueError, TypeError):
                    reasons.append(f'{attr}/{arm}: undefined {metric}')
            if len(axes) == 3:
                deltas.append(sign * (axes['N_parageo'] - axes[comparator]))
        if len(deltas) == 2:
            values[content] = float(np.mean(deltas))
        else:
            excluded[content] = reasons
    return values, excluded


def interval(values, repeats=10000, seed=20261214):
    x = np.array(list(values.values()), dtype=float)
    if len(x) < 2:
        return {'mean': float(x.mean()) if len(x) else None, 'ci95': None,
                'bonferroni_family95': None, 'sentences': len(x)}
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(len(x), size=(repeats, len(x)))].mean(axis=1)
    return {'mean': float(x.mean()), 'ci95': np.quantile(draws, [.025, .975]).tolist(),
            'bonferroni_family95': np.quantile(draws, [.05/12, 1-.05/12]).tolist(),
            'sentences': len(x), 'repeats': repeats, 'seed': seed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    root = a.run.resolve()
    selection = json.loads((root/'b2/development/selection.json').read_text())
    alpha = float(selection['alpha'])
    manifest = read_jsonl(root/'test/records.jsonl')
    contents = sorted({r['content_id'] for r in manifest})
    if len(contents) != 20:
        raise ValueError('Expected 20 fixed parent test contents')
    rows, hashes = {}, {}
    for arm in ('N', 'N_parageo', 'N_pca', 'N_full'):
        path = root/f'b2/test/{arm}_{alpha:g}/acoustics/records.jsonl'
        records = read_jsonl(path)
        expected = {(c, attr) for c in contents for _, attrs in FAMILIES.values() for attr, _ in attrs}
        if len(records) != 120 or {(r['content_id'], r['attribute']) for r in records} != expected:
            raise ValueError(f'{arm}: incomplete or duplicate planned panel')
        hashes[str(path.relative_to(root))] = file_sha256(path)
        for row in records:
            rows[arm, row['content_id'], row['attribute']] = row
    comparisons = {}
    for family in FAMILIES:
        for comparator in ('N_pca', 'N_full'):
            values, excluded = paired_family(rows, contents, family, comparator)
            comparisons[f'{family}:PG-{comparator}'] = {
                **interval(values), 'sentence_values': values, 'excluded_contents': excluded,
                'planned_contents': 20, 'support': 'both family attributes and all three arms valid'}
    atomic_json(root/'b2/evaluation/direct_family_comparisons.json', {
        'comparisons': comparisons, 'inputs': hashes, 'alpha': alpha,
        'diagnostic_only': selection['diagnostic_only'],
        'multiple_comparisons': 'six fixed comparisons; Bonferroni-adjusted percentile bootstrap intervals',
        'interpretation': 'conditional on common complete family support, fixed training fit and generated audio; positive means stronger target-oriented change, not naturalness or optimality',
        'protocol_status': 'analysis implementation frozen before B2 test generation; parent test contents previously exposed'})


if __name__ == '__main__':
    main()

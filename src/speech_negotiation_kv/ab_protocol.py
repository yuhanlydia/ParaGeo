"""Matched-reference geometry for the prospective 100-sentence A/B study."""
from __future__ import annotations

import numpy as np

REFERENCE = 'Reference::ordinary natural reading'


def matched_differences(bank, names, reference=REFERENCE):
    """No imputation: both finite, eligible feature rows are required per cell."""
    contents = sorted({str(r['content_id']) for r in bank.requests})
    out = np.full((len(contents), len(names), bank.features.shape[1]), np.nan)
    cells = {}
    for i, row in enumerate(bank.rows):
        key = (row['content_id'], row['attribute'])
        if key in cells:
            raise ValueError(f'duplicate feature cell {key}')
        cells[key] = bank.features[i]
    for i, content in enumerate(contents):
        baseline = cells.get((content, reference))
        if baseline is None:
            continue
        for j, name in enumerate(names):
            target = cells.get((content, name))
            if target is not None:
                out[i, j] = target - baseline
    return out, contents


def unit_differences(differences, eps=1e-8):
    norms = np.linalg.norm(differences, axis=-1)
    valid = np.isfinite(differences).all(axis=-1) & (norms > eps)
    units = np.zeros_like(differences)
    np.divide(differences, norms[..., None], out=units, where=valid[..., None])
    return units, valid


def pair_statistics(units, valid, families):
    """Matrices [attribute, source sentence, other sentence], diagonal excluded.

    Other-attribute similarity is averaged within the same family per query and
    other sentence. Both same and other similarities must exist for the gap.
    This prevents cross-family co-occurrence being counted as a classification error.
    """
    n, a, _ = units.shape
    similarities = np.einsum('iad,jbd->iajb', units, units)
    same = np.full((a, n, n), np.nan)
    gap = np.full_like(same, np.nan)
    for k in range(a):
        peers = [b for b in range(a) if b != k and families[b] == families[k]]
        if not peers:
            raise ValueError('Every target family requires at least two attributes')
        mask = valid[:, k, None] & valid[None, :, k] & ~np.eye(n, dtype=bool)
        same[k] = np.where(mask, similarities[:, k, :, k], np.nan)
        peer_valid = valid[:, peers]
        sums = (similarities[:, k, :, :][:, :, peers] * peer_valid[None, :, :]).sum(-1)
        counts = peer_valid.sum(-1)
        other = np.divide(sums, counts[None, :], out=np.zeros((n, n)), where=counts[None, :] > 0)
        gap[k] = np.where(mask & (counts[None, :] > 0), same[k] - other, np.nan)
    return same, gap


def weighted_macro(matrix, weights=None):
    n = matrix.shape[1]
    weights = np.ones(n) if weights is None else np.asarray(weights)
    pair_weights = weights[:, None] * weights[None, :]
    # Original-identical sentences stay excluded even when bootstrap selects duplicates.
    valid = np.isfinite(matrix)
    den = (valid * pair_weights).sum(axis=(1, 2))
    num = (np.where(valid, matrix, 0) * pair_weights).sum(axis=(1, 2))
    per_attribute = np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)
    finite = np.isfinite(per_attribute)
    return (float(per_attribute[finite].mean()) if finite.any() else None), per_attribute


def cluster_bootstrap(matrix, *, repeats=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    n = matrix.shape[1]
    values = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        value, _ = weighted_macro(matrix, weights)
        if value is not None:
            values.append(value)
    return {'ci95': np.quantile(values, [.025, .975]).tolist() if values else None,
            'defined_replicates': len(values), 'requested_replicates': repeats,
            'unit': 'source sentence', 'seed': seed}


def family_permutation(units, valid, families, *, repeats=1000, seed=20261204):
    rng = np.random.default_rng(seed)
    observed = weighted_macro(pair_statistics(units, valid, families)[1])[0]
    groups = [[i for i, x in enumerate(families) if x == family] for family in sorted(set(families))]
    null = []
    for _ in range(repeats):
        u, v = units.copy(), valid.copy()
        for sentence in range(len(u)):
            for group in groups:
                order = rng.permutation(group)
                u[sentence, group] = units[sentence, order]
                v[sentence, group] = valid[sentence, order]
        value = weighted_macro(pair_statistics(u, v, families)[1])[0]
        if value is not None:
            null.append(value)
    return {'observed_gap': observed, 'null': null,
            'p_upper': ((1 + sum(x >= observed for x in null)) / (len(null) + 1)
                        if observed is not None and null else None),
            'interpretation': 'conditional descriptive permutation diagnostic; no multiple-test adjustment',
            'seed': seed}


def contrast_directions(differences, basis):
    """Estimate mean and signed uncentered SVD from training contrasts only.

    ``raw_mean`` retains the unprojected, unscaled finite training mean.
    ``mean`` is the lifted basis projection, not a raw-space prototype.
    Full and SVD directions match the lifted mean direction's global norm.
    In particular, norm-matched ``full`` must not substitute for ``raw_mean``
    when combining attributes or projecting into another method's basis.
    A missing or near-zero prototype is an explicit failure, never a random fallback.
    """
    means, svds, fulls, raw_means, counts = [], [], [], [], []
    for j in range(differences.shape[1]):
        x = differences[:, j]
        x = x[np.isfinite(x).all(axis=1)]
        if len(x) < 2:
            raise ValueError(f'attribute {j}: fewer than two matched training contrasts')
        z = x @ basis
        mean = z.mean(axis=0) @ basis.T
        norm = np.linalg.norm(mean)
        raw_mean = x.mean(axis=0)
        full = raw_mean.copy()
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        svd = vt[0] @ basis.T
        dot = float(svd @ mean)
        if norm <= 1e-8 or np.linalg.norm(full) <= 1e-8 or abs(dot) <= 1e-8:
            raise ValueError(f'attribute {j}: undefined mean/SVD orientation')
        svd *= np.sign(dot) * norm / np.linalg.norm(svd)
        full *= norm / np.linalg.norm(full)
        means.append(mean); svds.append(svd); fulls.append(full)
        raw_means.append(raw_mean); counts.append(len(x))
    return {'mean': np.stack(means), 'svd': np.stack(svds), 'full': np.stack(fulls),
            'raw_mean': np.stack(raw_means), 'counts': np.asarray(counts)}


def matched_random(direction, feature_shape, seed):
    rng = np.random.default_rng(seed)
    source = np.asarray(direction).reshape(feature_shape)
    random = rng.normal(size=feature_shape)
    # Per layer and K/V norm matching, including any zero chunk.
    random *= np.linalg.norm(source, axis=-1, keepdims=True) / np.linalg.norm(random, axis=-1, keepdims=True)
    return random.reshape(-1)

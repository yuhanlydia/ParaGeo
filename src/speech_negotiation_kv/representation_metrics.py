"""Exploratory balanced-panel statistics; never used to fit a test transform."""
import numpy as np
import time

COMPONENTS = ('sentence', 'reading', 'residual', 'total')


def energy_components(panel):
    z = np.asarray(panel, dtype=np.float64)
    if z.ndim != 3 or min(z.shape[:2]) < 2 or not np.isfinite(z).all():
        raise ValueError('Need a finite balanced [sentence, reading, feature] panel')
    grand = z.mean(axis=(0, 1))
    sentence = z.mean(axis=1) - grand
    reading = z.mean(axis=0) - grand
    residual = z - grand - sentence[:, None] - reading[None, :]
    out = dict(sentence=float(np.square(sentence).sum(axis=-1).mean()),
               reading=float(np.square(reading).sum(axis=-1).mean()),
               residual=float(np.square(residual).sum(axis=-1).mean()),
               total=float(np.square(z-grand).sum(axis=-1).mean()))
    if not np.isclose(out['total'], sum(out[k] for k in COMPONENTS[:3]),
                      rtol=1e-9, atol=1e-12):
        raise ArithmeticError('Balanced energy decomposition did not close')
    return out


def ratio(value, reference):
    return float(value/reference) if reference > 0 else None


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError('Correlation arrays must align')
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3:
        return {'n': len(x), 'r': None}
    x, y = x-x.mean(), y-y.mean()
    den = np.linalg.norm(x)*np.linalg.norm(y)
    return {'n': len(x), 'r': float(np.clip(x@y/den, -1, 1)) if den else None}


def correlations(scores, acoustics, sentence_ids):
    x, y = np.asarray(scores, float), np.asarray(acoustics, float)
    ids = np.asarray(sentence_ids)
    if x.shape != y.shape or x.shape != ids.shape:
        raise ValueError('Scores, acoustic values and sentence IDs must align')
    keep = np.isfinite(x) & np.isfinite(y)
    x, y, ids = x[keep], y[keep], ids[keep]
    overall = pearson(x, y)
    xc, yc = x.copy(), y.copy()
    for sid in set(ids.tolist()):
        at = ids == sid
        xc[at] -= x[at].mean()
        yc[at] -= y[at].mean()
    return {'overall': overall, 'within_sentence': pearson(xc, yc),
            'sentences': len(set(ids.tolist()))}


def alignment(panel, prototypes, reference_index):
    """Per-cell cosine against train-only paired target-minus-reference means."""
    z, directions = np.asarray(panel, float), np.asarray(prototypes, float)
    if directions.shape != z.shape[1:]:
        raise ValueError('Prototype shape must match reading/feature dimensions')
    delta = z-z[:, reference_index:reference_index+1]
    denom = np.linalg.norm(delta, axis=-1)*np.linalg.norm(directions, axis=-1)[None]
    result = np.full(denom.shape, np.nan)
    np.divide(np.einsum('sad,ad->sa', delta, directions), denom,
              out=result, where=denom > 0)
    result[:, reference_index] = np.nan
    return result


def interval(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    return {'defined_resamples': len(a), 'ci95': np.quantile(a, [.025, .975]).tolist() if len(a) else None}


def paired_bootstrap(panels, *, pg='parageo16', pca='pca16', repeats=2000, seed=2026120410, deadline_epoch=None):
    if repeats < 1 or 'full' not in panels or pg not in panels or pca not in panels:
        raise ValueError('Need Full, PG and PCA panels and positive repeats')
    shapes = {np.asarray(z).shape[:2] for z in panels.values()}
    if len(shapes) != 1:
        raise ValueError('Methods must share sentence and reading cells')
    n = next(iter(shapes))[0]
    samples = {key: {k: [] for k in COMPONENTS} for key in panels}
    differences = {k: [] for k in COMPONENTS}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            raise RuntimeError('Original execution deadline reached during bootstrap')
        ids = rng.integers(0, n, size=n)
        energy = {key: energy_components(z[ids]) for key, z in panels.items()}
        for k in COMPONENTS:
            den = energy['full'][k]
            for key in panels:
                samples[key][k].append(ratio(energy[key][k], den))
            differences[k].append(ratio(energy[pg][k]-energy[pca][k], den))
    return {'seed': seed, 'repeats': repeats, 'cluster': 'sentence; all readings retained',
            'retention': {key: {k: interval(v) for k, v in by.items()} for key, by in samples.items()},
            'pg_minus_pca_retention': {k: interval(v) for k, v in differences.items()},
            'interpretation': 'Exploratory percentile intervals, no noninferiority claim'}


def paired_alignment_summary(first, second, *, repeats=2000, seed=2026120410, deadline_epoch=None):
    a, b = np.asarray(first, float), np.asarray(second, float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('Alignment cells must share sentence/reading identities')
    shared = np.isfinite(a) & np.isfinite(b)
    values = np.asarray([np.mean((x-y)[m]) if m.any() else np.nan
                         for x,y,m in zip(a,b,shared)])
    finite = values[np.isfinite(values)]
    samples=[]; rng=np.random.default_rng(seed)
    for _ in range(repeats):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            raise RuntimeError('Original execution deadline reached during alignment bootstrap')
        picked=values[rng.integers(0,len(values),len(values))]
        picked=picked[np.isfinite(picked)]
        samples.append(float(picked.mean()) if len(picked) else None)
    return {'mean_sentence_paired_cosine_difference': float(finite.mean()) if len(finite) else None,
            'planned_sentences':len(values),'defined_sentences':len(finite),
            'shared_cells_per_sentence':shared.sum(axis=1).tolist(),
            'interval':interval(samples),'bootstrap_repeats':repeats,'bootstrap_seed':seed,
            'note':'Only jointly defined cells enter each paired difference; all coverage reported'}

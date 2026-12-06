import numpy as np
from speech_negotiation_kv.ab_protocol import (
    unit_differences, pair_statistics, weighted_macro, contrast_directions,
    matched_random, matched_differences, REFERENCE,
)
from speech_negotiation_kv.rebuttal_geometry import FeatureBank, fit_geometry, ProbeSpec


def test_collapsed_attributes_have_no_discrimination():
    x = np.ones((5, 4, 3))
    u, valid = unit_differences(x)
    same, gap = pair_statistics(u, valid, ['a','a','b','b'])
    assert np.isclose(weighted_macro(same)[0], 1)
    assert np.isclose(weighted_macro(gap)[0], 0)


def test_orthogonal_attributes_and_missing_reference():
    x = np.tile(np.eye(4)[None], (5,1,1))
    x[0] = np.nan
    u, valid = unit_differences(x)
    same, gap = pair_statistics(u, valid, ['a','a','b','b'])
    assert valid.sum() == 16
    assert np.isclose(weighted_macro(gap)[0], 1)
    assert np.isnan(same[:,0,:]).all()
    # Resampling only one original sentence cannot create independent pairs.
    assert weighted_macro(same, [0,5,0,0,0])[0] is None


def test_per_chunk_random_norm_and_reproducibility():
    x=np.arange(24,dtype=float).reshape(2,2,6)
    a=matched_random(x.ravel(),x.shape,77).reshape(x.shape)
    b=matched_random(x.ravel(),x.shape,77).reshape(x.shape)
    assert np.array_equal(a,b)
    assert np.allclose(np.linalg.norm(a,axis=-1),np.linalg.norm(x,axis=-1))
    assert not np.allclose(a,x)


def test_svd_sign_and_global_norm():
    rng=np.random.default_rng(42)
    differences=rng.normal(size=(30,3,8)) + np.arange(8)
    basis=np.eye(8)[:,:4]
    d=contrast_directions(differences,basis)
    assert (np.sum(d['mean']*d['svd'],axis=-1)>0).all()
    for method in ('full','svd'):
        assert np.allclose(np.linalg.norm(d[method],axis=-1),np.linalg.norm(d['mean'],axis=-1))
    assert np.allclose(d['mean'][:,4:],0)


def test_raw_mean_retains_unscaled_finite_training_contrasts():
    differences = np.asarray([
        [[2, 1, 8, 0], [1, 3, 0, 12]],
        [[4, 1, 10, 0], [1, 5, 0, 16]],
        [[np.nan, np.nan, np.nan, np.nan], [1, 7, 0, 20]],
    ])
    original = differences.copy()
    directions = contrast_directions(differences, np.eye(4)[:, :2])
    expected_raw = np.asarray([[3, 1, 9, 0], [1, 5, 0, 16]])
    assert np.allclose(directions['raw_mean'], expected_raw)
    assert np.array_equal(directions['counts'], [2, 3])
    assert np.allclose(directions['mean'], expected_raw * [1, 1, 0, 0])
    raw_norm = np.linalg.norm(expected_raw, axis=1, keepdims=True)
    projected_norm = np.linalg.norm(directions['mean'], axis=1, keepdims=True)
    assert np.allclose(directions['full'], expected_raw * projected_norm / raw_norm)
    assert not np.allclose(directions['raw_mean'], directions['full'])
    assert np.array_equal(differences, original, equal_nan=True)


def test_basis_is_invariant_to_style_labels_and_difference_pairing():
    rng=np.random.default_rng(8)
    rows=[]
    for c in range(8):
        for a in range(3):
            rows.append({'branch_id':f'{c}-{a}','content_id':str(c),
                         'attribute':REFERENCE if a==0 else str(a)})
    x=rng.normal(size=(24,8))
    bank=FeatureBank(x,rows,rows,(0,),(1,2,4))
    renamed=[dict(r,attribute=f'arbitrary-{i}') for i,r in enumerate(rows)]
    other=FeatureBank(x,renamed,renamed,(0,),(1,2,4))
    spec=ProbeSpec(rank=2)
    a=fit_geometry(bank,spec).basis
    b=fit_geometry(other,spec).basis
    assert np.allclose(a@a.T,b@b.T)
    differences,_=matched_differences(bank,['1','2'])
    assert np.allclose(differences[0,0],x[1]-x[0])
    assert np.allclose(differences[0,1],x[2]-x[0])

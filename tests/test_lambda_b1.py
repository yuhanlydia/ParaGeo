"""CPU scientific-contract tests for B1 five-lambda fixed-trajectory probing.

All features and teacher-forced scores in this file are synthetic fixtures.
These tests do NOT constitute results from GLM-4-Voice or the historical B1.
"""
from __future__ import annotations
from functools import lru_cache
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))
from speech_negotiation_kv.lambda_b1 import (
    LAMBDA_KEYS,LAMBDA_VALUES,RANDOM_KEYS,CONDITIONS,PAIRED_NAMES,
    construct_axes,summarize_fixed_probabilities)
from speech_negotiation_kv.ab_b2 import block_match_to_parageo
from speech_negotiation_kv.rebuttal_geometry import (
    FeatureBank,ProbeSpec,fit_geometry)


@lru_cache(maxsize=1)
def synthetic_source():
    rng=np.random.default_rng(113)
    names=["Reference::ordinary natural reading"] + [
        "Emotion::happy emotion","Emotion::sad emotion",
        "Pace::fast pace","Pace::slow pace",
        "Pitch::high pitch","Pitch::low pitch",
        "Volume::loudly volume","Volume::quietly volume",
        "Timbre::bright timbre","Timbre::hoarse timbre",
        "Emotion::fearful emotion","Emotion::angry emotion"]
    shape=(2,2,32)
    style=rng.normal(size=(len(names),128))
    rows=[];feats=[]
    for i in range(60):
        content=rng.normal(size=128)
        for j,name in enumerate(names):
            record={"branch_id":f"train:{i}:{j}",
                    "content_id":f"train:{i}",
                    "attribute":name,
                    "target_text":f"synthetic training text {i}",
                    "matched_semantics":True,
                    "audio_token_ids":[1,2]}
            rows.append(record)
            feats.append(content+style[j]+rng.normal(scale=.04,size=128))
    train=FeatureBank(np.asarray(feats),rows,[dict(r) for r in rows],(16,20),shape)
    pg=fit_geometry(train,ProbeSpec(rank=16,method="parageo"))
    names=sorted(set(train.attributes.tolist())-{"Reference::ordinary natural reading"})
    m={name: np.mean([v for r,v in zip(train.rows,train.features)
                      if r["attribute"]==name],axis=0) for name in names}
    raw_means=np.stack([m[name] for name in names])
    raw=(m["Pitch::high pitch"]-m["Pitch::low pitch"])/2
    baseline=(raw@pg.basis)@pg.basis.T
    if not np.all(np.linalg.norm(baseline.reshape(shape),axis=-1)>1e-8):
        raise RuntimeError("Synthetic PG block degenerate; change fixture")
    controls={}
    for i in range(1,4):
        random=rng.normal(size=128)
        controls[f"R{i}"],_=block_match_to_parageo(random,baseline,shape)
    frozen={"names":np.asarray(names,dtype=str),
            "feature_shape":np.asarray(shape),
            "layers":np.asarray(train.layers),
            "training_content_ids":np.asarray(sorted(set(train.contents.tolist()))),
            "raw_mean":raw_means,"pca_r16":pg.raw_basis,
            "parageo_r16":pg.basis}
    return train,frozen,{"PG":baseline,**controls}


def test_conditions_and_denominator():
    assert LAMBDA_VALUES==(0.0,.25,.5,.75,1.0)
    assert LAMBDA_KEYS==("L000","L025","L050","L075","L100")
    assert len(CONDITIONS)==17
    assert len(PAIRED_NAMES)==8
    assert 20*2*len(CONDITIONS)==680
    assert CONDITIONS.count("zero")==1


def test_train_only_five_axes_match_historical_pg_and_per_block_norms():
    train,frozen,legacy=synthetic_source()
    axes,meta=construct_axes(train,frozen,legacy)
    assert tuple(axes)==(*LAMBDA_KEYS,*RANDOM_KEYS)
    assert np.array_equal(axes["L100"],legacy["PG"])
    for key in (*LAMBDA_KEYS,*RANDOM_KEYS):
        assert axes[key].shape==(128,)
        assert np.allclose(np.linalg.norm(axes[key].reshape(2,2,32),axis=-1),
                           np.linalg.norm(axes["L100"].reshape(2,2,32),axis=-1),
                           atol=1e-8,rtol=1e-6)
    assert meta["lambda_values"]["L025"]==.25
    assert meta["lambda_values"]["L075"]==.75
    assert meta["reference_reconstruction_max_abs"]<1e-8


def test_wrong_training_data_or_projected_mean_fails_closed():
    train,frozen,legacy=synthetic_source()
    with pytest.raises(ValueError,match="Missing frozen"):
        construct_axes(train,{k:v for k,v in frozen.items() if k!="raw_mean"},legacy)
    wrong=dict(frozen,training_content_ids=np.asarray(["unseen"]*60))
    with pytest.raises(ValueError,match="identity"):
        construct_axes(train,wrong,legacy)
    perturbed=dict(legacy,PG=legacy["PG"]+1.0)
    with pytest.raises(ValueError,match="Historical B1 PG cannot"):
        construct_axes(train,frozen,perturbed)


def synthetic_scores(drop_last=False):
    items=[{"content_id":f"test:{i}"} for i in range(20)]
    rows=[]
    strengths={k: .003+i*.003 for i,k in enumerate(LAMBDA_KEYS)}
    strengths.update(R1=.001,R2=-.0005,R3=.0004)
    for i,row in enumerate(items):
        for arm in ("high","low"):
            for condition in CONDITIONS:
                base=-2.0
                delta=0.
                if condition!="zero":
                    m,sign=condition.rsplit("_",1)
                    delta=strengths[m]*(1 if sign=="plus" else -1)
                score=base+(delta if arm=="high" else 0.0)
                rows.append({"content_id":row["content_id"],"source_arm":arm,
                             "condition":condition,"audio_mean":score,
                             "audio_count":17})
    return items,rows[:-1] if drop_last else rows


def test_b1_complete_probability_grid_and_paired_effects():
    items,rows=synthetic_scores()
    result=summarize_fixed_probabilities(items,rows,draws=512,seed=13)
    assert result["planned_scores"]==result["observed_scores"]==680
    assert result["source_sentence_count"]==20
    assert all(result["methods"][k]["both_signs_correct"]==20 for k in LAMBDA_KEYS)
    assert result["methods"]["R2"]["both_signs_correct"]==0
    assert result["contrasts"]["L100_minus_PCA"]["point"]>0
    assert result["contrasts"]["L100_minus_PCA"]["bonferroni_family_size"]==8
    assert result["contrasts"]["L025_minus_mean_random"]["bonferroni_family_size"]==5
    assert len(result["per_sentence"])==20


def test_b1_rejects_missing_or_duplicate_score():
    items,rows=synthetic_scores(drop_last=True)
    with pytest.raises(ValueError,match="Incomplete"):
        summarize_fixed_probabilities(items,rows,draws=32)
    rows.append(rows[0])
    with pytest.raises(ValueError,match="Duplicate"):
        summarize_fixed_probabilities(items,rows,draws=32)


def test_score_identity_uses_child_protocol_and_parent_selection(tmp_path):
    import json
    sys.path.insert(0, str(PROJECT / 'scripts'))
    from score_lambda_b1 import score_identity
    from speech_negotiation_kv.rebuttal_identity import file_sha256
    parent = tmp_path / 'parent'
    child = tmp_path / 'child'
    parent.mkdir(); child.mkdir()
    (parent / 'selection.json').write_text('{"items": []}')
    protocol = {'b1_root': str(parent)}
    (child / 'PROTOCOL.json').write_text(json.dumps(protocol))
    assert not (child / 'selection.json').exists()
    assert score_identity(child, parent) == {
        'plan_sha256': file_sha256(child / 'PROTOCOL.json'),
        'selection_sha256': file_sha256(parent / 'selection.json'),
    }


def test_recover_raw_means_from_train_not_projected_values():
    from speech_negotiation_kv.lambda_b1 import recover_raw_means
    from speech_negotiation_kv.ab_protocol import matched_differences
    bank, frozen, legacy = synthetic_source()
    old = {k: v.copy() for k, v in frozen.items() if k != 'raw_mean'}
    d, _ = matched_differences(bank, list(map(str, old['names'])))
    means = np.stack([x[np.isfinite(x).all(axis=1)].mean(axis=0)
                      for x in d.transpose(1, 0, 2)])
    old['mean'] = means @ old['parageo_r16'] @ old['parageo_r16'].T
    old['counts'] = np.isfinite(d).all(axis=2).sum(axis=0)
    recovered = recover_raw_means(bank, old)
    np.testing.assert_allclose(recovered['raw_mean'], means)
    assert 'raw_mean' not in old
    broken = dict(old, mean=old['mean'] + .1)
    with pytest.raises(ValueError, match='projected means'):
        recover_raw_means(bank, broken)

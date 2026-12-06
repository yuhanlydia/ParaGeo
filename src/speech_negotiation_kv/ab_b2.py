"""Protocol primitives for the no-target-style six-arm B2 generation study."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

ARMS = frozenset({"N", "N_parageo", "N_pca", "N_full", "N_random", "P"})
ORDINARY = "ordinary natural reading"
_ATTRIBUTES = (
    "Pace::fast pace", "Pace::slow pace", "Pitch::high pitch", "Pitch::low pitch",
    "Volume::loudly volume", "Volume::quietly volume",
)
_ATTRIBUTE_SIGN = {
    "Pace::fast pace": ("pace", 1), "Pace::slow pace": ("pace", -1),
    "Pitch::high pitch": ("pitch", 1), "Pitch::low pitch": ("pitch", -1),
    "Volume::loudly volume": ("volume", 1), "Volume::quietly volume": ("volume", -1),
}


def selected_b2_attributes(names: Sequence[str]) -> list[str]:
    """Return the fixed six-attribute acoustic panel in protocol order."""
    available = set(map(str, names))
    missing = set(_ATTRIBUTES) - available
    if missing:
        raise ValueError(f"missing preregistered B2 attributes: {sorted(missing)}")
    return list(_ATTRIBUTES)


def paired_generation_seed(content_id: str, attribute: str) -> int:
    """Stable 31-bit seed shared by all arms for one content/attribute cell."""
    payload = json.dumps(["ab_b2_cell_seed_v1", content_id, attribute],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % (2**31 - 1)


def build_generation_row(source: Mapping, arm: str, *, cell_seed: int) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown B2 arm: {arm}")
    required = ("branch_id", "bank_id", "content_id", "attribute", "dimension", "control", "target_text")
    missing = [key for key in required if key not in source]
    if missing:
        raise ValueError(f"source row missing {missing}")
    row = {key: source[key] for key in required}
    row.update({"seed": int(cell_seed), "control": str(source["control"]) if arm == "P" else ORDINARY,
                "b2_arm": arm, "pair_id": f"{source['content_id']}::{source['attribute']}"})
    return row


def block_match_to_parageo(candidate, target, feature_shape):
    """Match candidate norms to ParaGeo per layer and K/V block.

    Inputs are flattened vectors or [layers, 2, channels] arrays. A nonzero target
    block paired with a zero candidate block is undefined and is never randomized.
    """
    shape = tuple(int(x) for x in feature_shape)
    if len(shape) != 3 or shape[1] != 2:
        raise ValueError("feature_shape must be [layers, 2, channels]")
    cand = np.asarray(candidate, dtype=float).reshape(shape).copy()
    ref = np.asarray(target, dtype=float).reshape(shape)
    if not np.isfinite(cand).all() or not np.isfinite(ref).all():
        raise ValueError("directions must be finite")
    c_norm = np.linalg.norm(cand, axis=-1)
    t_norm = np.linalg.norm(ref, axis=-1)
    undefined = (t_norm > 0) & (c_norm == 0)
    if undefined.any():
        raise ValueError("zero candidate block cannot match positive ParaGeo block")
    scale = np.divide(t_norm, c_norm, out=np.zeros_like(t_norm), where=c_norm > 0)
    matched = cand * scale[..., None]
    return matched.reshape(-1), {"status": "defined", "matched_blocks": int(np.sum(t_norm > 0)),
                                "zero_reference_blocks": int(np.sum(t_norm == 0)),
                                "reference_norms": t_norm.tolist(),
                                "candidate_norms_before": c_norm.tolist()}


def development_gate(baseline_wer, candidate_wer, *, min_valid: int = 23,
                     max_mean_delta: float = 0.02) -> dict:
    """Check one candidate against its paired N arm; None denotes unusable WAV/ASR."""
    b = [None if value is None or not np.isfinite(float(value)) else float(value) for value in baseline_wer]
    c = [None if value is None or not np.isfinite(float(value)) else float(value) for value in candidate_wer]
    if len(b) != 24 or len(c) != 24:
        raise ValueError("B2 development gate requires exactly 24 planned cells")
    bv = sum(x is not None for x in b)
    cv = sum(x is not None for x in c)
    paired = [(x, y) for x, y in zip(b, c) if x is not None and y is not None]
    delta = float(np.mean([y - x for x, y in paired])) if paired else None
    passed = cv >= min_valid and cv >= bv and delta is not None and delta <= max_mean_delta
    return {"passed": bool(passed), "planned": 24, "baseline_valid": bv,
            "candidate_valid": cv, "paired_valid": len(paired),
            "mean_normalized_wer_delta": delta, "min_valid": min_valid,
            "max_mean_normalized_wer_delta": max_mean_delta,
            "rule": "candidate >=23/24 valid; candidate count >= N; paired mean normalized WER increase <=0.02"}


def select_development_alpha(gates: Mapping[float, Mapping[str, Mapping]],
                             candidates: Sequence[str] = ("N_parageo", "N_pca", "N_full", "N_random")) -> dict:
    """Freeze first alpha where every prespecified intervention passes; no outcome tuning."""
    for alpha in (0.5, 0.25):
        if alpha not in gates:
            continue
        missing = set(candidates) - set(gates[alpha])
        if missing:
            raise ValueError(f"incomplete alpha {alpha} development gates: {sorted(missing)}")
        passed = all(bool(gates[alpha][arm].get("passed")) for arm in candidates)
        if passed:
            return {"alpha": alpha, "passed": True, "diagnostic_only": False,
                    "arm_gates": dict(gates[alpha]), "selection_rule": "first alpha in [0.5,0.25] where all four KV arms pass"}
    if 0.25 not in gates:
        raise ValueError("alpha 0.25 results are required before declaring both strengths failed")
    return {"alpha": 0.25, "passed": False, "diagnostic_only": True,
            "arm_gates": dict(gates[0.25]),
            "selection_rule": "both fixed strengths failed at least one KV-arm development gate; use 0.25 as diagnostic only"}


def oriented_acoustic_delta(attribute: str, baseline_value: float, intervention_value: float) -> float:
    """Prespecified signed change: positive means movement in named target direction."""
    if attribute not in _ATTRIBUTE_SIGN:
        raise ValueError(f"unsupported B2 attribute: {attribute}")
    family, sign = _ATTRIBUTE_SIGN[attribute]
    b, x = float(baseline_value), float(intervention_value)
    if not math.isfinite(b) or not math.isfinite(x):
        raise ValueError("acoustic values must be finite")
    if family in {"pace", "pitch"}:
        if b <= 0 or x <= 0:
            raise ValueError(f"{family} measurements must be positive")
        return sign * (math.log(x) - math.log(b)) * (-1 if family == "pace" else 1)
    return sign * (x - b)


def acoustic_axis(attribute: str, value: float) -> float:
    """Convert an objective measurement to its preregistered family axis."""
    if attribute not in _ATTRIBUTE_SIGN:
        raise ValueError(f"unsupported B2 attribute: {attribute}")
    family, _ = _ATTRIBUTE_SIGN[attribute]
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("acoustic value must be finite")
    if family == "pace":
        if value <= 0:
            raise ValueError("duration must be positive")
        return -math.log(value)
    if family == "pitch":
        if value <= 0:
            raise ValueError("F0 must be positive")
        return math.log(value)
    return value


def sentence_bootstrap(values: Mapping[str, Sequence[float]], *, seed: int,
                       repeats: int = 10000) -> dict:
    """Percentile interval over source sentences; missing/nonfinite cells stay missing."""
    per_sentence = {}
    for key, row in values.items():
        finite = []
        for value in row:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                finite.append(value)
        if finite:
            per_sentence[str(key)] = float(np.mean(finite))
    observed = list(per_sentence.values())
    if not observed:
        return {"mean": None, "ci95": None, "sentences": 0,
                "requested_replicates": repeats, "defined_replicates": 0, "seed": seed}
    rng = np.random.default_rng(seed)
    samples = rng.choice(np.asarray(observed), size=(repeats, len(observed)), replace=True).mean(axis=1)
    return {"mean": float(np.mean(observed)), "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "sentences": len(observed), "requested_replicates": repeats,
            "defined_replicates": repeats, "seed": seed, "unit": "source sentence"}

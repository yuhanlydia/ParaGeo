"""Prospective signed-axis diagnostic identities; does not change frozen B2."""
import hashlib
import json
import math


def _seed(namespace, identity, repeat):
    if not isinstance(identity, str) or not identity:
        raise ValueError('A nonempty identity is required')
    if type(repeat) is not int or repeat < 0:
        raise ValueError('Repeat must be a nonnegative integer')
    payload = json.dumps([namespace, identity, repeat], ensure_ascii=False,
                         separators=(',', ':')).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], 'big') % (2**31 - 1)


def generation_seed(sentence_id, repeat_id):
    """Reuse across method, axis, sign, dose and hook stage; no such inputs exist."""
    return _seed('parageo_diagnostic_generation_v1', sentence_id, repeat_id)


def decode_seed(sentence_id, repeat_id):
    """Paired decoder seed, independent namespace from generation."""
    return _seed('parageo_diagnostic_decode_v1', sentence_id, repeat_id)


def random_axis_seed(attribute_family, random_replicate_id):
    """One seed per family/replicate, with no sentence or generation seed input.

    Caller must sample once, match a frozen training-reference budget, save the
    actual vector/hash and reuse it. A shared seed alone does not prove reuse.
    """
    if attribute_family not in ('pace', 'pitch', 'volume'):
        raise ValueError('Unsupported attribute family')
    return _seed('parageo_diagnostic_random_axis_v1', attribute_family,
                 random_replicate_id)


def signed_response(q_minus, q_zero, q_plus):
    """O=(q+ - q-)/2; E=(q+ + q-)/2-q0 on a prespecified acoustic scale.

    Missing/nonfinite measurements stay undefined, never replaced with zero.
    This arithmetic does not establish content admission or statistical effect.
    """
    if any(q is None or not math.isfinite(q) for q in (q_minus, q_zero, q_plus)):
        return {'odd': None, 'even': None, 'status': 'missing_measurement'}
    return {'odd': (q_plus-q_minus)/2,
            'even': (q_plus+q_minus)/2-q_zero, 'status': 'defined'}

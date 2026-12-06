"""Immutable runtime extension; parent assets and qualified arithmetic stay unchanged."""
import json
from pathlib import Path
from run_b_confirmation_generation import validate_runtime as validate_parent
from speech_negotiation_kv.rebuttal_identity import file_sha256


def validate_runtime(root):
    root=Path(root).resolve();lock=json.loads((root/'runtime_lock.json').read_text())
    parent=Path(lock['parent_root'])
    if file_sha256(parent/'runtime_lock.json')!=lock['parent_runtime_sha256']:raise ValueError('Parent lock changed')
    validate_parent(parent)
    for path,digest in lock['files'].items():
        if file_sha256(path)!=digest:raise ValueError('Frozen child runtime changed: '+path)
    prep=json.loads((root/'preparation.json').read_text())
    if len(prep['items'])!=96 or len({r['item_id'] for r in prep['items']})!=96:raise ValueError('Expected 96 source outputs')
    if file_sha256(root/'directions.npz')!=prep['directions_sha256']:raise ValueError('Directions changed')
    if prep['deadline']!=lock['deadline']:raise ValueError('Deadline changed')
    return prep,lock,file_sha256(root/'runtime_lock.json')

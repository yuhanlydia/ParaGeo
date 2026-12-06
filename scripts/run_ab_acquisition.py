#!/usr/bin/env python
"""Versioned A/B acquisition. Reuses the qualified collector/replay/decoder."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
import run_rebuttal_gpu as gpu
from speech_negotiation_kv.rebuttal_identity import output_lock
from speech_negotiation_kv.rebuttal_pipeline import atomic_json, atomic_jsonl, file_hash, read_jsonl

ATTRIBUTES = {
    'Emotion': ['happy emotion', 'sad emotion', 'angry emotion', 'fearful emotion'],
    'Pace': ['fast pace', 'slow pace'],
    'Pitch': ['high pitch', 'low pitch'],
    'Volume': ['loudly volume', 'quietly volume'],
    'Timbre': ['hoarse timbre', 'bright timbre'],
    'Reference': ['ordinary natural reading'],
}
SEED = 20261203


def prepare(run: Path, parent: Path) -> None:
    if run.exists():
        raise FileExistsError('A new preparation cannot overwrite an existing run')
    texts_path = PROJECT / 'rounds/20261203_ab/sentences.txt'
    texts = [s.strip() for s in texts_path.read_text().splitlines() if s.strip()]
    if len(texts) != 100 or len({s.casefold() for s in texts}) != 100:
        raise ValueError('Exactly 100 unique authored sentences required')
    # Stable prospective split; no observed feature or score is consulted.
    texts.sort(key=lambda s: hashlib.sha256(f'{SEED}|{s}'.encode()).hexdigest())
    cfg = gpu.load_json(parent / 'configs/calibration80.json')
    cfg['parageo'].pop('priority_cells', None)
    cfg['parageo']['calibration_seed'] = SEED
    cfg['parageo']['dimensions'] = list(ATTRIBUTES)
    catalog = {f'{family}::{value}': {'dimension': family, 'control': value}
               for family, values in ATTRIBUTES.items() for value in values}
    parent_status = gpu.load_json(parent / 'queue/status.json')
    deadline = parent_status['absolute_deadline']
    if time.time() >= deadline - 21600:
        raise RuntimeError('Inherited cumulative deadline/reserve exhausted')
    protocol = {
        'schema': 'parageo_ab_contrast_v1', 'seed': SEED,
        'sentence_source': 'agent-authored neutral everyday English, frozen before new outputs',
        'sentences_sha256': file_hash(texts_path), 'catalog': catalog,
        'splits': {'train': texts[:60], 'dev': texts[60:80], 'test': texts[80:]},
        'model': cfg['model'], 'layers': cfg['parageo']['kv_layers'],
        'reference': 'Reference::ordinary natural reading',
        'rank_primary': 16, 'ranks_secondary': [4, 8, 32],
        'fitting_information': 'training features and content IDs only; no style labels for basis',
        'direction_information': 'training matched attribute-minus-reference differences',
        'main_metrics': ['cross_content_direction_cosine', 'same_minus_within_family_other_cosine'],
        'arms': ['prompt_only', 'mean', 'random', 'full', 'svd'],
        'alpha_policy': {'ordered_candidates': [0.5, 0.25], 'selection': 'development paired WAV WER and validity only; no naturalness claim', 'max_wer_increase': 0.02},
        'paid_api_enabled': False, 'local_audio_judge': 'auxiliary_after_generation_asr_acoustics',
        'parent_run': str(parent), 'absolute_deadline': deadline,
        'source_hashes': {str(p.relative_to(PROJECT)): file_hash(p) for p in [
            Path(__file__), PROJECT/'scripts/collect_parageo_calibration.py',
            PROJECT/'scripts/extract_parageo_kv.py', PROJECT/'scripts/run_rebuttal_gpu.py',
            PROJECT/'src/speech_negotiation_kv/glm_voice.py',
            PROJECT/'src/speech_negotiation_kv/kv_hooks.py']},
    }
    encoded = json.dumps(protocol, sort_keys=True).encode()
    protocol['protocol_hash'] = hashlib.sha256(encoded).hexdigest()
    atomic_json(run/'F0.json', protocol)
    atomic_json(run/'inputs/catalog13.json', catalog)
    for split, sentences in protocol['splits'].items():
        split_cfg = copy.deepcopy(cfg)
        split_cfg['parageo']['calibration_sentences'] = sentences
        atomic_json(run/f'configs/{split}.json', split_cfg)
    atomic_json(run/'status.json', {'stage': 'prepared', 'requested_bank_audio': 1300,
                                    'requested_test_generation': 1200, 'paid_api_attempts': 0})
    print(json.dumps({'run': str(run), 'protocol_hash': protocol['protocol_hash'], 'deadline': deadline}), flush=True)


def acquire(run: Path, pilot: bool) -> None:
    f0 = gpu.load_json(run/'F0.json')
    for name, digest in f0['source_hashes'].items():
        if file_hash(PROJECT/name) != digest:
            raise RuntimeError(f'Pinned acquisition source changed: {name}')
    deadline = f0['absolute_deadline'] - 21600
    gpu.boundary(deadline)
    if shutil.disk_usage(run).free < 4 * 1024**3:
        raise RuntimeError('Less than 4 GiB free; acquisition waiting for storage')
    collect = gpu.load_script('collect_parageo_calibration')
    replay = gpu.load_script('extract_parageo_kv')
    catalog = gpu.load_json(run/'inputs/catalog13.json')
    with output_lock(str(run/'acquisition.lock')):
        cfg = gpu.load_json(run/'configs/train.json')
        backend = gpu.make_backend(cfg)
        decoder = gpu.make_decoder(cfg)
        for bank in ('train', 'dev', 'test'):
            cfg = gpu.load_json(run/f'configs/{bank}.json')
            folder = run/bank
            records, memory = folder/'records.jsonl', folder/'memory.npz'
            while True:
                gpu.boundary(deadline)
                started = time.monotonic()
                result = collect.collect_calibration(cfg, catalog, records,
                    protocol_mode='rebuttal', bank_id=bank, protocol_hash=f0['protocol_hash'],
                    backend=backend, max_items=13 if pilot else 26)
                gpu.profile(run, f'{bank}-collect', started, result)
                gpu.boundary(deadline)
                started = time.monotonic()
                extracted = replay.extract_calibration(cfg, records, memory,
                    shard_dir=folder/'kv_shards', shard_size=26, protocol_mode='rebuttal',
                    protocol_hash=f0['protocol_hash'], backend=backend, max_items=26)
                gpu.profile(run, f'{bank}-replay', started, extracted)
                summary = gpu.decode_batch(run, bank, cfg, decoder, deadline, limit=26)
                atomic_json(run/'status.json', {'stage': 'acquisition', 'bank': bank,
                    'completed_requests': result['completed'], 'planned_requests': result['requested'],
                    'decode_summary': summary, 'observed_epoch': time.time()})
                print(json.dumps({'bank': bank, 'completed': result['completed'],
                                  'requested': result['requested'], 'decode': summary}), flush=True)
                if pilot:
                    gpu.receipt(run, 'pilot13', [records, run/'decoded/train/records.jsonl'],
                                collection=result, replay=extracted, decode=summary)
                    return
                if result['complete'] and extracted['complete']:
                    while summary['pending_in_this_manifest']:
                        gpu.boundary(deadline)
                        summary = gpu.decode_batch(run, bank, cfg, decoder, deadline, limit=26)
                    gpu.receipt(run, bank, [records, memory], collection=result, replay=extracted)
                    gpu.receipt(run, f'decode_{bank}', [run/f'decoded/{bank}/records.jsonl'], summary=summary)
                    break
        atomic_json(run/'status.json', {'stage': 'acquisition_complete', 'observed_epoch': time.time(),
                                       'downstream': 'geometry_fit_generation_asr_acoustics_pending'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'pilot', 'acquire'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--parent', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if args.parent is None:
            parser.error('--parent required for prepare')
        prepare(args.run.resolve(), args.parent.resolve())
    else:
        acquire(args.run.resolve(), args.stage == 'pilot')

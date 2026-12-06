"""Assemble first valid source inputs from immutable ordinary acquisition exports.

This is pre-B input repair, not a source quality or B-outcome screen. It does
not generate audio, rewrite an old run, or manufacture replacement receipts.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from speech_negotiation_kv.rebuttal_identity import (
    atomic_write_json, canonical_hash, file_sha256, output_lock, verify_record,
)

COLLECTION_SCHEMA = 'attribute_audio_source_collection_v2'
RUNTIME_SCHEMA = 'attribute_audio_source_collection_runtime_v2'
ORDINARY_SCHEMA = 'attribute_audio_sources_runtime_v1'
ENCODING = 'official_speech_tokenizer_of_source_wav'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(path, expected):
    path = Path(path).resolve()
    if file_sha256(path) != expected:
        raise ValueError('Source provenance hash changed: ' + str(path))
    return path


def inspect_manifest(path):
    """Validate an ordinary export's shared provenance, allowing subset exports."""
    path = Path(path).resolve()
    doc = read(path)
    if (doc.get('schema') != 'attribute_audio_b_sources_v1' or doc.get('encoding') != ENCODING
            or doc.get('collection_schema')):
        raise ValueError('Collection inputs must be ordinary acquisition exports, not nested collections')
    runtime_path = checked(doc['acquisition_runtime_path'], doc['acquisition_runtime_sha256'])
    runtime = read(runtime_path)
    if runtime.get('schema') != ORDINARY_SCHEMA:
        raise ValueError('Expected an original ordinary acquisition runtime')
    prep_path = runtime_path.parent / 'preparation.json'
    checked(prep_path, runtime['files'][str(prep_path)])
    prep = read(prep_path)
    if prep['deadline'] != runtime['deadline']:
        raise ValueError('Acquisition deadline differs from preparation')
    if any(row.get('arm') != 'N' or row.get('control') != 'ordinary tone'
           or row.get('repeat') != 1 for row in prep['items']):
        raise ValueError('Recovery inputs must be ordinary, unsteered source acquisitions')
    retry = prep.get('recovery')
    if retry:
        if retry.get('b_outcome_selection') is not False:
            raise ValueError('Source retry cannot select on B outcomes')
        checked(retry['previous_manifest_path'], retry['previous_manifest_sha256'])
        checked(Path(retry['previous_root']) / 'runtime_lock.json', retry['previous_runtime_sha256'])
    receipt_path = checked(doc['tokenization_receipt_path'], doc['tokenization_receipt_sha256'])
    receipt = read(receipt_path)
    if (receipt.get('schema') != 'attribute_audio_source_tokenization_v1'
            or receipt.get('encoding') != ENCODING
            or Path(receipt['acquisition_runtime_path']).resolve() != runtime_path
            or receipt['acquisition_runtime_sha256'] != doc['acquisition_runtime_sha256']):
        raise ValueError('Source tokenizer receipt is not bound to its acquisition runtime')
    complete_path = path.parent / 'complete.json'
    complete = read(complete_path)
    checked(path, complete['files'][str(path)])
    checked(receipt_path, complete['files'][str(receipt_path)])
    sources = doc['sources']
    if not 1 <= len(sources) <= 20 or len({r['content_id'] for r in sources}) != len(sources):
        raise ValueError('Ordinary export has missing or duplicated source identities')
    codes = {r['content_id']: r for r in receipt['sources']}
    if len(codes) != len(receipt['sources']) or set(codes) != {r['content_id'] for r in sources}:
        raise ValueError('Source and tokenizer receipt identities differ')
    generation_path = runtime_path.parent / 'generation/records.jsonl'
    checked(generation_path, complete['files'][str(generation_path)])
    rows = [json.loads(line) for line in generation_path.read_text().splitlines() if line.strip()]
    generations = {row['item_id']: row for row in rows}
    if len(generations) != len(rows):
        raise ValueError('Duplicate original generation record')
    planned = {r['item_id']: r for r in prep['items']}
    if set(generations) != set(planned):
        raise ValueError('Original generation coverage is incomplete')
    files = {str(p): file_sha256(p) for p in (
        path, runtime_path, prep_path, receipt_path, complete_path, generation_path)}
    return doc, {'manifest_path': str(path), 'runtime_path': str(runtime_path),
        'runtime': runtime, 'preparation': prep, 'receipt': receipt, 'codes': codes,
        'generations': generations, 'planned': planned, 'files': files}


def inspect_source(source, origin):
    """Check structure/identity only; WER, novelty and traits are not read."""
    cid, iid = source['content_id'], source['source_item_id']
    gen = origin['generations'][iid]
    verify_record(gen)
    planned = origin['planned'][iid]
    if (gen.get('status') != 'complete' or gen.get('content_id') != cid
            or gen.get('record_hash') != source['source_record_hash']
            or gen.get('runtime_lock_sha256') != file_sha256(origin['runtime_path'])
            or any(gen.get(key) != value for key, value in planned.items())
            or gen.get('target_text') != source['target_text']):
        raise ValueError('Original generation/source identity mismatch')
    if source.get('reference_source') != 'frozen_source_waveform_asr':
        raise ValueError('Reference must be the actual source waveform ASR')
    wav = checked(source['source_wav_path'], source['source_audio_sha256'])
    asr_path = checked(source['source_asr_record_path'], source['source_asr_record_sha256'])
    asr = read(asr_path)
    reference = source.get('reference_text')
    if (not isinstance(reference, str) or not reference.strip()
            or asr.get('status') != 'complete' or asr.get('measurement_stage') != 'asr'
            or asr.get('item_id') != iid or asr.get('record_hash') != gen['record_hash']
            or asr.get('runtime_lock_sha256') != gen['runtime_lock_sha256']
            or Path(asr['wav_path']).resolve() != wav
            or asr.get('audio_sha256') != source['source_audio_sha256']
            or asr.get('asr', {}).get('empty_transcript')
            or (asr.get('asr', {}).get('transcript_raw') or '').strip() != reference.strip()):
        raise ValueError('Source WAV/ASR reference identity mismatch or empty transcript')
    tokens = source['audio_token_ids']
    receipt = origin['codes'][cid]
    if (not isinstance(tokens, list) or not tokens
            or any(type(code) is not int or not 0 <= code < 16384 for code in tokens)
            or receipt.get('source_audio_sha256') != source['source_audio_sha256']
            or receipt.get('audio_token_ids_sha256') != canonical_hash(tokens)):
        raise ValueError('Actual WAV tokenizer identity mismatch')
    return {str(wav): source['source_audio_sha256'], str(asr_path): source['source_asr_record_sha256']}


def _collection_runtime(manifest):
    runtime = read(checked(manifest['acquisition_runtime_path'], manifest['acquisition_runtime_sha256']))
    marked = manifest.get('collection_schema') == COLLECTION_SCHEMA
    collection = runtime.get('schema') == RUNTIME_SCHEMA
    if marked != collection or ('collection_schema' in manifest and not marked):
        raise ValueError('Mismatched source collection schema')
    return runtime if collection else None


def validate_collection(manifest):
    """Verify every selected row against its original immutable export."""
    runtime = _collection_runtime(manifest)
    if runtime is None:
        return
    if (runtime.get('selection_rule') != 'first_structurally_valid_input_per_slot_before_B'
            or runtime.get('b_outcome_selection') is not False or not runtime.get('origins')):
        raise ValueError('Invalid source collection selection contract')
    for path, sha in runtime['files'].items():
        checked(path, sha)
    origin_docs, contexts = {}, {}
    previous_epoch, tokenizer = None, None
    if len(runtime['origins']) != len(set(runtime['origins'])):
        raise ValueError('Duplicate source collection origin')
    for index, path in enumerate(runtime['origins']):
        doc, context = inspect_manifest(path)
        if context['runtime']['deadline'] != runtime['deadline']:
            raise ValueError('Recovery acquisition changed inherited deadline')
        epoch = context['preparation']['created_epoch']
        if previous_epoch is not None and epoch < previous_epoch:
            raise ValueError('Collection acquisition chronology changed')
        previous_epoch = epoch
        if index == 0:
            if len(doc['sources']) != 20 or context['preparation'].get('recovery'):
                raise ValueError('Collection must begin with the original twenty-slot acquisition')
        elif context['preparation'].get('recovery', {}).get('previous_manifest_path') not in origin_docs:
            raise ValueError('Collection retry is not linked to a preceding origin')
        current_tokenizer = (context['receipt']['speech_tokenizer_path'], context['receipt']['speech_tokenizer_files'])
        if index == 0:
            tokenizer = current_tokenizer
        elif current_tokenizer != tokenizer:
            raise ValueError('Collection tokenizer changed between acquisitions')
        if any(runtime['files'].get(name) != sha for name, sha in context['files'].items()):
            raise ValueError('Collection origin provenance is not fully bound')
        origin_docs[path], contexts[path] = doc, context
    sources = manifest['sources']
    if len(sources) != 20 or len({s['content_id'] for s in sources}) != 20:
        raise ValueError('Collection requires all twenty original source slots')
    for source in sources:
        cid = source['content_id']
        selected = runtime['selected'][cid]
        doc, context = origin_docs[selected['origin_manifest_path']], contexts[selected['origin_manifest_path']]
        original = next((r for r in doc['sources'] if r['content_id'] == cid), None)
        if original != source or canonical_hash(source) != selected['source_sha256']:
            raise ValueError('Collected source differs from its original export')
        bound = inspect_source(source, context)
        if any(runtime['files'].get(name) != sha for name, sha in bound.items()):
            raise ValueError('Collected source waveform/reference is not fully bound')
    # Recompute the first-valid choice. Later valid candidates must not displace
    # an earlier valid one, including one with poor WER or historical overlap.
    chosen = {}
    for path in runtime['origins']:
        for source in origin_docs[path]['sources']:
            cid = source['content_id']
            if cid in chosen:
                continue
            try:
                inspect_source(source, contexts[path])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            chosen[cid] = path
    if chosen != {cid: row['origin_manifest_path'] for cid, row in runtime['selected'].items()}:
        raise ValueError('Collection did not retain the first structurally valid source')


def collection_bound_files(manifest):
    runtime = _collection_runtime(manifest)
    return {} if runtime is None else dict(runtime['files'])


def collection_acquisition_roots(manifest):
    runtime = _collection_runtime(manifest)
    if runtime is None:
        return []
    return [str(Path(read(path)['acquisition_runtime_path']).resolve().parent) for path in runtime['origins']]


def collect(manifests, output):
    from prepare_attribute_audio_b import load_panel
    panel = load_panel()
    expected = {r['content_id']: r['target_text'] for r in panel}
    paths = [Path(path).resolve() for path in manifests]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError('Supply distinct original/retry exports in chronological order')
    output = Path(output).resolve()
    if any(output == path.parent or path.parent in output.parents for path in paths):
        raise ValueError('Collection must use a separate output directory')
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output / 'collection.owner.lock'):
        if any((output / name).exists() for name in ('runtime_lock.json', 'source_manifest.json', 'ATTEMPTS.json')):
            raise FileExistsError('Keep the previous collection; use a new output directory')
        selected, selection, origins, files, attempts = {}, {}, [], {}, []
        deadline, tokenizer, token_files, previous_epoch = None, None, None, None
        for index, path in enumerate(paths):
            doc, context = inspect_manifest(path)
            epoch = context['preparation']['created_epoch']
            if previous_epoch is not None and epoch < previous_epoch:
                raise ValueError('Supply acquisition exports in chronological order')
            previous_epoch = epoch
            if index == 0 and ({s['content_id'] for s in doc['sources']} != set(expected)
                               or context['preparation'].get('recovery')):
                raise ValueError('First collection input must be the original complete twenty-slot export')
            if index:
                recovery = context['preparation'].get('recovery', {})
                if recovery.get('previous_manifest_path') not in origins:
                    raise ValueError('Retry export is not linked to an earlier supplied acquisition')
            current = (context['runtime']['deadline'], context['receipt']['speech_tokenizer_path'],
                       context['receipt']['speech_tokenizer_files'])
            if index == 0:
                deadline, tokenizer, token_files = current
            elif current != (deadline, tokenizer, token_files):
                raise ValueError('Source recovery changed deadline or official tokenizer')
            origins.append(str(path))
            files.update(context['files'])
            for source in doc['sources']:
                cid = source['content_id']
                if cid not in expected or source['target_text'] != expected[cid]:
                    raise ValueError('Recovery changed a source slot or planned sentence')
                entry = {'content_id': cid, 'origin_manifest_path': str(path)}
                try:
                    bound = inspect_source(source, context)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    entry.update(status='structurally_invalid', reason=str(exc))
                    # Retain available failed input bytes as failure evidence.
                    for key in ('source_wav_path', 'source_asr_record_path'):
                        failed = Path(source.get(key, '')).resolve()
                        if failed.is_file():
                            files[str(failed)] = file_sha256(failed)
                else:
                    files.update(bound)
                    if cid in selected:
                        entry['status'] = 'retained_prior_valid_source'
                    else:
                        selected[cid] = copy.deepcopy(source)
                        selection[cid] = {'origin_manifest_path': str(path), 'source_sha256': canonical_hash(source)}
                        entry['status'] = 'selected_first_structurally_valid'
                attempts.append(entry)
        atomic_write_json(output / 'ATTEMPTS.json', {'attempts': attempts, 'candidate_slots': 20,
            'selected_slots': len(selected), 'source_quality_filter': None, 'b_outcome_selection': False})
        if set(selected) != set(expected):
            raise ValueError('Collection incomplete; retained ATTEMPTS.json lists unresolved source slots')
        if time.time() >= deadline:
            raise RuntimeError('Inherited effective deadline reached')
        runtime_path = output / 'runtime_lock.json'
        files[str(output / 'ATTEMPTS.json')] = file_sha256(output / 'ATTEMPTS.json')
        runtime = {'schema': RUNTIME_SCHEMA, 'deadline': deadline, 'origins': origins,
            'files': files, 'selected': selection, 'source_count': 20,
            'selection_rule': 'first_structurally_valid_input_per_slot_before_B',
            'b_outcome_selection': False, 'created_epoch': time.time()}
        atomic_write_json(runtime_path, runtime)
        sources = [selected[row['content_id']] for row in panel]
        tokenization_path = output / 'tokenization_receipt.json'
        tokenization = {'schema': 'attribute_audio_source_tokenization_v1', 'encoding': ENCODING,
            'acquisition_runtime_path': str(runtime_path), 'acquisition_runtime_sha256': file_sha256(runtime_path),
            'speech_tokenizer_path': tokenizer, 'speech_tokenizer_files': token_files,
            'collection_schema': COLLECTION_SCHEMA,
            'sources': [{'content_id': s['content_id'], 'source_audio_sha256': s['source_audio_sha256'],
                'audio_token_ids_sha256': canonical_hash(s['audio_token_ids']),
                'origin_manifest_path': selection[s['content_id']]['origin_manifest_path']} for s in sources]}
        atomic_write_json(tokenization_path, tokenization)
        manifest = {'schema': 'attribute_audio_b_sources_v1', 'collection_schema': COLLECTION_SCHEMA,
            'encoding': ENCODING, 'acquisition_runtime_path': str(runtime_path),
            'acquisition_runtime_sha256': file_sha256(runtime_path),
            'tokenization_receipt_path': str(tokenization_path),
            'tokenization_receipt_sha256': file_sha256(tokenization_path), 'sources': sources,
            'source_quality_filter': None, 'source_generation_is_separate_from_b_inference': True}
        validate_collection(manifest)
        manifest_path = output / 'source_manifest.json'
        atomic_write_json(manifest_path, manifest)
        print('COLLECTED twenty source slots; prior valid sources retained:', manifest_path, flush=True)
        return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, action='append', required=True,
                        help='Original export first, then linked retry exports in chronological order')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    collect(args.manifest, args.output)


if __name__ == '__main__':
    main()

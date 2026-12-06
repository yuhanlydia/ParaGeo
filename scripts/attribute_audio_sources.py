"""Prepare 20 ordinary source recordings and re-encode their actual WAVs.

This acquisition is separate from B inference. It never selects a source by
WER, emotion, speed, or B outcome. Existing local assets and deadline are reused.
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
from source_audio_b_runtime import (
    historical_development, bind_assets, bind_file, read_json, validate_environment,
)
from speech_negotiation_kv.rebuttal_identity import (
    atomic_write_json, canonical_hash, file_sha256, output_lock, stable_seed, verify_record,
)

SCHEMA = 'attribute_audio_sources_runtime_v1'
ENCODING = 'official_speech_tokenizer_of_source_wav'


def recovery_plan(previous_root, content_ids, note, candidates, deadline):
    """Retry only structurally broken exported inputs; keep good sources intact."""
    from recover_attribute_audio_sources import inspect_manifest, inspect_source
    previous_root = Path(previous_root).resolve()
    if not note or not note.strip() or not content_ids:
        raise ValueError('Source recovery requires content IDs and a technical recovery note')
    if len(content_ids) != len(set(content_ids)):
        raise ValueError('Duplicate recovery content ID')
    manifest_path = previous_root / 'export/source_manifest.json'
    manifest, origin = inspect_manifest(manifest_path)
    previous_prep = read_json(previous_root / 'preparation.json')
    previous_lock = read_json(previous_root / 'runtime_lock.json')
    if (previous_lock.get('schema') != SCHEMA or previous_prep.get('deadline') != deadline
            or previous_lock.get('deadline') != deadline
            or previous_lock.get('files', {}).get(str(previous_root / 'preparation.json'))
            != file_sha256(previous_root / 'preparation.json')
            or Path(manifest['acquisition_runtime_path']).resolve() != previous_root / 'runtime_lock.json'):
        raise ValueError('Recovery parent preparation/runtime/deadline is not the original acquisition')
    by_id = {row['content_id']: row for row in manifest['sources']}
    expected = {row['content_id']: row for row in candidates}
    failures = []
    for cid in content_ids:
        if cid not in by_id or cid not in expected or by_id[cid]['target_text'] != expected[cid]['target_text']:
            raise ValueError('Recovery must keep the original content ID and planned sentence')
        try:
            inspect_source(by_id[cid], origin)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({'content_id': cid, 'reason': str(exc)})
        else:
            raise ValueError('Structurally valid source cannot be retried for WER, history overlap, or B outcome: ' + cid)
    index = int(previous_prep.get('recovery', {}).get('attempt_index', 0)) + 1
    context = {'schema': 'attribute_audio_source_recovery_v2', 'attempt_index': index,
        'previous_root': str(previous_root), 'previous_manifest_path': str(manifest_path),
        'previous_manifest_sha256': file_sha256(manifest_path),
        'previous_runtime_sha256': file_sha256(previous_root / 'runtime_lock.json'),
        'content_ids': sorted(content_ids), 'technical_note': note.strip(), 'structural_failures': failures,
        'selection_rule': 'first_structurally_valid_input_per_slot_before_B', 'b_outcome_selection': False}
    return [row for row in candidates if row['content_id'] in set(content_ids)], context


def acquisition_seed(content_id, kind, recovery=None):
    if recovery is None:
        return stable_seed(SCHEMA, kind, content_id)
    return stable_seed('attribute_audio_source_recovery_v2', kind, content_id, recovery['attempt_index'])


def validate_runtime(root):
    root = Path(root).resolve()
    lock = read_json(root / 'runtime_lock.json')
    if lock.get('schema') != SCHEMA:
        raise ValueError('Wrong ordinary-source acquisition runtime')
    for required in (root / 'preparation.json', root / 'directions.npz', Path(__file__).resolve()):
        if str(required) not in lock['files']:
            raise ValueError('Missing frozen acquisition input: ' + str(required))
    for path, expected in lock['files'].items():
        if file_sha256(path) != expected:
            raise ValueError('Frozen acquisition input changed: ' + path)
    prep = read_json(root / 'preparation.json')
    recovery = prep.get('recovery')
    expected_count = len(recovery['content_ids']) if recovery else 20
    if (prep.get('schema') != 'attribute_audio_sources_preparation_v1'
            or not 1 <= expected_count <= 20 or len(prep['items']) != expected_count
            or prep['planned_outputs'] != expected_count or prep['deadline'] != lock['deadline']):
        raise ValueError('Acquisition panel or deadline changed')
    if recovery:
        if ({r['content_id'] for r in prep['items']} != set(recovery['content_ids'])
                or recovery.get('b_outcome_selection') is not False
                or file_sha256(recovery['previous_manifest_path']) != recovery['previous_manifest_sha256']
                or file_sha256(Path(recovery['previous_root']) / 'runtime_lock.json') != recovery['previous_runtime_sha256']):
            raise ValueError('Source recovery lineage changed')
    development = Path(lock['development_root'])
    old = read_json(development / 'preparation.json')
    if (old['deadline'] != prep['deadline'] or old['config'] != prep['config']
            or file_sha256(development / 'runtime_lock.json') != lock['development_runtime_sha256']):
        raise ValueError('Inherited runtime changed')
    for row in prep['items']:
        if row['arm'] != 'N' or row['control'] != 'ordinary tone' or row['repeat'] != 1:
            raise ValueError('Source acquisition has no steering')
        if (row['seed'] != acquisition_seed(row['content_id'], 'source_generation', recovery)
                or row['decode_seed'] != acquisition_seed(row['content_id'], 'source_decode', recovery)):
            raise ValueError('Source recovery seed sequence changed')
    return prep, lock, file_sha256(root / 'runtime_lock.json')


def prepare(args):
    from attribute_audio_b_runtime import SOURCE_PANEL
    from prepare_attribute_audio_b import load_panel, history_audit
    root = args.output.resolve()
    parent = args.development.resolve()
    if root == parent or parent in root.parents:
        raise ValueError('Use a separate source run outside the historical development root')
    root.mkdir(parents=True, exist_ok=True)
    with output_lock(root / 'prepare.lock'):
        if (root / 'preparation.json').exists() or (root / 'runtime_lock.json').exists():
            raise RuntimeError('Source acquisition is immutable; preserve the existing run')
        prior, plock, native, historical, files = historical_development(args.development)
        validate_environment(native, 'glm')
        bind_assets(prior, plock, historical, files)
        candidates = load_panel(SOURCE_PANEL)
        recovery = None
        if getattr(args, 'retry_of', None):
            previous_root = args.retry_of.resolve()
            if root == previous_root or previous_root in root.parents or root in previous_root.parents:
                raise ValueError('Use a new sibling recovery root; preserve the previous source run')
            candidates, recovery = recovery_plan(previous_root, args.content_id,
                args.recovery_note, candidates, prior['deadline'])
        elif getattr(args, 'content_id', None) or getattr(args, 'recovery_note', None):
            raise ValueError('Recovery options require --retry-of')
        try:
            excludes = [PROJECT, root]
            if recovery:
                excludes.append(Path(recovery['previous_root']))
            audit = history_audit([p.resolve() for p in args.history_root], candidates,
                                  exclude_roots=excludes)
        except ValueError as error:
            if hasattr(error, 'audit'):
                atomic_write_json(root / 'history_audit.json', error.audit)
            raise
        atomic_write_json(root / 'history_audit.json', audit)
        config = copy.deepcopy(prior['config'])
        settings = config['model']
        if (settings['temperature'], settings['top_p'], settings['max_new_tokens']) != (.2, .8, 768):
            raise ValueError('Inherited sampling settings differ from the frozen design')
        from transformers import AutoTokenizer
        from speech_negotiation_kv.glm_voice import GLMVoiceBackend
        class Capture(GLMVoiceBackend):
            def generate(self, prompt, *, seed):
                return prompt
        tokenizer = AutoTokenizer.from_pretrained(settings['name'], trust_remote_code=True,
                                                  local_files_only=True)
        items = []
        for source in candidates:
            cid = source['content_id']
            seed = acquisition_seed(cid, 'source_generation', recovery)
            prompt = Capture().render_exact(source['target_text'], 'ordinary tone', seed=seed)
            items.append({**source, 'item_id': cid + '::source::N', 'pair_id': cid + '::source',
                'repeat': 1, 'arm': 'N', 'control': 'ordinary tone', 'seed': seed,
                'decode_seed': acquisition_seed(cid, 'source_decode', recovery), 'prompt': prompt,
                'prompt_token_ids': tokenizer([prompt], return_tensors=None)['input_ids'][0]})
        # The unchanged source generator reads this archive, but N never uses an axis.
        import numpy as np
        np.savez(root / 'directions.npz')
        prep = {'schema': 'attribute_audio_sources_preparation_v1', 'items': items,
            'planned_outputs': len(items), 'config': config, 'axes_metadata': {'layers': []},
            'deadline': prior['deadline'], 'source_panel_sha256': file_sha256(SOURCE_PANEL),
            'source_quality_filter': None, 'created_epoch': time.time()}
        if recovery:
            prep['recovery'] = recovery
            bind_file(files, recovery['previous_manifest_path'], recovery['previous_manifest_sha256'])
            bind_file(files, Path(recovery['previous_root']) / 'runtime_lock.json', recovery['previous_runtime_sha256'])
        if time.time() >= prep['deadline']:
            raise RuntimeError('Inherited effective deadline reached')
        atomic_write_json(root / 'preparation.json', prep)
        # Freeze this isolated checkout, without changing any historical source lock.
        current_sources = sorted((PROJECT / 'scripts').glob('*.py'))
        current_sources += sorted((PROJECT / 'src').rglob('*.py'))
        for path in current_sources + [SOURCE_PANEL, root / 'history_audit.json',
                                      root / 'preparation.json', root / 'directions.npz']:
            bind_file(files, path)
        lock = {'schema': SCHEMA, 'development_root': str(args.development.resolve()),
            'development_runtime_sha256': file_sha256(args.development / 'runtime_lock.json'),
            'files': files, 'arithmetic': plock['arithmetic'], 'evaluation': plock['evaluation'],
            'owner': native['owner'], 'environments': native['environments'],
            'deadline': prep['deadline'], 'created_epoch': time.time()}
        atomic_write_json(root / 'runtime_lock.json', lock)
        print('PREPARED', len(items), 'ordinary source recordings; no quality selection', flush=True)


def load_records(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len({row['item_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate source acquisition records')
    return {row['item_id']: row for row in rows}


def source_rows(root, prep, digest):
    """Require structural completeness; never filter by content or target trait."""
    generations = load_records(root / 'generation/records.jsonl')
    decoded = load_records(root / 'decoded/records.jsonl')
    asr = load_records(root / 'asr/records.jsonl')
    expected = {row['item_id'] for row in prep['items']}
    if any(set(rows) != expected for rows in (generations, decoded, asr)):
        raise ValueError('All ' + str(len(expected)) + ' planned sources must be accounted for; preserve failed attempts')
    result = []
    for planned in prep['items']:
        iid = planned['item_id']
        gen, wav, transcript = generations[iid], decoded[iid], asr[iid]
        verify_record(gen)
        for row in (gen, wav, transcript):
            if (row.get('runtime_lock_sha256') != digest or row.get('status') != 'complete'
                    or any(row.get(k) != v for k, v in planned.items())
                    or row.get('record_hash') != gen['record_hash']):
                raise ValueError('Incomplete or mismatched source: ' + iid)
        wav_path = Path(wav['wav_path']).resolve()
        observed = file_sha256(wav_path)
        if (observed != wav['audio_sha256'] or observed != transcript['audio_sha256']
                or Path(transcript['wav_path']).resolve() != wav_path):
            raise ValueError('Source WAV/ASR identity mismatch')
        reference = transcript['asr']['transcript_raw'].strip()
        if not reference or transcript['asr'].get('empty_transcript'):
            raise ValueError('Missing source transcript; preserve failure and use a separate recovery run')
        result.append((planned, gen, wav, transcript, reference))
    return result


def export(args):
    root = args.root.resolve()
    with output_lock(root / 'export.owner.lock'):
        prep, lock, digest = validate_runtime(root)
        validate_environment(lock, 'glm')
        out = root / 'export'
        manifest_path = out / 'source_manifest.json'
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest['acquisition_runtime_sha256'] != digest:
                raise ValueError('Completed source export belongs to another runtime')
            for path, sha in read_json(out / 'complete.json')['files'].items():
                if file_sha256(path) != sha:
                    raise ValueError('Completed source export changed')
            print('Existing immutable source manifest:', manifest_path, flush=True)
            return
        if (out / 'attempt.json').exists():
            raise RuntimeError('Interrupted source tokenization requires reconciliation')
        rows = source_rows(root, prep, digest)
        if time.time() >= prep['deadline']:
            raise RuntimeError('Inherited effective deadline reached')
        atomic_write_json(out / 'attempt.json', {'runtime_sha256': digest, 'started_epoch': time.time()})
        official = prep['config']['official_glm']
        sys.path.insert(0, official['repo_root'])
        from transformers import WhisperFeatureExtractor
        from speech_tokenizer.modeling_whisper import WhisperVQEncoder
        from speech_tokenizer.utils import extract_speech_token
        import torch
        encoder = WhisperVQEncoder.from_pretrained(official['speech_tokenizer_path'],
            local_files_only=True).eval().to(prep['config']['model']['device'])
        extractor = WhisperFeatureExtractor.from_pretrained(official['speech_tokenizer_path'],
                                                             local_files_only=True)
        sources, token_receipts = [], []
        for planned, gen, wav, transcript, reference in rows:
            if time.time() >= prep['deadline']:
                raise RuntimeError('Inherited effective deadline reached')
            with torch.inference_mode():
                encoded = extract_speech_token(encoder, extractor, [wav['wav_path']])
            audio = [int(x) for x in encoded[0]]
            if not audio or any(x < 0 or x >= 16384 for x in audio):
                raise ValueError('Invalid native source encoding; preserve attempt and recover in a separate run')
            ref_path = out / 'source_references' / (canonical_hash(planned['content_id']) + '.json')
            atomic_write_json(ref_path, transcript)
            sources.append({'content_id': planned['content_id'], 'target_text': planned['target_text'],
                'reference_text': reference, 'reference_source': 'frozen_source_waveform_asr',
                'audio_token_ids': audio, 'source_wav_path': str(Path(wav['wav_path']).resolve()),
                'source_audio_sha256': wav['audio_sha256'], 'source_item_id': planned['item_id'],
                'source_record_hash': gen['record_hash'], 'source_asr_record_path': str(ref_path.resolve()),
                'source_asr_record_sha256': file_sha256(ref_path)})
            token_receipts.append({'content_id': planned['content_id'],
                'source_audio_sha256': wav['audio_sha256'], 'audio_token_ids_sha256': canonical_hash(audio)})
        token_root = Path(official['speech_tokenizer_path']).resolve()
        token_files = {p: sha for p, sha in lock['files'].items()
                       if Path(p).is_relative_to(token_root)}
        receipt_path = out / 'tokenization_receipt.json'
        atomic_write_json(receipt_path, {'schema': 'attribute_audio_source_tokenization_v1',
            'encoding': ENCODING, 'acquisition_runtime_path': str(root / 'runtime_lock.json'),
            'acquisition_runtime_sha256': digest, 'speech_tokenizer_path': str(token_root),
            'speech_tokenizer_files': token_files, 'sources': token_receipts, 'created_epoch': time.time()})
        manifest = {'schema': 'attribute_audio_b_sources_v1', 'encoding': ENCODING,
            'acquisition_runtime_path': str(root / 'runtime_lock.json'),
            'acquisition_runtime_sha256': digest, 'tokenization_receipt_path': str(receipt_path.resolve()),
            'tokenization_receipt_sha256': file_sha256(receipt_path), 'sources': sources,
            'source_quality_filter': None, 'source_generation_is_separate_from_b_inference': True}
        atomic_write_json(manifest_path, manifest)
        frozen = [manifest_path, receipt_path] + [Path(s['source_asr_record_path']) for s in sources]
        frozen += [root / phase / 'records.jsonl' for phase in ('generation', 'decoded', 'asr')]
        atomic_write_json(out / 'complete.json', {'files': {str(p.resolve()): file_sha256(p) for p in frozen},
                                               'sources': len(sources), 'runtime_sha256': digest})
        print('EXPORTED', len(sources), 'actual WAV encodings; frozen source-ASR references:', manifest_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--development', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--history-root', type=Path, action='append', required=True)
    p.add_argument('--retry-of', type=Path, help='Prior exported source run with a structural input failure')
    p.add_argument('--content-id', action='append', default=[], help='Original source slot to recover')
    p.add_argument('--recovery-note', help='Technical diagnosis; never an outcome-based selection reason')
    p = sub.add_parser('export')
    p.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else export)(args)


if __name__ == '__main__':
    main()

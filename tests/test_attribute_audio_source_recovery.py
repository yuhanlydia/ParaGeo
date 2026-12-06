"""CPU-only contracts for input recovery; these are not audio experiments."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'scripts'), str(PROJECT / 'src')]
import attribute_audio_sources as acquisition
import prepare_attribute_audio_b as prepare
import recover_attribute_audio_sources as recovery
from speech_negotiation_kv.rebuttal_identity import canonical_hash, file_sha256, seal_record


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def export_fixture(root, panel=None, recovery_info=None, epoch=1):
    panel = prepare.load_panel() if panel is None else panel
    items = [{'item_id': p['content_id'] + '::source::N', **p, 'repeat': 1, 'arm': 'N',
              'control': 'ordinary tone', 'seed': acquisition.acquisition_seed(p['content_id'], 'source_generation', recovery_info),
              'decode_seed': acquisition.acquisition_seed(p['content_id'], 'source_decode', recovery_info)} for p in panel]
    prep = {'schema': 'attribute_audio_sources_preparation_v1', 'items': items,
            'planned_outputs': len(items), 'deadline': 9999999999, 'created_epoch': epoch}
    if recovery_info:
        prep['recovery'] = recovery_info
    prep_path = root / 'preparation.json'
    write(prep_path, prep)
    runtime_path = root / 'runtime_lock.json'
    runtime = {'schema': acquisition.SCHEMA, 'deadline': prep['deadline'],
               'files': {str(prep_path): file_sha256(prep_path)}}
    write(runtime_path, runtime)
    digest = file_sha256(runtime_path)
    sources, records = [], []
    for index, item in enumerate(items):
        gen = seal_record({**item, 'status': 'complete', 'runtime_lock_sha256': digest,
                           'audio_token_ids': [index, 51], 'raw_token_ids': [152353 + index]})
        records.append(gen)
        wav = root / f'original_{index}.wav'
        wav.write_bytes(f'Identity-only WAV fixture {root.name} {index}'.encode())
        reference = 'Actual spoken words ' + item['content_id']
        asr = {**gen, 'wav_path': str(wav), 'audio_sha256': file_sha256(wav),
               'measurement_stage': 'asr', 'asr': {'transcript_raw': reference,
                  'empty_transcript': False, 'normalized_wer': {'wer': 4.0}}}
        asr_path = root / 'export' / f'asr_{index}.json'
        write(asr_path, asr)
        sources.append({'content_id': item['content_id'], 'target_text': item['target_text'],
            'reference_text': reference, 'reference_source': 'frozen_source_waveform_asr',
            'source_wav_path': str(wav), 'source_audio_sha256': file_sha256(wav),
            'source_asr_record_path': str(asr_path), 'source_asr_record_sha256': file_sha256(asr_path),
            'source_item_id': item['item_id'], 'source_record_hash': gen['record_hash'],
            'audio_token_ids': [index, 51]})
    records_path = root / 'generation/records.jsonl'
    records_path.parent.mkdir()
    records_path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    tokenizer_path = root / 'export/tokenization_receipt.json'
    tokenizer = {'schema': 'attribute_audio_source_tokenization_v1', 'encoding': recovery.ENCODING,
        'acquisition_runtime_path': str(runtime_path), 'acquisition_runtime_sha256': digest,
        'speech_tokenizer_path': '/fixture/existing-official-tokenizer', 'speech_tokenizer_files': {},
        'sources': [{'content_id': s['content_id'], 'source_audio_sha256': s['source_audio_sha256'],
                     'audio_token_ids_sha256': canonical_hash(s['audio_token_ids'])} for s in sources]}
    write(tokenizer_path, tokenizer)
    manifest_path = root / 'export/source_manifest.json'
    manifest = {'schema': 'attribute_audio_b_sources_v1', 'encoding': recovery.ENCODING,
        'acquisition_runtime_path': str(runtime_path), 'acquisition_runtime_sha256': digest,
        'tokenization_receipt_path': str(tokenizer_path), 'tokenization_receipt_sha256': file_sha256(tokenizer_path),
        'sources': sources}
    write(manifest_path, manifest)
    write(root / 'export/complete.json', {'files': {str(p): file_sha256(p) for p in
        [manifest_path, tokenizer_path, records_path] + [Path(s['source_asr_record_path']) for s in sources]}})
    return manifest_path, manifest


def test_valid_high_wer_source_not_retryable(tmp_path):
    root = tmp_path / 'original'
    path, manifest = export_fixture(root)
    cid = manifest['sources'][0]['content_id']
    with pytest.raises(ValueError, match='Structurally valid'):
        acquisition.recovery_plan(root, [cid], 'WER is 400 percent', prepare.load_panel(), 9999999999)
    assert path.exists()


def test_retry_has_new_deterministic_seed_and_keeps_original_text(tmp_path):
    root = tmp_path / 'original'
    _, manifest = export_fixture(root)
    source = manifest['sources'][0]
    Path(source['source_wav_path']).unlink()
    panel, info = acquisition.recovery_plan(root, [source['content_id']], 'Missing source WAV',
                                           prepare.load_panel(), 9999999999)
    assert panel == [prepare.load_panel()[0]]
    assert info['attempt_index'] == 1 and info['b_outcome_selection'] is False
    first = acquisition.acquisition_seed(source['content_id'], 'source_generation', info)
    assert first == acquisition.acquisition_seed(source['content_id'], 'source_generation', info)
    assert first != acquisition.acquisition_seed(source['content_id'], 'source_generation')


def test_collect_preserves_good_nineteen_and_replaces_only_missing_waveform(tmp_path):
    original_root = tmp_path / 'original'
    original_path, original = export_fixture(original_root)
    broken = original['sources'][16]
    Path(broken['source_wav_path']).unlink()
    panel, info = acquisition.recovery_plan(original_root, [broken['content_id']], 'Source file missing',
                                           prepare.load_panel(), 9999999999)
    retry_path, retry = export_fixture(tmp_path / 'retry', panel, info, epoch=2)
    output = recovery.collect([original_path, retry_path], tmp_path / 'collection')
    collected = recovery.read(output)
    rows, _ = prepare.validate_sources(output, prepare.load_panel())
    assert len(rows) == 20
    assert rows[16] == retry['sources'][0]
    assert all(rows[i] == original['sources'][i] for i in range(20) if i != 16)
    assert collected['collection_schema'] == recovery.COLLECTION_SCHEMA
    recovery.validate_collection(collected)
    assert str(original_root) in recovery.collection_acquisition_roots(collected)
    assert str(retry_path) in recovery.collection_bound_files(collected)
    exclusions = prepare.source_history_exclusions(collected, tmp_path / 'b')
    assert original_root.resolve() in set(map(Path, exclusions))
    assert (original_root / 'export/source_manifest.json').read_text() == json.dumps(original)


def test_collection_retains_valid_high_wer_and_disallows_best_of_replacement(tmp_path):
    path, original = export_fixture(tmp_path / 'original')
    # A valid source is always retained regardless of its 400% intended-text WER.
    output = recovery.collect([path], tmp_path / 'collection')
    collected = recovery.read(output)
    assert collected['sources'] == original['sources']
    assert recovery.read(output.parent / 'ATTEMPTS.json')['selected_slots'] == 20


def test_no_full_export_means_explicit_recovery_limitation(tmp_path):
    with pytest.raises(FileNotFoundError):
        acquisition.recovery_plan(tmp_path / 'incomplete', ['unknown'], 'Missing acquisition',
                                  prepare.load_panel(), 9999999999)


def test_collection_does_not_silently_drop_unresolved_source(tmp_path):
    path, original = export_fixture(tmp_path / 'original')
    Path(original['sources'][1]['source_wav_path']).unlink()
    with pytest.raises(ValueError, match='Collection incomplete'):
        recovery.collect([path], tmp_path / 'collection')
    audit = recovery.read(tmp_path / 'collection/ATTEMPTS.json')
    assert audit['selected_slots'] == 19 and audit['candidate_slots'] == 20
    assert not (tmp_path / 'collection/source_manifest.json').exists()


def test_composite_does_not_allow_receipt_identity_bypass(tmp_path):
    path, _ = export_fixture(tmp_path / 'original')
    output = recovery.collect([path], tmp_path / 'collection')
    manifest = recovery.read(output)
    changed = deepcopy(manifest)
    changed['sources'][0]['reference_text'] = 'Fabricated text'
    with pytest.raises(ValueError, match='differs from its original'):
        recovery.validate_collection(changed)
    changed = deepcopy(manifest)
    changed.pop('collection_schema')
    with pytest.raises(ValueError, match='Mismatched'):
        recovery.validate_collection(changed)


def test_duplicate_retry_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match='Duplicate recovery'):
        acquisition.recovery_plan(tmp_path, ['x', 'x'], 'missing WAV', prepare.load_panel(), 9999999999)


def test_legacy_minimal_runtime_is_a_collection_noop(tmp_path):
    runtime = tmp_path / 'runtime.json'
    write(runtime, {'deadline': 9999999999})
    manifest = {'acquisition_runtime_path': str(runtime), 'acquisition_runtime_sha256': file_sha256(runtime)}
    recovery.validate_collection(manifest)
    assert recovery.collection_bound_files(manifest) == {}
    assert recovery.collection_acquisition_roots(manifest) == []


@pytest.mark.parametrize('marker', [None, '', 'unknown'])
def test_invalid_collection_marker_cannot_downgrade_to_legacy(tmp_path, marker):
    runtime = tmp_path / 'runtime.json'
    write(runtime, {'deadline': 9999999999})
    manifest = {'collection_schema': marker, 'acquisition_runtime_path': str(runtime),
                'acquisition_runtime_sha256': file_sha256(runtime)}
    with pytest.raises(ValueError, match='Mismatched'):
        recovery.validate_collection(manifest)

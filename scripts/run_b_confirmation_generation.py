"""Generate the fixed ordinary-tone panel from an admitted immutable runtime lock.

This runner never chooses sentences from baseline outcomes, retries scientific
failures, or interprets a precision diagnostic as native qualification.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from functools import wraps
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from speech_negotiation_kv.rebuttal_identity import (
    atomic_write_json, atomic_write_jsonl, canonical_hash, file_sha256,
    model_failure_reason, output_lock, seal_record, verify_record,
    verify_backend_configuration,
)


def validate_runtime(root):
    lock_path = root / 'runtime_lock.json'
    lock = json.loads(lock_path.read_text())
    if lock.get('admission', {}).get('admitted') is not True:
        raise ValueError('Runtime is not admitted')
    for path, digest in lock['files'].items():
        if file_sha256(path) != digest:
            raise ValueError('Frozen runtime changed: ' + path)
    required = [root / 'preparation.json', root / 'directions.npz', Path(__file__).resolve(),
                PROJECT / 'src/speech_negotiation_kv/kv_hooks.py',
                PROJECT / 'src/speech_negotiation_kv/glm_voice.py']
    if any(str(p.resolve()) not in lock['files'] for p in required):
        raise ValueError('Runtime must bind preparation, axes, runner and backend sources')
    prep = json.loads((root / 'preparation.json').read_text())
    if prep['directions_sha256'] != file_sha256(root / 'directions.npz'):
        raise ValueError('Prepared directions changed')
    if len(prep['items']) != 348 or len({r['item_id'] for r in prep['items']}) != 348:
        raise ValueError('Expected complete fixed panel')
    mode = lock['arithmetic']
    receipt = lock['admission']
    qualification = json.loads(Path(receipt['qualification_path']).read_text())
    if file_sha256(receipt['qualification_path']) != receipt['qualification_sha256']:
        raise ValueError('Qualification receipt changed')
    if not qualification['passed']:
        raise ValueError('Failed numerical qualification')
    fp32 = qualification['plan'].get('float32_diagnostic', False)
    reference = qualification['plan']['matmul_mode'] == 'reference_single_token_diagnostic'
    if mode == 'native':
        if fp32 or reference:
            raise ValueError('Diagnostic qualification cannot admit native arithmetic')
    elif mode == 'int4_weights_fp32_reference':
        if not fp32 or not reference or not receipt.get('approved_protocol_amendment_sha256'):
            raise ValueError('FP32 requires matching qualification and approved amendment')
        amendment = Path(receipt['approved_protocol_amendment_path'])
        if file_sha256(amendment) != receipt['approved_protocol_amendment_sha256']:
            raise ValueError('Protocol amendment changed')
    else:
        raise ValueError('Unsupported arithmetic')
    return prep, lock, file_sha256(lock_path)


def configure_arithmetic(model, mode):
    if mode == 'native':
        return
    import torch
    import bitsandbytes as bnb
    from bitsandbytes.autograd._functions import MatMul4Bit
    def reference_matmul(A, B, quant_state, out=None, bias=None):
        return MatMul4Bit.apply(A, B, out, bias, quant_state)
    bnb.matmul_4bit = reference_matmul
    torch.backends.cuda.matmul.allow_tf32 = False
    for parameter in model.parameters():
        if parameter.is_floating_point() and not isinstance(parameter, bnb.nn.Params4bit):
            parameter.data = parameter.data.float()
    for module in model.modules():
        if isinstance(module, bnb.nn.Linear4bit):
            module.compute_dtype = torch.float32
            module.compute_type_is_set = True


def check_existing(record, row, runtime_hash):
    verify_record(record)
    if record.get('runtime_lock_sha256') != runtime_hash:
        raise ValueError('Resume runtime mismatch')
    for key, value in row.items():
        if record.get(key) != value:
            raise ValueError('Resume identity mismatch: ' + key)
    if record.get('status') not in ('complete', 'generation_failed'):
        raise ValueError('Nonterminal record cannot be reused')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    with output_lock(root / 'generation.owner.lock'):
        prep, lock, runtime_hash = validate_runtime(root)
        import numpy as np
        import torch
        import run_rebuttal_gpu as gpu
        from speech_negotiation_kv.kv_hooks import FusedQKVSteerer, split_fused_qkv
        torch.set_num_threads(4)
        backend = gpu.make_backend(prep['config'])
        verify_backend_configuration(backend, prep['config']['model'])
        backend._ensure_loaded()
        model = backend.model
        configure_arithmetic(model, lock['arithmetic'])
        assert not model.training
        cfg = model.config
        params = dict(num_attention_heads=cfg.num_attention_heads, kv_channels=cfg.kv_channels,
                      multi_query_group_num=cfg.multi_query_group_num)
        axes = dict(np.load(root / 'directions.npz', allow_pickle=False))
        phase = {'name': 'prefill', 'calls': 0}
        original_prepare = model.prepare_inputs_for_generation
        @wraps(original_prepare)
        def prepare(*a, **kw):
            past = kw.get('past_key_values')
            if phase['calls'] == 0:
                if past is not None:
                    raise RuntimeError('Arm did not start with clean cache')
                phase['name'] = 'prefill'
            else:
                if past is None:
                    raise RuntimeError('Native cached generation lost its cache')
                phase['name'] = 'decode'
            inputs = original_prepare(*a, **kw)
            if phase['calls'] and inputs['input_ids'].shape[1] != 1:
                raise RuntimeError('Unexpected cached token span')
            phase['calls'] += 1
            return inputs
        model.prepare_inputs_for_generation = prepare
        class Trace(FusedQKVSteerer):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.rows = []
            def _hook_for(self, layer):
                parent = super()._hook_for(layer)
                def hook(mod, inputs, output):
                    result = parent(mod, inputs, output)
                    before = output[0] if isinstance(output, (tuple, list)) else output
                    after = result[0] if isinstance(result, (tuple, list)) else result
                    q, k, v = split_fused_qkv(before, **params)
                    qa, ka, va = split_fused_qkv(after, **params)
                    if not torch.equal(q, qa):
                        raise RuntimeError('Q changed during K/V intervention')
                    self.rows.append(dict(layer=layer, phase=phase['name'], shape=list(before.shape),
                        dtype=str(before.dtype), q_unchanged=True,
                        k_ratio=float((ka.float()-k.float()).norm()/k.float().norm().clamp_min(1e-12)),
                        v_ratio=float((va.float()-v.float()).norm()/v.float().norm().clamp_min(1e-12))))
                    return result
                return hook
        committed = []
        try:
            for row in prep['items']:
                folder = root / 'generation' / canonical_hash(row['item_id'])
                record_path = folder / 'record.json'
                if record_path.exists():
                    record = json.loads(record_path.read_text())
                    check_existing(record, row, runtime_hash)
                    committed.append(record)
                    continue
                if time.time() >= prep['deadline']:
                    raise RuntimeError('Inherited deadline reached')
                if (folder / 'attempt.json').exists():
                    raise RuntimeError('Interrupted attempt requires reconciliation: ' + row['item_id'])
                actual_ids = backend.tokenizer([row['prompt']], return_tensors=None)['input_ids'][0]
                if actual_ids != row['prompt_token_ids']:
                    raise RuntimeError('Frozen prompt tokenizer identity changed')
                atomic_write_json(folder / 'attempt.json', dict(item_id=row['item_id'],
                    seed=row['seed'], runtime_lock_sha256=runtime_hash, started=time.time()))
                phase.update(name='prefill', calls=0)
                arm = row['arm']
                hook = None
                if arm.startswith(('PG_', 'R1_', 'R2_', 'R3_')):
                    name, sign = arm.rsplit('_', 1)
                    hook = Trace(model, layer_indices=prep['axes_metadata']['layers'], direction=axes[name],
                                 scale=.5 if sign == 'plus' else -.5, **params)
                payload = dict(transcript=None, raw_token_ids=[], audio_token_ids=[])
                reason = None
                try:
                    with hook if hook else nullcontext():
                        output = backend.generate(row['prompt'], seed=row['seed'])
                    payload = dict(transcript=output.transcript, raw_token_ids=output.raw_token_ids,
                                   audio_token_ids=output.audio_token_ids)
                    if not output.audio_token_ids:
                        reason = 'empty_audio_tokens'
                except Exception as exc:
                    reason = model_failure_reason(exc)
                    if reason is None:
                        atomic_write_json(folder / 'infrastructure_failure.json',
                                          dict(type=type(exc).__name__, message=str(exc), time=time.time()))
                        raise
                if hook is not None and reason is None:
                    expected_layers = set(prep['axes_metadata']['layers'])
                    if {r['layer'] for r in hook.rows} != expected_layers:
                        raise RuntimeError('Missing intervention layer')
                    for layer in expected_layers:
                        if sum(r['layer'] == layer for r in hook.rows) != phase['calls']:
                            raise RuntimeError('Hook invocation count differs from forward count')
                raw = payload['raw_token_ids']
                parser_stops = [i for i, token in enumerate(raw) if token in (151336, 151329)]
                eos = model.generation_config.eos_token_id
                eos_ids = eos if isinstance(eos, list) else [eos]
                record = seal_record({**row, **payload, 'runtime_lock_sha256':runtime_hash,
                    'status':'generation_failed' if reason else 'complete', 'failure_reason':reason,
                    'injection_trace':hook.rows if hook else [], 'clean_initial_cache':True,
                    'generation_forward_calls':phase['calls'], 'completed_epoch':time.time(),
                    'stop_trace':{'raw_length':len(raw), 'audio_length':len(payload['audio_token_ids']),
                        'hit_token_limit':len(raw)>=backend.max_new_tokens, 'native_eos_ids':eos_ids,
                        'last_token_is_native_eos':bool(raw and raw[-1] in eos_ids),
                        'first_parser_stop_index':parser_stops[0] if parser_stops else None,
                        'raw_tail':raw[-16:]}})
                atomic_write_json(record_path, record)
                committed.append(record)
                atomic_write_jsonl(root / 'generation/records.jsonl', committed)
                print(row['item_id'], record['status'], len(payload['audio_token_ids']), flush=True)
            atomic_write_jsonl(root / 'generation/records.jsonl', committed)
            if len(committed) != 348:
                raise RuntimeError('Incomplete panel')
            atomic_write_json(root / 'generation/complete.json', dict(count=348,
                manifest_sha256=file_sha256(root / 'generation/records.jsonl'),runtime_lock_sha256=runtime_hash))
        finally:
            model.prepare_inputs_for_generation = original_prepare

if __name__ == '__main__':
    main()

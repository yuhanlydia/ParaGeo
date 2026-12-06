"""One source-audio intervention during native GLM prefill, before RoPE.

The pinned GLM-4-Voice modeling_chatglm.py (352e5a64063448d5e46394753fb65bf1dbab975b)
uses [batch, sequence, width] at SelfAttention.query_key_value. Its older class
docstring mentions sequence-first, but the forward implementation is batch-first.
This adapter accepts only that explicit layout and the native tuple K/V cache.

Only original audio *code* positions receive a direct delta. Task text and audio
delimiters receive no direct delta; subsequent hidden states can still change
through attention. Cached decoding is an exact hook no-op, not a fresh steering
step. The pre-RoPE direction is never added directly to a post-RoPE cache.
"""
from __future__ import annotations

from copy import deepcopy
from functools import wraps
import inspect
import math

import torch

from .kv_hooks import split_fused_qkv


LAYOUT = 'batch_sequence_width'
_MISSING = object()
_OWNER = '_source_audio_prefill_kv_owner'


def _ids(value, name):
    """Normalize a single frozen token sequence without coercing floats/bools."""
    if isinstance(value, torch.Tensor):
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(name + ' must contain integer token IDs')
        value = value.detach().cpu().tolist()
    value = list(value)
    if len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = list(value[0])
    if not value or any(type(token) is not int for token in value):
        raise ValueError(name + ' must be a nonempty single sequence of integer IDs')
    return value


def _arguments(signature, args, kwargs):
    bound = dict(signature.bind_partial(*args, **kwargs).arguments)
    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            bound.update(bound.pop(name, {}))
    return bound


class SourceAudioPrefillSteerer:
    """Single-use context around one ``backend.generate`` call, batch size one.

    ``direction`` uses the unchanged frozen [layer, K, V, channel] flattening.
    ``audit()`` verifies a complete call; ``audit(require_complete=False)`` keeps
    partial evidence when the caller records a failed generation. No tensors are
    returned in audit metadata. Context exit always restores native methods.
    """

    def __init__(self, model, *, layer_indices, direction, num_attention_heads,
                 kv_channels, multi_query_group_num, prompt_token_ids,
                 input_audio_token_ids, audio_offset, audio_vocab_size=16384,
                 scale=0.5, layout=LAYOUT):
        if layout != LAYOUT:
            raise ValueError('Only explicit [batch, sequence, width] QKV layout is supported')
        self.model, self.layout, self.scale = model, layout, float(scale)
        if not math.isfinite(self.scale):
            raise ValueError('scale must be finite')
        self.layer_indices = list(layer_indices)
        if (not self.layer_indices or any(type(i) is not int or i < 0 for i in self.layer_indices)
                or len(set(self.layer_indices)) != len(self.layer_indices)):
            raise ValueError('layer_indices must be unique nonnegative integers')
        for value in (num_attention_heads, kv_channels, multi_query_group_num, audio_vocab_size):
            if type(value) is not int or value <= 0:
                raise ValueError('Head dimensions and audio vocabulary size must be positive integers')
        if type(audio_offset) is not int or audio_offset < 0:
            raise ValueError('audio_offset must be a nonnegative integer')
        self.params = dict(num_attention_heads=num_attention_heads, kv_channels=kv_channels,
                           multi_query_group_num=multi_query_group_num)
        self.audio_offset, self.audio_vocab_size = audio_offset, audio_vocab_size
        self.prompt_ids = _ids(prompt_token_ids, 'prompt_token_ids')
        self.audio_ids = _ids(input_audio_token_ids, 'input_audio_token_ids')
        if any(token < 0 or token >= audio_vocab_size for token in self.audio_ids):
            raise ValueError('input_audio_token_ids contain invalid native audio codes')
        self.source_mask_positions = [i for i, token in enumerate(self.prompt_ids)
                                      if audio_offset <= token < audio_offset + audio_vocab_size]
        if [self.prompt_ids[i] - audio_offset for i in self.source_mask_positions] != self.audio_ids:
            raise ValueError('Frozen prompt audio codes do not exactly match source audio tokens')
        self._mask = torch.zeros((1, len(self.prompt_ids)), dtype=torch.bool)
        self._mask[0, self.source_mask_positions] = True
        self._modules = [(name, module) for name, module in model.named_modules()
                         if name.endswith('query_key_value')]
        if not self._modules or max(self.layer_indices) >= len(self._modules):
            raise ValueError('Selected QKV layer is absent')
        vector = torch.as_tensor(direction).detach().flatten().cpu().clone()
        width = multi_query_group_num * kv_channels
        if vector.numel() != len(self.layer_indices) * 2 * width or not torch.isfinite(vector).all():
            raise ValueError('Frozen direction must be finite and match selected layer/K/V widths')
        self._deltas = {layer: (vector[pos * 2 * width:(pos * 2 + 1) * width],
                                vector[(pos * 2 + 1) * width:(pos + 1) * 2 * width])
                        for pos, layer in enumerate(self.layer_indices)}
        self.trace, self.cache_trace = [], []
        self.forward_calls = self.prefill_forwards = self.decode_forwards = 0
        self.prefill_hook_calls = {layer: 0 for layer in self.layer_indices}
        self.source_injection_calls = {layer: 0 for layer in self.layer_indices}
        self.decode_noop_calls = {layer: 0 for layer in self.layer_indices}
        self._handles, self._saved = [], {}
        self._pending = self._forward = self._prefix = None
        self._entered = self._closed = False
        self._error = None

    def _cache_views(self, cache, sequence_length):
        if not isinstance(cache, (tuple, list)) or len(cache) != len(self._modules):
            raise RuntimeError('Expected the native per-layer tuple K/V cache')
        expected = (1, self.params['multi_query_group_num'], sequence_length, self.params['kv_channels'])
        views = {}
        for layer in self.layer_indices:
            pair = cache[layer]
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise RuntimeError('Expected a native (K, V) cache pair')
            if any(not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected for tensor in pair):
                raise RuntimeError('Cache must be [batch, KV-heads, sequence, head-dimension]')
            views[layer] = pair
        return views

    def _verify_prefix(self, cache, sequence_length, stage):
        views = self._cache_views(cache, sequence_length)
        length = len(self.prompt_ids)
        for layer, pair in views.items():
            if any(not torch.equal(tensor[:, :, :length], original)
                   for tensor, original in zip(pair, self._prefix[layer])):
                raise RuntimeError('Previously frozen prefill cache prefix changed')
        self.cache_trace.append({'stage': stage, 'cache_sequence_length': sequence_length,
                                 'prefix_length': length, 'selected_layer_prefixes_exact': True})

    def _prepared(self, original, signature, args, kwargs):
        if self._pending is not None or self._forward is not None:
            raise RuntimeError('Prepare was called without consuming the prior forward')
        supplied = _arguments(signature, args, kwargs)
        supplied_past = supplied.get('past_key_values')
        phase = 'prefill' if self.forward_calls == 0 else 'decode'
        if phase == 'prefill' and supplied_past is not None:
            raise RuntimeError('The source intervention requires a clean initial cache')
        if phase == 'decode' and supplied_past is None:
            raise RuntimeError('Cached decoding lost its past; source must not be injected again')
        prepared = original(*args, **kwargs)
        if not isinstance(prepared, dict):
            raise RuntimeError('Native generation preparation must return a dict')
        ids = prepared.get('input_ids')
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError('Native input_ids must be [1, sequence]')
        if prepared.get('past_key_values') is not supplied_past:
            raise RuntimeError('Generation preparation replaced the original cache object')
        actual = _ids(ids, 'prepared input_ids')
        if phase == 'prefill' and actual != self.prompt_ids:
            raise RuntimeError('Prefill input differs from the frozen complete prompt')
        if phase == 'decode' and len(actual) != 1:
            raise RuntimeError('Cached decoding must process exactly one new token')
        use_cache = prepared.get('use_cache')
        if use_cache is None:
            use_cache = getattr(getattr(self.model, 'config', None), 'use_cache', None)
        if use_cache is not True:
            raise RuntimeError('Native generation must keep use_cache=True')
        self._pending = {'phase': phase, 'ids': actual, 'past': supplied_past}
        return prepared

    def _run_forward(self, original, signature, args, kwargs):
        if self._pending is None or self._forward is not None:
            raise RuntimeError('Forward must follow exactly one native generation preparation')
        arguments = _arguments(signature, args, kwargs)
        pending = self._pending
        if _ids(arguments.get('input_ids'), 'forward input_ids') != pending['ids']:
            raise RuntimeError('Forward token span differs from generation preparation')
        if arguments.get('past_key_values') is not pending['past']:
            raise RuntimeError('Forward did not receive the prepared native cache')
        if arguments.get('inputs_embeds') is not None or arguments.get('labels') is not None:
            raise RuntimeError('Source-only free generation requires token IDs, without labels/embeddings')
        phase = pending['phase']
        cache_length = len(self.prompt_ids) + self.decode_forwards
        if phase == 'decode':
            self._verify_prefix(pending['past'], cache_length, 'before_decode')
        self._pending = None
        self._forward = {'phase': phase, 'sequence_length': len(pending['ids']),
                         'calls': {layer: 0 for layer in self.layer_indices}}
        try:
            result = original(*args, **kwargs)
            if any(count != 1 for count in self._forward['calls'].values()):
                raise RuntimeError('Each selected QKV layer must run once per model forward')
            cache = getattr(result, 'past_key_values', None)
            if cache is None and isinstance(result, dict):
                cache = result.get('past_key_values')
            if phase == 'prefill':
                views = self._cache_views(cache, len(self.prompt_ids))
                self._prefix = {layer: tuple(tensor.detach().clone() for tensor in pair)
                                for layer, pair in views.items()}
                self.prefill_forwards += 1
            else:
                self._verify_prefix(cache, cache_length + 1, 'after_decode')
                self.decode_forwards += 1
            self.forward_calls += 1
            return result
        finally:
            self._forward = None

    def _hook_for(self, layer):
        def hook(_module, _inputs, output):
            if self._forward is None:
                raise RuntimeError('QKV called outside the prepared native model forward')
            self._forward['calls'][layer] += 1
            if self._forward['calls'][layer] != 1:
                raise RuntimeError('Repeated QKV evaluation would apply source steering twice')
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 3
                    or tuple(tensor.shape[:2]) != (1, self._forward['sequence_length'])):
                raise RuntimeError('QKV layout mismatch: expected explicit [1, sequence, width]')
            q, k, v = split_fused_qkv(tensor, **self.params)
            phase = self._forward['phase']
            trace = {'layer': layer, 'module': self._modules[layer][0], 'phase': phase,
                     'forward_index': self.forward_calls, 'layout': self.layout,
                     'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'scale': self.scale,
                     'direct_source_positions': 0 if phase == 'decode' else len(self.audio_ids),
                     'q_unchanged': True, 'non_audio_positions_unchanged': True}
            if phase == 'decode':
                self.decode_noop_calls[layer] += 1
                trace.update(k_delta_norm=0.0, v_delta_norm=0.0,
                             decode_output_identity=True, output_identity=True)
                self.trace.append(trace)
                return output
            self.prefill_hook_calls[layer] += 1
            mask = self._mask.to(device=tensor.device)
            before_k, before_v = k[mask], v[mask]
            steered = tensor
            if self.scale != 0:
                dk, dv = [delta.to(device=tensor.device, dtype=tensor.dtype) for delta in self._deltas[layer]]
                steered = tensor.clone()
                _, sk, sv = split_fused_qkv(steered, **self.params)
                sk[mask] = before_k + self.scale * dk
                sv[mask] = before_v + self.scale * dv
                self.source_injection_calls[layer] += 1
            sq, sk, sv = split_fused_qkv(steered, **self.params)
            if not torch.equal(q, sq) or not torch.equal(tensor[~mask], steered[~mask]):
                raise RuntimeError('Direct intervention changed Q or a non-audio position')
            for name, before, after in [('k', before_k, sk[mask]), ('v', before_v, sv[mask])]:
                norm = float(before.float().norm())
                change = float((after.float() - before.float()).norm())
                if not math.isfinite(norm) or not math.isfinite(change):
                    raise RuntimeError('Nonfinite source K/V magnitude')
                trace[name + '_source_norm'] = norm
                trace[name + '_delta_norm'] = change
                trace[name + '_relative_delta'] = change / norm if norm > 0 else (0.0 if change == 0 else None)
            trace.update(decode_output_identity=None, output_identity=self.scale == 0)
            self.trace.append(trace)
            if self.scale == 0:
                return output  # Exact object identity: do not perform even an addition of zero.
            if isinstance(output, tuple):
                return (steered, *output[1:])
            if isinstance(output, list):
                return [steered, *output[1:]]
            return steered
        return hook

    def _restore(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for name, previous in self._saved.items():
            if previous is _MISSING:
                self.model.__dict__.pop(name, None)
            else:
                setattr(self.model, name, previous)
        self._saved.clear()
        if self.model.__dict__.get(_OWNER) is self:
            self.model.__dict__.pop(_OWNER, None)
        self._prefix = None

    def __enter__(self):
        if self._entered or self.model.__dict__.get(_OWNER) is not None:
            raise RuntimeError('Source intervention contexts are single-use and cannot be nested')
        if self.model.training:
            raise RuntimeError('Source-only steering requires the frozen model in eval mode')
        if any(self._modules[layer][1]._forward_hooks for layer in self.layer_indices):
            raise RuntimeError('Selected QKV modules already have forward hooks')
        self._entered = True
        self.model.__dict__[_OWNER] = self
        try:
            original_prepare = self.model.prepare_inputs_for_generation
            original_forward = self.model.forward
            prepare_signature = inspect.signature(original_prepare)
            forward_signature = inspect.signature(original_forward)
        except BaseException:
            self._restore()
            raise
        @wraps(original_prepare)
        def prepare(*args, **kwargs):
            return self._prepared(original_prepare, prepare_signature, args, kwargs)
        @wraps(original_forward)
        def forward(*args, **kwargs):
            return self._run_forward(original_forward, forward_signature, args, kwargs)
        try:
            for name, replacement in [('prepare_inputs_for_generation', prepare), ('forward', forward)]:
                self._saved[name] = self.model.__dict__.get(name, _MISSING)
                setattr(self.model, name, replacement)
            for layer in self.layer_indices:
                self._handles.append(self._modules[layer][1].register_forward_hook(self._hook_for(layer)))
        except BaseException:
            self._restore()
            raise
        return self

    def assert_complete(self):
        if self._error is not None or not self._entered or self.prefill_forwards != 1:
            raise RuntimeError('Source intervention did not complete exactly one clean prefill')
        if self._pending is not None or self._forward is not None:
            raise RuntimeError('Unconsumed or unfinished native generation forward')
        if any(count != 1 for count in self.prefill_hook_calls.values()):
            raise RuntimeError('Each selected layer needs exactly one prefill observation')
        expected = 0 if self.scale == 0 else 1
        if any(count != expected for count in self.source_injection_calls.values()):
            raise RuntimeError('Incorrect number of direct source interventions')
        if any(count != self.decode_forwards for count in self.decode_noop_calls.values()):
            raise RuntimeError('Every cached continuation must be an exact no-op at every selected layer')
        if len(self.cache_trace) != 2 * self.decode_forwards:
            raise RuntimeError('Missing frozen-prefix cache verification')

    def audit(self, *, require_complete=True):
        try:
            self.assert_complete()
            complete = True
        except RuntimeError:
            if require_complete:
                raise
            complete = False
        return {'schema': 'source_audio_prefill_kv_v1', 'complete': complete, 'error': self._error,
                'layout': self.layout, 'scale': self.scale, 'layer_indices': list(self.layer_indices),
                'prompt_token_count': len(self.prompt_ids), 'source_token_count': len(self.audio_ids),
                'source_mask_positions': list(self.source_mask_positions),
                'forward_calls': self.forward_calls, 'prefill_forwards': self.prefill_forwards,
                'decode_forwards': self.decode_forwards,
                'prefill_hook_calls': {str(k): v for k, v in self.prefill_hook_calls.items()},
                'source_injection_calls': {str(k): v for k, v in self.source_injection_calls.items()},
                'decode_noop_calls': {str(k): v for k, v in self.decode_noop_calls.items()},
                'q_unchanged': all(row['q_unchanged'] for row in self.trace),
                'non_audio_positions_unchanged': all(row['non_audio_positions_unchanged'] for row in self.trace),
                'decode_outputs_identical': all(row['decode_output_identity'] for row in self.trace if row['phase'] == 'decode'),
                'zero_strength_exact_noop': all(row['output_identity'] for row in self.trace) if self.scale == 0 else None,
                'cache_prefix_checks': len(self.cache_trace), 'cache_trace': deepcopy(self.cache_trace),
                'cache_prefix_scope': 'Entire original prefill prefix at selected layers; read-only validation',
                'direct_change_scope': 'Prefill source audio code K/V only, before native RoPE/cache construction',
                'trace': deepcopy(self.trace)}

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc is not None:
                self._error = f'{exc_type.__name__}: {exc}'
            else:
                try:
                    self.assert_complete()
                except BaseException as error:
                    self._error = f'{type(error).__name__}: {error}'
                    raise
        finally:
            self._restore()
            self._closed = True
        return False

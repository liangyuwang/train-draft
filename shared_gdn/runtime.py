"""Full-context execution and actual bounded-region backward recomputation.

No GDN state or short-convolution history resets at execution cuts. Different
chunks carry true state; this is NOT independent zero-communication CP.
Checkpoints contain numeric values only, never forward AD graphs. Backward
reconstructs one loop and one sequence chunk at a time, including state VJPs.
The single shared parameter-gradient accumulator may simulate FP32/BF16
rounding. Other math uses Python doubles: this is not a low-precision kernel.
Disk checkpoints model a storage boundary, not GPU HBM or asynchronous DMA.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields
import hashlib
import math
from pathlib import Path
import pickle
import shutil
import struct
import tempfile

from .autodiff import Value, backward, value, as_leaves, parameter_leaves
from .core import (LayerState, copy_state, numeric_state, new_layer_state,
                   state_scalar_count, validate_state, step, forward_layer)


@dataclass
class Cache:
    position: int
    layers: list


@dataclass
class ForwardResult:
    outputs: list
    cache: Cache
    stats: dict


@dataclass
class GradientResult:
    outputs: list
    dx: list
    dparams: dict
    dinitial: list
    stats: dict


def _map(tree, fn):
    if isinstance(tree, LayerState):
        return LayerState(*[_map(getattr(tree, f.name), fn) for f in fields(tree)])
    if isinstance(tree, list):
        return [_map(x, fn) for x in tree]
    if isinstance(tree, tuple):
        return tuple(_map(x, fn) for x in tree)
    if isinstance(tree, dict):
        return {key: _map(x, fn) for key, x in tree.items()}
    return fn(tree)


def _flat(tree):
    if isinstance(tree, LayerState):
        return [v for f in fields(tree) for v in _flat(getattr(tree, f.name))]
    if isinstance(tree, dict):
        return [v for x in tree.values() for v in _flat(x)]
    if isinstance(tree, (tuple, list)):
        return [v for x in tree for v in _flat(x)]
    return [tree]


def _same_shape(a, b):
    if isinstance(a, LayerState):
        return isinstance(b, LayerState) and all(
            _same_shape(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(
            _same_shape(x, y) for x, y in zip(a, b))
    return not isinstance(b, (list, tuple, LayerState))


def _positive_int(number, name):
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise ValueError(name+' must be a positive integer')


def _rows(rows, cfg):
    result = [list(row) for row in rows]
    if any(len(row) != cfg.dim for row in result):
        raise ValueError('input width does not match config.dim')
    if any(not math.isfinite(value(x)) for row in result for x in row):
        raise ValueError('inputs must be finite')
    return result


def new_cache(cfg):
    return Cache(0, [new_layer_state(cfg) for _ in range(cfg.loops)])


def copy_cache(cache, cfg):
    if not isinstance(cache, Cache) or len(cache.layers) != cfg.loops:
        raise ValueError('cache must have one independent state per loop')
    if isinstance(cache.position, bool) or not isinstance(cache.position, int) or cache.position < 0:
        raise ValueError('cache position must be a nonnegative integer')
    for state in cache.layers:
        validate_state(state, cfg)
    return Cache(cache.position, [copy_state(s) for s in cache.layers])


def cache_scalar_count(cache):
    return sum(state_scalar_count(s) for s in cache.layers)


def _cuts(length, chunk_size, cuts=None):
    _positive_int(chunk_size, 'chunk_size')
    result = list(cuts) if cuts is not None else list(range(0, length, chunk_size))+[length]
    if (not result or result[0] != 0 or result[-1] != length or
            any(isinstance(x, bool) or not isinstance(x, int) for x in result) or
            any(a >= b for a, b in zip(result, result[1:]))):
        raise ValueError('cuts must strictly increase from zero to input length')
    return result


def full_prefill(inputs, params, cfg, cache=None):
    """Reference order: a complete sequence pass for each logical loop."""
    current = _rows(inputs, cfg)
    result_cache = copy_cache(cache, cfg) if cache is not None else new_cache(cfg)
    length, start = len(current), result_cache.position
    for loop in range(cfg.loops):
        current, result_cache.layers[loop] = forward_layer(
            current, params, cfg, result_cache.layers[loop], start)
    result_cache.position += length
    return ForwardResult(current, result_cache,
                         dict(layer_tokens=length*cfg.loops, weight_sets=1,
                              cache_scalars=cache_scalar_count(result_cache)))


def chunked_prefill(inputs, params, cfg, chunk_size=7, cuts=None, cache=None):
    """Chunk-major, loop-inner; true state crosses every execution cut."""
    rows = _rows(inputs, cfg)
    boundaries = _cuts(len(rows), chunk_size, cuts)
    result_cache = copy_cache(cache, cfg) if cache is not None else new_cache(cfg)
    outputs, start = [], result_cache.position
    for a, b in zip(boundaries, boundaries[1:]):
        hidden = rows[a:b]
        for loop in range(cfg.loops):
            hidden, result_cache.layers[loop] = forward_layer(
                hidden, params, cfg, result_cache.layers[loop], start+a)
        outputs.extend(hidden)
    result_cache.position += len(rows)
    return ForwardResult(outputs, result_cache,
                         dict(layer_tokens=len(rows)*cfg.loops, weight_sets=1,
                              chunks=len(boundaries)-1,
                              peak_active_hidden_rows=2*max(
                                  (b-a for a, b in zip(boundaries, boundaries[1:])), default=0),
                              cache_scalars=cache_scalar_count(result_cache)))


def decode_step(token, cache, params, cfg):
    """Mutates this request's cache. No per-token KV history is retained."""
    if len(cache.layers) != cfg.loops:
        raise ValueError('cache has the wrong loop count')
    hidden = list(token)
    for loop in range(cfg.loops):
        hidden = step(hidden, cache.layers[loop], params, cfg, cache.position)
    cache.position += 1
    return hidden


def decode(inputs, params, cfg, cache=None):
    result_cache = copy_cache(cache, cfg) if cache is not None else new_cache(cfg)
    outputs = [decode_step(row, result_cache, params, cfg) for row in _rows(inputs, cfg)]
    return ForwardResult(outputs, result_cache,
                         dict(layer_tokens=len(outputs)*cfg.loops, weight_sets=1,
                              cache_scalars=cache_scalar_count(result_cache)))


def prefill_stream(chunks, params, cfg, cache=None):
    """Yield each output chunk; only current chunk plus recurrent caches needed."""
    current_cache = copy_cache(cache, cfg) if cache is not None else new_cache(cfg)
    for chunk in chunks:
        result = chunked_prefill(chunk, params, cfg, cache=current_cache)
        current_cache = result.cache
        yield result


class MemoryCheckpointStore:
    """Numeric backing storage, separate from the active recomputation graph."""
    def __init__(self):
        self._data, self._counts = {}, {}
        self.written_scalars = self.read_scalars = self.live_scalars = self.peak_live_scalars = 0
        self.closed = False

    def put(self, key, data):
        if self.closed:
            raise RuntimeError('checkpoint store is closed')
        numeric = _map(data, value)
        count = len(_flat(numeric))
        self.live_scalars += count-self._counts.get(key, 0)
        self._counts[key] = count
        self.written_scalars += count
        self.peak_live_scalars = max(self.peak_live_scalars, self.live_scalars)
        self._write(key, numeric)

    def _write(self, key, data):
        self._data[key] = data

    def _read(self, key):
        return copy.deepcopy(self._data[key])

    def get(self, key):
        if self.closed:
            raise RuntimeError('checkpoint store is closed')
        self.read_scalars += self._counts[key]
        return self._read(key)

    def delete(self, key):
        self.live_scalars -= self._counts.pop(key)
        del self._data[key]

    def close(self):
        self._data.clear()
        self._counts.clear()
        self.live_scalars = 0
        self.closed = True


class DirectoryCheckpointStore(MemoryCheckpointStore):
    """Write numeric checkpoints to an owned temporary subdirectory.

    Only files generated by this process are deserialized. This is NOT a
    general pickle loader. close() deletes only this owned subdirectory.
    """
    def __init__(self, directory):
        super().__init__()
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix='gdn-checkpoints-', dir=str(directory)))
        self.written_file_bytes = self.read_file_bytes = 0

    def _path(self, key):
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        return self.directory/(digest+'.pkl')

    def _write(self, key, data):
        blob = pickle.dumps(data, protocol=4)
        self._path(key).write_bytes(blob)
        self.written_file_bytes += len(blob)

    def _read(self, key):
        blob = self._path(key).read_bytes()
        self.read_file_bytes += len(blob)
        return pickle.loads(blob)

    def delete(self, key):
        self.live_scalars -= self._counts.pop(key)
        self._path(key).unlink()

    def close(self):
        if not self.closed:
            shutil.rmtree(self.directory)
        super().close()


def _fingerprint(params):
    digest = hashlib.sha256()
    for name in sorted(params):
        digest.update(name.encode())
        digest.update(struct.pack('!Q', len(params[name])))
        for x in params[name]:
            digest.update(struct.pack('!d', value(x)))
    return digest.hexdigest()


@dataclass
class TrainingTape:
    outputs: list
    final_cache: Cache
    stats: dict
    store: object
    params: dict
    cfg: object
    cuts: list
    initial_cache: Cache
    checkpoint_state_stride: int
    parameter_fingerprint: str

    def close(self):
        self.store.close()


def train_forward(inputs, params, cfg, chunk_size=7, checkpoint_state_stride=1,
                  store=None, cache=None, cuts=None):
    """Chunk-major forward: save boundaries while reusing the current hidden.

    All loop caches remain live so each chunk can traverse the entire shared
    block stack before the next chunk arrives. Stores are synchronous in this
    CPU reference; there is no claim of asynchronous device offload.
    """
    _positive_int(checkpoint_state_stride, 'checkpoint_state_stride')
    if any(isinstance(x, Value) for row in params.values() for x in row):
        raise ValueError('train_forward requires numeric parameters, not AD Values')
    rows = _map(_rows(inputs, cfg), value)
    boundaries = _cuts(len(rows), chunk_size, cuts)
    backing = MemoryCheckpointStore() if store is None else store
    if backing.closed or backing.live_scalars:
        raise ValueError('training requires a fresh, empty checkpoint store')
    initial = copy_cache(cache, cfg) if cache is not None else new_cache(cfg)
    initial = Cache(initial.position, [numeric_state(s) for s in initial.layers])
    final = copy_cache(initial, cfg)
    state_checkpoints = 0
    for j, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        hidden = rows[a:b]
        backing.put(('hidden', 0, j), hidden)
        for loop in range(cfg.loops):
            if j % checkpoint_state_stride == 0:
                backing.put(('state', loop, j), final.layers[loop])
                state_checkpoints += 1
            hidden, final.layers[loop] = forward_layer(
                hidden, params, cfg, final.layers[loop], initial.position+a)
            backing.put(('hidden', loop+1, j), hidden)
    final.position += len(rows)
    outputs = [row for j in range(len(boundaries)-1)
               for row in backing.get(('hidden', cfg.loops, j))]
    stats = dict(weight_sets=1, forward_layer_tokens=len(rows)*cfg.loops,
                 forward_schedule='chunk_major_loop_inner',
                 forward_boundary_reads_for_compute=0,
                 all_loop_cache_scalars=cache_scalar_count(final),
                 saved_boundary_scalars=(cfg.loops+1)*len(rows)*cfg.dim,
                 state_checkpoints=state_checkpoints,
                 saved_state_scalars=backing.live_scalars-(cfg.loops+1)*len(rows)*cfg.dim,
                 checkpoint_store_live_scalars=backing.live_scalars,
                 checkpoint_store_written_scalars=backing.written_scalars,
                 checkpoint_store_read_scalars=backing.read_scalars,
                 forward_ad_graph_nodes=0,
                 parameter_scalars=sum(map(len, params.values())),
                 chunks=len(boundaries)-1)
    return TrainingTape(outputs, final, stats, backing, params, cfg, boundaries,
                        initial, checkpoint_state_stride, _fingerprint(params))


def quantize(number, dtype):
    """Round scalar storage, with nearest-even BF16 through an FP32 value."""
    dtype = {'fp32': 'float32', 'bf16': 'bfloat16', 'fp64': 'float64'}.get(dtype, dtype)
    number = float(number)
    if dtype == 'float64':
        return number
    if dtype not in ('float32', 'bfloat16'):
        raise ValueError('grad_storage must be float64, float32, or bfloat16')
    try:
        blob = struct.pack('!f', number)
    except OverflowError:
        blob = struct.pack('!f', math.copysign(math.inf, number))
    if dtype == 'float32':
        return struct.unpack('!f', blob)[0]
    bits = struct.unpack('!I', blob)[0]
    if (bits & 0x7f800000) != 0x7f800000:
        bits = (bits+0x7fff+((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('!f', struct.pack('!I', bits))[0]


def _gradient_add(total, contribution, storage):
    if storage in ('float64', 'fp64'):
        return total+contribution
    # Model a FP32 add into a BF16/FP32 stored running total. All upstream
    # differentiation is still in double precision, not BF16 training math.
    partial = quantize(contribution, 'float32')
    return quantize(quantize(total+partial, 'float32'), storage)


def _cotangents(outputs, final_cache, dy, final_state_grads):
    hidden = _map(outputs, value) if dy is None else _map(dy, value)
    if not _same_shape(outputs, hidden):
        raise ValueError('dy must have the same shape as outputs')
    states = (_map(final_cache.layers, lambda _: 0.0) if final_state_grads is None
              else _map(final_state_grads, value))
    if not _same_shape(final_cache.layers, states):
        raise ValueError('final_state_grads must match all final recurrent/conv cache fields')
    return hidden, states


def _state_grad(state):
    return _map(state, lambda x: x.grad if isinstance(x, Value) else 0.0)


def backward_checkpointed(tape, dy=None, final_state_grads=None, grad_storage='float64'):
    """Exact double VJP, or explicit low-precision running parameter-grad storage.

    Sparse state checkpoints are reconstructed by a numeric prefix replay.
    The backward graph spans ONE loop and ONE chunk only. State and conv
    adjoints pass backwards across cuts; no detach/truncated BPTT is used.
    """
    quantize(0.0, grad_storage)
    if _fingerprint(tape.params) != tape.parameter_fingerprint:
        raise ValueError('parameters changed after forward; checkpoint replay would be incorrect')
    if tape.store.closed:
        raise RuntimeError('training tape is closed')
    cfg, params, store = tape.cfg, tape.params, tape.store
    dy, final_grads = _cotangents(tape.outputs, tape.final_cache, dy, final_state_grads)
    boundaries, chunks = tape.cuts, len(tape.cuts)-1
    for j, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        store.put(('gradient', cfg.loops, j), dy[a:b])
    accumulator = {name: [0.0]*len(row) for name, row in params.items()}
    dinitial = [None]*cfg.loops
    stats = dict(tape.stats, recomputed_layer_tokens=0, replayed_prefix_tokens=0,
                 peak_ad_layer_tokens=0, peak_ad_graph_nodes=0,
                 parameter_gradient_accumulator_scalars=sum(map(len, params.values())),
                 parameter_gradient_accumulator_count=1, grad_storage=grad_storage)
    for loop in reversed(range(cfg.loops)):
        state_adjoint = final_grads[loop]
        for j in reversed(range(chunks)):
            a, b = boundaries[j:j+2]
            checkpoint = (j//tape.checkpoint_state_stride)*tape.checkpoint_state_stride
            initial = store.get(('state', loop, checkpoint))
            for earlier in range(checkpoint, j):
                replay = store.get(('hidden', loop, earlier))
                _, initial = forward_layer(replay, params, cfg, initial,
                                           tape.initial_cache.position+boundaries[earlier])
                stats['replayed_prefix_tokens'] += len(replay)
            x = as_leaves(store.get(('hidden', loop, j)))
            p = parameter_leaves(params)
            initial_leaves = _map(initial, lambda v: Value(value(v)))
            y, final = forward_layer(x, p, cfg, initial_leaves, tape.initial_cache.position+a)
            local_dy = store.get(('gradient', loop+1, j))
            nodes = backward([y, _flat(final)], [local_dy, _flat(state_adjoint)])
            state_adjoint = _state_grad(initial_leaves)
            store.put(('gradient', loop, j), [[leaf.grad for leaf in row] for row in x])
            store.delete(('gradient', loop+1, j))
            for name, row in p.items():
                for index, leaf in enumerate(row):
                    accumulator[name][index] = _gradient_add(
                        accumulator[name][index], leaf.grad, grad_storage)
            stats['recomputed_layer_tokens'] += b-a
            stats['peak_ad_layer_tokens'] = max(stats['peak_ad_layer_tokens'], b-a)
            stats['peak_ad_graph_nodes'] = max(stats['peak_ad_graph_nodes'], nodes)
            # Release this graph before rebuilding the next chunk.
            del y, final, x, p, initial_leaves
        dinitial[loop] = state_adjoint
    dx = [row for j in range(chunks) for row in store.get(('gradient', 0, j))]
    for j in range(chunks):
        store.delete(('gradient', 0, j))
    stats.update(checkpoint_store_written_scalars=store.written_scalars,
                 checkpoint_store_read_scalars=store.read_scalars,
                 checkpoint_store_peak_live_scalars=store.peak_live_scalars,
                 peak_active_state_scalars=max((state_scalar_count(s) for s in tape.final_cache.layers), default=0))
    return GradientResult(tape.outputs, dx, accumulator, dinitial, stats)


def reference_gradients(inputs, params, cfg, dy=None, cache=None, final_state_grads=None):
    """Independent whole-sequence, whole-depth AD graph; tiny tests only."""
    x, p = as_leaves(_rows(inputs, cfg)), parameter_leaves(params)
    original = copy_cache(cache, cfg) if cache is not None else new_cache(cfg)
    initial_leaves = _map(original.layers, lambda v: Value(value(v)))
    result = full_prefill(x, p, cfg, Cache(original.position, initial_leaves))
    dy, state_grads = _cotangents(result.outputs, result.cache, dy, final_state_grads)
    nodes = backward([result.outputs, _flat(result.cache.layers)], [dy, _flat(state_grads)])
    return GradientResult(_map(result.outputs, value), [[leaf.grad for leaf in row] for row in x],
                          {name: [leaf.grad for leaf in row] for name, row in p.items()},
                          _state_grad(initial_leaves), dict(ad_graph_nodes=nodes, weight_sets=1))

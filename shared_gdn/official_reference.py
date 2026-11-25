"""Independent mathematical reference for the pinned NVlabs GatedDeltaNet.

This module intentionally imports no implementation from core.py or runtime.py.
It projects a whole sequence, applies chronological Conv1d kernels, and uses a
value-major state with decay-before-delta updates. Its input parameter tree has
the official module's state_dict names and shapes. Only scalar AD primitives
are shared, so VJPs can be compared without installing PyTorch.

This is a double-precision mathematical port, not execution of PyTorch/FLA
kernels. The frozen numeric fixture supplies another equation check; its source
provenance is recorded in upstream/manifest.json. Original source is not vendored.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass

from .autodiff import Value, backward, exp, sigmoid, softplus, value


L2_EPSILON = 1e-6


@dataclass
class ReferenceState:
    state: list
    conv_q: list
    conv_k: list
    conv_v: list


@dataclass
class ReferenceCache:
    position: int
    layers: list


@dataclass
class ReferenceResult:
    outputs: list
    cache: ReferenceCache
    stats: dict


@dataclass
class ReferenceGradient:
    outputs: list
    dx: list
    dparams: dict
    dinitial: list
    stats: dict


def tree_map(tree, fn):
    if is_dataclass(tree):
        return type(tree)(**{f.name: tree_map(getattr(tree, f.name), fn) for f in fields(tree)})
    if isinstance(tree, list):
        return [tree_map(item, fn) for item in tree]
    if isinstance(tree, tuple):
        return tuple(tree_map(item, fn) for item in tree)
    if isinstance(tree, dict):
        return {key: tree_map(item, fn) for key, item in tree.items()}
    return fn(tree)


def flatten(tree):
    if is_dataclass(tree):
        return [x for f in fields(tree) for x in flatten(getattr(tree, f.name))]
    if isinstance(tree, dict):
        return [x for key in sorted(tree) for x in flatten(tree[key])]
    if isinstance(tree, (tuple, list)):
        return [x for item in tree for x in flatten(item)]
    return [tree]


def official_state_dict(params, cfg):
    """Map identical scalar parameters to canonical NVlabs names/shapes.

    norm_1 is outside GatedDeltaNet and belongs to its attention residual
    wrapper. Convolution weights are already stored oldest-to-current, as in
    PyTorch Conv1d. This does not synthesize/reinitialize missing parameters.
    """
    expected = {'in_norm', 'out_norm', 'q', 'k', 'v', 'gate', 'out', 'dt_proj',
                'dt_bias', 'A_log', 'D', 'beta', 'beta_bias', 'conv_q', 'conv_k', 'conv_v'}
    if set(params) != expected:
        raise ValueError('parameter keys must match the official default GDN schema')
    result = {}
    matrix_shapes = dict(q=(cfg.heads*cfg.key_dim, cfg.dim),
                         k=(cfg.heads*cfg.key_dim, cfg.dim),
                         v=(cfg.heads*cfg.value_dim, cfg.dim),
                         gate=(cfg.heads*cfg.value_dim, cfg.dim),
                         out=(cfg.dim, cfg.heads*cfg.value_dim),
                         dt_proj=(cfg.heads, cfg.dim), beta=(cfg.heads, cfg.dim))
    official_names = dict(q='q_proj', k='k_proj', v='v_proj', gate='g_proj',
                          out='o_proj', dt_proj='gk_proj', beta='b_proj')
    for name, (height, width) in matrix_shapes.items():
        if len(params[name]) != height*width:
            raise ValueError('wrong matrix size for '+name)
        result['attn.'+official_names[name]+'.weight'] = [
            list(params[name][row*width:(row+1)*width]) for row in range(height)]
    for name, official_name, length in (
            ('in_norm', 'norm_1.weight', cfg.dim),
            ('out_norm', 'attn.g_norm_swish_gate.weight', cfg.value_dim),
            ('beta_bias', 'attn.b_proj.bias', cfg.heads),
            ('dt_bias', 'attn.dt_bias', cfg.heads),
            ('A_log', 'attn.A_log', cfg.heads),
            ('D', 'attn.D', cfg.heads)):
        if len(params[name]) != length:
            raise ValueError('wrong vector size for '+name)
        result[official_name] = list(params[name])
    for name, width in (('q', cfg.heads*cfg.key_dim), ('k', cfg.heads*cfg.key_dim),
                        ('v', cfg.heads*cfg.value_dim)):
        kernel = params['conv_'+name]
        if len(kernel) != width*cfg.conv_size:
            raise ValueError('wrong convolution size for '+name)
        result['attn.'+name+'_conv1d.weight'] = [
            [list(kernel[c*cfg.conv_size:(c+1)*cfg.conv_size])] for c in range(width)]
    return result


to_official_state_dict = official_state_dict


def from_official_state_dict(weights, cfg):
    """Strict reverse mapping; missing, extra and wrongly shaped tensors fail."""
    sizes = dict(in_norm=cfg.dim, out_norm=cfg.value_dim,
                 q=cfg.heads*cfg.key_dim*cfg.dim, k=cfg.heads*cfg.key_dim*cfg.dim,
                 v=cfg.heads*cfg.value_dim*cfg.dim, gate=cfg.heads*cfg.value_dim*cfg.dim,
                 out=cfg.dim*cfg.heads*cfg.value_dim, dt_proj=cfg.heads*cfg.dim,
                 beta=cfg.heads*cfg.dim, beta_bias=cfg.heads, dt_bias=cfg.heads,
                 A_log=cfg.heads, D=cfg.heads,
                 conv_q=cfg.heads*cfg.key_dim*cfg.conv_size,
                 conv_k=cfg.heads*cfg.key_dim*cfg.conv_size,
                 conv_v=cfg.heads*cfg.value_dim*cfg.conv_size)
    # Identifiers let the same independently checked layout describe both maps.
    indexed = {name: [(name, index) for index in range(count)] for name, count in sizes.items()}
    layout = official_state_dict(indexed, cfg)
    if set(weights) != set(layout):
        raise ValueError('state_dict keys must exactly match the official attention sublayer')
    output = {name: [None]*count for name, count in sizes.items()}

    def assign(template, actual):
        if isinstance(template, list):
            if not isinstance(actual, (list, tuple)) or len(actual) != len(template):
                raise ValueError('official state_dict tensor shape mismatch')
            for a, b in zip(template, actual):
                assign(a, b)
        else:
            if isinstance(actual, (list, tuple, dict)):
                raise ValueError('official state_dict tensor rank mismatch')
            name, index = template
            output[name][index] = actual

    for name in layout:
        assign(layout[name], weights[name])
    return output


def _linear(rows, matrix, bias=None):
    return [[sum(row[i]*weight[i] for i in range(len(row)))
             +(bias[j] if bias is not None else 0.0)
             for j, weight in enumerate(matrix)] for row in rows]


def _rms(row, gains, eps):
    denom = (sum(v*v for v in row)/len(row)+eps)**0.5
    return [v/denom*g for v, g in zip(row, gains)]


def _silu(v):
    return v*sigmoid(v)


def _softplus(v):
    # torch.nn.functional.softplus uses beta=1 and threshold=20 by default.
    return v if value(v) > 20.0 else softplus(v)


def _convolution(projected, history, weights, width):
    kernel_size = len(weights[0][0])
    all_inputs = [list(row) for row in history]+projected
    output = []
    for token in range(len(history), len(all_inputs)):
        row = []
        for channel in range(width):
            result = 0.0
            for tap in range(kernel_size):
                position = token-kernel_size+1+tap
                if position >= 0:
                    result += all_inputs[position][channel]*weights[channel][0][tap]
            row.append(_silu(result))
        output.append(row)
    new_history = all_inputs[-(kernel_size-1):] if kernel_size > 1 else []
    return output, [list(row) for row in new_history]


def _empty_state(cfg):
    return ReferenceState([[[0.0 for _ in range(cfg.value_dim)]
                            for _ in range(cfg.key_dim)] for _ in range(cfg.heads)], [], [], [])


def _state_copy(state):
    return ReferenceState(*[tree_map(getattr(state, name), lambda x: x)
                            for name in ('state', 'conv_q', 'conv_k', 'conv_v')])


def layer(inputs, weights, cfg, initial=None):
    """Official attention sublayer with its pre-RMSNorm and ordinary residual.

    Feature/control computation is sequence-wide; recurrence uses a transposed
    state and a separate decay followed by prediction, unlike core.step().
    """
    current = _empty_state(cfg) if initial is None else _state_copy(initial)
    normalized = [_rms(row, weights['norm_1.weight'], cfg.norm_epsilon) for row in inputs]
    q_width, v_width = cfg.heads*cfg.key_dim, cfg.heads*cfg.value_dim
    q, current.conv_q = _convolution(
        _linear(normalized, weights['attn.q_proj.weight']), current.conv_q,
        weights['attn.q_conv1d.weight'], q_width)
    k, current.conv_k = _convolution(
        _linear(normalized, weights['attn.k_proj.weight']), current.conv_k,
        weights['attn.k_conv1d.weight'], q_width)
    v, current.conv_v = _convolution(
        _linear(normalized, weights['attn.v_proj.weight']), current.conv_v,
        weights['attn.v_conv1d.weight'], v_width)
    beta = _linear(normalized, weights['attn.b_proj.weight'], weights['attn.b_proj.bias'])
    decay = _linear(normalized, weights['attn.gk_proj.weight'])
    gate = _linear(normalized, weights['attn.g_proj.weight'])
    # FLA's L2 normalization has an independent epsilon, not RMSNorm's epsilon.
    l2_epsilon = L2_EPSILON
    transposed = [[[current.state[h][i][j] for i in range(cfg.key_dim)]
                   for j in range(cfg.value_dim)] for h in range(cfg.heads)]
    mixed = []
    for token in range(len(inputs)):
        row = []
        for head in range(cfg.heads):
            qh = q[token][head*cfg.key_dim:(head+1)*cfg.key_dim]
            kh = k[token][head*cfg.key_dim:(head+1)*cfg.key_dim]
            qden = (sum(z*z for z in qh)+l2_epsilon)**0.5
            kden = (sum(z*z for z in kh)+l2_epsilon)**0.5
            query = [z/qden/(cfg.key_dim**0.5) for z in qh]
            key = [z/kden for z in kh]
            alpha = exp(-exp(weights['attn.A_log'][head])*
                        _softplus(decay[token][head]+weights['attn.dt_bias'][head]))
            write = sigmoid(beta[token][head])
            decayed = [[alpha*z for z in channel] for channel in transposed[head]]
            correction = [(v[token][head*cfg.value_dim+j]
                           -sum(decayed[j][i]*key[i] for i in range(cfg.key_dim)))*write
                          for j in range(cfg.value_dim)]
            transposed[head] = [[decayed[j][i]+correction[j]*key[i]
                                 for i in range(cfg.key_dim)] for j in range(cfg.value_dim)]
            readout = [sum(query[i]*transposed[head][j][i] for i in range(cfg.key_dim))
                       for j in range(cfg.value_dim)]
            normed = _rms(readout, weights['attn.g_norm_swish_gate.weight'], cfg.norm_epsilon)
            row.extend(z*_silu(gate[token][head*cfg.value_dim+j]) for j, z in enumerate(normed))
        mixed.append(row)
    projected = _linear(mixed, weights['attn.o_proj.weight'])
    outputs = [[a+b for a, b in zip(row, branch)] for row, branch in zip(inputs, projected)]
    current.state = [[[transposed[h][j][i] for j in range(cfg.value_dim)]
                      for i in range(cfg.key_dim)] for h in range(cfg.heads)]
    return outputs, current


def forward(inputs, params, cfg, cache=None):
    weights = official_state_dict(params, cfg)
    initial = (ReferenceCache(0, [_empty_state(cfg) for _ in range(cfg.loops)])
               if cache is None else ReferenceCache(cache.position, [_state_copy(s) for s in cache.layers]))
    current = [list(row) for row in inputs]
    for loop in range(cfg.loops):
        current, initial.layers[loop] = layer(current, weights, cfg, initial.layers[loop])
    initial.position += len(inputs)
    return ReferenceResult(current, initial, dict(reference='independent NVlabs mathematical port'))


def gradients(inputs, params, cfg, dy, cache=None, final_state_grads=None):
    x = [[Value(value(v)) for v in row] for row in inputs]
    p = {name: [Value(value(v)) for v in row] for name, row in params.items()}
    initial = (ReferenceCache(0, [_empty_state(cfg) for _ in range(cfg.loops)])
               if cache is None else ReferenceCache(cache.position, [_state_copy(s) for s in cache.layers]))
    initial.layers = tree_map(initial.layers, lambda v: Value(value(v)))
    result = forward(x, p, cfg, initial)
    seeds = (tree_map(result.cache.layers, lambda _: 0.0) if final_state_grads is None
             else final_state_grads)
    count = backward([result.outputs, flatten(result.cache.layers)], [dy, flatten(seeds)])
    grad = lambda v: v.grad if isinstance(v, Value) else 0.0
    return ReferenceGradient(tree_map(result.outputs, value), tree_map(x, grad),
                             tree_map(p, grad), tree_map(initial.layers, grad),
                             dict(reference='independent NVlabs mathematical port', ad_graph_nodes=count))

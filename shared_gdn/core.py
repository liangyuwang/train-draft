"""NVlabs GDN attention branch with pre-RMSNorm and an unscaled residual.

There are no physical-chunk or logical-window resets. The caller owns one
LayerState per logical loop. The same parameter dictionary may be used for
every loop. All routines support Python floats and the small local AD engine.
Matches the official default mathematical path: L2 Q/K, Mamba decay,
SiLU shortconv/output gate, no input gate or Mamba D*v skip. See upstream/
and official_reference.py for the pinned source contract and comparisons.
Shared loops are an execution wrapper, not a modified token-mixing rule.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .autodiff import exp, sigmoid, silu, softplus, value


QK_NORM_EPSILON = 1e-6  # FLA l2_norm default, independent of RMSNorm epsilon.


@dataclass(frozen=True)
class Config:
    dim: int = 8
    heads: int = 2
    key_dim: int = 3
    value_dim: int = 6
    loops: int = 3
    conv_size: int = 4
    norm_epsilon: float = 1e-5

    def __post_init__(self):
        for name in ('dim', 'heads', 'key_dim', 'value_dim', 'loops', 'conv_size'):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError(name+' must be a positive integer')
        if not math.isfinite(self.norm_epsilon) or self.norm_epsilon <= 0:
            raise ValueError('norm_epsilon must be finite and positive')


@dataclass
class LayerState:
    state: list
    conv_q: list
    conv_k: list
    conv_v: list


def new_layer_state(cfg):
    return LayerState([[[0.0]*cfg.value_dim for _ in range(cfg.key_dim)]
                       for _ in range(cfg.heads)], [], [], [])


def copy_state(state):
    """Copy containers only; AD scalar nodes retain their identities."""
    return LayerState([[list(row) for row in head] for head in state.state],
                      [list(row) for row in state.conv_q],
                      [list(row) for row in state.conv_k],
                      [list(row) for row in state.conv_v])


def numeric_state(state):
    return LayerState([[[value(x) for x in row] for row in head] for head in state.state],
                      [[value(x) for x in row] for row in state.conv_q],
                      [[value(x) for x in row] for row in state.conv_k],
                      [[value(x) for x in row] for row in state.conv_v])


def state_scalar_count(state):
    return (sum(len(row) for head in state.state for row in head) +
            sum(len(row) for history in (state.conv_q, state.conv_k, state.conv_v)
                for row in history))


def validate_state(state, cfg):
    if (not isinstance(state, LayerState) or len(state.state) != cfg.heads or
            any(len(head) != cfg.key_dim or any(len(row) != cfg.value_dim for row in head)
                for head in state.state)):
        raise ValueError('recurrent state shape does not match configuration')
    for history, width in ((state.conv_q, cfg.heads*cfg.key_dim),
                           (state.conv_k, cfg.heads*cfg.key_dim),
                           (state.conv_v, cfg.heads*cfg.value_dim)):
        if len(history) > cfg.conv_size-1 or any(len(row) != width for row in history):
            raise ValueError('convolution cache shape does not match configuration')
    if not (len(state.conv_q) == len(state.conv_k) == len(state.conv_v)):
        raise ValueError('Q/K/V convolution histories must cover the same positions')


def make_parameters(cfg, seed=7):
    """Official standalone module initialization distributions, Python RNG.

    nn.Linear/Conv1d use Kaiming-uniform(a=sqrt(5)); this simplifies to
    uniform +/- 1/sqrt(fan_in). A and dt follow the official constructor.
    Seeds are not numerically interchangeable with PyTorch RNG seeds:
    equivalence tests transfer actual weights, never rely on seed matching.
    This is not the optional whole-language-model reinitialization policy.
    """
    rng = random.Random(seed)
    dk, dv = cfg.heads*cfg.key_dim, cfg.heads*cfg.value_dim

    def weight(input_dim, output_dim):
        bound = 1.0/math.sqrt(input_dim)
        return [rng.uniform(-bound, bound) for _ in range(input_dim*output_dim)]

    params = {
        'in_norm': [1.0]*cfg.dim,
        'out_norm': [1.0]*cfg.value_dim,
        'q': weight(cfg.dim, dk),
        'k': weight(cfg.dim, dk),
        'v': weight(cfg.dim, dv),
        'gate': weight(cfg.dim, dv),
        'out': weight(dv, cfg.dim),
        'dt_proj': weight(cfg.dim, cfg.heads),
        'beta': weight(cfg.dim, cfg.heads),
        'beta_bias': [rng.uniform(-1.0/math.sqrt(cfg.dim), 1.0/math.sqrt(cfg.dim))
                      for _ in range(cfg.heads)],
    }
    # D is registered upstream even when use_residual=False; preserve its
    # schema entry but do not introduce a D*v path into the default model.
    params['A_log'] = [math.log(max(rng.uniform(0.0, 16.0), 1e-38))
                       for _ in range(cfg.heads)]
    params['D'] = [1.0]*cfg.heads
    dt = [math.exp(rng.uniform(math.log(0.001), math.log(0.1))) for _ in range(cfg.heads)]
    params['dt_bias'] = [x+math.log(-math.expm1(-x)) for x in dt]
    for name, width in (('conv_q', dk), ('conv_k', dk), ('conv_v', dv)):
        bound = 1.0/math.sqrt(cfg.conv_size)
        params[name] = [rng.uniform(-bound, bound) for _ in range(width*cfg.conv_size)]
    return params


def dot(a, b):
    if len(a) != len(b):
        raise ValueError('dot operands must have equal length')
    return sum(x*y for x, y in zip(a, b))


def linear(x, weights, output_dim):
    width = len(x)
    if len(weights) != width*output_dim:
        raise ValueError('linear weight shape mismatch')
    return [dot(x, weights[j*width:(j+1)*width]) for j in range(output_dim)]


def rmsnorm(x, gain, epsilon):
    if len(x) != len(gain):
        raise ValueError('normalization gain shape mismatch')
    inverse = (dot(x, x)/len(x)+epsilon)**-0.5
    return [a*inverse*g for a, g in zip(x, gain)]


def l2norm(x, epsilon):
    inverse = (dot(x, x)+epsilon)**-0.5
    return [a*inverse for a in x]


def _convolve(raw, history, weights, cfg):
    if len(weights) != len(raw)*cfg.conv_size:
        raise ValueError('convolution weight shape mismatch')
    inputs = [raw]+list(reversed(history))
    # nn.Conv1d stores each channel's kernel from oldest tap to current tap.
    result = [silu(sum(row[channel]*weights[channel*cfg.conv_size+cfg.conv_size-1-lag]
                       for lag, row in enumerate(inputs)))
              for channel in range(len(raw))]
    if cfg.conv_size == 1:
        history[:] = []
    else:
        history.append(list(raw))
        if len(history) > cfg.conv_size-1:
            del history[:len(history)-(cfg.conv_size-1)]
    return result


def step(x, state, params, cfg, position):
    """Process one token; update caller-owned state without resetting at cuts."""
    if len(x) != cfg.dim:
        raise ValueError('input width does not match config.dim')
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError('position must be a nonnegative global token index')
    validate_state(state, cfg)
    normalized = rmsnorm(x, params['in_norm'], cfg.norm_epsilon)
    dk, dv = cfg.heads*cfg.key_dim, cfg.heads*cfg.value_dim
    q_all = _convolve(linear(normalized, params['q'], dk), state.conv_q, params['conv_q'], cfg)
    k_all = _convolve(linear(normalized, params['k'], dk), state.conv_k, params['conv_k'], cfg)
    v_all = _convolve(linear(normalized, params['v'], dv), state.conv_v, params['conv_v'], cfg)
    dt = linear(normalized, params['dt_proj'], cfg.heads)
    beta = linear(normalized, params['beta'], cfg.heads)
    if len(params['beta_bias']) != cfg.heads or len(params['D']) != cfg.heads:
        raise ValueError('head parameter shape mismatch')
    if len(params['A_log']) != cfg.heads or len(params['dt_bias']) != cfg.heads:
        raise ValueError('decay parameter shape mismatch')
    output = []
    for h in range(cfg.heads):
        q_start, v_start = h*cfg.key_dim, h*cfg.value_dim
        q = [x*(cfg.key_dim**-0.5) for x in
             l2norm(q_all[q_start:q_start+cfg.key_dim], QK_NORM_EPSILON)]
        k = l2norm(k_all[q_start:q_start+cfg.key_dim], QK_NORM_EPSILON)
        v = v_all[v_start:v_start+cfg.value_dim]
        decay = exp(-exp(params['A_log'][h])*softplus(dt[h]+params['dt_bias'][h]))
        write = sigmoid(beta[h]+params['beta_bias'][h])
        previous = state.state[h]
        prediction = [sum(k[i]*previous[i][j] for i in range(cfg.key_dim))
                      for j in range(cfg.value_dim)]
        updated = [[decay*previous[i][j]+write*k[i]*(v[j]-decay*prediction[j])
                    for j in range(cfg.value_dim)] for i in range(cfg.key_dim)]
        state.state[h] = updated
        readout = [sum(q[i]*updated[i][j] for i in range(cfg.key_dim))
                   for j in range(cfg.value_dim)]
        output.extend(rmsnorm(readout, params['out_norm'], cfg.norm_epsilon))
    gate = linear(normalized, params['gate'], dv)
    projected = linear([y*silu(g) for y, g in zip(output, gate)], params['out'], cfg.dim)
    return [a+b for a, b in zip(x, projected)]


def forward_layer(rows, params, cfg, initial=None, start_position=0):
    if isinstance(start_position, bool) or not isinstance(start_position, int) or start_position < 0:
        raise ValueError('start_position must be a nonnegative integer')
    current = new_layer_state(cfg) if initial is None else copy_state(initial)
    validate_state(current, cfg)
    output = [step(row, current, params, cfg, start_position+i) for i, row in enumerate(rows)]
    return output, current

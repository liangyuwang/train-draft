"""Small first-order scalar AD engine, using only the Python standard library.

This is a correctness tool. Scalar graphs are deliberately materialized during
one checkpoint recomputation and do not model the memory layout of GPU tensors.
"""
from __future__ import annotations

import math
from numbers import Real


class Value:
    __slots__ = ('value', 'grad', 'parents')

    def __init__(self, number, parents=()):
        self.value = float(number)
        self.grad = 0.0
        self.parents = tuple(parents)

    def __repr__(self):
        return 'Value(%r, grad=%r)' % (self.value, self.grad)

    def __float__(self):
        return self.value

    def __add__(self, other):
        if isinstance(other, Value):
            return Value(self.value+other.value, ((self, 1.0), (other, 1.0)))
        if isinstance(other, Real):
            return Value(self.value+other, ((self, 1.0),))
        return NotImplemented

    __radd__ = __add__

    def __neg__(self):
        return Value(-self.value, ((self, -1.0),))

    def __sub__(self, other):
        if isinstance(other, (Value, Real)):
            return self + (-other)
        return NotImplemented

    def __rsub__(self, other):
        if isinstance(other, (Value, Real)):
            return other + (-self)
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, Value):
            return Value(self.value*other.value,
                         ((self, other.value), (other, self.value)))
        if isinstance(other, Real):
            return Value(self.value*other, ((self, float(other)),))
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Value):
            return self * other**-1
        if isinstance(other, Real):
            return self * (1.0/other)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, (Value, Real)):
            return other * self**-1
        return NotImplemented

    def __pow__(self, exponent):
        if not isinstance(exponent, Real):
            return NotImplemented
        result = self.value**exponent
        derivative = 0.0 if exponent == 0 else exponent*self.value**(exponent-1)
        return Value(result, ((self, derivative),))

    def backward(self, gradient=1.0):
        return backward(self, gradient)


def value(x):
    return x.value if isinstance(x, Value) else float(x)


def exp(x):
    result = math.exp(value(x))
    return Value(result, ((x, result),)) if isinstance(x, Value) else result


def log(x):
    result = math.log(value(x))
    return Value(result, ((x, 1.0/value(x)),)) if isinstance(x, Value) else result


def sigmoid(x):
    number = value(x)
    if number >= 0:
        result = 1.0/(1.0+math.exp(-number))
    else:
        numerator = math.exp(number)
        result = numerator/(1.0+numerator)
    return (Value(result, ((x, result*(1.0-result)),))
            if isinstance(x, Value) else result)


def softplus(x):
    """PyTorch default softplus: beta=1, linear branch above threshold=20."""
    number = value(x)
    if number > 20.0:
        return x
    result = max(number, 0.0) + math.log1p(math.exp(-abs(number)))
    return Value(result, ((x, sigmoid(number)),)) if isinstance(x, Value) else result


def silu(x):
    return x*sigmoid(x)


def _flatten(items):
    if isinstance(items, (tuple, list)):
        return [entry for item in items for entry in _flatten(item)]
    return [items]


def _topology(outputs):
    order, seen = [], set()
    stack = [(node, False) for node in _flatten(outputs) if isinstance(node, Value)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((parent, False) for parent, _ in node.parents)
    return order


def graph_node_count(outputs):
    return len(_topology(outputs))


def backward(outputs, grads=None):
    """VJP of scalar/nested roots; seeds are constants and repeated roots add.

    Clears gradients in the reachable graph before differentiation. Returns
    the number of graph nodes, useful for checking bounded recomputation.
    """
    roots = _flatten(outputs)
    seeds = [1.0]*len(roots) if grads is None else _flatten(grads)
    if len(roots) != len(seeds):
        raise ValueError('outputs and grads must have equal flattened lengths')
    order = _topology(roots)
    for node in order:
        node.grad = 0.0
    for root, seed in zip(roots, seeds):
        if isinstance(root, Value):
            root.grad += value(seed)
    for node in reversed(order):
        for parent, derivative in node.parents:
            parent.grad += node.grad*derivative
    return len(order)


def as_leaves(rows):
    return [[Value(value(x)) for x in row] for row in rows]


def parameter_leaves(params):
    return {name: [Value(value(x)) for x in row] for name, row in params.items()}


def values(items):
    if isinstance(items, dict):
        return {key: values(item) for key, item in items.items()}
    if isinstance(items, list):
        return [values(item) for item in items]
    if isinstance(items, tuple):
        return tuple(values(item) for item in items)
    return value(items)

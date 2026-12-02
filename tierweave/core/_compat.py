"""Resolve explicitly requested legacy names without importing their owners eagerly.

Compatibility tables are literal declarations checked by check_structure.py.
Production modules import the canonical owner directly; only legacy callers
need this lookup. A missing name must preserve normal module attribute lookup.
"""
from __future__ import annotations

from importlib import import_module
from typing import Mapping


def resolve(name: str, exports: Mapping[str, tuple[str, str]]) -> object:
    try:
        module, attribute = exports[name]
    except KeyError:
        raise AttributeError(f"No compatibility export named {name!r}") from None
    return getattr(import_module(module), attribute)

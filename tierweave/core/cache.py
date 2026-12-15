"""Owned metadata mappings with observable mutation and cheap snapshots.

VersionedDict tracks membership/reference replacement, not mutations inside a
value. Values must be immutable metadata or have their own lifetime/version
contract. copy/snapshot share storage until the next write; they never retain a
previous generation after its readers disappear. No tensor library is imported.
"""
from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView, Mapping, MutableMapping, ValuesView
from types import MappingProxyType
from typing import Any, Generic, TypeVar


_K = TypeVar("_K")
_V = TypeVar("_V")
_MISSING = object()


class _Keys(KeysView):
    def __iter__(self) -> Iterator[Any]:
        return iter(self._mapping._values)


class _Values(ValuesView):
    def __iter__(self) -> Iterator[Any]:
        return iter(self._mapping._values.values())


class _Items(ItemsView):
    def __iter__(self) -> Iterator[Any]:
        return iter(self._mapping._values.items())


class VersionedDict(MutableMapping[_K, _V], Generic[_K, _V]):
    """A dict-compatible owned mapping; all public writes advance revision."""

    def __init__(self, values: Any = (), **kwargs: _V) -> None:
        self._values: dict[_K, _V] = dict(values, **kwargs)
        self._revision = 0
        self._shared = False

    @property
    def revision(self) -> int:
        return self._revision

    def __getitem__(self, key: _K) -> _V:
        return self._values[key]

    def __iter__(self) -> Iterator[_K]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, key: object) -> bool:
        return key in self._values

    def get(self, key: _K, default: Any = None) -> Any:
        return self._values.get(key, default)

    def keys(self) -> Any:
        return _Keys(self)

    def values(self) -> Any:
        return _Values(self)

    def items(self) -> Any:
        return _Items(self)

    def __reversed__(self) -> Iterator[_K]:
        return reversed(self._values)

    def popitem(self) -> tuple[_K, _V]:
        if not self._values:
            raise KeyError("popitem(): mapping is empty")
        key = next(reversed(self._values))
        value = self._values[key]
        del self[key]
        return key, value

    def _write(self) -> None:
        if self._shared:
            self._values = self._values.copy()
            self._shared = False
        self._revision += 1

    def __setitem__(self, key: _K, value: _V) -> None:
        if self._values.get(key, _MISSING) is value:
            return
        self._write()
        self._values[key] = value

    def __delitem__(self, key: _K) -> None:
        if key not in self._values:
            raise KeyError(key)
        self._write()
        del self._values[key]

    def clear(self) -> None:
        if self._values:
            self._revision += 1
            self._values = {}
            self._shared = False

    def copy(self) -> VersionedDict[_K, _V]:
        result = type(self).__new__(type(self))
        self._shared = True
        result._values = self._values
        result._revision = self._revision
        result._shared = True
        return result

    def __copy__(self) -> VersionedDict[_K, _V]:
        return self.copy()

    def snapshot(self) -> Mapping[_K, _V]:
        self._shared = True
        return MappingProxyType(self._values)

    def __ior__(self, values: Any) -> VersionedDict[_K, _V]:
        self.update(values)
        return self

    def __or__(self, values: Any) -> dict[_K, _V]:
        return self._values | dict(values)

    def __ror__(self, values: Any) -> dict[_K, _V]:
        return dict(values) | self._values

    def __repr__(self) -> str:
        return repr(self._values)


__all__ = ("VersionedDict",)

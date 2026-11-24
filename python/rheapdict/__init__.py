"""rheapdict: a Rust-backed indexed priority queue (heap + dict) for Python."""

from collections.abc import MutableMapping

from ._rheapdict import HeapDict, __version__

MutableMapping.register(HeapDict)

# Familiar aliases for people migrating from `heapdict` / `pqdict`.
heapdict = HeapDict
pqdict = HeapDict

__all__ = ["HeapDict", "heapdict", "pqdict", "__version__"]

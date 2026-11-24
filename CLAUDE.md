# CLAUDE.md

## Overview

`rheapdict` is a Rust indexed priority queue exposed to Python via
PyO3/maturin.

- `src/heap.rs`: `IndexedHeap<P>`, a PyO3-free binary heap over stable slots
  with a caller-supplied fallible comparator. Ties are broken by insertion
  `seq` (FIFO). Priorities are stored inline in the heap array for cache
  locality; `pos[slot]` maps a slot to its heap index. Has Rust unit tests.
- `src/lib.rs`: `PyHeapDict`, a thin `#[pyclass]`. It keeps a `PyDict`
  (key -> slot) and a `Vec` (slot -> key). Priorities are compared natively
  when both are exact `int`/`float`, and via Python `<` otherwise
  (`prio_lt`).

## Commands

```sh
cargo test --no-default-features
cargo fmt --check && cargo clippy --no-default-features -- -D warnings
pip install -e '.[dev]' && maturin develop --release && pytest
ruff check . && ruff format --check .
python benchmarks/bench.py
```

`extension-module` is a default Cargo feature, so plain `cargo test` tries
to link libpython; use `--no-default-features`.

## Conventions

- Heap logic goes in `heap.rs` (no PyO3). The binding only marshals types
  and errors.
- Keep the core structurally consistent on comparator errors (no lost
  items, valid `pos` links). The tests rely on this.
- Public API changes need matching updates to `python/rheapdict/__init__.pyi`
  and the README API table.
- `abi3-py311` must match `requires-python`. Keep `version` in sync between
  `Cargo.toml` and `pyproject.toml`.

## Releasing

`release.yml`: `workflow_dispatch` publishes to TestPyPI, and a `v*` tag
publishes to PyPI, both via Trusted Publishing (OIDC). A trusted publisher
must be configured on pypi.org/test.pypi.org (owner `f4hy`, repo
`rheapdict`, workflow `release.yml`, environment `pypi`/`testpypi`) before
the first release.

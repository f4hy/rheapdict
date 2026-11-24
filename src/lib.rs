//! Rust-backed indexed priority queue for Python.
//!
//! The heap algorithm lives in [`heap::IndexedHeap`] (plain Rust, no PyO3).
//! [`PyHeapDict`] is a thin `#[pyclass]` that maps Python keys to heap slots
//! through a `dict` (so key hashing/equality run at C speed with Python
//! semantics) and compares priorities natively when both are exact
//! `int`/`float`, falling back to Python's `<` for anything else (tuples,
//! `Decimal`, custom objects, ...).

pub mod heap;

use heap::IndexedHeap;
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyTuple};

/// Ints with magnitude <= 2^53 convert to f64 exactly.
const EXACT_F64_INT: i64 = 1 << 53;

#[derive(Clone, Copy)]
enum Fast {
    Int(i64),
    Float(f64),
    Obj,
}

struct Prio {
    obj: Py<PyAny>,
    fast: Fast,
}

impl Prio {
    fn new(o: &Bound<'_, PyAny>) -> Self {
        let fast = if o.is_exact_instance_of::<PyFloat>() {
            o.extract::<f64>().map(Fast::Float).unwrap_or(Fast::Obj)
        } else if o.is_exact_instance_of::<PyInt>() {
            o.extract::<i64>().map(Fast::Int).unwrap_or(Fast::Obj)
        } else {
            Fast::Obj
        };
        Self {
            obj: o.clone().unbind(),
            fast,
        }
    }

    fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            obj: self.obj.clone_ref(py),
            fast: self.fast,
        }
    }
}

#[inline]
fn prio_lt(py: Python<'_>, a: &Prio, b: &Prio) -> PyResult<bool> {
    use Fast::*;
    match (a.fast, b.fast) {
        (Int(x), Int(y)) => Ok(x < y),
        (Float(x), Float(y)) => Ok(x < y),
        (Int(x), Float(y)) if x.abs() <= EXACT_F64_INT => Ok((x as f64) < y),
        (Float(x), Int(y)) if y.abs() <= EXACT_F64_INT => Ok(x < (y as f64)),
        _ => a.obj.bind(py).lt(b.obj.bind(py)),
    }
}

/// A dict-like priority queue: `hd[key] = priority`, `hd.popitem()` returns
/// the `(key, priority)` with the lowest (or highest, with `max_heap=True`)
/// priority. Changing a key's priority is `O(log n)` (decrease-key).
#[pyclass(name = "HeapDict", module = "rheapdict", subclass)]
pub struct PyHeapDict {
    /// key -> slot
    map: Py<PyDict>,
    /// slot -> key
    keys: Vec<Option<Py<PyAny>>>,
    heap: IndexedHeap<Prio>,
}

impl PyHeapDict {
    fn empty(py: Python<'_>, max_heap: bool) -> Self {
        Self {
            map: PyDict::new(py).unbind(),
            keys: Vec::new(),
            heap: IndexedHeap::new(max_heap),
        }
    }

    fn slot_of(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
        match self.map.bind(key.py()).get_item(key)? {
            Some(v) => Ok(Some(v.extract::<usize>()?)),
            None => Ok(None),
        }
    }

    fn require_slot(&self, key: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.slot_of(key)?
            .ok_or_else(|| PyKeyError::new_err(key.clone().unbind()))
    }

    fn set_key(&mut self, slot: usize, key: &Bound<'_, PyAny>) -> PyResult<()> {
        if slot >= self.keys.len() {
            self.keys.resize_with(slot + 1, || None);
        }
        self.keys[slot] = Some(key.clone().unbind());
        self.map.bind(key.py()).set_item(key, slot)
    }

    fn insert_new(&mut self, key: &Bound<'_, PyAny>, prio: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        // Reserve the dict entry first: if hashing the key fails we bail out
        // before touching the heap.
        self.map.bind(py).set_item(key, usize::MAX)?;
        let (slot, r) = self
            .heap
            .push(Prio::new(prio), &mut |a, b| prio_lt(py, a, b));
        self.set_key(slot, key)?;
        r
    }

    fn set(&mut self, key: &Bound<'_, PyAny>, prio: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        match self.slot_of(key)? {
            Some(slot) => {
                self.heap
                    .update(slot, Prio::new(prio), &mut |a, b| prio_lt(py, a, b))
                    .1
            }
            None => self.insert_new(key, prio),
        }
    }

    /// Remove a slot, returning `(key, priority)`.
    fn remove_slot(&mut self, py: Python<'_>, slot: usize) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (prio, r) = self.heap.remove(slot, &mut |a, b| prio_lt(py, a, b));
        let key = self.keys[slot].take().expect("live slot has a key");
        self.map.bind(py).del_item(key.bind(py))?;
        r?;
        Ok((key, prio.obj))
    }

    fn top_slot(&self) -> PyResult<usize> {
        self.heap
            .peek()
            .ok_or_else(|| PyKeyError::new_err("heapdict is empty"))
    }

    fn key_at(&self, py: Python<'_>, slot: usize) -> Py<PyAny> {
        self.keys[slot].as_ref().expect("live slot").clone_ref(py)
    }

    fn prio_at(&self, py: Python<'_>, slot: usize) -> Py<PyAny> {
        self.heap.get(slot).expect("live slot").obj.clone_ref(py)
    }

    fn load(&mut self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = iterable.py();
        let pairs = if iterable.hasattr("items")? {
            iterable.call_method0("items")?
        } else {
            iterable.clone()
        };
        let bulk = self.heap.is_empty();
        for pair in pairs.try_iter()? {
            let pair = pair?;
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract().map_err(|_| {
                PyTypeError::new_err("HeapDict expects a mapping or an iterable of (key, priority)")
            })?;
            if !bulk {
                self.set(&k, &v)?;
                continue;
            }
            match self.slot_of(&k)? {
                Some(slot) => {
                    self.heap.set_unordered(slot, Prio::new(&v));
                }
                None => {
                    self.map.bind(py).set_item(&k, usize::MAX)?;
                    let slot = self.heap.push_unordered(Prio::new(&v));
                    self.set_key(slot, &k)?;
                }
            }
        }
        if bulk {
            self.heap.heapify(&mut |a, b| prio_lt(py, a, b))?;
        }
        Ok(())
    }

    fn items_by_seq<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<(Py<PyAny>, Py<PyAny>)> = self
            .heap
            .slots_by_seq()
            .into_iter()
            .map(|s| (self.key_at(py, s), self.prio_at(py, s)))
            .collect();
        PyList::new(py, items)
    }
}

#[pymethods]
impl PyHeapDict {
    #[new]
    #[pyo3(signature = (iterable=None, max_heap=false))]
    fn new(py: Python<'_>, iterable: Option<&Bound<'_, PyAny>>, max_heap: bool) -> PyResult<Self> {
        let mut hd = Self::empty(py, max_heap);
        if let Some(it) = iterable {
            hd.load(it)?;
        }
        Ok(hd)
    }

    /// `True` if this pops the *largest* priority first.
    #[getter]
    fn max_heap(&self) -> bool {
        self.heap.max_heap()
    }

    fn __len__(&self) -> usize {
        self.heap.len()
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.slot_of(key)?.is_some())
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let slot = self.require_slot(key)?;
        Ok(self.prio_at(key.py(), slot))
    }

    fn __setitem__(&mut self, key: &Bound<'_, PyAny>, prio: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(key, prio)
    }

    fn __delitem__(&mut self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let slot = self.require_slot(key)?;
        self.remove_slot(key.py(), slot).map(|_| ())
    }

    /// Iterate keys in insertion order (a snapshot; mutation during iteration
    /// is safe but not reflected).
    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.map.bind(py).keys().into_any().try_iter()?.into_any())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let mut parts = Vec::with_capacity(self.heap.len());
        for s in self.heap.slots_by_seq() {
            let k = self.keys[s].as_ref().expect("live").bind(py).repr()?;
            let v = self.heap.get(s).expect("live").obj.bind(py).repr()?;
            parts.push(format!("{k}: {v}"));
        }
        let mh = if self.heap.max_heap() {
            ", max_heap=True"
        } else {
            ""
        };
        Ok(format!("HeapDict({{{}}}{mh})", parts.join(", ")))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let this = slf.borrow();
        let args = (this.items_by_seq(py)?, this.heap.max_heap());
        (slf.get_type(), args).into_pyobject(py)
    }

    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        self.copy(py)
    }

    /// Shallow copy (keys and priorities are shared, tie order is kept).
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let mut hd = Self::empty(py, self.heap.max_heap());
        for s in self.heap.slots_by_seq() {
            let key = self.keys[s].as_ref().expect("live").bind(py);
            let slot = hd
                .heap
                .push_unordered(self.heap.get(s).expect("live").clone_ref(py));
            hd.set_key(slot, key)?;
        }
        hd.heap.heapify(&mut |a, b| prio_lt(py, a, b))?;
        Ok(hd)
    }

    #[pyo3(signature = (key, default=None))]
    fn get(&self, key: &Bound<'_, PyAny>, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        let py = key.py();
        Ok(match self.slot_of(key)? {
            Some(slot) => self.prio_at(py, slot),
            None => default.unwrap_or_else(|| py.None()),
        })
    }

    fn keys<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.map.bind(py).keys()
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(self.heap.len());
        for (_, slot) in self.map.bind(py).iter() {
            out.push(self.prio_at(py, slot.extract::<usize>()?));
        }
        PyList::new(py, out)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(self.heap.len());
        for (k, slot) in self.map.bind(py).iter() {
            out.push((k.unbind(), self.prio_at(py, slot.extract::<usize>()?)));
        }
        PyList::new(py, out)
    }

    fn clear(&mut self, py: Python<'_>) {
        self.map.bind(py).clear();
        self.keys.clear();
        self.heap.clear();
    }

    /// Set priorities from a mapping or iterable of `(key, priority)` pairs.
    fn update(&mut self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.load(other)
    }

    #[pyo3(signature = (key, default=None))]
    fn setdefault(
        &mut self,
        key: &Bound<'_, PyAny>,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let py = key.py();
        if let Some(slot) = self.slot_of(key)? {
            return Ok(self.prio_at(py, slot));
        }
        let none = py.None().into_bound(py);
        let d = default.unwrap_or(&none);
        self.insert_new(key, d)?;
        Ok(d.clone().unbind())
    }

    /// `pop()` removes and returns the top *key*; `pop(key[, default])`
    /// removes `key` and returns its priority (like `dict.pop`).
    #[pyo3(signature = (*args))]
    fn pop(&mut self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        match args.len() {
            0 => {
                let slot = self.top_slot()?;
                Ok(self.remove_slot(py, slot)?.0)
            }
            1 | 2 => {
                let key = args.get_item(0)?;
                match self.slot_of(&key)? {
                    Some(slot) => Ok(self.remove_slot(py, slot)?.1),
                    None if args.len() == 2 => Ok(args.get_item(1)?.unbind()),
                    None => Err(PyKeyError::new_err(key.unbind())),
                }
            }
            n => Err(PyTypeError::new_err(format!(
                "pop expected at most 2 arguments, got {n}"
            ))),
        }
    }

    /// Remove and return the top `(key, priority)`. `KeyError` if empty.
    fn popitem(&mut self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let slot = self.top_slot()?;
        self.remove_slot(py, slot)
    }

    /// Return the top `(key, priority)` without removing it.
    fn peekitem(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let slot = self.top_slot()?;
        Ok((self.key_at(py, slot), self.prio_at(py, slot)))
    }

    /// Alias of `peekitem` (pqdict naming).
    fn topitem(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        self.peekitem(py)
    }

    /// Return the top key without removing it.
    fn top(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.key_at(py, self.top_slot()?))
    }

    /// Insert a *new* key; `KeyError` if it is already present.
    fn push(&mut self, key: &Bound<'_, PyAny>, prio: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.slot_of(key)?.is_some() {
            return Err(PyKeyError::new_err(key.clone().unbind()));
        }
        self.insert_new(key, prio)
    }

    /// Alias of `push` (pqdict naming).
    fn additem(&mut self, key: &Bound<'_, PyAny>, prio: &Bound<'_, PyAny>) -> PyResult<()> {
        self.push(key, prio)
    }

    /// Change the priority of an *existing* key; `KeyError` if missing.
    fn updateitem(&mut self, key: &Bound<'_, PyAny>, prio: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let slot = self.require_slot(key)?;
        self.heap
            .update(slot, Prio::new(prio), &mut |a, b| prio_lt(py, a, b))
            .1
    }

    /// Push a new item then pop the top item, more efficiently than the two
    /// calls separately. `KeyError` if `key` is already present.
    fn pushpopitem(
        &mut self,
        key: &Bound<'_, PyAny>,
        prio: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let py = key.py();
        if self.slot_of(key)?.is_some() {
            return Err(PyKeyError::new_err(key.clone().unbind()));
        }
        let new = Prio::new(prio);
        let new_first = match self.heap.peek() {
            None => true,
            Some(top) => {
                let t = self.heap.get(top).expect("live");
                // The new item has the newest seq, so it only wins a strict
                // comparison against the current top.
                if self.heap.max_heap() {
                    prio_lt(py, t, &new)?
                } else {
                    prio_lt(py, &new, t)?
                }
            }
        };
        if new_first {
            return Ok((key.clone().unbind(), new.obj));
        }
        let out = self.popitem(py)?;
        self.insert_new(key, prio)?;
        Ok(out)
    }
}

#[pymodule]
fn _rheapdict(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHeapDict>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

import copy
import pickle
from collections.abc import MutableMapping

import pytest

from rheapdict import HeapDict, heapdict, pqdict


def drain(hd):
    out = []
    while hd:
        out.append(hd.popitem())
    return out


def test_aliases_and_abc():
    assert heapdict is HeapDict and pqdict is HeapDict
    assert isinstance(HeapDict(), MutableMapping)


def test_construct_from_mapping_and_pairs():
    assert drain(HeapDict({"a": 3, "b": 1, "c": 2})) == [("b", 1), ("c", 2), ("a", 3)]
    assert drain(HeapDict([("a", 3), ("b", 1)])) == [("b", 1), ("a", 3)]


def test_duplicate_keys_in_constructor_last_wins():
    hd = HeapDict([("a", 1), ("b", 2), ("a", 5)])
    assert len(hd) == 2
    assert drain(hd) == [("b", 2), ("a", 5)]


def test_bad_constructor_input():
    with pytest.raises(TypeError):
        HeapDict([1, 2, 3])


def test_decrease_and_increase_key():
    hd = HeapDict({i: i for i in range(100)})
    hd[99] = -1
    hd[0] = 1000
    assert hd.peekitem() == (99, -1)
    items = drain(hd)
    assert items[-1] == (0, 1000)
    assert [p for _, p in items] == sorted(p for _, p in items)


def test_getitem_contains_delitem_len():
    hd = HeapDict()
    hd["x"] = 5
    assert "x" in hd and hd["x"] == 5 and len(hd) == 1
    del hd["x"]
    assert "x" not in hd and len(hd) == 0
    with pytest.raises(KeyError):
        hd["x"]
    with pytest.raises(KeyError):
        del hd["x"]


def test_empty_pop_raises_keyerror():
    hd = HeapDict()
    for f in (hd.popitem, hd.peekitem, hd.topitem, hd.top, hd.pop):
        with pytest.raises(KeyError):
            f()


def test_pop_variants():
    hd = HeapDict({"a": 2, "b": 1})
    assert hd.pop() == "b"
    assert hd.pop("a") == 2
    assert hd.pop("zz", "dflt") == "dflt"
    with pytest.raises(KeyError):
        hd.pop("zz")
    with pytest.raises(TypeError):
        hd.pop(1, 2, 3)


def test_push_additem_updateitem():
    hd = HeapDict()
    hd.push("a", 1)
    hd.additem("b", 0)
    with pytest.raises(KeyError):
        hd.push("a", 3)
    hd.updateitem("a", -5)
    with pytest.raises(KeyError):
        hd.updateitem("nope", 1)
    assert hd.top() == "a"


def test_pushpopitem():
    hd = HeapDict({"a": 5})
    assert hd.pushpopitem("b", 1) == ("b", 1)  # new item wins, never inserted
    assert "b" not in hd
    assert hd.pushpopitem("c", 9) == ("a", 5)
    assert dict(hd.items()) == {"c": 9}
    with pytest.raises(KeyError):
        hd.pushpopitem("c", 0)
    assert HeapDict().pushpopitem("z", 1) == ("z", 1)


def test_pushpopitem_tie_pops_existing_first():
    hd = HeapDict({"a": 1})
    assert hd.pushpopitem("b", 1) == ("a", 1)


def test_max_heap():
    hd = HeapDict({"a": 1, "b": 3, "c": 2}, max_heap=True)
    assert hd.max_heap
    assert [k for k, _ in drain(hd)] == ["b", "c", "a"]


def test_ties_are_fifo():
    hd = HeapDict()
    for i in range(20):
        hd[f"k{i}"] = 1
    assert [k for k, _ in drain(hd)] == [f"k{i}" for i in range(20)]


def test_mixed_numeric_priorities():
    hd = HeapDict({"i": 2, "f": 1.5, "big": 2**70, "neg": -(2**70), "b": True})
    assert [k for k, _ in drain(hd)] == ["neg", "b", "f", "i", "big"]


def test_big_int_vs_float_precision():
    # 2**53 + 1 is not representable as f64; must still compare exactly.
    hd = HeapDict({"int": 2**53 + 1, "float": float(2**53)})
    assert hd.popitem()[0] == "float"


def test_tuple_priorities():
    hd = HeapDict({"a": (1, "z"), "b": (1, "a"), "c": (0, "q")})
    assert [k for k, _ in drain(hd)] == ["c", "b", "a"]


def test_incomparable_priorities_raise_typeerror_but_keep_structure():
    hd = HeapDict({"a": 1})
    with pytest.raises(TypeError):
        hd["b"] = "string"
    # The item was still inserted (like heapq), and the structure is intact.
    assert len(hd) == 2 and "b" in hd
    del hd["b"]
    assert drain(hd) == [("a", 1)]


def test_unhashable_key():
    hd = HeapDict()
    with pytest.raises(TypeError):
        hd[[1, 2]] = 1
    assert len(hd) == 0


def test_returns_original_priority_objects():
    from decimal import Decimal

    d = Decimal("1.5")
    hd = HeapDict({"a": d, "b": Decimal("0.5")})
    assert hd["a"] is d
    assert hd.popitem() == ("b", Decimal("0.5"))


def test_iteration_is_insertion_order_snapshot():
    hd = HeapDict({"c": 3, "a": 1, "b": 2})
    assert list(hd) == ["c", "a", "b"]
    assert hd.keys() == ["c", "a", "b"]
    assert hd.values() == [3, 1, 2]
    assert hd.items() == [("c", 3), ("a", 1), ("b", 2)]
    for k in hd:  # mutation during iteration doesn't crash
        hd[k + "!"] = 0


def test_get_setdefault_update_clear():
    hd = HeapDict()
    assert hd.get("a") is None and hd.get("a", 7) == 7
    assert hd.setdefault("a", 3) == 3
    assert hd.setdefault("a", 9) == 3
    hd.update({"b": 0, "a": 10})
    hd.update([("c", -1)])
    assert drain(hd.copy()) == [("c", -1), ("b", 0), ("a", 10)]
    hd.clear()
    assert len(hd) == 0
    hd["z"] = 1
    assert hd.popitem() == ("z", 1)


def test_copy_is_independent_and_keeps_tie_order():
    hd = HeapDict()
    for k in "abcde":
        hd[k] = 0
    c = copy.copy(hd)
    c["a"] = 100
    assert hd["a"] == 0
    assert [k for k, _ in drain(hd)] == list("abcde")


def test_pickle_roundtrip_preserves_order_and_mode():
    hd = HeapDict(max_heap=True)
    for k in "abcde":
        hd[k] = 1
    hd["z"] = 2
    r = pickle.loads(pickle.dumps(hd))
    assert r.max_heap
    assert drain(r) == drain(hd)


def test_repr():
    assert repr(HeapDict({"a": 1})) == "HeapDict({'a': 1})"
    assert repr(HeapDict(max_heap=True)) == "HeapDict({}, max_heap=True)"


def test_subclassable():
    class Mine(HeapDict):
        pass

    m = Mine({"a": 1})
    assert m.popitem() == ("a", 1)


def test_dijkstra():
    graph = {
        "a": {"b": 7, "c": 9, "f": 14},
        "b": {"a": 7, "c": 10, "d": 15},
        "c": {"a": 9, "b": 10, "d": 11, "f": 2},
        "d": {"b": 15, "c": 11, "e": 6},
        "e": {"d": 6, "f": 9},
        "f": {"a": 14, "c": 2, "e": 9},
    }
    dist = {}
    pq = HeapDict({"a": 0})
    while pq:
        u, du = pq.popitem()
        dist[u] = du
        for v, w in graph[u].items():
            if v not in dist and du + w < pq.get(v, float("inf")):
                pq[v] = du + w
    assert dist == {"a": 0, "b": 7, "c": 9, "d": 20, "e": 20, "f": 11}

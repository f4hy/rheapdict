"""Stateful property test: HeapDict vs. a trivially-correct reference model."""

import hypothesis.strategies as st
from hypothesis import settings
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from rheapdict import HeapDict

keys = st.integers(0, 30)
prios = st.one_of(
    st.integers(-50, 50),
    st.floats(-50, 50, allow_nan=False),
    st.integers(2**60, 2**70),
)


class Model:
    """dict + insertion counter; top = min (prio, seq)."""

    def __init__(self, max_heap):
        self.d = {}
        self.seq = {}
        self.n = 0
        self.max_heap = max_heap

    def set(self, k, p):
        if k not in self.d:
            self.seq[k] = self.n
            self.n += 1
        self.d[k] = p

    def top(self):
        if self.max_heap:
            best = max(self.d.values())
        else:
            best = min(self.d.values())
        return min((self.seq[k], k) for k, v in self.d.items() if v == best)[1]

    def pop(self, k):
        del self.seq[k]
        return self.d.pop(k)


class HeapDictMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.hd = None

    @precondition(lambda self: self.hd is None)
    @rule(max_heap=st.booleans())
    def init(self, max_heap):
        self.hd = HeapDict(max_heap=max_heap)
        self.m = Model(max_heap)

    @precondition(lambda self: self.hd is not None)
    @rule(k=keys, p=prios)
    def setitem(self, k, p):
        self.hd[k] = p
        self.m.set(k, p)

    @precondition(lambda self: self.hd is not None)
    @rule(k=keys)
    def delitem(self, k):
        if k in self.m.d:
            del self.hd[k]
            self.m.pop(k)
        else:
            assert k not in self.hd

    @precondition(lambda self: self.hd is not None and len(self.m.d) > 0)
    @rule()
    def popitem(self):
        k = self.m.top()
        assert self.hd.popitem() == (k, self.m.pop(k))

    @precondition(lambda self: self.hd is not None and len(self.m.d) > 0)
    @rule()
    def peek(self):
        k = self.m.top()
        assert self.hd.peekitem() == (k, self.m.d[k])

    @precondition(lambda self: self.hd is not None)
    @rule()
    def roundtrip_copy(self):
        self.hd = self.hd.copy()

    @invariant()
    def same_contents(self):
        if self.hd is not None:
            assert len(self.hd) == len(self.m.d)
            assert dict(self.hd.items()) == self.m.d


HeapDictMachine.TestCase.settings = settings(max_examples=300, stateful_step_count=60)
TestHeapDict = HeapDictMachine.TestCase

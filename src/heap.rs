//! PyO3-free indexed binary heap.
//!
//! Items live in stable *slots* (`usize` handles). The heap orders slots by
//! `(priority, seq)` where `seq` is a monotonically increasing insertion
//! counter, so items with equal priority pop in FIFO order (stable, and
//! deterministic across runs). Because each slot knows its position in the
//! heap array, `update`/`remove` of an arbitrary item are `O(log n)`.
//!
//! The priority comparison is supplied by the caller as a fallible closure
//! `less(a, b) -> Result<bool, E>`: the Python binding uses it to compare
//! native ints/floats directly and fall back to Python's `<` otherwise. If a
//! comparison fails mid-sift the heap stays *structurally* consistent (all
//! slot <-> position links are valid, no item is lost), only the ordering
//! invariant may be violated for the items involved.

pub struct IndexedHeap<P> {
    /// Heap array. Priorities are stored inline so sifting walks contiguous
    /// memory instead of chasing slot indirections.
    heap: Vec<Node<P>>,
    /// slot -> index into `heap`; `usize::MAX` for free slots.
    pos: Vec<usize>,
    free: Vec<usize>,
    next_seq: u64,
    max_heap: bool,
}

struct Node<P> {
    prio: P,
    seq: u64,
    slot: usize,
}

const FREE: usize = usize::MAX;

impl<P> IndexedHeap<P> {
    pub fn new(max_heap: bool) -> Self {
        Self {
            heap: Vec::new(),
            pos: Vec::new(),
            free: Vec::new(),
            next_seq: 0,
            max_heap,
        }
    }

    pub fn max_heap(&self) -> bool {
        self.max_heap
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    pub fn clear(&mut self) {
        self.heap.clear();
        self.pos.clear();
        self.free.clear();
    }

    /// Priority stored in a live slot.
    pub fn get(&self, slot: usize) -> Option<&P> {
        match self.pos.get(slot) {
            Some(&i) if i != FREE => Some(&self.heap[i].prio),
            _ => None,
        }
    }

    /// The slot currently at the top of the heap.
    pub fn peek(&self) -> Option<usize> {
        self.heap.first().map(|n| n.slot)
    }

    /// Live slots sorted by insertion sequence (oldest first).
    pub fn slots_by_seq(&self) -> Vec<usize> {
        let mut v: Vec<(u64, usize)> = self.heap.iter().map(|n| (n.seq, n.slot)).collect();
        v.sort_unstable();
        v.into_iter().map(|(_, s)| s).collect()
    }

    fn alloc_slot(&mut self) -> usize {
        match self.free.pop() {
            Some(s) => s,
            None => {
                self.pos.push(FREE);
                self.pos.len() - 1
            }
        }
    }

    fn append(&mut self, prio: P) -> (usize, usize) {
        let slot = self.alloc_slot();
        let seq = self.next_seq;
        self.next_seq += 1;
        let i = self.heap.len();
        self.heap.push(Node { prio, seq, slot });
        self.pos[slot] = i;
        (slot, i)
    }

    /// Does node `a` belong above node `b`?
    #[inline]
    fn before<E, F>(&self, a: usize, b: usize, less: &mut F) -> Result<bool, E>
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let (na, nb) = (&self.heap[a], &self.heap[b]);
        let (x, y) = if self.max_heap {
            (&nb.prio, &na.prio)
        } else {
            (&na.prio, &nb.prio)
        };
        if less(x, y)? {
            return Ok(true);
        }
        if less(y, x)? {
            return Ok(false);
        }
        Ok(na.seq < nb.seq)
    }

    #[inline]
    fn swap(&mut self, i: usize, j: usize) {
        self.heap.swap(i, j);
        self.pos[self.heap[i].slot] = i;
        self.pos[self.heap[j].slot] = j;
    }

    fn sift_up<E, F>(&mut self, mut i: usize, less: &mut F) -> Result<usize, E>
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.before(i, parent, less)? {
                self.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
        Ok(i)
    }

    fn sift_down<E, F>(&mut self, mut i: usize, less: &mut F) -> Result<usize, E>
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let n = self.heap.len();
        loop {
            let l = 2 * i + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let mut best = l;
            if r < n && self.before(r, l, less)? {
                best = r;
            }
            if self.before(best, i, less)? {
                self.swap(i, best);
                i = best;
            } else {
                break;
            }
        }
        Ok(i)
    }

    /// Restore the heap property for the node at heap index `i`.
    fn fix<E, F>(&mut self, i: usize, less: &mut F) -> Result<(), E>
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let j = self.sift_up(i, less)?;
        if j == i {
            self.sift_down(i, less)?;
        }
        Ok(())
    }

    /// Insert a new item, returning its slot.
    ///
    /// The item is fully inserted (and its slot valid) even if a comparison
    /// error is returned.
    pub fn push<E, F>(&mut self, prio: P, less: &mut F) -> (usize, Result<(), E>)
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let (slot, i) = self.append(prio);
        let r = self.sift_up(i, less).map(|_| ());
        (slot, r)
    }

    /// Append without restoring order; call [`Self::heapify`] afterwards.
    pub fn push_unordered(&mut self, prio: P) -> usize {
        self.append(prio).0
    }

    /// Replace the priority of a live slot without restoring order (for bulk
    /// loading before [`Self::heapify`]). Returns the old priority.
    pub fn set_unordered(&mut self, slot: usize, prio: P) -> P {
        let i = self.pos[slot];
        std::mem::replace(&mut self.heap[i].prio, prio)
    }

    /// Floyd's O(n) bottom-up heap construction.
    pub fn heapify<E, F>(&mut self, less: &mut F) -> Result<(), E>
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let n = self.heap.len();
        for i in (0..n / 2).rev() {
            self.sift_down(i, less)?;
        }
        Ok(())
    }

    /// Change the priority of a live slot. Returns the old priority.
    ///
    /// The value is replaced even if a comparison error is returned.
    pub fn update<E, F>(&mut self, slot: usize, prio: P, less: &mut F) -> (P, Result<(), E>)
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let old = self.set_unordered(slot, prio);
        let i = self.pos[slot];
        (old, self.fix(i, less))
    }

    /// Remove a live slot. Returns its priority.
    ///
    /// The item is removed even if a comparison error is returned.
    pub fn remove<E, F>(&mut self, slot: usize, less: &mut F) -> (P, Result<(), E>)
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let i = self.pos[slot];
        let last = self.heap.len() - 1;
        if i != last {
            self.swap(i, last);
        }
        let node = self.heap.pop().expect("non-empty");
        self.pos[slot] = FREE;
        self.free.push(slot);
        let r = if i < self.heap.len() {
            self.fix(i, less)
        } else {
            Ok(())
        };
        (node.prio, r)
    }

    /// Remove and return the top item.
    pub fn pop<E, F>(&mut self, less: &mut F) -> Option<(usize, P, Result<(), E>)>
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        let slot = self.peek()?;
        let (p, r) = self.remove(slot, less);
        Some((slot, p, r))
    }

    /// Check the heap invariant (for tests).
    #[cfg(test)]
    fn check<E: std::fmt::Debug, F>(&self, less: &mut F) -> bool
    where
        F: FnMut(&P, &P) -> Result<bool, E>,
    {
        for i in 1..self.heap.len() {
            if self.before(i, (i - 1) / 2, less).unwrap() {
                return false;
            }
        }
        self.heap
            .iter()
            .enumerate()
            .all(|(i, n)| self.pos[n.slot] == i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lt(a: &i64, b: &i64) -> Result<bool, ()> {
        Ok(a < b)
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    #[test]
    fn pops_in_sorted_order() {
        let mut h = IndexedHeap::new(false);
        let mut rng = Lcg(7);
        let mut vals = vec![];
        for _ in 0..1000 {
            let v = (rng.next() % 100) as i64;
            vals.push(v);
            h.push(v, &mut lt).1.unwrap();
        }
        assert!(h.check(&mut lt));
        vals.sort();
        let mut out = vec![];
        while let Some((_, p, r)) = h.pop(&mut lt) {
            r.unwrap();
            out.push(p);
        }
        assert_eq!(out, vals);
    }

    #[test]
    fn max_heap_pops_descending() {
        let mut h = IndexedHeap::new(true);
        for v in [3, 1, 4, 1, 5, 9, 2, 6] {
            h.push(v, &mut lt).1.unwrap();
        }
        let mut out = vec![];
        while let Some((_, p, _)) = h.pop(&mut lt) {
            out.push(p);
        }
        assert_eq!(out, vec![9, 6, 5, 4, 3, 2, 1, 1]);
    }

    #[test]
    fn ties_pop_fifo() {
        let mut h = IndexedHeap::new(false);
        let slots: Vec<usize> = (0..50).map(|_| h.push(1, &mut lt).0).collect();
        let mut popped = vec![];
        while let Some((s, _, _)) = h.pop(&mut lt) {
            popped.push(s);
        }
        assert_eq!(popped, slots);
    }

    #[test]
    fn random_updates_and_removes_keep_invariant() {
        let mut h = IndexedHeap::new(false);
        let mut rng = Lcg(42);
        let mut live: Vec<usize> = vec![];
        for _ in 0..20_000 {
            match rng.next() % 4 {
                0 | 1 => live.push(h.push((rng.next() % 1000) as i64, &mut lt).0),
                2 if !live.is_empty() => {
                    let s = live[(rng.next() as usize) % live.len()];
                    h.update(s, (rng.next() % 1000) as i64, &mut lt).1.unwrap();
                }
                _ if !live.is_empty() => {
                    let k = (rng.next() as usize) % live.len();
                    let s = live.swap_remove(k);
                    h.remove(s, &mut lt).1.unwrap();
                }
                _ => {}
            }
        }
        assert_eq!(h.len(), live.len());
        assert!(h.check(&mut lt));
    }

    #[test]
    fn heapify_builds_valid_heap() {
        let mut h = IndexedHeap::new(false);
        let mut rng = Lcg(3);
        for _ in 0..5000 {
            h.push_unordered((rng.next() % 500) as i64);
        }
        h.heapify(&mut lt).unwrap();
        assert!(h.check(&mut lt));
    }

    #[test]
    fn slots_are_reused() {
        let mut h = IndexedHeap::new(false);
        let a = h.push(1, &mut lt).0;
        h.remove(a, &mut lt).1.unwrap();
        let b = h.push(2, &mut lt).0;
        assert_eq!(a, b);
        assert_eq!(h.get(b), Some(&2));
    }
}

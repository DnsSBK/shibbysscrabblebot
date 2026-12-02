//! GADDAG (Gordon, 1994) stored as a *minimised* automaton in flat arrays.
//!
//! For every word w and every split 1..=len(w) we store `rev(w[..i]) + SEP + w[i..]`.
//! The strings are sorted and fed to Daciuk et al.'s incremental algorithm for
//! sorted input, which merges identical sub-trees as it goes, so the unminimised
//! trie never exists in memory. A full ~280k-word lexicon fits in tens of MB.
//!
//! Node layout: a `Node` is its `mask`, with bit L set if the node has an edge
//! for letter L (0..26 = A..Z, 26 = SEP) and bit 31 set if the node is terminal,
//! plus `first`, where its children start in `edges`, ordered by letter, so a
//! child lookup is a popcount. Each edge holds the child's `Node` itself rather
//! than an id, so stepping down the graph is a single memory read.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub const SEP: u8 = 26;
const TERM: u32 = 1 << 31;
/// Bits of the 26 real letters.
pub const LETTER_BITS: u32 = (1 << 26) - 1;

/// A GADDAG node: its edge mask (plus terminal bit) and where its children start.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Node {
    mask: u32,
    first: u32,
}

pub struct Gaddag {
    edges: Vec<Node>,
    root: Node,
    nodes: usize,
    pub word_count: usize,
}

#[derive(Default)]
struct Pending {
    mask: u32,
    children: Vec<u32>,
}

/// FxHash: much faster than SipHash for the small integer keys used while building.
#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

struct Builder {
    stack: Vec<Pending>,
    register: FxMap<(u32, Box<[u32]>), u32>,
    masks: Vec<u32>,
    first: Vec<u32>,
    edges: Vec<u32>,
}

impl Builder {
    fn freeze(&mut self, p: Pending) -> u32 {
        let key = (p.mask, p.children.into_boxed_slice());
        if let Some(&id) = self.register.get(&key) {
            return id;
        }
        let id = self.masks.len() as u32;
        self.masks.push(key.0);
        self.first.push(self.edges.len() as u32);
        self.edges.extend_from_slice(&key.1);
        self.register.insert(key, id);
        id
    }

    /// Freeze the path until only `depth + 1` nodes remain on the stack.
    fn shrink_to(&mut self, depth: usize) {
        while self.stack.len() > depth + 1 {
            let node = self.stack.pop().unwrap();
            let id = self.freeze(node);
            *self.stack.last_mut().unwrap().children.last_mut().unwrap() = id;
        }
    }
}

/// Parse a word into letter indices; `None` if it is not a playable word.
fn encode(word: &str) -> Option<Vec<u8>> {
    let w = word.trim();
    if w.len() < 2 || w.len() > 15 || !w.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    Some(w.bytes().map(|b| b.to_ascii_uppercase() - b'A').collect())
}

impl Gaddag {
    pub fn build<'a, I: IntoIterator<Item = &'a str>>(words: I) -> Gaddag {
        let mut words: Vec<Vec<u8>> = words.into_iter().filter_map(encode).collect();
        words.sort_unstable();
        words.dedup();

        let mut seqs: Vec<Vec<u8>> = Vec::with_capacity(words.iter().map(|w| w.len()).sum());
        for w in &words {
            for i in 1..=w.len() {
                let mut s = Vec::with_capacity(w.len() + 1);
                s.extend(w[..i].iter().rev());
                s.push(SEP);
                s.extend_from_slice(&w[i..]);
                seqs.push(s);
            }
        }
        seqs.sort_unstable();
        seqs.dedup();

        let mut b = Builder {
            stack: vec![Pending::default()],
            register: FxMap::default(),
            masks: Vec::new(),
            first: Vec::new(),
            edges: Vec::new(),
        };
        let mut prev: &[u8] = &[];
        for s in &seqs {
            let cp = prev.iter().zip(s.iter()).take_while(|(a, b)| a == b).count();
            b.shrink_to(cp);
            for &l in &s[cp..] {
                let parent = b.stack.last_mut().unwrap();
                parent.mask |= 1 << l;
                parent.children.push(u32::MAX);
                b.stack.push(Pending::default());
            }
            b.stack.last_mut().unwrap().mask |= TERM;
            prev = s;
        }
        b.shrink_to(0);
        let root_pending = b.stack.pop().unwrap();
        let root = b.freeze(root_pending);

        let node = |id: u32| Node { mask: b.masks[id as usize], first: b.first[id as usize] };
        Gaddag {
            edges: b.edges.iter().map(|&id| node(id)).collect(),
            root: node(root),
            nodes: b.masks.len(),
            word_count: words.len(),
        }
    }

    #[inline]
    pub fn root(&self) -> Node {
        self.root
    }

    pub fn node_count(&self) -> usize {
        self.nodes
    }

    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Node>() * self.edges.len()
    }

    #[inline]
    pub fn is_terminal(&self, node: Node) -> bool {
        node.mask & TERM != 0
    }

    /// Bitmask of the real letters (not SEP) that have an edge out of `node`.
    #[inline]
    pub fn letters(&self, node: Node) -> u32 {
        node.mask & LETTER_BITS
    }

    #[inline]
    pub fn child(&self, node: Node, letter: u8) -> Option<Node> {
        let bit = 1u32 << letter;
        if node.mask & bit == 0 {
            return None;
        }
        let idx = node.first + (node.mask & (bit - 1)).count_ones();
        Some(self.edges[idx as usize])
    }

    fn follow(&self, mut node: Node, letters: &[u8]) -> Option<Node> {
        for &l in letters {
            node = self.child(node, l)?;
        }
        Some(node)
    }

    #[allow(dead_code)] // public API; used by tests
    /// Is `word` (letter indices) in the lexicon? Uses the split after the first letter.
    pub fn contains(&self, word: &[u8]) -> bool {
        if word.len() < 2 {
            return false;
        }
        self.follow(self.root, &[word[0], SEP])
            .and_then(|n| self.follow(n, &word[1..]))
            .is_some_and(|n| self.is_terminal(n))
    }

    #[allow(dead_code)]
    pub fn contains_str(&self, word: &str) -> bool {
        encode(word).is_some_and(|w| self.contains(&w))
    }

    /// Letters L (as a bitmask) such that `above + L + below` is a word.
    pub fn cross_set(&self, above: &[u8], below: &[u8]) -> u32 {
        let mut set = 0;
        if above.is_empty() {
            // split after L: L + SEP + below
            let mut bits = self.letters(self.root);
            while bits != 0 {
                let l = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let ok = self
                    .follow(self.root, &[l, SEP])
                    .and_then(|n| self.follow(n, below))
                    .is_some_and(|n| self.is_terminal(n));
                if ok {
                    set |= 1 << l;
                }
            }
        } else {
            // split before L: rev(above) + SEP + L + below
            let mut node = self.root;
            for &c in above.iter().rev() {
                match self.child(node, c) {
                    Some(n) => node = n,
                    None => return 0,
                }
            }
            let Some(node) = self.child(node, SEP) else { return 0 };
            let mut bits = self.letters(node);
            while bits != 0 {
                let l = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let ok = self
                    .child(node, l)
                    .and_then(|n| self.follow(n, below))
                    .is_some_and(|n| self.is_terminal(n));
                if ok {
                    set |= 1 << l;
                }
            }
        }
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membership() {
        let g = Gaddag::build(["CAT", "CATS", "AT", "SCAT", "ACT", "TAX"]);
        for w in ["CAT", "CATS", "AT", "SCAT", "ACT", "TAX", "cat"] {
            assert!(g.contains_str(w), "{w}");
        }
        for w in ["CA", "ATS", "TA", "C", "SCATS", "XAT"] {
            assert!(!g.contains_str(w), "{w}");
        }
    }

    #[test]
    fn cross_sets() {
        let g = Gaddag::build(["CAT", "CATS", "AT", "SCAT", "ACT", "TAX", "TA"]);
        let enc = |s: &str| encode(s).unwrap_or_default();
        // _AT -> C ; CA_ -> T ; _ -> nothing ; AT_ -> none ; CAT_ -> S
        assert_eq!(g.cross_set(&[], &enc("AT")), 1 << 2);
        assert_eq!(g.cross_set(&enc("CA"), &[]), 1 << 19);
        assert_eq!(g.cross_set(&enc("CAT"), &[]), 1 << 18);
        assert_eq!(g.cross_set(&[], &enc("CAT")), 1 << 18);
        // T_X -> A ; _A -> T
        assert_eq!(g.cross_set(&[19], &[23]), 1 << 0);
        assert_eq!(g.cross_set(&[], &[0]), 1 << 19);
    }
}

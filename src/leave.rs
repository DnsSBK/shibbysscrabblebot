//! Rack-leave valuation: how many points the tiles you keep are worth on future turns.
//!
//! The model is linear in a few features of the leave:
//! - `single[t]`: holding at least one tile `t`
//! - `extra[t]`:  each duplicate copy of `t` beyond the first
//! - `balance[v][c]`: having `v` vowels (AEIOU) and `c` consonants (incl. Y; blanks excluded)
//! - `q_no_u`: a Q without a U
//!
//! `LeaveModel::default()` is a hand-tuned heuristic. `train-leaves` fits the same
//! features from self-play (see `train.rs`) and saves them with `save`, and
//! `--leaves FILE` loads the result.
//!
//! **Superleaves.** A linear model cannot see tiles that work together (ERS,
//! ING, AEINST, ?S). Like Quackle and Macondo, a model can also carry a table
//! with one learned value per leave (`train-superleaves`). A leave in the table
//! uses its own value; any other leave falls back to the linear features.

use crate::tiles::*;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

pub const MAX_LEAVE: usize = RACK_SIZE - 1;
const Q: usize = 16;
const U: usize = 20;

/// Feature vector indices (shared with the trainer).
pub const F_SINGLE: usize = 0;
pub const F_EXTRA: usize = 27;
pub const F_BALANCE: usize = 54;
pub const F_QNOU: usize = F_BALANCE + (MAX_LEAVE + 1) * (MAX_LEAVE + 1);
pub const N_FEATURES: usize = F_QNOU + 1;

#[inline]
pub fn is_vowel(i: usize) -> bool {
    matches!(i, 0 | 4 | 8 | 14 | 20)
}

/// Leave key: the sorted tiles, 5 bits each (tile index + 1), so up to 6 tiles fit in 30 bits.
#[inline]
pub fn leave_key(leave: &Rack) -> u32 {
    let mut k = 0u32;
    for t in 0..27 {
        for _ in 0..leave.counts[t] {
            k = (k << 5) | (t as u32 + 1);
        }
    }
    k
}

/// Multiplicative hash for the u32 leave keys (SipHash is needlessly slow here).
#[derive(Default)]
pub struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001B3);
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.0 = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16;
    }
}
pub type LeaveTable = HashMap<u32, f32, BuildHasherDefault<KeyHasher>>;

#[derive(Clone)]
pub struct LeaveModel {
    pub w: [f64; N_FEATURES],
    /// Learned values of individual leaves (superleaves), if any.
    pub table: Option<Arc<LeaveTable>>,
    /// Weights of the board features in `defence.rs` (zero = board-blind).
    pub board: [f64; crate::defence::N_BOARD],
}

impl std::fmt::Debug for LeaveModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LeaveModel {{ w: {:?}, table: {} leaves }}", &self.w[..], self.table.as_ref().map_or(0, |t| t.len()))
    }
}

impl Default for LeaveModel {
    fn default() -> Self {
        // Approximate single-tile leave values from Scrabble engine folklore:
        // blank and S are gold, Q/V/U are liabilities.
        const SINGLE: [f64; 27] = [
            1.0, -3.5, -0.5, 0.0, 4.0, -3.0, -3.5, 1.0, -1.5, -2.5, -2.5, -1.0, -1.0, 0.5, -2.5, -1.5, -11.5,
            1.5, 7.5, 0.0, -4.5, -6.5, -4.0, 3.5, -2.5, 3.0, 24.5,
        ];
        let mut w = [0.0; N_FEATURES];
        w[F_SINGLE..F_SINGLE + 27].copy_from_slice(&SINGLE);
        for t in 0..27 {
            w[F_EXTRA + t] = match t {
                BLANK => 15.0,
                18 => -2.0,                       // S
                4 => -3.0,                        // E
                8 | 14 | 20 => -6.5,              // I, O, U
                21 | 22 | 1 | 5 | 6 | 15 => -7.0, // V W B F G P
                _ => -4.5,
            };
        }
        for v in 0..=MAX_LEAVE {
            for c in 0..=MAX_LEAVE - v {
                let imbalance = (v as f64 - c as f64).abs() - 1.0;
                let mut x = -3.0 * imbalance.max(0.0);
                if v == 0 && c >= 2 {
                    x -= 2.0;
                }
                w[F_BALANCE + v * (MAX_LEAVE + 1) + c] = x;
            }
        }
        w[F_QNOU] = -7.0;
        LeaveModel { w, table: None, board: [0.0; crate::defence::N_BOARD] }
    }
}

impl LeaveModel {
    /// Sparse features (index, value) of a leave. The empty leave has none, so it is worth 0.
    pub fn features(leave: &Rack, out: &mut Vec<(usize, f64)>) {
        out.clear();
        let (mut v, mut c) = (0, 0);
        for t in 0..27 {
            let n = leave.counts[t] as usize;
            if n == 0 {
                continue;
            }
            out.push((F_SINGLE + t, 1.0));
            if n > 1 {
                out.push((F_EXTRA + t, (n - 1) as f64));
            }
            if t != BLANK {
                if is_vowel(t) {
                    v += n;
                } else {
                    c += n;
                }
            }
        }
        if v + c > 0 && v + c <= MAX_LEAVE {
            out.push((F_BALANCE + v * (MAX_LEAVE + 1) + c, 1.0));
        }
        if leave.counts[Q] > 0 && leave.counts[U] == 0 {
            out.push((F_QNOU, 1.0));
        }
    }

    /// Value of keeping `leave`, in points.
    #[inline]
    pub fn value(&self, leave: &Rack) -> f64 {
        if let Some(t) = &self.table {
            let n = leave.len();
            if (1..=MAX_LEAVE).contains(&n) {
                if let Some(&v) = t.get(&leave_key(leave)) {
                    return v as f64;
                }
            }
        }
        self.linear(leave)
    }

    /// Value from the linear features alone (the prior for superleaves).
    #[inline]
    pub fn linear(&self, leave: &Rack) -> f64 {
        let w = &self.w;
        let (mut x, mut v, mut c) = (0.0, 0usize, 0usize);
        for t in 0..27 {
            let n = leave.counts[t] as usize;
            if n == 0 {
                continue;
            }
            x += w[F_SINGLE + t] + w[F_EXTRA + t] * (n - 1) as f64;
            if t != BLANK {
                if is_vowel(t) {
                    v += n;
                } else {
                    c += n;
                }
            }
        }
        if v + c > 0 && v + c <= MAX_LEAVE {
            x += w[F_BALANCE + v * (MAX_LEAVE + 1) + c];
        }
        if leave.counts[Q] > 0 && leave.counts[U] == 0 {
            x += w[F_QNOU];
        }
        x
    }

    /// Leave term used in equity. Once the bag is empty there is nothing to draw
    /// to, so kept tiles are just points you may get stuck with.
    #[inline]
    pub fn term(&self, leave: &Rack, bag_after: usize) -> f64 {
        if bag_after > 0 {
            self.value(leave)
        } else {
            -(leave.value() as f64)
        }
    }

    pub fn save(&self) -> String {
        let mut s = String::from("# scrabble-bot leave model\n");
        for t in 0..27 {
            let _ = writeln!(s, "single {} {:.3}", index_char(t), self.w[F_SINGLE + t]);
        }
        for t in 0..27 {
            let _ = writeln!(s, "extra {} {:.3}", index_char(t), self.w[F_EXTRA + t]);
        }
        for v in 0..=MAX_LEAVE {
            for c in 0..=MAX_LEAVE - v {
                let _ = writeln!(s, "balance {v} {c} {:.3}", self.w[F_BALANCE + v * (MAX_LEAVE + 1) + c]);
            }
        }
        let _ = writeln!(s, "qnou {:.3}", self.w[F_QNOU]);
        if self.board.iter().any(|&x| x != 0.0) {
            for (name, x) in crate::defence::BOARD_NAMES.iter().zip(&self.board) {
                let _ = writeln!(s, "board {name} {x:.3}");
            }
        }
        if let Some(t) = &self.table {
            let _ = writeln!(s, "# superleaves: {} leaves", t.len());
            let mut rows: Vec<(String, f32)> = t.iter().map(|(&k, &v)| (key_string(k), v)).collect();
            rows.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
            for (k, v) in rows {
                let _ = writeln!(s, "leave {k} {v:.2}");
            }
        }
        s
    }

    /// Parse `save` output. Missing entries keep their default values.
    pub fn load(text: &str) -> Result<LeaveModel, String> {
        let mut m = LeaveModel::default();
        let tile = |s: &str| -> Result<usize, String> {
            match s.as_bytes() {
                [b'?'] => Ok(BLANK),
                [c @ b'A'..=b'Z'] => Ok((c - b'A') as usize),
                _ => Err(format!("bad tile {s:?}")),
            }
        };
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            let num = |s: &str| s.parse::<f64>().map_err(|_| format!("line {}: bad number {s:?}", n + 1));
            let idx = |s: &str| s.parse::<usize>().ok().filter(|&x| x <= MAX_LEAVE).ok_or(format!("line {}: bad count", n + 1));
            match f.as_slice() {
                ["single", t, x] => m.w[F_SINGLE + tile(t)?] = num(x)?,
                ["extra", t, x] => m.w[F_EXTRA + tile(t)?] = num(x)?,
                ["balance", v, c, x] => {
                    let (v, c) = (idx(v)?, idx(c)?);
                    m.w[F_BALANCE + v * (MAX_LEAVE + 1) + c] = num(x)?;
                }
                ["qnou", x] => m.w[F_QNOU] = num(x)?,
                ["board", name, x] => {
                    let i = crate::defence::BOARD_NAMES
                        .iter()
                        .position(|n| n == name)
                        .ok_or(format!("line {}: unknown board feature {name:?}", n + 1))?;
                    m.board[i] = num(x)?;
                }
                ["leave", l, x] => {
                    let r = Rack::parse(l).map_err(|e| format!("line {}: {e}", n + 1))?;
                    if r.is_empty() || r.len() > MAX_LEAVE {
                        return Err(format!("line {}: a leave has 1-{MAX_LEAVE} tiles", n + 1));
                    }
                    let v = num(x)? as f32;
                    Arc::make_mut(m.table.get_or_insert_with(Default::default)).insert(leave_key(&r), v);
                }
                _ => return Err(format!("line {}: cannot parse {line:?}", n + 1)),
            }
        }
        Ok(m)
    }
}

fn key_string(mut k: u32) -> String {
    let mut s = Vec::new();
    while k != 0 {
        s.push(index_char(((k & 31) - 1) as usize));
        k >>= 5;
    }
    s.reverse();
    s.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_orders_leaves_sensibly() {
        let m = LeaveModel::default();
        let v = |s: &str| m.value(&Rack::parse(s).unwrap());
        assert_eq!(v(""), 0.0);
        assert!(v("ERS?") > v("ERS") && v("ERS") > v("UUV"));
        assert!(v("QU") > v("Q"));
        assert!(v("AEIOU") < v("AEN"));
    }

    #[test]
    fn features_match_value_and_roundtrip() {
        let m = LeaveModel::default();
        let mut f = Vec::new();
        for s in ["", "Q", "EERS?", "AAIIOU", "BCDFGH", "??S"] {
            let r = Rack::parse(s).unwrap();
            LeaveModel::features(&r, &mut f);
            let dot: f64 = f.iter().map(|&(i, x)| m.w[i] * x).sum();
            assert!((dot - m.value(&r)).abs() < 1e-9, "{s}");
        }
        let back = LeaveModel::load(&m.save()).unwrap();
        assert!(m.w.iter().zip(back.w.iter()).all(|(a, b)| (a - b).abs() < 1e-3));
    }

    #[test]
    fn superleaves_override_and_roundtrip() {
        let mut m = LeaveModel::default();
        let r = |s: &str| Rack::parse(s).unwrap();
        // keys are distinct for multisets that differ only in counts
        assert_ne!(leave_key(&r("A")), leave_key(&r("AA")));
        assert_eq!(key_string(leave_key(&r("SER?"))), "ERS?");
        let mut t = LeaveTable::default();
        t.insert(leave_key(&r("ERS")), 12.5);
        m.table = Some(Arc::new(t));
        assert_eq!(m.value(&r("SER")), 12.5);
        assert_eq!(m.value(&r("ERT")), m.linear(&r("ERT")));
        assert_eq!(m.value(&r("")), 0.0);
        let back = LeaveModel::load(&m.save()).unwrap();
        assert_eq!(back.value(&r("RSE")), 12.5);
        assert_eq!(back.table.unwrap().len(), 1);
    }
}

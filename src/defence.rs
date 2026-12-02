//! Board-aware static equity: what a move opens up for the opponent.
//!
//! Static equity (score + leave) ignores the board. A move that puts a tile
//! next to an empty triple-word square, or leaves a clear lane to one, hands the
//! opponent points. Quackle has a hand-tuned "defence" term for this; here a few
//! cheap features are counted for each move, and `train-board` learns what each
//! is worth from self-play:
//!
//! - premium squares newly made playable (adjacent to a tile), by type;
//! - triple-word squares newly within reach along a clear row or column;
//! - vowels placed next to an empty letter-premium square (hot spots for X/Z/J);
//! - net change in the number of playable squares (board openness).
//!
//! The weights live in the leave file (`board NAME VALUE`), default zero. They
//! only change static rankings (the static bot and which candidates get
//! simulated); the simulation itself already plays out the opponent's reply.

use crate::board::{multipliers, Board, Move, SIZE};
use crate::leave::is_vowel;
use crate::tiles::*;

pub const N_BOARD: usize = 7;
pub const BOARD_NAMES: [&str; N_BOARD] = ["tw_anchor", "dw_anchor", "tl_anchor", "dl_anchor", "tw_lane", "vowel_hot", "openness"];

const DIRS: [(isize, isize); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
/// How far along a clear line a tile still "reaches" a triple-word square.
const LANE: usize = 7;

#[inline]
fn at(b: &Board, r: isize, c: isize) -> Option<u8> {
    if r < 0 || c < 0 || r >= SIZE as isize || c >= SIZE as isize {
        None
    } else {
        Some(b.grid[r as usize][c as usize])
    }
}

#[inline]
fn anchored(b: &Board, r: usize, c: usize) -> bool {
    b.grid[r][c] == EMPTY && DIRS.iter().any(|&(dr, dc)| at(b, r as isize + dr, c as isize + dc).is_some_and(|x| x != EMPTY))
}

/// An empty triple-word square with a tile within `LANE` squares along a clear row or column.
fn tw_reached(b: &Board, r: usize, c: usize) -> bool {
    b.grid[r][c] == EMPTY
        && DIRS.iter().any(|&(dr, dc)| {
            for d in 1..=LANE as isize {
                match at(b, r as isize + dr * d, c as isize + dc * d) {
                    None => return false,
                    Some(EMPTY) => continue,
                    Some(_) => return true,
                }
            }
            false
        })
}

fn tile_letter(sq: u8) -> Option<usize> {
    (sq != EMPTY).then_some((sq & !BLANK_BIT) as usize)
}

/// Features of playing `m` on `before`.
pub fn features(before: &Board, m: &Move) -> [f64; N_BOARD] {
    let mut after = before.clone();
    after.place(m);
    let mut f = [0.0; N_BOARD];
    // Only squares within reach of a new tile can change; scan a box around the move.
    let (mut r0, mut r1, mut c0, mut c1) = (SIZE, 0, SIZE, 0);
    for &(r, c, _) in &m.tiles {
        r0 = r0.min(r);
        r1 = r1.max(r);
        c0 = c0.min(c);
        c1 = c1.max(c);
    }
    if m.tiles.is_empty() {
        return f;
    }
    let lo = |x: usize| x.saturating_sub(LANE);
    let hi = |x: usize| (x + LANE).min(SIZE - 1);
    for r in lo(r0)..=hi(r1) {
        for c in lo(c0)..=hi(c1) {
            let (lm, wm) = multipliers(r, c);
            let near = (r + 1 >= r0 && r <= r1 + 1) && (c + 1 >= c0 && c <= c1 + 1);
            if near {
                let (a, b) = (anchored(&after, r, c), anchored(before, r, c));
                if a != b || before.grid[r][c] != after.grid[r][c] {
                    let delta = a as i32 as f64 - b as i32 as f64;
                    f[6] += delta;
                    if a && !b {
                        match (lm, wm) {
                            (_, 3) => f[0] += 1.0,
                            (_, 2) => f[1] += 1.0,
                            (3, _) => f[2] += 1.0,
                            (2, _) => f[3] += 1.0,
                            _ => {}
                        }
                    }
                }
            }
            if wm == 3 && tw_reached(&after, r, c) && !tw_reached(before, r, c) {
                f[4] += 1.0;
            }
        }
    }
    for &(r, c, sq) in &m.tiles {
        if !tile_letter(sq).is_some_and(is_vowel) {
            continue;
        }
        for &(dr, dc) in &DIRS {
            let (rr, cc) = (r as isize + dr, c as isize + dc);
            if at(&after, rr, cc) == Some(EMPTY) && multipliers(rr as usize, cc as usize).0 > 1 {
                f[5] += 1.0;
            }
        }
    }
    f
}

/// Playable empty squares (adjacent to a tile): how open the board already is.
pub fn openness(b: &Board) -> usize {
    (0..SIZE).flat_map(|r| (0..SIZE).map(move |c| (r, c))).filter(|&(r, c)| anchored(b, r, c)).count()
}

/// Points the board features of `m` are worth (negative = gives the opponent chances).
pub fn value(w: &[f64; N_BOARD], before: &Board, m: &Move) -> f64 {
    if w.iter().all(|&x| x == 0.0) {
        return 0.0;
    }
    features(before, m).iter().zip(w).map(|(f, w)| f * w).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(tiles: &[(usize, usize, char)]) -> Move {
        Move {
            horizontal: true,
            row: tiles[0].0,
            col: tiles[0].1,
            word: tiles.iter().map(|t| (t.2 as u8 - b'A')).collect(),
            tiles: tiles.iter().map(|&(r, c, ch)| (r, c, ch as u8 - b'A')).collect(),
            score: 0,
        }
    }

    #[test]
    fn counts_opened_premiums() {
        let b = Board::new();
        // CAT across 8G-8I (row 7, cols 6..8): no premium is adjacent except DLs at 7,6 / 9,6 etc.
        let f = features(&b, &mv(&[(7, 6, 'C'), (7, 7, 'A'), (7, 8, 'T')]));
        assert_eq!(f[0], 0.0);
        assert!(f[6] > 0.0);
        // A word along row 1 (index 0) next to the corner opens the TW at A1.
        let f = features(&b, &mv(&[(0, 1, 'A'), (0, 2, 'T')]));
        assert_eq!(f[0], 1.0, "{f:?}");
        assert!(f[4] >= 1.0, "{f:?}");
        // A vowel next to an empty TL is a hot spot.
        let f = features(&b, &mv(&[(5, 4, 'E')]));
        assert!(f[5] >= 1.0, "{f:?}");
    }
}

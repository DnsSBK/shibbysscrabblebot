//! Endgame solver: once the bag is empty both racks are known, so Scrabble is a
//! two-player perfect-information game and chess-engine search applies.
//!
//! - **Negamax with alpha-beta pruning.** A node's value is the spread (mover's
//!   points minus opponent's points) from here to the end of the game.
//! - **Iterative deepening.** Search depth 1, 2, 3, ... until the deadline. Each
//!   finished iteration orders the root moves for the next one.
//! - **Transposition table** keyed by a Zobrist hash of board + both racks + side
//!   to move + pass state. It stores the value, its bound type and the best move,
//!   which is tried first when the position comes up again.
//! - **Move ordering:** TT move, then moves that go out, then by score.
//! - **Leaves:** at the depth limit, both sides play out greedily (best score) to
//!   the end of the game. A subtree that never hits the depth limit is *exact*;
//!   when the whole root is exact the endgame is solved and deepening stops.
//!
//! Game-end rules match `game.rs`: going out earns 2 × the opponent's rack (they
//! lose it, you gain it); two passes in a row with the bag empty end the game and
//! each side loses its own rack.

use crate::board::{best_by, moves_from, Analysis, Board, Move, SIZE};
use crate::rng::Rng;
use crate::tiles::*;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

struct Zobrist {
    sq: Vec<[u64; 52]>,
    rack: [[[u64; 8]; 27]; 2],
    side: u64,
    passed: u64,
}

fn zobrist() -> &'static Zobrist {
    static Z: OnceLock<Zobrist> = OnceLock::new();
    Z.get_or_init(|| {
        let mut rng = Rng::new(0x2B5E_EDED);
        let mut z = Zobrist { sq: vec![[0; 52]; SIZE * SIZE], rack: [[[0; 8]; 27]; 2], side: rng.next_u64(), passed: rng.next_u64() };
        for s in z.sq.iter_mut() {
            for v in s.iter_mut() {
                *v = rng.next_u64();
            }
        }
        for p in z.rack.iter_mut() {
            for t in p.iter_mut() {
                for v in t.iter_mut() {
                    *v = rng.next_u64();
                }
            }
        }
        z
    })
}

#[inline]
fn sq_key(r: usize, c: usize, sq: u8) -> u64 {
    let code = sq_letter(sq) as usize + if sq & BLANK_BIT != 0 { 26 } else { 0 };
    zobrist().sq[r * SIZE + c][code]
}

fn board_key(b: &Board) -> u64 {
    let mut h = 0;
    for r in 0..SIZE {
        for c in 0..SIZE {
            if b.grid[r][c] != EMPTY {
                h ^= sq_key(r, c, b.grid[r][c]);
            }
        }
    }
    h
}

/// Hash delta of placing `m`; also identifies the move in the TT. Pass = 1.
fn move_key(m: Option<&Move>) -> u64 {
    match m {
        None => 1,
        Some(m) => m.tiles.iter().fold(0, |h, &(r, c, sq)| h ^ sq_key(r, c, sq)),
    }
}

fn rack_key(racks: &[Rack; 2]) -> u64 {
    let z = zobrist();
    let mut h = 0;
    for p in 0..2 {
        for t in 0..27 {
            h ^= z.rack[p][t][(racks[p].counts[t] as usize).min(7)];
        }
    }
    h
}

const EXACT: u8 = 0;
const LOWER: u8 = 1;
const UPPER: u8 = 2;
const SOLVED_DEPTH: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct TtEntry {
    depth: u32,
    value: i32,
    flag: u8,
    best: u64,
}

/// One root option. `value` is exact for the best line and an upper bound for
/// the others (alpha-beta only proves they are no better).
#[derive(Clone, Debug)]
pub struct RootLine {
    pub mv: Option<Move>,
    pub value: i32,
    pub upper_bound: bool,
}

#[derive(Clone, Debug)]
pub struct Solution {
    /// Best first. Empty only if `min_depth == 0` and depth 1 never finished.
    pub lines: Vec<RootLine>,
    /// Value for the side to move (exact when `solved`).
    pub value: i32,
    /// Deepest fully searched iteration (0 = greedy playout only).
    pub depth: u32,
    /// Every line was searched to the end of the game.
    pub solved: bool,
    pub nodes: u64,
}

struct Search<'a> {
    g: &'a crate::gaddag::Gaddag,
    deadline: Instant,
    tt: HashMap<u64, TtEntry>,
    nodes: u64,
    aborted: bool,
    /// Abort checks are disabled while the mandatory first iteration runs.
    can_abort: bool,
}

/// Value of the game end for `mover` when the rack `mover` holds and `other`
/// holds are left after two passes.
#[inline]
fn both_pass_value(mover: &Rack, other: &Rack) -> i32 {
    other.value() - mover.value()
}

impl Search<'_> {
    #[inline]
    fn tick(&mut self) {
        self.nodes += 1;
        if self.can_abort && self.nodes % 256 == 0 && Instant::now() > self.deadline {
            self.aborted = true;
        }
    }

    /// Both sides play their best-scoring move until the game ends.
    fn playout(&mut self, board: &Board, an: &Analysis, racks: [Rack; 2], side: usize, passes: u8) -> i32 {
        let mut b = board.clone();
        let mut an = an.clone();
        let (mut r, mut s, mut passes) = (racks, side, passes);
        let mut pts = [0i32; 2];
        for _ in 0..16 {
            self.tick();
            match best_by(self.g, &an, &r[s], |m| m.score as f64) {
                Some((m, _)) => {
                    b.place(&m);
                    an = an.after(&b, self.g, &m);
                    pts[s] += m.score;
                    r[s] = r[s].minus(&m.used());
                    passes = 0;
                    if r[s].is_empty() {
                        let left = r[1 - s].value();
                        pts[s] += left;
                        pts[1 - s] -= left;
                        break;
                    }
                }
                None => {
                    passes += 1;
                    if passes >= 2 {
                        pts[0] -= r[0].value();
                        pts[1] -= r[1].value();
                        break;
                    }
                }
            }
            s = 1 - s;
        }
        pts[side] - pts[1 - side]
    }

    /// Returns (value for the side to move, exact?).
    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        board: &mut Board,
        an: &Analysis,
        bkey: u64,
        racks: [Rack; 2],
        side: usize,
        passes: u8,
        depth: u32,
        mut alpha: i32,
        mut beta: i32,
    ) -> (i32, bool) {
        self.tick();
        if self.aborted {
            return (0, false);
        }
        let z = zobrist();
        let key = bkey ^ rack_key(&racks) ^ if side == 1 { z.side } else { 0 } ^ if passes > 0 { z.passed } else { 0 };
        let mut tt_best = 0;
        if let Some(e) = self.tt.get(&key).copied() {
            tt_best = e.best;
            if e.depth >= depth {
                let exact = e.depth == SOLVED_DEPTH;
                match e.flag {
                    EXACT => return (e.value, exact),
                    LOWER => alpha = alpha.max(e.value),
                    _ => beta = beta.min(e.value),
                }
                if alpha >= beta {
                    return (e.value, exact);
                }
            }
        }
        if depth == 0 {
            return (self.playout(board, an, racks, side, passes), false);
        }

        let (mover, other) = (racks[side], racks[1 - side]);
        let mut moves: Vec<Option<Move>> = moves_from(self.g, an, &mover).into_iter().map(Some).collect();
        moves.push(None);
        order(&mut moves, &mover, tt_best);

        let alpha0 = alpha;
        let (mut best, mut best_key, mut all_exact) = (i32::MIN, 0, true);
        for mv in &moves {
            let (v, exact) = match mv {
                Some(m) => {
                    let left = mover.minus(&m.used());
                    if left.is_empty() {
                        (m.score + 2 * other.value(), true)
                    } else {
                        board.place(m);
                        let child = an.after(board, self.g, m);
                        let mut next = racks;
                        next[side] = left;
                        let (cv, ce) = self.negamax(board, &child, bkey ^ move_key(Some(m)), next, 1 - side, 0, depth - 1, -beta, -alpha);
                        board.unplace(m);
                        (m.score - cv, ce)
                    }
                }
                None if passes > 0 => (both_pass_value(&mover, &other), true),
                None => {
                    let (cv, ce) = self.negamax(board, an, bkey, racks, 1 - side, 1, depth - 1, -beta, -alpha);
                    (-cv, ce)
                }
            };
            if self.aborted {
                return (0, false);
            }
            all_exact &= exact;
            if v > best {
                best = v;
                best_key = move_key(mv.as_ref());
            }
            alpha = alpha.max(v);
            if alpha >= beta {
                break;
            }
        }
        let flag = if best <= alpha0 {
            UPPER
        } else if best >= beta {
            LOWER
        } else {
            EXACT
        };
        if self.tt.len() > 4_000_000 {
            self.tt.clear();
        }
        self.tt.insert(key, TtEntry { depth: if all_exact { SOLVED_DEPTH } else { depth }, value: best, flag, best: best_key });
        (best, all_exact)
    }
}

/// TT move first, then moves that go out (highest score first), then by score.
fn order(moves: &mut [Option<Move>], mover: &Rack, tt_best: u64) {
    let n = mover.len();
    moves.sort_by_key(|m| {
        let k = move_key(m.as_ref());
        let tier = if tt_best != 0 && k == tt_best {
            0
        } else if m.as_ref().is_some_and(|m| m.tiles.len() == n) {
            1
        } else {
            2
        };
        (tier, -m.as_ref().map_or(-1, |m| m.score))
    });
}

/// Solve the endgame for `side` to move. `passes` = 1 if the opponent just passed.
/// Iterations at or below `min_depth` always finish, whatever the deadline
/// (`min_depth = 0` means only the greedy playout is guaranteed).
pub fn solve(
    g: &crate::gaddag::Gaddag,
    board: &Board,
    racks: [Rack; 2],
    side: usize,
    passes: u8,
    deadline: Instant,
    min_depth: u32,
    max_depth: u32,
) -> Solution {
    let mut s = Search { g, deadline, tt: HashMap::new(), nodes: 0, aborted: false, can_abort: false };
    let mut b = board.clone();
    let an0 = Analysis::new(&b, g);
    let bkey = board_key(&b);
    let mut sol = Solution { lines: Vec::new(), value: 0, depth: 0, solved: false, nodes: 0 };
    if min_depth == 0 {
        sol.value = s.playout(&b, &an0, racks, side, passes);
        if Instant::now() > deadline {
            sol.nodes = s.nodes;
            return sol;
        }
    }

    let (mover, other) = (racks[side], racks[1 - side]);
    let mut moves: Vec<Option<Move>> = moves_from(g, &an0, &mover).into_iter().map(Some).collect();
    moves.push(None);
    order(&mut moves, &mover, 0);

    for depth in 1..=max_depth.max(1) {
        s.can_abort = depth > min_depth;
        let mut alpha = i32::MIN + 1;
        let mut lines = Vec::with_capacity(moves.len());
        let mut all_exact = true;
        for mv in &moves {
            let (v, exact) = match mv {
                Some(m) => {
                    let left = mover.minus(&m.used());
                    if left.is_empty() {
                        (m.score + 2 * other.value(), true)
                    } else {
                        b.place(m);
                        let child = an0.after(&b, g, m);
                        let mut next = racks;
                        next[side] = left;
                        let (cv, ce) = s.negamax(&mut b, &child, bkey ^ move_key(Some(m)), next, 1 - side, 0, depth - 1, i32::MIN + 1, -alpha);
                        b.unplace(m);
                        (m.score - cv, ce)
                    }
                }
                None if passes > 0 => (both_pass_value(&mover, &other), true),
                None => {
                    let (cv, ce) = s.negamax(&mut b, &an0, bkey, racks, 1 - side, 1, depth - 1, i32::MIN + 1, -alpha);
                    (-cv, ce)
                }
            };
            if s.aborted {
                break;
            }
            all_exact &= exact;
            lines.push(RootLine { mv: mv.clone(), value: v, upper_bound: v <= alpha });
            alpha = alpha.max(v);
        }
        if s.aborted {
            break;
        }
        lines.sort_by_key(|l| (l.upper_bound, -l.value));
        moves = lines.iter().map(|l| l.mv.clone()).collect();
        sol.value = lines[0].value;
        sol.lines = lines;
        sol.depth = depth;
        sol.solved = all_exact;
        if all_exact {
            break;
        }
    }
    sol.nodes = s.nodes;
    sol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::generate_moves;
    use crate::gaddag::Gaddag;

    /// Plain minimax with no pruning, no TT and no depth limit.
    fn brute(g: &Gaddag, board: &mut Board, racks: [Rack; 2], side: usize, passes: u8) -> i32 {
        let (mover, other) = (racks[side], racks[1 - side]);
        let mut best = if passes > 0 {
            both_pass_value(&mover, &other)
        } else {
            -brute(g, board, racks, 1 - side, 1)
        };
        for m in generate_moves(g, board, &mover) {
            let left = mover.minus(&m.used());
            let v = if left.is_empty() {
                m.score + 2 * other.value()
            } else {
                board.place(&m);
                let mut next = racks;
                next[side] = left;
                let v = m.score - brute(g, board, next, 1 - side, 0);
                board.unplace(&m);
                v
            };
            best = best.max(v);
        }
        best
    }

    #[test]
    fn matches_brute_force_minimax() {
        let g = Gaddag::build([
            "AT", "TA", "AX", "XI", "TAX", "TAXI", "AI", "IT", "TI", "QI", "ZA", "ZAX", "AA", "ATT", "TAT", "IS", "SI", "ITS",
            "SIT", "SAT", "AS", "TAS", "TIS", "AXIS", "TAXIS", "QAT", "QATS", "ZIT", "ZITS", "ZITI", "ZAS",
        ]);
        let base = {
            let mut b = Board::new();
            for (i, ch) in "TAXI".chars().enumerate() {
                b.grid[7][5 + i] = sq_from_char(ch).unwrap();
            }
            b
        };
        let cases = [("QTS", "ZIA"), ("SAT", "Z"), ("ZQ", "IST"), ("AIS", "TTZ"), ("QZ", "AI"), ("I", "QZST")];
        for (a, b) in cases {
            let racks = [Rack::parse(a).unwrap(), Rack::parse(b).unwrap()];
            let mut bd = base.clone();
            let want = brute(&g, &mut bd, racks, 0, 0);
            let far = Instant::now() + std::time::Duration::from_secs(60);
            let sol = solve(&g, &base, racks, 0, 0, far, 1, 30);
            assert!(sol.solved, "{a} vs {b} not solved");
            assert_eq!(sol.value, want, "{a} vs {b}");
            assert_eq!(sol.lines[0].value, want);
        }
    }
}

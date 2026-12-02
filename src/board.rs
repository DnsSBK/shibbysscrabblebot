//! Board, move generation (GADDAG anchor algorithm) and scoring.
//!
//! Generation is split in two phases so the opponent simulations are cheap:
//! `Analysis::new` computes anchors, cross-check sets and cross-word scores for a
//! board once; `for_each_move` then enumerates moves for any number of racks on
//! that board without allocating per move.

use crate::gaddag::{Gaddag, Node, LETTER_BITS, SEP};
use crate::tiles::*;
use std::fmt;

pub const SIZE: usize = 15;
pub const CENTER: usize = 7;

/// T = triple word, D = double word, t = triple letter, d = double letter.
const PREMIUM: [&[u8; SIZE]; SIZE] = [
    b"T..d...T...d..T",
    b".D...t...t...D.",
    b"..D...d.d...D..",
    b"d..D...d...D..d",
    b"....D.....D....",
    b".t...t...t...t.",
    b"..d...d.d...d..",
    b"T..d...D...d..T",
    b"..d...d.d...d..",
    b".t...t...t...t.",
    b"....D.....D....",
    b"d..D...d...D..d",
    b"..D...d.d...D..",
    b".D...t...t...D.",
    b"T..d...T...d..T",
];

/// (letter multiplier, word multiplier)
#[inline]
pub fn multipliers(r: usize, c: usize) -> (i32, i32) {
    match PREMIUM[r][c] {
        b'd' => (2, 1),
        b't' => (3, 1),
        b'D' => (1, 2),
        b'T' => (1, 3),
        _ => (1, 1),
    }
}

#[derive(Clone)]
pub struct Board {
    pub grid: [[u8; SIZE]; SIZE],
}

impl Default for Board {
    fn default() -> Self {
        Board { grid: [[EMPTY; SIZE]; SIZE] }
    }
}

impl Board {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.grid.iter().flatten().all(|&s| s == EMPTY)
    }

    pub fn place(&mut self, m: &Move) {
        for &(r, c, sq) in &m.tiles {
            assert_eq!(self.grid[r][c], EMPTY, "square {r},{c} already occupied");
            self.grid[r][c] = sq;
        }
    }

    /// Undo `place`.
    pub fn unplace(&mut self, m: &Move) {
        for &(r, c, _) in &m.tiles {
            self.grid[r][c] = EMPTY;
        }
    }

    pub fn with_move(&self, m: &Move) -> Board {
        let mut b = self.clone();
        b.place(m);
        b
    }

    /// Tile counts on the board, blanks counted under `BLANK`.
    pub fn tile_counts(&self) -> [u8; 27] {
        let mut counts = [0u8; 27];
        for &sq in self.grid.iter().flatten() {
            if sq != EMPTY {
                counts[sq_rack_index(sq)] += 1;
            }
        }
        counts
    }

    /// 15 rows of 15 cells. A letter is a tile (lowercase = blank); any other
    /// character (`.`, `-`, `_`) is an empty square. Rows may also be written with a
    /// space between cells. Blank lines and `#` comments are skipped.
    pub fn parse(text: &str) -> Result<Board, String> {
        let mut b = Board::new();
        let lines: Vec<&str> = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        if lines.len() != SIZE {
            return Err(format!("board needs {SIZE} rows, found {}", lines.len()));
        }
        for (r, line) in lines.iter().enumerate() {
            let mut cells: Vec<char> = line.chars().collect();
            if cells.len() == 2 * SIZE - 1 {
                cells = cells.into_iter().step_by(2).collect();
            }
            if cells.len() != SIZE {
                return Err(format!("row {} has {} cells, expected {SIZE}", r + 1, cells.len()));
            }
            for (c, &ch) in cells.iter().enumerate() {
                if let Some(sq) = sq_from_char(ch) {
                    b.grid[r][c] = sq;
                }
            }
        }
        Ok(b)
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "   ")?;
        for c in 0..SIZE {
            write!(f, " {}", (b'A' + c as u8) as char)?;
        }
        writeln!(f)?;
        for r in 0..SIZE {
            write!(f, "{:>2} ", r + 1)?;
            for c in 0..SIZE {
                let sq = self.grid[r][c];
                let ch = if sq != EMPTY {
                    sq_char(sq)
                } else {
                    match PREMIUM[r][c] {
                        b'.' => '·',
                        p => p as char,
                    }
                };
                write!(f, " {ch}")?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub horizontal: bool,
    pub row: usize,
    pub col: usize,
    /// Main word, every square (existing + new), blanks with `BLANK_BIT`.
    pub word: Vec<u8>,
    /// Newly placed tiles: (row, col, square).
    pub tiles: Vec<(usize, usize, u8)>,
    pub score: i32,
}

impl Move {
    /// Scrabble notation: `8H` = row 8 col H across; `H8` = down.
    pub fn coord(&self) -> String {
        let (r, c) = ((self.row + 1).to_string(), (b'A' + self.col as u8) as char);
        if self.horizontal {
            format!("{r}{c}")
        } else {
            format!("{c}{r}")
        }
    }

    pub fn word_string(&self) -> String {
        self.word.iter().map(|&s| sq_char(s)).collect()
    }

    /// The rack tiles this move consumes.
    pub fn used(&self) -> Rack {
        let mut r = Rack::default();
        for &(_, _, sq) in &self.tiles {
            r.add(sq_rack_index(sq));
        }
        r
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:>4} {:<15} {:>4}", self.coord(), self.word_string(), self.score)
    }
}

// --------------------------------------------------------------------------- //
// Per-board precomputation
// --------------------------------------------------------------------------- //

/// One row (horizontal pass) or column (vertical pass) of the board.
#[derive(Clone, PartialEq, Debug)]
pub struct LineInfo {
    row: [u8; SIZE],
    /// Letters allowed on each empty square by the perpendicular word.
    cross: [u32; SIZE],
    /// Whether placing here forms a perpendicular word.
    has_cross: [bool; SIZE],
    /// Face value of the existing tiles of that perpendicular word.
    cross_score: [i32; SIZE],
    anchor: [bool; SIZE],
    any_anchor: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Analysis {
    lines: [Vec<LineInfo>; 2], // [horizontal, vertical]
    first_move: bool,
}

/// Compute one line: row `r` of the horizontal pass, or column `r` of the vertical pass.
fn line_info(board: &Board, g: &Gaddag, horizontal: bool, r: usize, first_move: bool) -> LineInfo {
    // line `r`, position `c` -> board square
    let at = |r: usize, c: usize| if horizontal { board.grid[r][c] } else { board.grid[c][r] };
    let mut li = LineInfo {
        row: [EMPTY; SIZE],
        cross: [LETTER_BITS; SIZE],
        has_cross: [false; SIZE],
        cross_score: [0; SIZE],
        anchor: [false; SIZE],
        any_anchor: false,
    };
    let mut above = [0u8; SIZE];
    let mut below = [0u8; SIZE];
    for c in 0..SIZE {
        li.row[c] = at(r, c);
        if li.row[c] != EMPTY {
            continue;
        }
        let mut score = 0;
        let mut top = r;
        while top > 0 && at(top - 1, c) != EMPTY {
            top -= 1;
        }
        let na = r - top;
        for (k, rr) in (top..r).enumerate() {
            above[k] = sq_letter(at(rr, c));
            score += sq_value(at(rr, c));
        }
        let mut nb = 0;
        let mut rr = r + 1;
        while rr < SIZE && at(rr, c) != EMPTY {
            below[nb] = sq_letter(at(rr, c));
            score += sq_value(at(rr, c));
            nb += 1;
            rr += 1;
        }
        let along = (c > 0 && at(r, c - 1) != EMPTY) || (c + 1 < SIZE && at(r, c + 1) != EMPTY);
        if na > 0 || nb > 0 {
            li.has_cross[c] = true;
            li.cross_score[c] = score;
            li.cross[c] = g.cross_set(&above[..na], &below[..nb]);
        }
        li.anchor[c] = if first_move { r == CENTER && c == CENTER } else { li.has_cross[c] || along };
        li.any_anchor |= li.anchor[c];
    }
    li
}

impl Analysis {
    pub fn new(board: &Board, g: &Gaddag) -> Analysis {
        let first_move = board.is_empty();
        let mk = |h: bool| (0..SIZE).map(|r| line_info(board, g, h, r, first_move)).collect();
        Analysis { lines: [mk(true), mk(false)], first_move }
    }

    /// Analysis of `after` = the analysed board plus move `m`, recomputing only
    /// the lines `m` can change: for each new tile, its own row and column (the
    /// contents and anchors change) and the lines through the empty squares at
    /// both ends of the runs it joins (their cross-checks change).
    pub fn after(&self, after: &Board, g: &Gaddag, m: &Move) -> Analysis {
        if self.first_move {
            return Analysis::new(after, g);
        }
        let [rows, cols] = changed_lines(after, m);
        let mut an = Analysis { lines: [self.lines[0].clone(), self.lines[1].clone()], first_move: false };
        for i in 0..SIZE {
            if rows[i] {
                an.lines[0][i] = line_info(after, g, true, i, false);
            }
            if cols[i] {
                an.lines[1][i] = line_info(after, g, false, i, false);
            }
        }
        an
    }

    pub fn is_first_move(&self) -> bool {
        self.first_move
    }
}

/// The lines whose `LineInfo` move `m` can change ([horizontal-pass rows,
/// vertical-pass columns]), given the board `after` it was played. Every other
/// line keeps exactly the same moves, with the same scores.
pub fn changed_lines(after: &Board, m: &Move) -> [[bool; SIZE]; 2] {
    {
        let mut rows = [false; SIZE]; // horizontal-pass lines to redo
        let mut cols = [false; SIZE]; // vertical-pass lines to redo
        for &(r, c, _) in &m.tiles {
            rows[r] = true;
            cols[c] = true;
            // empty ends of the vertical run through (r, c): their rows' cross-checks change
            let mut t = r;
            while t > 0 && after.grid[t - 1][c] != EMPTY {
                t -= 1;
            }
            if t > 0 {
                rows[t - 1] = true;
            }
            let mut b = r;
            while b + 1 < SIZE && after.grid[b + 1][c] != EMPTY {
                b += 1;
            }
            if b + 1 < SIZE {
                rows[b + 1] = true;
            }
            // empty ends of the horizontal run: their columns' cross-checks change
            let mut l = c;
            while l > 0 && after.grid[r][l - 1] != EMPTY {
                l -= 1;
            }
            if l > 0 {
                cols[l - 1] = true;
            }
            let mut rt = c;
            while rt + 1 < SIZE && after.grid[r][rt + 1] != EMPTY {
                rt += 1;
            }
            if rt + 1 < SIZE {
                cols[rt + 1] = true;
            }
        }
        [rows, cols]
    }
}

// --------------------------------------------------------------------------- //
// Generation
// --------------------------------------------------------------------------- //

/// A generated move, borrowed from the generator's scratch state.
pub struct MoveView<'a> {
    pub horizontal: bool,
    pub line: usize,
    pub start: usize,
    pub end: usize,
    pub score: i32,
    /// Tiles left on the rack after this move (before drawing).
    pub leave: &'a Rack,
    /// Index of `leave` among the sub-racks of the searched rack, below
    /// `LEAVE_SLOTS` (see `score_plus_leave`).
    pub leave_idx: usize,
    cur: &'a [u8; SIZE],
    orig: &'a [u8; SIZE],
}

impl MoveView<'_> {
    pub fn to_move(&self) -> Move {
        let pos = |c: usize| if self.horizontal { (self.line, c) } else { (c, self.line) };
        let (row, col) = pos(self.start);
        Move {
            horizontal: self.horizontal,
            row,
            col,
            word: self.cur[self.start..=self.end].to_vec(),
            tiles: (self.start..=self.end)
                .filter(|&c| self.orig[c] == EMPTY)
                .map(|c| {
                    let (r, cc) = pos(c);
                    (r, cc, self.cur[c])
                })
                .collect(),
            score: self.score,
        }
    }
}

struct Gen<'a, F> {
    g: &'a Gaddag,
    info: &'a LineInfo,
    horizontal: bool,
    line: usize,
    anchor: usize,
    cur: [u8; SIZE],
    rack: Rack,
    /// Letters (not the blank) with at least one copy on `rack`.
    rack_bits: u32,
    /// Mixed-radix index of the current rack's sub-rack: sum of count × stride.
    leave_idx: usize,
    stride: [u16; 27],
    nplaced: usize,
    /// Premiums of the current line: (letter multiplier, word multiplier).
    mult: [(i32, i32); SIZE],
    /// Running score of the tiles on the path so far: main-word face value
    /// (letter premiums applied), product of word multipliers, cross words.
    main: i32,
    word_mult: i32,
    cross_total: i32,
    f: F,
}

impl<F: FnMut(&MoveView)> Gen<'_, F> {
    /// The score of the current word (without the bingo bonus), summed square
    /// by square: checks the running totals in debug builds.
    fn score_from_scratch(&self, start: usize, end: usize) -> i32 {
        let info = self.info;
        let (mut main, mut word_mult, mut cross_total) = (0, 1, 0);
        for c in start..=end {
            let sq = self.cur[c];
            if info.row[c] != EMPTY {
                main += sq_value(sq);
                continue;
            }
            // premium squares only count for newly placed tiles
            let (lm, wm) = if self.horizontal { multipliers(self.line, c) } else { multipliers(c, self.line) };
            let v = sq_value(sq) * lm;
            main += v;
            word_mult *= wm;
            if info.has_cross[c] {
                cross_total += (info.cross_score[c] + v) * wm;
            }
        }
        main * word_mult + cross_total
    }

    fn gen(&mut self, pos: usize, node: Node, leftmost: usize) {
        let sq = self.info.row[pos];
        if sq != EMPTY {
            if let Some(n) = self.g.child(node, sq_letter(sq)) {
                let v = sq_value(sq);
                self.main += v;
                self.go_on(pos, n, leftmost);
                self.main -= v;
            }
            return;
        }
        let has_blank = self.rack.counts[BLANK] > 0;
        if self.rack_bits == 0 && !has_blank {
            return;
        }
        let options = self.g.letters(node) & self.info.cross[pos];
        if options == 0 {
            return;
        }
        let (lm, wm) = self.mult[pos];
        let (has_cross, cross_score) = (self.info.has_cross[pos], self.info.cross_score[pos]);
        self.word_mult *= wm;
        // only letters actually on the rack
        let mut bits = options & self.rack_bits;
        while bits != 0 {
            let l = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.rack.counts[l] -= 1;
            if self.rack.counts[l] == 0 {
                self.rack_bits &= !(1 << l);
            }
            self.leave_idx -= self.stride[l] as usize;
            self.nplaced += 1;
            self.cur[pos] = l as u8;
            let v = LETTER_VALUES[l] * lm;
            let x = if has_cross { (cross_score + v) * wm } else { 0 };
            self.main += v;
            self.cross_total += x;
            let n = self.g.child(node, l as u8).unwrap();
            self.go_on(pos, n, leftmost);
            self.main -= v;
            self.cross_total -= x;
            self.nplaced -= 1;
            self.leave_idx += self.stride[l] as usize;
            self.rack.counts[l] += 1;
            self.rack_bits |= 1 << l;
        }
        if has_blank {
            self.rack.counts[BLANK] -= 1;
            self.leave_idx -= self.stride[BLANK] as usize;
            self.nplaced += 1;
            // a blank scores 0 itself; its cross word still counts
            let x = if has_cross { cross_score * wm } else { 0 };
            self.cross_total += x;
            let mut bits = options;
            while bits != 0 {
                let l = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                self.cur[pos] = l | BLANK_BIT;
                let n = self.g.child(node, l).unwrap();
                self.go_on(pos, n, leftmost);
            }
            self.cross_total -= x;
            self.nplaced -= 1;
            self.leave_idx += self.stride[BLANK] as usize;
            self.rack.counts[BLANK] += 1;
        }
        self.word_mult /= wm;
        self.cur[pos] = EMPTY;
    }

    fn go_on(&mut self, pos: usize, node: Node, leftmost: usize) {
        let row = &self.info.row;
        let anchor = self.anchor;
        if pos <= anchor {
            // growing left from the anchor
            let left_clear = pos == 0 || row[pos - 1] == EMPTY;
            let right_clear = anchor == SIZE - 1 || row[anchor + 1] == EMPTY;
            let sep = self.g.child(node, SEP);
            if let Some(s) = sep {
                if self.g.is_terminal(s) && left_clear && right_clear {
                    self.record(pos, anchor);
                }
            }
            // keep going left, but never onto another empty anchor (avoids duplicates)
            if pos > 0 && (row[pos - 1] != EMPTY || !self.info.anchor[pos - 1]) {
                self.gen(pos - 1, node, 0);
            }
            // cross the separator and grow right of the anchor
            if let Some(s) = sep {
                if left_clear && anchor < SIZE - 1 {
                    self.gen(anchor + 1, s, pos);
                }
            }
        } else {
            let right_clear = pos == SIZE - 1 || row[pos + 1] == EMPTY;
            if self.g.is_terminal(node) && right_clear {
                self.record(leftmost, pos);
            }
            if pos < SIZE - 1 {
                self.gen(pos + 1, node, leftmost);
            }
        }
    }

    fn record(&mut self, start: usize, end: usize) {
        let info = self.info;
        // A one-tile play that forms words both ways is found by both passes;
        // keep the horizontal copy.
        if !self.horizontal && self.nplaced == 1 {
            let p = (start..=end).find(|&c| info.row[c] == EMPTY).unwrap();
            if info.has_cross[p] {
                return;
            }
        }
        let bingo = if self.nplaced == RACK_SIZE { 50 } else { 0 };
        let score = self.main * self.word_mult + self.cross_total + bingo;
        debug_assert_eq!(score, self.score_from_scratch(start, end) + bingo);
        let view = MoveView {
            horizontal: self.horizontal,
            line: self.line,
            start,
            end,
            score,
            leave: &self.rack,
            leave_idx: self.leave_idx,
            cur: &self.cur,
            orig: &info.row,
        };
        (self.f)(&view);
    }
}

/// Sub-racks of a 7-tile rack: at most 2^7 (seven different tiles).
pub const LEAVE_SLOTS: usize = 1 << RACK_SIZE;

/// Strides of the mixed-radix sub-rack index, and the number of sub-racks.
/// The full rack has index `slots - 1`. A rack with more sub-racks than
/// `LEAVE_SLOTS` gets every stride 0 and index `usize::MAX` (not cached).
fn leave_strides(rack: &Rack) -> ([u16; 27], usize) {
    let mut stride = [0u16; 27];
    let mut slots = 1usize;
    for t in 0..27 {
        if rack.counts[t] > 0 {
            stride[t] = slots as u16;
            slots *= rack.counts[t] as usize + 1;
        }
    }
    if slots > LEAVE_SLOTS {
        return ([0; 27], 0);
    }
    (stride, slots)
}

/// Value function `score + leave_term(leave)` for one search, computing the
/// leave term once per distinct leave (at most `LEAVE_SLOTS` of them) instead
/// of once per move. Use a fresh one for every search: the cache is indexed
/// relative to the searched rack. Oversized racks are not cached.
pub fn score_plus_leave<L: FnMut(&Rack) -> f64>(mut leave_term: L) -> impl FnMut(&MoveView) -> f64 {
    let mut memo = [f64::NAN; LEAVE_SLOTS];
    move |m: &MoveView| {
        let v = if m.leave_idx < LEAVE_SLOTS {
            let slot = &mut memo[m.leave_idx];
            if slot.is_nan() {
                *slot = leave_term(m.leave);
            }
            *slot
        } else {
            leave_term(m.leave)
        };
        m.score as f64 + v
    }
}

/// Call `f` for every legal move of `rack` on the analysed board.
pub fn for_each_move<F: FnMut(&MoveView)>(g: &Gaddag, an: &Analysis, rack: &Rack, f: F) {
    for_each_move_in(g, an, rack, &[[true; SIZE]; 2], f)
}

/// `for_each_move`, restricted to the lines marked in `lines` ([rows, columns]).
pub fn for_each_move_in<F: FnMut(&MoveView)>(g: &Gaddag, an: &Analysis, rack: &Rack, lines: &[[bool; SIZE]; 2], f: F) {
    let passes = if an.first_move { 1 } else { 2 }; // first move: vertical = transpose of horizontal
    let (stride, slots) = leave_strides(rack);
    let mut gen = Gen {
        g,
        info: &an.lines[0][0],
        horizontal: true,
        line: 0,
        anchor: 0,
        cur: [EMPTY; SIZE],
        rack: *rack,
        rack_bits: (0..BLANK).filter(|&l| rack.counts[l] > 0).fold(0, |b, l| b | 1 << l),
        leave_idx: slots.wrapping_sub(1),
        stride,
        mult: [(1, 1); SIZE],
        main: 0,
        word_mult: 1,
        cross_total: 0,
        nplaced: 0,
        f,
    };
    for o in 0..passes {
        for (line, info) in an.lines[o].iter().enumerate() {
            if !info.any_anchor || !lines[o][line] {
                continue;
            }
            gen.info = info;
            gen.horizontal = o == 0;
            gen.line = line;
            gen.cur = info.row;
            gen.mult = std::array::from_fn(|c| if o == 0 { multipliers(line, c) } else { multipliers(c, line) });
            for a in 0..SIZE {
                if info.anchor[a] {
                    gen.anchor = a;
                    gen.gen(a, g.root(), 0);
                }
            }
        }
    }
}

/// All legal moves, best score first.
pub fn generate_moves(g: &Gaddag, board: &Board, rack: &Rack) -> Vec<Move> {
    moves_from(g, &Analysis::new(board, g), rack)
}

/// All legal moves on an already analysed board, best score first.
pub fn moves_from(g: &Gaddag, an: &Analysis, rack: &Rack) -> Vec<Move> {
    let mut moves = Vec::new();
    for_each_move(g, an, rack, |m| moves.push(m.to_move()));
    moves.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| b.tiles.len().cmp(&a.tiles.len())));
    moves
}

/// The move maximising `value`, with that value. `None` if there is no legal move.
pub fn best_by<V: FnMut(&MoveView) -> f64>(g: &Gaddag, an: &Analysis, rack: &Rack, mut value: V) -> Option<(Move, f64)> {
    let mut best: Option<(Move, f64)> = None;
    for_each_move(g, an, rack, |m| {
        let v = value(m);
        if best.as_ref().is_none_or(|(_, b)| v > *b) {
            best = Some((m.to_move(), v));
        }
    });
    best
}

/// The best move by `value` on each line ([rows, columns]), for reuse across
/// boards that differ from this one only in a few lines (see `changed_lines`).
pub type LineBests = [[Option<(f64, Move)>; SIZE]; 2];

pub fn line_bests<V: FnMut(&MoveView) -> f64>(g: &Gaddag, an: &Analysis, rack: &Rack, mut value: V) -> LineBests {
    let mut out: LineBests = Default::default();
    for_each_move(g, an, rack, |m| {
        let v = value(m);
        let slot = &mut out[!m.horizontal as usize][m.line];
        if slot.as_ref().is_none_or(|(b, _)| v > *b) {
            *slot = Some((v, m.to_move()));
        }
    });
    out
}

/// The best move by `value` on a board that differs from the one `base` was
/// computed on only in the `changed` lines: those are generated afresh on `an`,
/// the rest come from `base`. Equal to `best_by` on `an` (up to ties).
pub fn best_by_reusing<V: FnMut(&MoveView) -> f64>(
    g: &Gaddag,
    an: &Analysis,
    rack: &Rack,
    base: &LineBests,
    changed: &[[bool; SIZE]; 2],
    mut value: V,
) -> Option<(Move, f64)> {
    let mut best: Option<(Move, f64)> = None;
    for o in 0..2 {
        for line in 0..SIZE {
            if changed[o][line] {
                continue;
            }
            if let Some((v, m)) = &base[o][line] {
                if best.as_ref().is_none_or(|(_, b)| *v > *b) {
                    best = Some((m.clone(), *v));
                }
            }
        }
    }
    for_each_move_in(g, an, rack, changed, |m| {
        let v = value(m);
        if best.as_ref().is_none_or(|(_, b)| v > *b) {
            best = Some((m.to_move(), v));
        }
    });
    best
}

/// Best value of `value` over all moves, without building `Move`s.
pub fn best_value<V: FnMut(&MoveView) -> f64>(g: &Gaddag, an: &Analysis, rack: &Rack, mut value: V) -> Option<f64> {
    let mut best: Option<f64> = None;
    for_each_move(g, an, rack, |m| {
        let v = value(m);
        if best.is_none_or(|b| v > b) {
            best = Some(v);
        }
    });
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words() -> Gaddag {
        Gaddag::build(["CAT", "CATS", "AT", "SCAT", "ACT", "TA", "AS", "TAX", "AX", "XI", "TAXI", "TAXIS"])
    }

    #[test]
    fn opening_scores() {
        let g = words();
        let moves = generate_moves(&g, &Board::new(), &Rack::parse("TAXIS").unwrap());
        let best = &moves[0];
        assert_eq!(best.word_string(), "TAXIS");
        assert!(moves.iter().all(|m| m.tiles.iter().any(|&(r, c, _)| r == CENTER && c == CENTER)));
        // TAXIS at 8D: T on the 8D double letter, centre double word: (2+1+8+1+1)*2 = 26
        let m = moves.iter().find(|m| m.word_string() == "TAXIS" && m.col == 3).unwrap();
        assert_eq!(m.score, 26);
    }

    #[test]
    fn hooks_and_cross_words() {
        let g = words();
        let mut b = Board::new();
        // CAT across at 8G-8I
        for (i, ch) in "CAT".chars().enumerate() {
            b.grid[7][6 + i] = sq_from_char(ch).unwrap();
        }
        let moves = generate_moves(&g, &b, &Rack::parse("S").unwrap());
        // S hooks CATS (8J) or SCAT (8F), or plays AS down from the A
        let mut found: Vec<String> = moves.iter().map(|m| format!("{} {}", m.coord(), m.word_string())).collect();
        found.sort();
        assert_eq!(found, vec!["8F SCAT", "8G CATS", "H8 AS"]);
        // CATS / SCAT: 3+1+1+1 = 6 (8F and 8J are plain); AS: 1 + 1 = 2 (9H plain)
        let score = |w: &str| moves.iter().find(|m| m.word_string() == w).unwrap().score;
        assert_eq!((score("CATS"), score("SCAT"), score("AS")), (6, 6, 2));
    }

    #[test]
    fn incremental_analysis_matches_full() {
        // Every 2- and 3-letter string over AEIRST is a word: dense boards, many moves.
        let alpha = ['A', 'E', 'I', 'R', 'S', 'T'];
        let mut words = Vec::new();
        for a in alpha {
            for b in alpha {
                words.push(format!("{a}{b}"));
                for c in alpha {
                    words.push(format!("{a}{b}{c}"));
                }
            }
        }
        let g = Gaddag::build(words.iter().map(|s| s.as_str()));
        let mut rng = crate::rng::Rng::new(5);
        for _game in 0..5 {
            let mut board = Board::new();
            let mut an = Analysis::new(&board, &g);
            for _turn in 0..40 {
                let rack = Rack::parse(&(0..7).map(|_| alpha[rng.below(6)]).collect::<String>()).unwrap();
                let mut moves = Vec::new();
                for_each_move(&g, &an, &rack, |m| moves.push(m.to_move()));
                if moves.is_empty() {
                    break;
                }
                let m = &moves[rng.below(moves.len())];
                board.place(m);
                an = an.after(&board, &g, m);
                assert_eq!(an, Analysis::new(&board, &g), "after {}", m);
            }
        }
    }

    #[test]
    fn blanks_score_zero() {
        let g = words();
        let moves = generate_moves(&g, &Board::new(), &Rack::parse("TA?").unwrap());
        let m = moves.iter().find(|m| m.word_string() == "TAx").unwrap();
        assert_eq!(m.tiles.len(), 3);
        assert_eq!(m.score, 4); // (1+1+0)*2
    }

    #[test]
    fn reusing_line_bests_matches_full_search() {
        // Dense AEIRST words (as above), so boards fill up and lines interact.
        let alpha = ['A', 'E', 'I', 'R', 'S', 'T'];
        let mut words = Vec::new();
        for a in alpha {
            for b in alpha {
                words.push(format!("{a}{b}"));
                for c in alpha {
                    words.push(format!("{a}{b}{c}"));
                }
            }
        }
        let g = Gaddag::build(words.iter().map(|s| s.as_str()));
        let mut rng = crate::rng::Rng::new(7);
        let rack = |rng: &mut crate::rng::Rng| {
            let mut s: String = (0..6).map(|_| alpha[rng.below(6)]).collect();
            s.push(if rng.below(4) == 0 { '?' } else { alpha[rng.below(6)] });
            Rack::parse(&s).unwrap()
        };
        let mut checked = 0;
        for _game in 0..4 {
            let mut board = Board::new();
            let mut an0 = Analysis::new(&board, &g);
            for _turn in 0..25 {
                let mine = rack(&mut rng);
                let moves = moves_from(&g, &an0, &mine);
                if moves.is_empty() {
                    break;
                }
                if !an0.is_first_move() {
                    let opp = rack(&mut rng);
                    let value = |m: &MoveView| m.score as f64 + 0.37 * m.leave.len() as f64;
                    let base = line_bests(&g, &an0, &opp, value);
                    for k in 0..6 {
                        let m = &moves[rng.below(moves.len()).max(k.min(moves.len() - 1))];
                        let b1 = board.with_move(m);
                        let an1 = an0.after(&b1, &g, m);
                        let full = best_by(&g, &an1, &opp, value).map(|x| x.1);
                        let reused = best_by_reusing(&g, &an1, &opp, &base, &changed_lines(&b1, m), value).map(|x| x.1);
                        assert_eq!(full, reused, "candidate {m}");
                        checked += 1;
                    }
                }
                let m = &moves[rng.below(moves.len())];
                board.place(m);
                an0 = an0.after(&board, &g, m);
            }
        }
        assert!(checked > 200, "{checked}");
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    /// `WORDS=path cargo test --release bench_ -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_analysis_vs_movegen() {
        let text = std::fs::read_to_string(std::env::var("WORDS").unwrap()).unwrap();
        let g = Gaddag::build(text.lines());
        let mut rng = crate::rng::Rng::new(1);
        let mut bag: Vec<usize> = (0..27).flat_map(|i| std::iter::repeat_n(i, TILE_COUNTS[i] as usize)).collect();
        rng.shuffle(&mut bag);
        let mut board = Board::new();
        let mut an = Analysis::new(&board, &g);
        let (mut t_new, mut t_after, mut t_gen7, mut t_gen3, mut n) = (0.0, 0.0, 0.0, 0.0, 0);
        let (mut t_count, mut t_leave, mut moves7) = (0.0, 0.0, 0usize);
        let leaves = crate::leave::LeaveModel::default();
        let mut rack = Rack::default();
        for _ in 0..30 {
            while rack.len() < 7 && !bag.is_empty() {
                rack.add(bag.pop().unwrap());
            }
            let t = Instant::now();
            let best = best_by(&g, &an, &rack, |m| m.score as f64);
            t_gen7 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let mut k = 0usize;
            for_each_move(&g, &an, &rack, |_| k += 1);
            t_count += t.elapsed().as_secs_f64();
            moves7 += k;
            let t = Instant::now();
            let _ = best_value(&g, &an, &rack, |m| m.score as f64 + leaves.value(m.leave));
            t_leave += t.elapsed().as_secs_f64();
            let tiles = rack.tiles();
            let small = Rack::from_tiles(&tiles[..tiles.len().min(3)]);
            let t = Instant::now();
            let _ = best_by(&g, &an, &small, |m| m.score as f64);
            t_gen3 += t.elapsed().as_secs_f64();
            let Some((m, _)) = best else { break };
            board.place(&m);
            rack = rack.minus(&m.used());
            let t = Instant::now();
            let full = Analysis::new(&board, &g);
            t_new += t.elapsed().as_secs_f64();
            let t = Instant::now();
            an = an.after(&board, &g, &m);
            t_after += t.elapsed().as_secs_f64();
            assert_eq!(an, full);
            n += 1;
        }
        let us = |x: f64| x / n as f64 * 1e6;
        println!(
            "per move over {n} moves: Analysis::new {:.0} us, Analysis::after {:.0} us, movegen 7 tiles {:.0} us, movegen 3 tiles {:.0} us",
            us(t_new), us(t_after), us(t_gen7), us(t_gen3)
        );
        println!(
            "7 tiles: {} moves on average; enumerate only {:.0} us, best score+leave {:.0} us",
            moves7 / n.max(1),
            us(t_count),
            us(t_leave)
        );
    }
}

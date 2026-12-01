//! Tile constants, board-square encoding and racks.
//!
//! Letters are indices 0..26 (A..Z); index 26 (`BLANK`) is the blank in rack counts.
//! A board square is a `u8`: `EMPTY`, or a letter index, with `BLANK_BIT` set when
//! the letter was played with a blank (worth 0 points).

use std::fmt;

pub const BLANK: usize = 26;
pub const EMPTY: u8 = 0xFF;
pub const BLANK_BIT: u8 = 0x80;
pub const RACK_SIZE: usize = 7;

pub const LETTER_VALUES: [i32; 26] = [
    1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10,
];
/// A..Z then blank. Sums to 100.
pub const TILE_COUNTS: [u8; 27] = [
    9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2,
];

#[inline]
pub fn sq_letter(sq: u8) -> u8 {
    sq & 0x1F
}

#[inline]
pub fn sq_value(sq: u8) -> i32 {
    if sq & BLANK_BIT != 0 {
        0
    } else {
        LETTER_VALUES[(sq & 0x1F) as usize]
    }
}

/// Which rack slot a placed square came from (blank-played letters came from `BLANK`).
#[inline]
pub fn sq_rack_index(sq: u8) -> usize {
    if sq & BLANK_BIT != 0 {
        BLANK
    } else {
        (sq & 0x1F) as usize
    }
}

pub fn sq_char(sq: u8) -> char {
    let c = (b'A' + (sq & 0x1F)) as char;
    if sq & BLANK_BIT != 0 {
        c.to_ascii_lowercase()
    } else {
        c
    }
}

/// Uppercase = normal tile, lowercase = blank playing that letter.
pub fn sq_from_char(c: char) -> Option<u8> {
    match c {
        'A'..='Z' => Some(c as u8 - b'A'),
        'a'..='z' => Some((c as u8 - b'a') | BLANK_BIT),
        _ => None,
    }
}

pub fn index_char(i: usize) -> char {
    if i == BLANK {
        '?'
    } else {
        (b'A' + i as u8) as char
    }
}

/// Multiset of tiles: counts[0..26] letters, counts[26] blanks.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Debug)]
pub struct Rack {
    pub counts: [u8; 27],
}

impl Rack {
    pub fn parse(s: &str) -> Result<Rack, String> {
        let mut r = Rack::default();
        for ch in s.chars() {
            match ch {
                'A'..='Z' | 'a'..='z' => r.counts[(ch.to_ascii_uppercase() as u8 - b'A') as usize] += 1,
                '?' | '_' => r.counts[BLANK] += 1,
                _ => return Err(format!("invalid rack character {ch:?}")),
            }
        }
        Ok(r)
    }

    pub fn len(&self) -> usize {
        self.counts.iter().map(|&c| c as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Face value of the tiles (blanks are 0).
    pub fn value(&self) -> i32 {
        (0..26).map(|i| self.counts[i] as i32 * LETTER_VALUES[i]).sum()
    }

    pub fn add(&mut self, idx: usize) {
        self.counts[idx] += 1;
    }

    /// `self - other` (saturating per tile).
    pub fn minus(&self, other: &Rack) -> Rack {
        let mut r = *self;
        for i in 0..27 {
            r.counts[i] = r.counts[i].saturating_sub(other.counts[i]);
        }
        r
    }

    pub fn plus(&self, other: &Rack) -> Rack {
        let mut r = *self;
        for i in 0..27 {
            r.counts[i] += other.counts[i];
        }
        r
    }

    pub fn from_tiles(tiles: &[usize]) -> Rack {
        let mut r = Rack::default();
        for &t in tiles {
            r.add(t);
        }
        r
    }

    /// Expanded list of tile indices.
    pub fn tiles(&self) -> Vec<usize> {
        (0..27).flat_map(|i| std::iter::repeat(i).take(self.counts[i] as usize)).collect()
    }
}

impl fmt::Display for Rack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s: String = self.tiles().into_iter().map(index_char).collect();
        f.pad(&s)
    }
}

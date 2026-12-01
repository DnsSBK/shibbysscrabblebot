"""
Scrabble move generator built on a GADDAG (Gordon, 1994).

Usage:
    python scrabble_movegen.py words.txt            # demo: best moves for a rack
    python scrabble_movegen.py words.txt --selfplay # greedy bot plays itself

words.txt = one word per line (e.g. CSW21 or NWL2023). Blanks in racks are '?'.
On the board, letters played with a blank are stored lowercase.

Note: a pure-Python GADDAG of a full ~280k-word lexicon needs several GB of RAM.
For a prototype, use a subset (--max-words) or move the GADDAG into flat arrays
or a faster language once you understand the algorithm.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field

SEP = "+"  # GADDAG separator: reversed prefix + SEP + suffix
SIZE = 15
CENTER = 7

LETTER_VALUES = {
    **dict.fromkeys("AEILNORSTU", 1), **dict.fromkeys("DG", 2),
    **dict.fromkeys("BCMP", 3), **dict.fromkeys("FHVWY", 4),
    "K": 5, **dict.fromkeys("JX", 8), **dict.fromkeys("QZ", 10),
}
TILE_COUNTS = {
    "A": 9, "B": 2, "C": 2, "D": 4, "E": 12, "F": 2, "G": 3, "H": 2, "I": 9,
    "J": 1, "K": 1, "L": 4, "M": 2, "N": 6, "O": 8, "P": 2, "Q": 1, "R": 6,
    "S": 4, "T": 6, "U": 4, "V": 2, "W": 2, "X": 1, "Y": 2, "Z": 1, "?": 2,
}
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# T = triple word, D = double word, t = triple letter, d = double letter
_HALF = [
    "T..d...T...d..T",
    ".D...t...t...D.",
    "..D...d.d...D..",
    "d..D...d...D..d",
    "....D.....D....",
    ".t...t...t...t.",
    "..d...d.d...d..",
    "T..d...D...d..T",
]
PREMIUM = _HALF + _HALF[-2::-1]  # mirror rows 0-6 below the centre row
assert len(PREMIUM) == SIZE


def tile_value(ch: str) -> int:
    """Value of a tile on the board; lowercase = blank = 0 points."""
    return 0 if ch.islower() else LETTER_VALUES[ch]


def multipliers(r: int, c: int) -> tuple[int, int]:
    """(letter multiplier, word multiplier). The board is symmetric under transpose."""
    return {"d": (2, 1), "t": (3, 1), "D": (1, 2), "T": (1, 3)}.get(PREMIUM[r][c], (1, 1))


# --------------------------------------------------------------------------- #
# GADDAG
# --------------------------------------------------------------------------- #
class Node:
    __slots__ = ("children", "terminal")

    def __init__(self):
        self.children: dict[str, Node] = {}
        self.terminal = False


class Gaddag:
    """For a word w, store rev(w[:i]) + SEP + w[i:] for every i in 1..len(w).
    That lets generation start at any letter of a word (the anchor), grow left,
    then cross the separator and grow right."""

    def __init__(self, words):
        self.root = Node()
        self.words: set[str] = set()
        for w in words:
            self.add(w)

    def add(self, word: str) -> None:
        w = word.strip().upper()
        if len(w) < 2 or not w.isalpha() or not w.isascii():
            return
        self.words.add(w)
        for i in range(1, len(w) + 1):
            node = self.root
            for ch in w[:i][::-1] + SEP + w[i:]:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = node.children[ch] = Node()
                node = nxt
            node.terminal = True

    def __contains__(self, word: str) -> bool:
        return word.upper() in self.words


# --------------------------------------------------------------------------- #
# Moves and board
# --------------------------------------------------------------------------- #
@dataclass
class Move:
    word: str                 # main word, blanks lowercase
    row: int
    col: int
    direction: str            # "H" or "V"
    tiles: list[tuple[int, int, str]] = field(repr=False)  # new tiles (r, c, letter)
    score: int = 0

    def coord(self) -> str:
        """Scrabble notation: 8H = row 8, col H across; H8 = down."""
        r, c = str(self.row + 1), "ABCDEFGHIJKLMNO"[self.col]
        return r + c if self.direction == "H" else c + r

    def __str__(self):
        return f"{self.coord():>4} {self.word:<15} {self.score:>4}"


class Board:
    def __init__(self, gaddag: Gaddag):
        self.g = gaddag
        self.grid: list[list[str | None]] = [[None] * SIZE for _ in range(SIZE)]

    def is_empty(self) -> bool:
        return all(sq is None for row in self.grid for sq in row)

    def place(self, move: Move) -> None:
        for r, c, ch in move.tiles:
            assert self.grid[r][c] is None
            self.grid[r][c] = ch

    def __str__(self):
        lines = ["   " + " ".join("ABCDEFGHIJKLMNO")]
        for r in range(SIZE):
            cells = []
            for c in range(SIZE):
                sq = self.grid[r][c]
                p = PREMIUM[r][c]
                cells.append(sq if sq else ("·" if p == "." else p))
            lines.append(f"{r + 1:>2} " + " ".join(cells))
        return "\n".join(lines)

    # ---------------- move generation ---------------- #
    def generate(self, rack: str) -> list[Move]:
        """All legal moves for `rack`, best score first."""
        rack = "".join(sorted(rack.upper()))
        moves: dict[frozenset, Move] = {}
        transposed = [list(col) for col in zip(*self.grid)]
        for grid, direction in ((self.grid, "H"), (transposed, "V")):
            for m in self._generate_on(grid, direction, rack):
                key = frozenset(m.tiles)  # one-tile plays get found in both directions
                if key not in moves or moves[key].score < m.score:
                    moves[key] = m
        return sorted(moves.values(), key=lambda m: -m.score)

    def _generate_on(self, grid, direction, rack):
        """Generate horizontal moves on `grid` (a transposed grid gives vertical ones)."""
        board_empty = self.is_empty()
        out: list[Move] = []
        for r in range(SIZE):
            row = grid[r]
            checks, cross_scores = self._cross_checks(grid, r)
            is_anchor = [False] * SIZE
            for c in range(SIZE):
                if row[c] is not None:
                    continue
                if board_empty:
                    is_anchor[c] = (r == CENTER and c == CENTER)
                else:
                    is_anchor[c] = any(
                        0 <= rr < SIZE and 0 <= cc < SIZE and grid[rr][cc] is not None
                        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                    )
            for a in range(SIZE):
                if is_anchor[a]:
                    self._gen_from_anchor(grid, r, a, is_anchor, checks, cross_scores,
                                          rack, direction, out)
        return out

    def _cross_checks(self, grid, r):
        """For each empty square in row r: the set of letters that make a valid
        perpendicular word (None = no perpendicular neighbours, anything goes)
        and the points already on the board in that perpendicular word."""
        checks: list[set[str] | None] = [None] * SIZE
        scores = [0] * SIZE
        for c in range(SIZE):
            if grid[r][c] is not None:
                continue
            above, rr = "", r - 1
            while rr >= 0 and grid[rr][c] is not None:
                above = grid[rr][c] + above
                rr -= 1
            below, rr = "", r + 1
            while rr < SIZE and grid[rr][c] is not None:
                below += grid[rr][c]
                rr += 1
            if not above and not below:
                continue
            scores[c] = sum(tile_value(ch) for ch in above + below)
            a, b = above.upper(), below.upper()
            checks[c] = {L for L in ALPHABET if a + L + b in self.g.words}
        return checks, scores

    def _gen_from_anchor(self, grid, r, anchor, is_anchor, checks, cross_scores,
                         rack, direction, out):
        row = grid[r]

        def record(start, word, placed):
            score = self._score(r, start, word, placed, row, checks, cross_scores, direction)
            if direction == "H":
                tiles = [(r, c, ch) for c, ch in placed]
                out.append(Move(word, r, start, "H", tiles, score))
            else:
                tiles = [(c, r, ch) for c, ch in placed]
                out.append(Move(word, start, r, "V", tiles, score))

        def gen(pos, word, placed, rack, node):
            sq = row[pos]
            if sq is not None:                       # existing tile: must follow it
                nxt = node.children.get(sq.upper())
                if nxt:
                    go_on(pos, sq, word, placed, rack, nxt)
                return
            allowed = checks[pos]
            tried = set()
            for i, t in enumerate(rack):
                if t in tried:
                    continue
                tried.add(t)
                rest = rack[:i] + rack[i + 1:]
                if t == "?":                         # blank: try every letter
                    for L, nxt in node.children.items():
                        if L != SEP and (allowed is None or L in allowed):
                            go_on(pos, L.lower(), word, placed + [(pos, L.lower())], rest, nxt)
                else:
                    nxt = node.children.get(t)
                    if nxt and (allowed is None or t in allowed):
                        go_on(pos, t, word, placed + [(pos, t)], rest, nxt)

        def go_on(pos, L, word, placed, rack, node):
            if pos <= anchor:                        # growing left from the anchor
                word = L + word
                left_clear = pos == 0 or row[pos - 1] is None
                right_clear = anchor == SIZE - 1 or row[anchor + 1] is None
                sep = node.children.get(SEP)
                if sep and sep.terminal and left_clear and right_clear:
                    record(pos, word, placed)
                # keep going left, but never onto another empty anchor (avoids duplicates)
                if pos > 0 and (row[pos - 1] is not None or not is_anchor[pos - 1]):
                    gen(pos - 1, word, placed, rack, node)
                # cross the separator and start growing right of the anchor
                if sep and left_clear and anchor < SIZE - 1:
                    gen(anchor + 1, word, placed, rack, sep)
            else:                                    # growing right
                word = word + L
                right_clear = pos == SIZE - 1 or row[pos + 1] is None
                if node.terminal and right_clear:
                    record(pos - len(word) + 1, word, placed)
                if pos < SIZE - 1:
                    gen(pos + 1, word, placed, rack, node)

        gen(anchor, "", [], rack, self.g.root)

    @staticmethod
    def _score(r, start, word, placed, row, checks, cross_scores, direction):
        new = dict(placed)
        main, word_mult, cross_total = 0, 1, 0
        for i, ch in enumerate(word):
            c = start + i
            if c not in new:
                main += tile_value(ch)
                continue
            # premium squares only count for newly placed tiles
            lm, wm = multipliers(r, c) if direction == "H" else multipliers(c, r)
            v = tile_value(ch) * lm
            main += v
            word_mult *= wm
            if checks[c] is not None:                # this tile also forms a cross word
                cross_total += (cross_scores[c] + v) * wm
        bingo = 50 if len(placed) == 7 else 0
        return main * word_mult + cross_total + bingo


# --------------------------------------------------------------------------- #
# Demo / self-play
# --------------------------------------------------------------------------- #
def load_words(path, max_words=None):
    with open(path) as f:
        words = [w.strip() for w in f if w.strip()]
    if max_words:
        random.Random(0).shuffle(words)
        words = words[:max_words]
    return words


def new_bag(rng):
    bag = [t for t, n in TILE_COUNTS.items() for _ in range(n)]
    rng.shuffle(bag)
    return bag


def selfplay(gaddag, seed=1):
    """Two greedy bots (always play the top-scoring move). Your baseline to beat."""
    rng = random.Random(seed)
    board, bag = Board(gaddag), new_bag(rng)
    racks, scores = [[], []], [0, 0]
    passes, turn = 0, 0
    while passes < 2:
        p = turn % 2
        while len(racks[p]) < 7 and bag:
            racks[p].append(bag.pop())
        moves = board.generate("".join(racks[p]))
        if not moves:
            passes += 1
            print(f"P{p + 1} passes with {''.join(racks[p])}")
        else:
            passes = 0
            m = moves[0]
            board.place(m)
            scores[p] += m.score
            for _, _, ch in m.tiles:
                racks[p].remove("?" if ch.islower() else ch)
            print(f"P{p + 1} {''.join(sorted(racks[p] + [ ('?' if ch.islower() else ch) for *_, ch in m.tiles])):<8} {m}")
            if not racks[p] and not bag:
                break
        turn += 1
    print(board)
    print("Final scores:", scores)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    max_words = None
    if "--max-words" in sys.argv:
        max_words = int(sys.argv[sys.argv.index("--max-words") + 1])
    words = load_words(sys.argv[1], max_words)
    print(f"Building GADDAG from {len(words):,} words...")
    gaddag = Gaddag(words)
    if "--selfplay" in sys.argv:
        selfplay(gaddag)
        return
    board = Board(gaddag)
    rack = "RETAINS"
    print(f"Opening moves for {rack}:")
    for m in board.generate(rack)[:10]:
        print(" ", m)


if __name__ == "__main__":
    main()

# scrabble-bot

A Rust rewrite of the Python prototype in `prototype/scrabble_movegen.py`. It uses the same GADDAG move generator and adds rack-leave valuation, opponent-rack inference, 2-ply simulation, exchanges, an endgame solver, a pre-endgame solver and a statistical testing harness. It has no dependencies.

```bash
cargo build --release
B=./target/release/scrabble-bot
$B words.txt demo --rack RETAINS
$B words.txt analyze --board examples/midgame.txt --rack UUVIIWO --opp-last "8D JOKE(R)S"
$B words.txt moves --board examples/midgame.txt --rack AEDLOT?
$B words.txt selfplay --games 40 --a sim2 --b greedy [--verbose] [--start N  # resume at game N]
$B words.txt selfplay --a static --b static+noend+nopeg --sprt 0,15   # test a change until it is decided
$B words.txt train-leaves --games 3000 --rounds 3 --out leaves/mywords.txt
$B words.txt analyze ... --leaves leaves/mywords.txt
```

`words.txt` has one word per line. In a rack, `?` is a blank. In a board file, `.` is an empty square, a capital letter is a tile, and a lowercase letter is a blank. Run with `--help` to see every option.

## How an action is chosen (`src/strategy.rs`)

1. **Candidates, scored by static equity:** score + leave value (`src/leave.rs`). The list includes every legal play and, when the bag holds 7 or more tiles, every exchange. The bot keeps the best 15 by equity, plus the 3 highest raw scores (score is the first priority), plus the 2 best exchanges.
2. **The opponent's rack.** The unseen pool is all tiles, minus the board, minus your rack.
   - With no other information, the opponent holds a uniform draw from the pool. `analyze` prints the exact hypergeometric odds for each letter.
   - With their last play (`--opp-last`, or automatically in self-play), the bot infers what they kept. A leave that would have allowed a much better play than the one they made is unlikely. Each possible kept leave K is weighted by `exp(−(best equity with K + played tiles − equity of their play) / τ)`. The kept leaves are resampled by weight, and their newly drawn tiles are added uniformly. For example, after JOKERS the inferred odds of them holding Z, X, U or a blank fall, and a second E becomes more likely.
   - Once the bag is empty, the opponent's rack is known exactly.
3. **2-ply simulation.** For each candidate and each sampled opponent rack (64 by default, the same racks for every candidate):
   - ply 1: the opponent makes their best play by score + leave;
   - ply 2: you draw from the bag (with the same bag order for every candidate) and make your best play by score + leave.
4. **Ranking, in your priority order:**
   | priority | term | weight |
   |---|---|---|
   | 1 — your points | score + your expected next turn, score + leave (`next`) | 1, `--w-next` 1 |
   | 2 — opponent's score | their expected reply (`opp avg`) | `--w-opp` 0.5 |
   | 3 — their big plays | mean of their worst 10% of replies above their average (`opp tail`); `P(big)` = chance of 50+ | `--w-tail` 0.25 |

   `--mode lexi` applies these strictly in order instead of weighting them. It keeps actions within 3 points of the best on priority 1, then those within 2 of the lowest `opp avg`, then picks the smallest tail. `--plies 0` uses static equity only and `--plies 1` stops after the opponent's reply.

The last few turns are handled differently: see the next section.

## End of the game

**Endgame solver (`src/endgame.rs`).** Once the bag is empty both racks are known, so the game has perfect information and chess-engine search applies:
- negamax with alpha-beta pruning, where a node's value is the final spread from that position;
- iterative deepening (depth 1, 2, 3, …) until `--endgame-ms` (default 2000) runs out;
- a transposition table keyed by a Zobrist hash of board + both racks + side to move + pass state, storing value, bound type and best move;
- move ordering: the table's best move, then moves that go out, then by score;
- at the depth limit, both sides play out greedily to the end of the game. Lines that never reach the depth limit are exact, and once every root line is exact the endgame is **solved** and the search stops.

Passing is a legal move. Going out earns 2× the opponent's rack, and two passes in a row end the game with each side losing its own rack. A unit test checks the search against plain brute-force minimax.

**Pre-endgame solver (`src/preendgame.rs`).** With 1–6 tiles in the bag, the unseen pool splits into (opponent rack, bag) in only a few hundred distinct ways. The solver enumerates **every split**, weighted by how many tile combinations produce it, instead of sampling 64 racks. For each candidate (the top 10 by equity, the top 3 by score, and passing) and each split:
1. you play and draw, with every distinct draw enumerated when you draw fewer tiles than the bag holds;
2. if that empties the bag, the endgame solver values the rest of the game;
3. otherwise the opponent replies with their best score + leave play, and if that empties the bag the endgame solver takes over.

A candidate's value is its expected final spread over all splits. Above `peg_max_splits` (300) distinct splits it samples them. The `--peg-ms` budget (default 3000) is shared out so every evaluation at least finishes its greedy playout and searches deeper with any time left.

In `analyze`, both solvers report equity as the final spread from now. In the endgame, `<=` marks lines that alpha-beta only proved can't be better.

## Leave values (`src/leave.rs`, `src/train.rs`)

The leave model is linear in four kinds of feature: holding a given tile, each duplicate copy, the vowel/consonant balance, and a Q without a U. `LeaveModel::default()` is a hand-tuned heuristic.

`train-leaves` fits the same features from self-play. Each leave's training target is the next score plus the value of the following leave (TD(0)). The fit uses ridge regression pulled toward the current model and runs for several rounds. `leaves/enable.txt` was trained on ENABLE with 3 × 3,000 games, about 1 minute. Retrain for CSW or NWL with your own word list.

## Verification

- `cargo test` runs 12 unit tests: GADDAG membership and cross-sets, scoring, blanks, hooks, hypergeometric odds, rack sampling, exchange enumeration, leave features and save/load, pre-endgame split weights, and the endgame search against brute-force minimax.
- The move generator was cross-checked against the Python prototype across 102 positions. Every move, coordinate and score was identical.
- ENABLE (173k words) builds a 6.4 MB GADDAG in about 1 s. A full 2-ply decision takes about 0.6 s on 4 cores.

## Testing changes (`selfplay`)

Modelled on Stockfish's fishtest:
- **Paired games:** games 2k and 2k+1 use the same tile sequence with the seats swapped, which cancels most of the draw luck.
- **Parallel games:** `--parallel N` (default: all cores) plays N games at once and splits the cores between them.
- **SPRT:** `--sprt ELO0,ELO1` keeps playing until a sequential probability ratio test accepts "a is ELO1 stronger" (H1) or "a is not" (H0), with 5% error rates (`--sprt-alpha`). `--games` is the cap. The test uses the normal approximation of the pentanomial model over pair scores. The summary also prints an Elo estimate with a 95% confidence interval.
- **Bot specs:** `TYPE[+MOD...]`, where TYPE is `greedy`, `static`, `sim1` or `sim2`, and the modifiers `noend`, `nopeg`, `noinfer` and `noexch` turn individual features off. That makes A/B tests one-liners, e.g. `--a sim2 --b sim2+noinfer`.
- **Resuming:** `--start N` resumes an interrupted run on the same seeds. With time-limited endgame search, a resumed game can differ slightly, because search depth depends on machine load.

## Self-play results (ENABLE)

Every two games use the same tile sequence with the seats swapped. "±" is 1 standard error of the average margin.

| matchup | games | W-L-T | margin per game |
|---|---|---|---|
| static (score + heuristic leave) vs greedy | 600 | 397-200-3 | **+33.4 ± 3.7** |
| static (score + trained leave) vs greedy | 600 | 391-209-0 | **+32.3 ± 3.9** |
| trained vs heuristic leave (both static) | 600 | 298-298-4 | +0.0 ± 3.7 |
| sim2 (simulation + inference) vs static | 120 | 70-50-0 | +13.5 ± 8.7 |
| static + endgame & pre-endgame solvers vs static without (SPRT 0,15; 0.5 s / 1 s budgets) | 258 | 134-120-1 | +8.3 ± 5.6; **Elo +21 (95% CI +5 to +37), H1 accepted** |

Leave valuation is worth about 33 points per game, and that result is solid. The trained values are as good as the heuristic but no better on ENABLE.

Simulation and inference look positive on top of that: a 58% win rate and +13.5 points per game. However, the result is only about 1.5 standard errors from zero, so 120 games can't confirm it. A 2-ply game takes about 10 s on 4 cores, so a decisive test needs a few hundred more games (run one with `--start` to resume if it is interrupted). Inference hasn't been tested on its own yet: `--a sim2 --b sim2+noinfer --sprt 0,10` would test it.

The endgame and pre-endgame solvers passed an SPRT (H1, about 15+ Elo stronger) after 258 games: a 53% score, about +21 Elo and +8 points per game. That was with short time budgets (0.5 s endgame, 1 s pre-endgame). The defaults are 2 s and 3 s, which should be at least as strong.

# scrabble-bot

A Rust rewrite of the Python prototype in `prototype/scrabble_movegen.py`. It uses the same GADDAG move generator and adds rack-leave valuation, opponent-rack inference, 2-ply simulation and exchanges. It has no dependencies.

```bash
cargo build --release
B=./target/release/scrabble-bot
$B words.txt demo --rack RETAINS
$B words.txt analyze --board examples/midgame.txt --rack UUVIIWO --opp-last "8D JOKE(R)S"
$B words.txt moves --board examples/midgame.txt --rack AEDLOT?
$B words.txt selfplay --games 40 --a sim2 --b greedy [--verbose] [--start N  # resume at game N]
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

There are also special rules for the end of the game. Going out with the bag empty earns 2× the opponent's rack. Tiles left on your rack once the bag is empty count as minus their face value.

## Leave values (`src/leave.rs`, `src/train.rs`)

The leave model is linear in four kinds of feature: holding a given tile, each duplicate copy, the vowel/consonant balance, and a Q without a U. `LeaveModel::default()` is a hand-tuned heuristic.

`train-leaves` fits the same features from self-play. Each leave's training target is the next score plus the value of the following leave (TD(0)). The fit uses ridge regression pulled toward the current model and runs for several rounds. `leaves/enable.txt` was trained on ENABLE with 3 × 3,000 games, about 1 minute. Retrain for CSW or NWL with your own word list.

## Verification

- `cargo test` runs 10 unit tests: GADDAG membership and cross-sets, scoring, blanks, hooks, hypergeometric odds, rack sampling, exchange enumeration, and leave features and save/load.
- The move generator was cross-checked against the Python prototype across 102 positions. Every move, coordinate and score was identical.
- ENABLE (173k words) builds a 6.4 MB GADDAG in about 1 s. A full 2-ply decision takes about 0.6 s on 4 cores.

## Self-play results (ENABLE)

Every two games use the same tile sequence with the seats swapped. "±" is 1 standard error of the average margin.

| matchup | games | W-L-T | margin per game |
|---|---|---|---|
| static (score + heuristic leave) vs greedy | 600 | 397-200-3 | **+33.4 ± 3.7** |
| static (score + trained leave) vs greedy | 600 | 391-209-0 | **+32.3 ± 3.9** |
| trained vs heuristic leave (both static) | 600 | 298-298-4 | +0.0 ± 3.7 |
| sim2 (simulation + inference) vs static | 120 | 70-50-0 | +13.5 ± 8.7 |

Leave valuation is worth about 33 points per game, and that result is solid. The trained values are as good as the heuristic but no better on ENABLE.

Simulation and inference look positive on top of that: a 58% win rate and +13.5 points per game. However, the result is only about 1.5 standard errors from zero, so 120 games can't confirm it. A 2-ply game takes about 10 s on 4 cores, so a decisive test needs a few hundred more games (run one with `--start` to resume if it is interrupted). Inference hasn't been tested on its own yet; that would need a sim2 vs sim2 `--no-infer` run.

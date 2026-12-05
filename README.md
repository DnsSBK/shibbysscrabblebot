# scrabble-bot

A Rust rewrite of the Python prototype in `prototype/scrabble_movegen.py`. It uses the same GADDAG move generator and adds rack-leave valuation, opponent-rack inference, a 2-ply simulation with racing, win-probability evaluation, exchanges, an endgame solver, a pre-endgame solver and a statistical testing harness. It has no dependencies.

```bash
cargo build --release
B=./target/release/scrabble-bot
$B words.txt demo --rack RETAINS
$B words.txt analyze --board examples/midgame.txt --rack UUVIIWO --opp-last "8D JOKE(R)S"
$B words.txt moves --board examples/midgame.txt --rack AEDLOT?
$B words.txt selfplay --games 40 --a sim2 --b greedy [--verbose] [--start N  # resume at game N]
$B words.txt selfplay --a static --b static+noend+nopeg --sprt 0,15   # test a change until it is decided
$B words.txt selfplay --a sim2+wopp0.7 --b sim2 --sprt-points 0,3     # same, on points per game (faster)
$B words.txt tune --a sim2 --params w_opp:0.2,w_tail:0.15,tau:3 --iters 200   # SPSA parameter tuning
$B words.txt train-superleaves --leaves leaves/enable.txt --games 100000 --out leaves/super.txt
$B words.txt train-board --leaves leaves/enable.txt --games 20000 --rounds 2 --out leaves/board.txt
$B words.txt train-leaves --games 3000 --rounds 3 --out leaves/mywords.txt
$B words.txt train-winprob --games 4000 --leaves leaves/mywords.txt --out winprob/mywords.txt
$B words.txt analyze --board examples/midgame.txt --rack EIQRSTU --spread -40
$B words.txt analyze ... --leaves leaves/mywords.txt
$B words.txt analyze ... --opp-last "-5"        # the opponent exchanged 5
```

`words.txt` has one word per line. In a rack, `?` is a blank. In a board file, `.` is an empty square, a capital letter is a tile, and a lowercase letter is a blank. Run with `--help` to see every option.

## How an action is chosen (`src/strategy.rs`)

1. **Candidates, scored by static equity:** score + leave value (`src/leave.rs`), plus an optional board term (`src/defence.rs`, below). The list includes every legal play and, when the bag holds 7 or more tiles, every exchange. The bot keeps the best 15 by equity, plus the 3 highest raw scores (score is the first priority), plus the 2 best exchanges.
2. **The opponent's rack.** The unseen pool is all tiles, minus the board, minus your rack.
   - With no other information, the opponent holds a uniform draw from the pool. `analyze` prints the exact hypergeometric odds for each letter.
   - With their last play (`--opp-last`, or automatically in self-play), the bot infers what they kept. A leave that would have allowed a much better play than the one they made is unlikely. Each possible kept leave K is weighted by `exp(−(best equity with K + played tiles − equity of their play) / τ)`. The kept leaves are resampled by weight, and their newly drawn tiles are added uniformly. For example, after JOKERS the inferred odds of them holding Z, X, U or a blank fall, and a second E becomes more likely.
   - After an exchange of N (`--opp-last "-N"`), the bot proposes their whole rack R from the pool, assumes they kept the best 7−N tiles of it by leave value, and weights R by `exp(−(their best play − value of what they kept) / τ)`. A rack that held a strong play makes the exchange unlikely. Their current rack is the kept tiles plus N fresh ones. After an exchange of 6, for example, the odds that they hold an E rise from 57% to 70% and a blank from 16% to 26%. It tested neutral (−1.6 points per game, 95% CI −5.1 to +1.9), so it is off by default; the modifier `xinfer` turns it on (`analyze` always uses it when given `-N`).
   - Once the bag is empty, the opponent's rack is known exactly.
3. **2-ply simulation.** For each candidate and each sampled opponent rack (up to 128, the same racks for every candidate):
   - ply 1: the opponent makes their best play by score + leave;
   - ply 2: you draw from the bag (with the same bag order for every candidate) and make your best play by score + leave.

   **Racing** (similar to Macondo's stopping condition): samples run in rounds of 16. From 32 samples on, any candidate whose paired difference to the current leader (same racks, same bags) is more than 3 standard errors below zero is dropped (`--race-z`). The remaining samples go to the close decisions; in `analyze`, dropped options show their sample count followed by `x`. `--sim-ms` adds a time limit, and `--no-race` turns racing off.

   **Reply sharing.** A candidate only changes the lines it touches. For each sampled opponent rack, the bot finds their best play in every row and column of the current board once, and each candidate regenerates only the lines it changed, taking the rest from that table. This gives exactly the same results (a test checks this) and makes the simulation about 19% faster (2.26 s against 2.78 s for 400 samples × 20 candidates on `examples/midgame.txt`). It applies while the bag holds more than 7 tiles after the candidate. `--no-reuse` turns it off.

   **Fast move generation.** Nearly all simulation time is move generation (about 73% for my next turn, 22% for the opponent's reply). Four changes make it about 1.7× faster in self-play, with identical moves and scores (self-play games come out move for move the same):
   - the generator only tries letters that are on the rack (or every letter, for a blank), instead of every letter the word graph allows and then checking the rack (25% faster on its own);
   - each GADDAG edge stores the child node's letter mask and first-edge index rather than its id, so a step down the graph is one memory read instead of three (another 25%);
   - a search values each distinct leave once (a 7-tile rack has at most 128 sub-racks), not once per move;
   - the score is summed as tiles are placed, not recomputed for every word found (checked against the square-by-square sum in debug builds).

   Sharing one ply-2 search between candidates with the same leave was tried and dropped: it saved under 3%, within benchmark noise.

   The saved time was spent on wider searches at the same cost per game (20 candidates × 256 samples, and 30 × 192). Neither measurably beat the default 15 × 128 (see results), so the defaults stay. The speedup goes to faster games, and to deeper endgame and pre-endgame searches, which run to a time budget. Use `c<N>` and `s<N>` in a bot spec to try wider searches, e.g. `sim2+c20+s256`.
4. **Ranking, in your priority order:**
   | priority | term | weight |
   |---|---|---|
   | 1 — your points | score + your expected next turn, score + leave (`next`) | 1, `--w-next` 1 |
   | 2 — opponent's score | their expected reply (`opp avg`) | `--w-opp` 0.75 |
   | 3 — their big plays | mean of their worst 10% of replies above their average (`opp tail`); `P(big)` = chance of 50+ | `--w-tail` 0.1 |

   With 20 or fewer tiles in the bag the bot ranks by **win probability** instead (the default `--mode win`, see below). `--mode weighted` uses this table all game, and `--mode lexi` applies the priorities strictly in order instead of weighting them. It keeps actions within 3 points of the best on priority 1, then those within 2 of the lowest `opp avg`, then picks the smallest tail. `--plies 0` uses static equity only and `--plies 1` stops after the opponent's reply.

   **Score-aware weights (`plan`, off by default).** An option that shifts the weights with the score. The lead is `tanh(spread / (2 × win-model spread scale for the tiles left))`, from −1 (well behind) to +1 (well ahead), so the same lead counts for more late in the game. The opponent weight becomes `w_opp + 0.25 × lead` and the big-play weight `max(0, w_tail + 0.15 × lead)` (defend when ahead), and when behind the bot adds `0.25 × (−lead) ×` the upside of its own next turn (the mean of its best 10% of next turns above its average) to chase big plays. Turn it on with `plan` in a bot spec, `--plan` for `analyze`, or set the strengths with `planopp<X>`, `plantail<X>`, `planup<X>` (all tunable with `tune`). Over 897 games against the default it was level on wins (440-450-7) and −2.1 ± 2.2 points per game, so it stays off. The chase part alone (`planup0.25`) was also level on wins over 448 games (225-220-3, −3.9 ± 2.3 points per game).

The last few turns are handled differently: see the next section.

## Win probability (`src/winprob.rs`)

Points matter more in a close game than in a blowout. The win model gives P(win) for the player who has just moved, from the spread and the tiles left in the bag:

`P = 1 / (1 + exp(−(spread + c) / (s0 + s1·√bag)))`

- `c` is the cost of the opponent moving next.
- `s0 + s1·√bag` is how much the spread can still swing.

**Racks.** The spread ignores what each side holds. The full model replaces the spread with `spread + wl·(my leave value) − wo·(opponent's last kept leave value)`. The opponent's kept leave is the known part of their next rack: in the simulation it's what they kept from their reply. Fitted on 12,000 static games (`winprob/enable-racks.txt`): wl = 1.18 and wo = 1.13. The opponent's leave matters about as much as your own, although the old model ignored it. Log-loss improves from 0.4354 (spread plus my leave at weight 1, the old usage) to 0.4307. The defaults wl = 1 and wo = 0 reproduce the old model exactly. Use `--winprob winprob/enable-racks.txt` to turn it on.

`train-winprob` fits (c, s0, s1) by maximum likelihood on positions from self-play. `winprob/enable.txt`, fitted on 4,000 games (90k positions), gives c = −15.4, s0 = 12.5 and s1 = 4.4. Its log-loss is 0.435, against 0.693 for always guessing 50%. Predicted win rates match the actual ones to within 1–3% in every decile. These values are also the built-in default.

Pass the current score difference with `--spread` (self-play does it automatically). Each phase then gets a win estimate:
- **Simulation:** each sample's end position is scored by the model.
- **Pre-endgame:** the share of (rack, bag) splits in which you finish ahead.
- **Endgame:** the solved outcome, which is exact.

`--mode win` is the default (bot modifier `+weighted` turns it off). It ranks by win%, with guards added after the first test lost points:
- **Only late:** win% is used once the bag holds `--win-bag` (20) tiles or fewer. Earlier, every option's win% is within sampling noise of the others, so ranking and racing use equity.
- **Noise counts as a tie:** an option behind the win% leader by less than `--win-tol` (1 percentage point) or less than `--win-tie-z` (1) standard errors of the paired difference is tied with it, and equity picks among the tied options. Before this, win mode gave up about 11.5 points per move in late blowouts for about 0.5% win (the self-play log of moves where win mode and weighted mode disagree showed this), while in close pre-endgames it traded 6–9 points for 3–5% win, as intended.

With those two guards, the late-blowout giveaways fell from 66% to 27.5% of moves. The rest came from racing: in a blowout every option is near 99.9% to win with a tiny standard error, so racing dropped the highest-equity move over a 0.3% gap before the tie rule saw it. In win mode, racing now drops a candidate only when it is clearly more than `win_tol` behind. With that, late-blowout giveaways fell to 4.5% of moves (4.4 points each), and win mode passed its SPRT: **+22 Elo (95% CI +6 to +38)**.

Changing how much the opponent's reply counts (`wopp1+wtail0`) made no measurable difference (see the results), so it was not the cause.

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

The base leave model is linear in four kinds of feature: holding a given tile, each duplicate copy, the vowel/consonant balance, and a Q without a U. `LeaveModel::default()` is a hand-tuned heuristic.

`train-leaves` fits the same features from self-play. Each leave's training target is the next score plus the value of the following leave (TD(0)). The fit uses ridge regression pulled toward the current model and runs for several rounds. `leaves/enable.txt` was trained on ENABLE with 3 × 3,000 games, about 1 minute. Retrain for CSW or NWL with your own word list.

**Superleaves.** A linear model can't see tiles that work together (ERS, ING, AEINST, ?S), and the trained linear values were no better than the heuristic. As in Quackle and Macondo, a leave file can also hold one learned value per leave (`leave ERS 9.31` lines). `train-superleaves` learns them from static self-play with the same TD(0) targets: each leave's value is the linear prior plus its mean residual, shrunk towards the prior as if the prior were `--shrink` (30) extra samples. Leaves seen fewer than `--min-count` (3) times are left out and use the linear value.

`leaves/enable-super.txt` (3 × 100,000 games, 27k leaves covering 97% of positions) learned plausible synergies: QU −1.0 against −9.3 linear, ING +0.7 against −4.9, ERS +12.6 against +9.3. But it **did not play better**: static with superleaves against static with linear leaves scored −1.4 points per game (95% CI −6.4 to +3.5, 438 pairs; the points SPRT was drifting towards H0 when the time limit stopped it). The linear leaves stay the default. A table probably needs many more games (Macondo uses tens of millions) or a smoother model before it beats the linear fit.

**Board-aware equity** (`src/defence.rs`). Static equity ignores what a move opens. `train-board` counts, for every play in static self-play, cheap board features: premium squares newly made playable (by type), triple-word squares newly in reach along a clear line, vowels placed next to empty letter premiums, and the net change in playable squares. It then regresses the opponent's next score and the mover's next score on them, controlling for how open the board was, the bag and the play's score. A feature's weight is its net cost over those two turns. The weights are stored in the leave file (`board tw_anchor -2.57` lines; zero by default) and only change static rankings: the static bot, and which candidates the simulation considers. `leaves/enable-board.txt` (2 × 20,000 games) found that only opening a triple-word square matters much: it costs **2.6 points**. Every other feature is worth under 0.4 points. That's small because the static bot already rarely opens triple-word squares (5% of plays). In sim2 it measured +3.5 then −2.1 points/game over two 330-game runs, so it stays opt-in (`--leaves leaves/enable-board.txt`).

## Verification

- `cargo test` runs 20 unit tests, including win mode's tie rule, superleave lookup and save/load, SPSA parameter parsing, reply sharing against full search, board features, and the rack-aware win model's parameter recovery: GADDAG membership and cross-sets, scoring, blanks, hooks, hypergeometric odds, rack sampling, exchange enumeration, leave features and save/load, pre-endgame split weights, the endgame search against brute-force minimax, incremental analysis against full analysis over 5 dense random games, and the win model's shape and parameter recovery.
- **Incremental analysis.** `Analysis::after` recomputes only the rows and columns a move can change (its own lines, and the lines through the empty squares at both ends of the runs it joins). On a real ENABLE game it took 13 µs per move against 51 µs for a full recompute, with identical results. Move generation dominates the midgame, though (586 µs for a 7-tile rack), so the simulation gets only about 5% faster. The endgame search, with small racks (31 µs for 3 tiles), gains much more. Run the benchmark with `WORDS=words.txt cargo test --release bench_ -- --ignored --nocapture`.
- The move generator was cross-checked against the Python prototype across 102 positions. Every move, coordinate and score was identical.
- ENABLE (173k words) builds a 6.5 MB GADDAG in about 1 s. A full 2-ply simulation decision takes 0.13–0.32 s on 4 cores (0.21–0.58 s before the fast move generation).

## Testing changes (`selfplay`)

Modelled on Stockfish's fishtest:
- **Paired games:** games 2k and 2k+1 use the same tile sequence with the seats swapped, which cancels most of the draw luck.
- **Parallel games:** `--parallel N` (default: all cores) plays N games at once and splits the cores between them.
- **SPRT:** `--sprt ELO0,ELO1` keeps playing until a sequential probability ratio test accepts "a is ELO1 stronger" (H1) or "a is not" (H0), with 5% error rates (`--sprt-alpha`). `--games` is the cap. The test uses the normal approximation of the pentanomial model over pair scores. The summary also prints an Elo estimate with a 95% confidence interval.
- **Points SPRT:** `--sprt-points M0,M1` runs the same test on the average points margin per pair, in points per game. Re-scoring past runs both ways, the margin's t-statistic was about 2.4× that of wins for changes meant to score more (solvers: +5.96 vs +2.52), so it needs about 6× fewer games. Win mode deliberately gives up points to win more (its margin was flat while it won 53%), so test win-mode changes with `--sprt`.
- **SPSA tuning:** `tune --a SPEC --params name[:start]:c,...` tunes parameters the way Stockfish does on fishtest. Each iteration moves every parameter by ±c at random, plays a pair of games between the + and − versions, and steps every parameter towards the side that scored more (`--lr`, default 0.1). One pair estimates the gradient for all parameters at once. Iterations run in parallel and are applied as they finish. The answer is the average over the second half, and the command prints a `--sprt-points` line to verify it. Tunable: `w_opp w_tail w_next tau tail_frac race_z win_tol win_bag`, each with a matching bot modifier (`wopp0.7`, `tau12`, `racez2.5`, …).
- **Bot specs:** `TYPE[+MOD...]`, where TYPE is `greedy`, `static`, `sim1` or `sim2`. The modifiers `noend`, `nopeg`, `noinfer`, `noexch` and `norace` turn individual features off (`xinfer` turns exchange inference on), `weighted` turns win mode off, and `s<N>` sets the maximum number of samples. That makes A/B tests one-liners, e.g. `--a sim2 --b sim2+noinfer`.
- **Resuming:** `--start N` resumes an interrupted run on the same seeds. With time-limited endgame search, a resumed game can differ slightly, because search depth depends on machine load.
- **How many games a test needs.** One pair's average margin has a standard deviation of about 66 points, so 450 games (one ~85-minute run on 4 cores) only resolve about ±10 points per game, or about ±5% in win rate. Real improvements are usually smaller: Macondo's developers measure 0.1–2% win-rate effects with 5,000–50,000 game pairs. A "level" result from a few hundred games means "no big effect", not "no effect".
- **Late-game tests from positions:** `--from-bag N` starts each pair from a position with at most N tiles in the bag, instead of from an empty board. The position comes from a game of `--gen` bots (default `static`, which is fast) against each other. Positions with a score gap over `--max-spread` (default 80) are skipped, because a decided game can't show a difference. Both games of the pair continue the same position with the seats swapped, so the points scored before it cancel. Use it for changes that only act late (such as `late<N>`, the solvers' budgets, win-mode settings). Each pair costs about half as much as a full game: most of the late-game time goes to the time-limited pre-endgame and endgame solvers. Its Elo and win rate are for close late-game positions, so a whole-game effect is smaller, by about the share of games still close at that point.
- **Several machines:** `scripts/run_chunk.sh OUT SECONDS selfplay-options...` downloads the word list, builds, runs one block of games under a time limit and prints a `STATS` line. Run blocks of the same test on several machines (or cloud sessions) with the same `--seed` and different `--start` ranges, then pool their `STATS` lines with `scripts/pool.py` (`--sprt=0,15` sets the hypotheses). It prints the pooled paired margin, pair win share, Elo and SPRT verdict. `scripts/stats.sh FILES` makes a `STATS` line from saved selfplay output.

## Auditing decisions (`audit`, `screen`)

Self-play games are mostly tile luck: a pair of games has a margin standard deviation of about 65 points, so 330 games only resolve effects of about ±10 points per game. Most changes worth making are smaller than that. These two commands compare *decisions* instead of games:

- **Reference search:** both commands score options with a deeper search. Each option is played out by score + leave, with the opponent's rack drawn from the bot's own inferred racks (`--ref-uniform` draws it from the unseen tiles instead).
  - **`screen`:** plays to the end of the game and scores the final spread.
  - **`audit`:** compares 28 options per position, so it stops after 4 turns (me, opponent, me, opponent) and scores the spread plus my last leave minus the opponent's (`--ref-plies N`; 0 = to the end).
- **`audit --a SPEC --games N`:**
  - Plays N self-play games and keeps every decision with 7+ tiles in the bag.
  - For each one, the reference picks its favourite of 25 plays, 3 exchanges and the bot's pick, using 250 racks.
  - It then compares that favourite with the bot's pick on 500 *fresh* racks, so the reference's own selection luck (winner's curse) is not counted against the bot.
  - It reports the average loss by phase, by rack type, and by why the bot differed: the favourite was never simulated, or it was simulated but ranked lower.
- **`screen --a SPEC --b SPEC`:** on the same positions, how often B decides differently from A, and the reference's paired estimate of each difference. Only changed decisions carry signal, so a screen resolves about ±1 point per game in roughly 7 minutes.
- **Caveats:**
  - The reference is not ground truth. It plays a fixed 4-turn horizon with greedy score + leave play, ignores rack inference, and values the plain points spread, so it favours configurations whose objective matches its own.
  - Win mode (bag ≤ 20) is still judged on points.
  - Treat a screen as a filter for what to test in games, not as a replacement for games.

The results below that use the 4-turn, uniform-rack reference were the first version, before the calibration further down.

**Audit of the default bot** (`sim2` with the old weights, opponent 0.5 and big plays 0.25; 20 games, 379 decisions):
- It loses 0.75 ± 0.11 points per decision to the reference, about 7 points per game, and agrees with it on 59% of decisions.
- The loss is spread evenly over the game: 0.77 with 50+ tiles in the bag, 0.54 for 30–49, 0.81 for 21–29, 0.93 for 7–20.
- **Candidates are not the problem:** the reference's favourite was missing from the bot's candidate list in only 10 decisions, which cost nothing on average.
- **Ranking is:** 145 decisions (17% of them over 5 points) had the favourite simulated but ranked lower.
- **Neither direction dominates:** the bot scored too little for its leave about as often as it cashed too many points.

**First screens against the default** (4-turn uniform reference, same 379 decisions, 500 racks per comparison):

| B | decisions changed | points per game by the reference |
|---|---|---|
| `static` (control: self-play says about −13) | 43.5% | −7.2 ± 1.7 |
| `sim2+weighted` (win mode off; near-null control) | 2.4% | +0.0 ± 0.2 |
| `sim2+s256` | 25.1% | +2.6 ± 1.0 |
| `sim2+s512` | 27.2% | +4.2 ± 0.9 |
| `sim2+wopp1` | 15.3% | +2.9 ± 0.8 |
| `sim2+wopp1+wtail0` | 19.3% | +3.8 ± 1.0 |
| `sim2+wopp0.75+wtail0.1` | 12.7% | +3.7 ± 0.8 |
| `sim2+wopp1+wtail0+s256` | 28.5% | +4.5 ± 1.0 |

Two things stand out:
- **The opponent's reply weight:** halving it, plus the tail penalty, costs about 3–4 points per game. Earlier self-play pointed the same way (`wopp1+wtail0`: +2.3 ± 4.8) but could not resolve it.
- **Samples:** more of them help by about the amount the 330-game budget tests above could not see.

`wopp0.75+wtail0.1` keeps the priority order (my points 1 > opponent's points 0.75 > big plays 0.1) and gets nearly all of the gain.

**Checked in games, it did not hold up.**
- `sim2+wopp0.75+wtail0.1+s256` vs `sim2` over 976 paired games (two back-to-back runs, seed 171) gave −0.7 ± 2.5 points per game (95% CI −5.6 to +4.1), with 250 pairs won and 232 lost.
- The screen's +4.5 is outside that interval, so it overstated the gain. The defaults stay.
- The likely cause is the reference itself:
  - its greedy 4-turn playout values the plain spread, so it rewards matching its objective;
  - the bot's discounted opponent term may be compensating for an upward bias in its own reply estimate, which the reference doesn't share.
- **Lesson:** a screen ranks changes cheaply, but its point estimates need calibrating against games. The static control went the other way: the screen gave −7.2 where games gave −13.5.
- **What the audit does establish:** candidate generation is not where points are lost. Any further gain has to come from ranking the candidates the bot already simulates.

**Calibrating the reference.** The same screens were re-run under two other references and compared with the games:

| reference | `wopp0.75+wtail0.1+s256` | `static` |
|---|---|---|
| 4 turns, uniform racks (the first version) | about +4.5 | −7.2 ± 1.7 |
| 4 turns, inferred racks | +2.9 ± 1.0 | −9.4 ± 1.8 |
| to the end of the game, inferred racks (300 racks) | **+1.0 ± 1.4** | **−9.7 ± 2.1** |
| games | −0.7 ± 2.5 | about −13.5 (whole game, not only the midgame) |

The bias came from the uniform racks and from the 4-turn horizon with leave values. Playing to the end with inferred racks agrees with the games, so it is now `screen`'s default.

**Screens with the calibrated reference** (to the end, inferred racks, 300 racks per comparison, same 379 decisions):

| B (A = `sim2` with the old weights) | decisions changed | points per game |
|---|---|---|
| `sim2+s256` | 25.1% | +0.5 ± 1.3 |
| `sim2+wnext0.8` | 11.1% | +0.0 ± 0.8 |
| `sim2+racez4` | 0.3% | −0.2 ± 0.2 |
| `sim2+tau15` | 14.2% | −1.3 ± 1.0 |
| `sim2+tau7` | 14.2% | +0.0 ± 1.1 |
| `sim2+wopp1+wtail0` | 19.3% | +2.6 ± 1.2 |
| `sim2+wopp1+wtail0.1` | 17.2% | +3.0 ± 1.2 |
| `sim2+wopp0.9+wtail0.05` | 16.6% | +2.4 ± 1.1 |
| `sim2+wopp0.75+wtail0.1` | 12.7% | +2.6 ± 1.0 |

**Only the opponent weights matter.** More samples, the next-turn weight, the race margin and the inference softness all screen flat.

**New default: opponent weight 0.75 and big-play weight 0.1** (were 0.5 and 0.25).
- This is the smallest change that gets the gain, and it keeps the priority order: my points 1 > the opponent's points 0.75 > big plays 0.1.
- In games, `sim2+wopp0.75+wtail0.1` vs the old default gave +1.9 ± 3.0 points per game (491 games, seed 171, 252-238-1).
- Pooled with the screen and the earlier long run, the evidence is about +2.1 ± 0.9 points per game.

## Self-play results (ENABLE)

Every two games use the same tile sequence with the seats swapped. "±" is 1 standard error of the average margin.

| matchup | games | W-L-T | margin per game |
|---|---|---|---|
| static (score + heuristic leave) vs greedy | 600 | 397-200-3 | **+33.4 ± 3.7** |
| static (score + trained leave) vs greedy | 600 | 391-209-0 | **+32.3 ± 3.9** |
| trained vs heuristic leave (both static) | 600 | 298-298-4 | +0.0 ± 3.7 |
| sim2 (simulation + inference) vs static | 120 | 70-50-0 | +13.5 ± 8.7 |
| static + endgame & pre-endgame solvers vs static without (SPRT 0,15; 0.5 s / 1 s budgets) | 258 | 134-120-1 | +8.3 ± 5.6; **Elo +21 (95% CI +5 to +37), H1 accepted** |
| sim2 + win mode vs sim2 weighted (SPRT 0,15; stopped by time limit; before the fixes below) | 426 | 218-207-1 | −7.8 ± 4.9; LLR +0.12, no decision |
| sim2 + win mode (win% only late, noise ties by equity) vs sim2 weighted (SPRT 0,15) | 330 | 170-158-2 | −0.4 ± 5.6; Elo +13 (95% CI −1 to +27), LLR +1.54, no decision |
| ... plus racing that keeps near-ties (SPRT 0,15, same seeds) | 254 | 134-118-2 | +0.2 ± 6.1; **Elo +22 (95% CI +6 to +38), H1 accepted** — now the default |
| static vs greedy (points SPRT 0,10; smoke test) | 50 | 36-13-1 | +46.7 (95% CI +23 to +70); H1 accepted after 50 games |
| sim2 with SPSA-tuned weights (w_opp 0.60, w_tail 0.13, w_next 0.97, tau 8.5; 120 iterations) vs defaults (points SPRT 0,3; stopped by a container restart) | 176 | 95-79-2 | +0.5 points/game (95% CI −8.4 to +9.4), LLR −0.14; no measurable gain, defaults kept |
| sim2 counting opponent fully (`wopp1+wtail0`) vs default weights (SPRT 0,15) | 330 | 168-161-1 | +2.3 ± 4.8; Elo +7 (95% CI −22 to +37), no decision |
| static with superleaves vs static with linear leaves (points SPRT 0,3; stopped by time limit) | 880 | 427-450-3 | −1.4 points/game (95% CI −6.4 to +3.5), LLR −1.38 towards H0; not adopted |
| static with board-aware equity vs without (points SPRT 0,3; stopped early: a sub-point effect can't be decided in time) | 80 | — | +3.5 points/game (95% CI −14 to +21); no decision |
| sim2 with board equity + rack-aware win model + exchange inference vs sim2 without all three (SPRT 0,20; rack model before its empty-bag fix) | 74 | 33-40-0 | −12.3 points/game (95% CI −21 to −3.6); **H0 accepted**, so each part was tested alone |
| sim2 with rack-aware win model (after the fix) vs the old model (SPRT 0,20) | 104 | 51-52-1 | −0.9 points/game (95% CI −2.5 to +0.6); Elo −3 (95% CI −10 to +3); H0 accepted, not adopted |
| sim2 with board-aware equity vs without (points SPRT 0,3; stopped at the game limit) | 330 | 173-157-0 | +3.5 points/game (95% CI −0.5 to +7.5); Elo +17 (95% CI +3 to +31); LLR +1.48, no decision but promising |
| same, confirmation on fresh seeds (seed 141) | 330 | 162-168-0 | −2.1 points/game (95% CI −6.0 to +1.8); Elo −6 (95% CI −21 to +9); no decision. Pooled over both runs (660 games): about +0.7 points/game, so board equity is **not adopted** as the default |
| sim2 with exchange inference vs without (points SPRT 0,3) | 66 | 34-33-0 | −1.6 points/game (95% CI −5.1 to +1.9); H0 accepted, off by default |
| sim2 with 20 candidates × 256 samples vs 15 × 128 (same time per game after the speedup; points SPRT 0,3; stopped by time limit) | 290 | 142-145-3 | +0.4 points/game (95% CI −10 to +11, paired); LLR −0.11, no decision; defaults kept |
| sim2 with 30 candidates × 192 samples vs 15 × 128 (same time; points SPRT 0,3; stopped by time limit) | 258 | 125-132-1 | −1.9 points/game (95% CI −12 to +8, paired); LLR −0.44, no decision; defaults kept |
| sim2 with `wopp0.75+wtail0.1+s256` (the best screen) vs sim2 (two runs of fixed games, pooled, seed 171) | 976 | 250-232 pairs | −0.7 points/game (95% CI −5.6 to +4.1, paired); not adopted |
| sim2 with `wopp0.75+wtail0.1` vs sim2 (old weights 0.5 / 0.25; fixed games, stopped by time limit, seed 181) | 491 | 252-238-1 | +1.9 points/game (95% CI −4.0 to +7.8, paired); with the calibrated screen (+2.6 ± 1.0), **adopted as the default** |
| sim2 with score-aware weights (`plan`: 0.25 / 0.15 / 0.25) vs sim2 (SPRT 0,15 on wins; two runs stopped by time limit, seed 191, pooled) | 897 | 440-450-7 | −2.1 points/game (95% CI −6.4 to +2.2, paired; 176-198 pairs); LLR −2.26 towards H0; **not adopted** |
| sim2 with only the chase-when-behind bonus (`planup0.25`) vs sim2 (SPRT 0,15 on wins; stopped by time limit, seed 201) | 448 | 225-220-3 | −3.9 points/game (95% CI −8.4 to +0.5, paired; 66-91 pairs); LLR −0.57; **not adopted** |
| sim2 ranking by win probability all game (`winbag100`, as Macondo's BestBot does) vs sim2 (win% from bag ≤ 20; SPRT 0,15 on wins, seed 211) | 74 | 36-38-0 | −0.7 points/game (95% CI −6.5 to +5.1, paired; 4-1 pairs, the other 32 split); H0 accepted. With 2-ply look-ahead, win% and equity disagree on only about 1% of decisions before bag 20, so the games barely change; not adopted |
| sim2 with to-the-end rollouts at bag 7–14 (`late14`) vs sim2 (full games, SPRT 0,15 on wins, seed 221) | 302 | 150-151-1 | +0.2 points/game (95% CI −2.2 to +2.6, paired); H0 accepted (not ~15 Elo stronger) |
| `late14` vs sim2, games started from level positions with 20 tiles in the bag (`--from-bag 20`, SPRT 0,15, seed 241) | 1840 | 903-925-12 | −0.5 points/game (95% CI −1.7 to +0.8, paired); Elo −4 (95% CI −12 to +4); H0 accepted — no gain, stays off |
| sim2 with bag cycling (`cycle`) vs sim2 (full games, seed 231) | 1396 | 714-681-1 | +2.0 points/game (95% CI −2.3 to +6.3, paired); Elo +8 (95% CI −8 to +25); no decision — at most a small gain, stays off |

Leave valuation is worth about 33 points per game, and that result is solid. The trained values are as good as the heuristic but no better on ENABLE.

Simulation and inference look positive on top of that: a 58% win rate and +13.5 points per game. However, the result is only about 1.5 standard errors from zero, so 120 games can't confirm it. A 2-ply game takes about 10 s on 4 cores, so a decisive test needs a few hundred more games (run one with `--start` to resume if it is interrupted). Inference hasn't been tested on its own yet: `--a sim2 --b sim2+noinfer --sprt 0,10` would test it.

The endgame and pre-endgame solvers passed an SPRT (H1, about 15+ Elo stronger) after 258 games: a 53% score, about +21 Elo and +8 points per game. That was with short time budgets (0.5 s endgame, 1 s pre-endgame). The defaults are 2 s and 3 s, which should be at least as strong.

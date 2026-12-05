//! Move selection with an opponent model.
//!
//! 1. **Candidates.** Every legal play, plus exchanges when the bag has 7+ tiles,
//!    gets a *static equity* = score + value of the tiles kept (`leave.rs`).
//!    The best `candidates` by static equity are kept, plus the top 3 by raw
//!    score, plus the best 2 exchanges.
//!
//! 2. **What can the opponent hold?** Unseen tiles = all tiles − board − my rack.
//!    Their rack is a draw of `min(7, unseen)` of these. Without other information
//!    the draw is uniform: hypergeometric odds (`letter_odds`). If we saw their last
//!    play, the tiles they *kept* are not uniform: a rack that would have made a much
//!    better play than the one they chose is unlikely. Each candidate kept-leave K
//!    is weighted by `exp(-(best_equity(K + played) - equity(their play)) / tau)`,
//!    racks are resampled by weight, and their freshly drawn tiles are added
//!    uniformly (`opponent_racks`). When the bag is empty their rack is known exactly.
//!
//! 3. **Simulation, per candidate and sampled opponent rack** (the same racks and
//!    bag orders are used for every candidate):
//!    - ply 1: the opponent replies with their best play by score + leave;
//!    - ply 2: I draw from the bag, then play my best reply by score + leave.
//!
//! 4. **Ranking**, in priority order:
//!    - my points: this move's score + `w_next` × my expected next turn
//!      (score + leave). With `plies = 1` the leave value replaces the next turn;
//!    - the opponent's expected reply score (`opp_mean`, weight `w_opp`);
//!    - their big plays: mean of the worst `tail_frac` replies (`opp_tail`),
//!      weight `w_tail` on the excess over the mean, plus `p_big` for display.
//!
//!    `Mode::Lexicographic` instead applies the priorities strictly, with tolerances.

use crate::board::{best_by, best_by_reusing, best_value, changed_lines, line_bests, moves_from, score_plus_leave, Analysis, Board, LineBests, Move, SIZE};
use crate::winprob::WinModel;
use crate::endgame;
use crate::preendgame;
use std::time::{Duration, Instant};
use crate::gaddag::Gaddag;
use crate::leave::LeaveModel;
use crate::rng::Rng;
use crate::tiles::*;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

// --------------------------------------------------------------------------- //
// Actions
// --------------------------------------------------------------------------- //

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Play(Move),
    /// Tiles returned to the bag.
    Exchange(Rack),
    Pass,
}

impl Action {
    pub fn score(&self) -> i32 {
        match self {
            Action::Play(m) => m.score,
            _ => 0,
        }
    }

    /// Tiles that leave the rack.
    pub fn used(&self) -> Rack {
        match self {
            Action::Play(m) => m.used(),
            Action::Exchange(r) => *r,
            Action::Pass => Rack::default(),
        }
    }

    pub fn coord(&self) -> String {
        match self {
            Action::Play(m) => m.coord(),
            Action::Exchange(_) => "xch".into(),
            Action::Pass => "pass".into(),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Action::Play(m) => m.word_string(),
            Action::Exchange(r) => format!("-{r}"),
            Action::Pass => String::new(),
        }
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:>4} {:<15} {:>4}", self.coord(), self.label(), self.score())
    }
}

// --------------------------------------------------------------------------- //
// Configuration and results
// --------------------------------------------------------------------------- //

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Weighted,
    /// Keep actions within `score_tol` of the best points, then within `opp_tol`
    /// of the lowest expected reply, then pick the smallest tail risk.
    Lexicographic { score_tol: f64, opp_tol: f64 },
    /// Maximise the probability of winning given the current spread (`winprob.rs`);
    /// ties (blowouts) are broken by weighted equity.
    WinProb,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Actions simulated (by static equity; top-3 by score and 2 exchanges are added).
    pub candidates: usize,
    /// Opponent racks per decision.
    pub samples: usize,
    /// 0 = static equity only, 1 = + opponent reply, 2 = + my next turn.
    pub plies: u8,
    /// Weight of my expected next turn (ply 2).
    pub w_next: f64,
    /// Weight of the opponent's expected reply.
    pub w_opp: f64,
    /// Weight of the opponent's tail risk above their expectation.
    pub w_tail: f64,
    pub tail_frac: f64,
    /// Score-aware weights ("game plan"), by `lead` in [-1, 1]: how far ahead I am
    /// compared with how much the game can still swing (`lead`). Ahead, the opponent's
    /// reply and big plays weigh more (defend); behind, less, and my own big-play
    /// chances next turn earn a bonus (keep comebacks possible). 0 = off.
    /// w_opp → w_opp + plan_opp · lead
    pub plan_opp: f64,
    /// w_tail → max(0, w_tail + plan_tail · lead)
    pub plan_tail: f64,
    /// + plan_up · max(0, −lead) · (my best next turns − my average next turn)
    pub plan_up: f64,
    pub big_play: i32,
    pub exchanges: bool,
    /// Infer the opponent's kept tiles from their last play.
    pub infer: bool,
    /// Also infer from exchanges (what a player keeps when exchanging N). Off by
    /// default: it tested neutral (−1.6 points/game, 95% CI −5.1 to +1.9).
    pub infer_exchanges: bool,
    /// Softness of the inference, in equity points.
    pub infer_tau: f64,
    /// Reuse the opponent's reply search across candidates (exact; for testing).
    pub reuse_replies: bool,
    /// Proposals per final sample when inferring.
    pub infer_proposals: usize,
    /// Endgame search time per decision when the bag is empty (0 = off).
    pub endgame_ms: u64,
    /// Pre-endgame time per decision with 1-6 tiles in the bag (0 = off).
    pub peg_ms: u64,
    /// Plays evaluated by the pre-endgame solver (plus passing).
    pub peg_candidates: usize,
    /// Above this many distinct (rack, bag) splits, sample them instead.
    pub peg_max_splits: usize,
    /// Bag cycling: deal the opponent's racks and my draws from rotations of one
    /// shuffle of the unseen tiles, so each tile comes up evenly (see `fill`).
    pub cycle: bool,
    /// Play every simulated line to the end of the game once the bag has at most
    /// this many tiles (and more than the pre-endgame handles); 0 = off.
    pub late_bag: usize,
    /// Drop candidates that are statistically worse than the leader as samples come in.
    pub race: bool,
    /// How many standard errors behind the leader a candidate must be to be dropped.
    pub race_z: f64,
    /// Stop simulating after this long (0 = only `samples` limits it).
    pub sim_ms: u64,
    /// Win mode only applies once the bag has at most this many tiles; before
    /// that, actions are ranked by weighted equity.
    pub win_bag: usize,
    /// Win% differences smaller than this (absolute, 0.01 = 1 point) are ties,
    /// broken by equity.
    pub win_tol: f64,
    /// ... and so are differences within this many standard errors of the
    /// paired (same racks) win% difference to the leader.
    pub win_tie_z: f64,
    pub mode: Mode,
    pub threads: usize,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            candidates: 15,
            samples: 128,
            plies: 2,
            w_next: 1.0,
            w_opp: 0.75,
            w_tail: 0.1,
            tail_frac: 0.1,
            plan_opp: 0.0,
            plan_tail: 0.0,
            plan_up: 0.0,
            big_play: 50,
            exchanges: true,
            infer: true,
            infer_exchanges: false,
            infer_tau: 10.0,
            reuse_replies: true,
            infer_proposals: 4,
            endgame_ms: 2000,
            peg_ms: 3000,
            peg_candidates: 10,
            peg_max_splits: 300,
            cycle: false,
            late_bag: 0,
            race: true,
            race_z: 3.0,
            sim_ms: 0,
            win_bag: 20,
            win_tol: 0.01,
            win_tie_z: 1.0,
            mode: Mode::WinProb,
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            seed: 0x5C2A_BB1E,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Evaluation {
    pub action: Action,
    /// Tiles kept.
    pub leave: Rack,
    /// Static value of the leave.
    pub leave_value: f64,
    /// Score + leave (+ going-out bonus): the pre-simulation estimate.
    pub static_equity: f64,
    pub opp_mean: f64,
    pub opp_tail: f64,
    pub p_big: f64,
    /// My expected next turn, score + leave (ply 2).
    pub next_mean: f64,
    /// Mean of my best `tail_frac` next turns (ply 2).
    pub next_tail: f64,
    /// Going out with the bag empty: 2 × the opponent's rack.
    pub out_bonus: i32,
    /// Priority 1: score + (leave, or my expected next turn) + going-out bonus.
    pub my_points: f64,
    pub equity: f64,
    /// Endgame search only proved the value is at most `equity`.
    pub upper_bound: bool,
    /// Estimated probability of winning the game.
    pub win: f64,
    /// Opponent racks this candidate was simulated against.
    pub samples: usize,
    /// Dropped early by racing: statistically worse than the leader.
    pub pruned: bool,
    /// Standard error of this action's paired win% difference to the win% leader.
    pub win_gap_se: f64,
}

/// A win-mode decision that differs from what weighted equity would pick.
#[derive(Clone, Debug)]
pub struct Disagreement {
    /// Equity given up: weighted favourite's equity minus the chosen action's.
    pub equity_cost: f64,
    /// Win probability gained (by the bot's own estimate).
    pub win_gain: f64,
}

pub struct Decision {
    /// Bag size and spread at decision time (for logging).
    pub bag: usize,
    pub spread: i32,
    /// Set in win mode when the chosen action is not the equity favourite.
    pub disagreement: Option<Disagreement>,
    /// Best first under the configured mode.
    pub evaluations: Vec<Evaluation>,
    pub total_moves: usize,
    /// The opponent racks the simulation used.
    pub opp_racks: Vec<Rack>,
    pub exact_opponent_rack: bool,
    /// Effective sample size of the inference weights, when inference ran.
    pub inference_ess: Option<f64>,
    /// How the decision was made, for display.
    pub phase: String,
}

/// The opponent's last play and the board it was made on.
#[derive(Clone)]
pub struct OppLast {
    pub board_before: Board,
    pub action: OppAction,
}

/// What the opponent did last turn, as far as we can see it.
#[derive(Clone)]
pub enum OppAction {
    Play(Move),
    /// Exchanged this many tiles (which ones is hidden).
    Exchange(usize),
}

// --------------------------------------------------------------------------- //
// Opponent rack model
// --------------------------------------------------------------------------- //

/// Tiles I cannot see: total distribution minus the board minus my rack.
pub fn unseen_pool(board: &Board, my_rack: &Rack) -> Rack {
    let on_board = board.tile_counts();
    let mut pool = Rack::default();
    for i in 0..27 {
        pool.counts[i] = TILE_COUNTS[i].saturating_sub(on_board[i]).saturating_sub(my_rack.counts[i]);
    }
    pool
}

#[derive(Clone, Debug)]
pub struct LetterOdds {
    pub tile: usize,
    /// Expected copies on the opponent's rack.
    pub expected: f64,
    /// P(opponent holds at least one).
    pub p_any: f64,
}

/// Exact hypergeometric odds for a uniform draw from the unseen pool.
pub fn letter_odds(pool: &Rack) -> Vec<LetterOdds> {
    let n = pool.len();
    let k = n.min(RACK_SIZE);
    (0..27)
        .filter(|&i| pool.counts[i] > 0)
        .map(|i| {
            let have = pool.counts[i] as usize;
            // P(none) = C(n - have, k) / C(n, k) = prod_{j<k} (n - have - j) / (n - j)
            let mut p_none = 1.0;
            for j in 0..k {
                if n - j <= have {
                    p_none = 0.0;
                    break;
                }
                p_none *= (n - have - j) as f64 / (n - j) as f64;
            }
            LetterOdds { tile: i, expected: k as f64 * have as f64 / n as f64, p_any: 1.0 - p_none }
        })
        .collect()
}

/// Odds estimated from sampled racks (used after inference).
pub fn empirical_odds(racks: &[Rack]) -> Vec<LetterOdds> {
    let n = racks.len().max(1) as f64;
    (0..27)
        .map(|i| LetterOdds {
            tile: i,
            expected: racks.iter().map(|r| r.counts[i] as f64).sum::<f64>() / n,
            p_any: racks.iter().filter(|r| r.counts[i] > 0).count() as f64 / n,
        })
        .filter(|o| o.expected > 0.0)
        .collect()
}

/// Uniform random `k`-tile subsets of `pool`.
fn draw(pool: &Rack, k: usize, count: usize, rng: &mut Rng) -> Vec<Rack> {
    let mut buf = pool.tiles();
    let k = k.min(buf.len());
    (0..count)
        .map(|_| {
            for i in 0..k {
                let j = i + rng.below(buf.len() - i);
                buf.swap(i, j);
            }
            Rack::from_tiles(&buf[..k])
        })
        .collect()
}

/// Uniform opponent racks; a single exact rack when the bag is empty.
pub fn sample_racks(pool: &Rack, samples: usize, rng: &mut Rng) -> Vec<Rack> {
    if pool.len() <= RACK_SIZE {
        return vec![*pool];
    }
    draw(pool, RACK_SIZE, samples, rng)
}

/// Opponent racks, conditioned on their last play when available.
fn opponent_racks(
    g: &Gaddag,
    leaves: &LeaveModel,
    pool: &Rack,
    opp_last: Option<&OppLast>,
    cfg: &Config,
    rng: &mut Rng,
) -> (Vec<Rack>, Vec<Vec<usize>>, Option<f64>) {
    let samples = cfg.samples.max(1);
    if pool.len() <= RACK_SIZE {
        return (vec![*pool], vec![Vec::new()], None);
    }
    let uniform = |rng: &mut Rng| {
        let (r, b) = fill(pool, &vec![Rack::default(); samples], cfg.cycle, rng);
        (r, b, None)
    };
    let Some(last) = opp_last.filter(|_| cfg.infer) else {
        return uniform(rng);
    };
    let mv = match &last.action {
        OppAction::Play(mv) => mv,
        OppAction::Exchange(_) if !cfg.infer_exchanges => return uniform(rng),
        OppAction::Exchange(n) => {
            let (racks, ess) = exchange_racks(g, leaves, pool, &last.board_before, *n, cfg, rng);
            let bags = racks.iter().map(|r| shuffled(&pool.minus(r), rng)).collect();
            return (racks, bags, ess);
        }
    };
    let played = mv.used();
    let kept_n = RACK_SIZE.saturating_sub(played.len());
    if kept_n == 0 {
        // They played all 7: nothing was kept, nothing to infer.
        return uniform(rng);
    }

    // Propose kept leaves uniformly from the pool and weight each by how
    // consistent their actual play is with holding it.
    let proposals = draw(pool, kept_n, samples * cfg.infer_proposals.max(1), rng);
    let mut uniq: Vec<Rack> = proposals.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let an = Analysis::new(&last.board_before, g);
    let their_eq = mv.score as f64;
    let uniq_w = par_map(&uniq, cfg.threads, |kept| {
        let eq_x = their_eq + leaves.value(kept);
        let rack_before = played.plus(kept);
        let best = best_value(g, &an, &rack_before, score_plus_leave(|l| leaves.value(l))).unwrap_or(eq_x);
        (-(best - eq_x).max(0.0) / cfg.infer_tau).exp()
    });
    let wmap: HashMap<Rack, f64> = uniq.into_iter().zip(uniq_w).collect();
    let weights: Vec<f64> = proposals.iter().map(|k| wmap[k]).collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return uniform(rng);
    }
    let ess = total * total / weights.iter().map(|w| w * w).sum::<f64>();

    // Systematic resampling of kept leaves, then the tiles they picked up
    // after playing are dealt from the rest (`fill`).
    let step = total / samples as f64;
    let mut target = rng.unit() * step;
    let (mut acc, mut idx) = (0.0, 0);
    let mut kept = Vec::with_capacity(samples);
    for _ in 0..samples {
        while acc + weights[idx] < target && idx + 1 < weights.len() {
            acc += weights[idx];
            idx += 1;
        }
        kept.push(proposals[idx]);
        target += step;
    }
    let (racks, bags) = fill(pool, &kept, cfg.cycle, rng);
    (racks, bags, Some(ess))
}

/// The unseen tiles of `pool` in a random order.
fn shuffled(pool: &Rack, rng: &mut Rng) -> Vec<usize> {
    let mut b = pool.tiles();
    rng.shuffle(&mut b);
    b
}

/// Complete each sample's opponent rack from its known part `kept[i]` and give
/// it a bag order (the rest of the pool, in the order I draw it).
///
/// Without cycling, the fresh tiles and the bag are independent random draws.
/// With cycling (Macondo's "bag cycling", from MAGPIE), the pool is shuffled
/// once per cycle of ⌈pool / 7⌉ samples and rotated a rack at a time, so over a
/// cycle every unseen tile is dealt to the opponent once and my draws cover the
/// pool evenly too. The rack and bag each still have the right distribution,
/// but the luck balances out within a cycle, so averages settle sooner.
fn fill(pool: &Rack, kept: &[Rack], cycle: bool, rng: &mut Rng) -> (Vec<Rack>, Vec<Vec<usize>>) {
    let rack_size = pool.len().min(RACK_SIZE);
    if !cycle {
        return kept
            .iter()
            .map(|k| {
                let rack = k.plus(&draw(&pool.minus(k), rack_size - k.len(), 1, rng)[0]);
                let bag = shuffled(&pool.minus(&rack), rng);
                (rack, bag)
            })
            .unzip();
    }
    let n = pool.len();
    let len = n.div_ceil(RACK_SIZE);
    let mut order = Vec::new();
    kept.iter()
        .enumerate()
        .map(|(i, k)| {
            if i % len == 0 {
                order = shuffled(pool, rng);
            }
            let start = RACK_SIZE * (i % len);
            let mut skip = *k; // the kept tiles are already on the rack
            let need = rack_size - k.len();
            let mut rack = *k;
            let mut bag = Vec::with_capacity(n);
            let mut fresh = 0;
            for j in 0..n {
                let t = order[(start + j) % n];
                if skip.counts[t] > 0 {
                    skip.counts[t] -= 1;
                } else if fresh < need {
                    rack.add(t);
                    fresh += 1;
                } else {
                    bag.push(t);
                }
            }
            (rack, bag)
        })
        .unzip()
}

/// Opponent racks after they exchanged `n` tiles. Their rack before was 7
/// unseen tiles R; they kept the best `7 - n` of them (K) and drew `n` fresh
/// tiles before putting the rest back. Each proposed R is weighted by how
/// reasonable the exchange was: exp(−(best option − value(K)) / τ), where the
/// best option is the better of their best play and keeping K. A rack that held
/// a strong play makes the exchange unlikely; a clumsy rack makes it natural.
fn exchange_racks(
    g: &Gaddag,
    leaves: &LeaveModel,
    pool: &Rack,
    board_before: &Board,
    n: usize,
    cfg: &Config,
    rng: &mut Rng,
) -> (Vec<Rack>, Option<f64>) {
    let samples = cfg.samples.max(1);
    let kept_n = RACK_SIZE.saturating_sub(n);
    if kept_n == 0 || pool.len() < RACK_SIZE + n {
        return (sample_racks(pool, samples, rng), None);
    }
    let proposals = draw(pool, RACK_SIZE, samples * cfg.infer_proposals.max(1), rng);
    let mut uniq: Vec<Rack> = proposals.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let an = Analysis::new(board_before, g);
    let scored = par_map(&uniq, cfg.threads, |r| {
        let kept = kept_subsets(r)
            .into_iter()
            .filter(|k| k.len() == kept_n)
            .max_by(|a, b| leaves.value(a).total_cmp(&leaves.value(b)))
            .unwrap_or_default();
        let eq_x = leaves.value(&kept);
        let best = best_value(g, &an, r, score_plus_leave(|l| leaves.value(l))).unwrap_or(f64::NEG_INFINITY);
        (kept, (-(best - eq_x).max(0.0) / cfg.infer_tau).exp())
    });
    let wmap: HashMap<Rack, (Rack, f64)> = uniq.into_iter().zip(scored).collect();
    let weights: Vec<f64> = proposals.iter().map(|r| wmap[r].1).collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return (sample_racks(pool, samples, rng), None);
    }
    let ess = total * total / weights.iter().map(|w| w * w).sum::<f64>();
    let step = total / samples as f64;
    let mut target = rng.unit() * step;
    let (mut acc, mut idx) = (0.0, 0);
    let mut racks = Vec::with_capacity(samples);
    for _ in 0..samples {
        while acc + weights[idx] < target && idx + 1 < weights.len() {
            acc += weights[idx];
            idx += 1;
        }
        let r = proposals[idx];
        let kept = wmap[&r].0;
        // the fresh tiles were drawn before the exchanged ones went back
        let fresh = draw(&pool.minus(&r), n, 1, rng)[0];
        racks.push(kept.plus(&fresh));
        target += step;
    }
    (racks, Some(ess))
}

// --------------------------------------------------------------------------- //
// Decision
// --------------------------------------------------------------------------- //

/// Run `f` over `items` on up to `threads` threads, keeping order.
pub fn par_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], threads: usize, f: F) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<R>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() {
                    break;
                }
                let r = f(&items[i]);
                out.lock().unwrap()[i] = Some(r);
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|r| r.unwrap()).collect()
}

/// Every proper sub-multiset of `rack` (the tiles kept by an exchange).
pub fn kept_subsets(rack: &Rack) -> Vec<Rack> {
    fn rec(rack: &Rack, i: usize, cur: &mut Rack, out: &mut Vec<Rack>) {
        if i == 27 {
            if cur != rack {
                out.push(*cur);
            }
            return;
        }
        for n in 0..=rack.counts[i] {
            cur.counts[i] = n;
            rec(rack, i + 1, cur, out);
        }
        cur.counts[i] = 0;
    }
    let mut out = Vec::new();
    rec(rack, 0, &mut Rack::default(), &mut out);
    out
}

/// What the player knows besides the board and its rack.
pub struct Knowledge<'a> {
    pub leaves: &'a LeaveModel,
    pub win: &'a WinModel,
    /// The opponent's last play, for rack inference.
    pub opp_last: Option<&'a OppLast>,
    /// My score minus the opponent's, before this move.
    pub spread: i32,
}

struct Ctx<'a> {
    g: &'a Gaddag,
    leaves: &'a LeaveModel,
    win: &'a WinModel,
    spread: f64,
    /// See `lead`.
    lead: f64,
    an0: &'a Analysis,
    board: &'a Board,
    cfg: &'a Config,
    bag: usize,
    opp_racks: Vec<Rack>,
    /// Per opponent rack: the rest of the unseen tiles in a random order (the bag).
    bag_orders: Vec<Vec<usize>>,
    /// My rack before the move.
    my_rack: Rack,
    /// Play each sample to the end of the game (`Config::late_bag`).
    to_end: bool,
}

/// Win indicator for a known final spread.
fn decided(final_spread: f64) -> f64 {
    if final_spread > 0.0 {
        1.0
    } else if final_spread < 0.0 {
        0.0
    } else {
        0.5
    }
}

/// Evaluate my options against the opponent model and rank them.
pub fn decide(g: &Gaddag, k: &Knowledge, board: &Board, my_rack: &Rack, cfg: &Config) -> Decision {
    let mut d = decide_inner(g, k, board, my_rack, cfg);
    if cfg.mode == Mode::WinProb && !d.phase.starts_with("endgame") {
        if let (Some(pick), Some(fav)) =
            (d.evaluations.first(), d.evaluations.iter().max_by(|a, b| a.equity.total_cmp(&b.equity)))
        {
            if pick.action != fav.action {
                d.disagreement = Some(Disagreement { equity_cost: fav.equity - pick.equity, win_gain: pick.win - fav.win });
            }
        }
    }
    d
}

fn decide_inner(g: &Gaddag, k: &Knowledge, board: &Board, my_rack: &Rack, cfg: &Config) -> Decision {
    let (leaves, opp_last, spread) = (k.leaves, k.opp_last, k.spread as f64);
    let pool = unseen_pool(board, my_rack);
    let bag = pool.len() - pool.len().min(RACK_SIZE);
    // Win% only decides late in the game; earlier, rank (and race) by equity.
    let early;
    let cfg = if cfg.mode == Mode::WinProb && bag > cfg.win_bag {
        early = Config { mode: Mode::Weighted, ..cfg.clone() };
        &early
    } else {
        cfg
    };
    let an0 = Analysis::new(board, g);
    let moves = moves_from(g, &an0, my_rack);
    let total_moves = moves.len();

    // ---- static evaluation of every option
    let static_eval = |action: Action| -> Evaluation {
        let leave = my_rack.minus(&action.used());
        let drawn = match &action {
            Action::Play(_) => (RACK_SIZE - leave.len()).min(bag),
            _ => 0,
        };
        let out_bonus = if bag == 0 && leave.is_empty() { 2 * pool.value() } else { 0 };
        let leave_value = leaves.term(&leave, bag - drawn);
        // what the move opens up for the opponent (only ranks options; the simulation plays it out)
        let board_value = match &action {
            Action::Play(m) if bag > 0 => crate::defence::value(&leaves.board, board, m),
            _ => 0.0,
        };
        let static_equity = action.score() as f64 + leave_value + out_bonus as f64 + board_value;
        Evaluation {
            action,
            leave,
            leave_value,
            static_equity,
            opp_mean: 0.0,
            opp_tail: 0.0,
            p_big: 0.0,
            next_mean: 0.0,
            next_tail: 0.0,
            out_bonus,
            my_points: static_equity,
            equity: static_equity,
            upper_bound: false,
            win: if bag == 0 && leave.is_empty() {
                decided(spread + static_equity)
            } else {
                k.win.after_move_racks(spread + static_equity - leave_value, leave_value, k.win.opp_mean, bag - drawn)
            },
            samples: 0,
            pruned: false,
            win_gap_se: 0.0,
        }
    };
    let mut plays: Vec<Evaluation> = moves.into_iter().map(|m| static_eval(Action::Play(m))).collect();
    let by_static = |a: &Evaluation, b: &Evaluation| b.static_equity.total_cmp(&a.static_equity);
    plays.sort_by(by_static);
    let n = cfg.candidates.max(1);
    let mut cands: Vec<Evaluation> = plays.iter().take(n).cloned().collect();
    // keep the top raw scores in play too: score is the first priority
    let mut by_score: Vec<&Evaluation> = plays.iter().skip(n).collect();
    by_score.sort_by_key(|e| -e.action.score());
    cands.extend(by_score.into_iter().take(3).cloned());
    if cfg.exchanges && bag >= RACK_SIZE {
        let mut xs: Vec<Evaluation> =
            kept_subsets(my_rack).into_iter().map(|kept| static_eval(Action::Exchange(my_rack.minus(&kept)))).collect();
        xs.sort_by(by_static);
        cands.extend(xs.into_iter().take(2));
    }

    // ---- endgame: bag empty, both racks known -> search
    if bag == 0 && cfg.endgame_ms > 0 {
        let deadline = Instant::now() + Duration::from_millis(cfg.endgame_ms);
        let sol = endgame::solve(g, board, [*my_rack, pool], 0, 0, deadline, 1, 40);
        let evaluations = sol
            .lines
            .iter()
            .map(|l| {
                let mut e = static_eval(l.mv.clone().map_or(Action::Pass, Action::Play));
                e.my_points = l.value as f64;
                e.equity = l.value as f64;
                e.upper_bound = l.upper_bound;
                e.win = decided(spread + l.value as f64);
                e
            })
            .collect();
        let how = if sol.solved { "solved".to_string() } else { format!("searched to depth {}", sol.depth) };
        return Decision {
            bag,
            spread: k.spread,
            disagreement: None,
            evaluations,
            total_moves,
            opp_racks: vec![pool],
            exact_opponent_rack: true,
            inference_ess: None,
            phase: format!("endgame {how}, {} nodes; equity = final spread from here", sol.nodes),
        };
    }

    // ---- pre-endgame: 1-6 tiles in the bag -> enumerate every split
    if (1..RACK_SIZE).contains(&bag) && cfg.peg_ms > 0 && !plays.is_empty() {
        let n = cfg.peg_candidates.max(1);
        let mut pc: Vec<Evaluation> = plays.iter().take(n).cloned().collect();
        let mut by_score: Vec<&Evaluation> = plays.iter().skip(n).collect();
        by_score.sort_by_key(|e| -e.action.score());
        pc.extend(by_score.into_iter().take(3).cloned());
        pc.push(static_eval(Action::Pass));
        let splits = preendgame::evaluate(g, leaves, board, &pool, &mut pc, spread, cfg);
        rank(&mut pc, cfg);
        return Decision {
            bag,
            spread: k.spread,
            disagreement: None,
            evaluations: pc,
            total_moves,
            opp_racks: Vec::new(),
            exact_opponent_rack: false,
            inference_ess: None,
            phase: format!("pre-endgame over {splits} rack/bag splits; equity = expected final spread from here"),
        };
    }

    if cfg.plies == 0 || cands.is_empty() {
        cands.sort_by(by_static);
        return Decision {
            bag,
            spread: k.spread,
            disagreement: None,
            evaluations: cands,
            total_moves,
            opp_racks: Vec::new(),
            exact_opponent_rack: bag == 0,
            inference_ess: None,
            phase: "static evaluation".into(),
        };
    }

    // ---- simulation
    let mut rng = Rng::new(cfg.seed);
    let (opp_racks, bag_orders, inference_ess) = opponent_racks(g, leaves, &pool, opp_last, cfg, &mut rng);
    let to_end = bag > 0 && bag <= cfg.late_bag;
    let ctx = Ctx { g, leaves, win: k.win, spread, lead: lead(k.win, spread, bag), an0: &an0, board, cfg, bag, opp_racks, bag_orders, my_rack: *my_rack, to_end };
    let (mut evaluations, rounds) = race(&ctx, cands);
    rank(&mut evaluations, cfg);
    let live = evaluations.iter().filter(|e| !e.pruned).count();
    Decision {
        bag,
        spread: k.spread,
        disagreement: None,
        evaluations,
        total_moves,
        opp_racks: ctx.opp_racks,
        exact_opponent_rack: bag == 0,
        inference_ess,
        phase: format!(
            "{} simulation, {rounds} samples max, {live} options left after racing{}",
            if to_end { "to-the-end".to_string() } else { format!("{}-ply", cfg.plies) },
            if cfg.mode == Mode::WinProb { "; ranked by win% (equity breaks ties)" } else { "" }
        ),
    }
}

/// A candidate being simulated, with its per-sample results.
struct Cand {
    e: Evaluation,
    board1: Board,
    an1: Option<Analysis>,
    my_draw: usize,
    bag1: usize,
    opp: Vec<i32>,
    next: Vec<f64>,
    win: Vec<f64>,
    /// Per-sample racing objective (linear part of equity, or win).
    obj: Vec<f64>,
    live: bool,
    /// Lines whose moves differ from the unplayed board (none for an exchange or pass).
    changed: [[bool; SIZE]; 2],
}

impl Cand {
    fn new(ctx: &Ctx, e: Evaluation) -> Cand {
        let (board1, an1) = match &e.action {
            Action::Play(m) => {
                let b = ctx.board.with_move(m);
                let a = if e.out_bonus > 0 { None } else { Some(ctx.an0.after(&b, ctx.g, m)) };
                (b, a)
            }
            _ => (ctx.board.clone(), Some(ctx.an0.clone())),
        };
        let my_draw = match &e.action {
            Action::Play(_) => (RACK_SIZE - e.leave.len()).min(ctx.bag),
            Action::Exchange(r) => r.len(),
            Action::Pass => 0,
        };
        let bag1 = match &e.action {
            Action::Play(_) => ctx.bag - my_draw,
            _ => ctx.bag,
        };
        let changed = match &e.action {
            Action::Play(m) => changed_lines(&board1, m),
            _ => [[false; SIZE]; 2],
        };
        Cand { e, board1, an1, my_draw, bag1, opp: vec![], next: vec![], win: vec![], obj: vec![], live: true, changed }
    }
}

/// The opponent's best play on each line of the unplayed board, for rack `i`.
/// Every candidate changes only a few lines, so its reply search reuses the
/// rest (`best_by_reusing`); valid while the bag keeps more than a rack of
/// tiles after my move, so that leaves are valued the same for every candidate.
fn reply_bases(ctx: &Ctx, range: std::ops::Range<usize>) -> Vec<LineBests> {
    let idx: Vec<usize> = range.collect();
    par_map(&idx, ctx.cfg.threads, |&i| line_bests(ctx.g, ctx.an0, &ctx.opp_racks[i], score_plus_leave(|l| ctx.leaves.value(l))))
}

/// Simulate candidate `c` against opponent rack `i`:
/// (opponent's reply score, my next turn as score + leave, my win probability).
fn sample(ctx: &Ctx, c: &Cand, i: usize, base: Option<&LineBests>) -> (i32, f64, f64) {
    let (g, leaves, cfg, e) = (ctx.g, ctx.leaves, ctx.cfg, &c.e);
    let score = e.action.score() as f64;
    let Some(an1) = &c.an1 else {
        // I go out: the game ends with no reply.
        return (0, 0.0, decided(ctx.spread + score + e.out_bonus as f64));
    };
    let opp = &ctx.opp_racks[i];
    if ctx.to_end {
        // Both sides play their best score + leave move until the game ends;
        // the result is the final spread change. The rollout pops the
        // opponent's rack first, then the bag in order.
        let mut order: Vec<usize> = ctx.bag_orders[i].iter().rev().copied().collect();
        order.extend(opp.tiles());
        let v = crate::audit::rollout(g, leaves, ctx.board, ctx.an0, &ctx.my_rack, &e.action, &order, 0, cfg.seed ^ (i as u64 + 1));
        return (0, v - score, decided(ctx.spread + v));
    }
    let bag1 = c.bag1;
    let my_stuck = e.leave.value(); // points I lose if the opponent goes out

    // ply 1: opponent's best play by score + leave
    let opp_len = opp.len();
    let reply = match base {
        Some(base) if bag1 > RACK_SIZE => {
            best_by_reusing(g, an1, opp, base, &c.changed, score_plus_leave(|l| leaves.value(l)))
        }
        _ => best_by(
            g,
            an1,
            opp,
            score_plus_leave(|l| {
                let bag_after = bag1.saturating_sub(opp_len - l.len());
                let out = if bag1 == 0 && l.is_empty() { 2 * my_stuck } else { 0 };
                leaves.term(l, bag_after) + out as f64
            }),
        ),
    };
    let opp_out = bag1 == 0 && reply.as_ref().is_some_and(|(m, _)| m.tiles.len() == opp_len);
    let opp_score = reply.as_ref().map_or(0, |(m, _)| m.score) + if opp_out { my_stuck } else { 0 };
    let opp_draw = reply.as_ref().map_or(0, |(m, _)| m.tiles.len()).min(bag1);
    // what the opponent kept (the known part of their next rack)
    let opp_leave = reply.as_ref().map_or(ctx.win.opp_mean, |(m, v)| v - m.score as f64);
    let bag2 = bag1 - opp_draw;
    let after_reply = ctx.spread + score - opp_score as f64;

    if opp_out {
        return (opp_score, -(my_stuck as f64), decided(after_reply - my_stuck as f64));
    }
    if cfg.plies < 2 {
        // I am to move after their reply; my leave is worth its value.
        let spread_now = after_reply + e.leave_value;
        let win = if ctx.win.has_racks() && bag2 > 0 {
            1.0 - ctx.win.after_move_racks(-after_reply, opp_leave, e.leave_value, bag2)
        } else {
            ctx.win.to_move(spread_now, bag2)
        };
        return (opp_score, 0.0, win);
    }

    // ply 2: I draw, then play my best by score + leave
    let rack2 = e.leave.plus(&Rack::from_tiles(&ctx.bag_orders[i][..c.my_draw]));
    let an2 = match &reply {
        Some((m, _)) => an1.after(&c.board1.with_move(m), g, m),
        None => an1.clone(),
    };
    let len2 = rack2.len();
    let best = best_by(g, &an2, &rack2, score_plus_leave(|l| leaves.term(l, bag2.saturating_sub(len2 - l.len()))));
    let (next, next_score, bag3) = match &best {
        Some((m, v)) => (*v, m.score as f64, bag2.saturating_sub(m.tiles.len())),
        None => (0.0, 0.0, bag2),
    };
    // After my next move the opponent is to move.
    let win = if bag2 == 0 && best.as_ref().is_some_and(|(m, _)| m.tiles.len() == len2) {
        decided(after_reply + next) // I go out
    } else {
        ctx.win.after_move_racks(after_reply + next_score, next - next_score, opp_leave, bag3)
    };
    (opp_score, next, win)
}

/// How far ahead I am, in [-1, 1], compared with how much the spread can still
/// swing: tanh(spread / (2 · scale)), with the win model's scale for the bag.
/// E.g. 50 ahead with 80 in the bag is +0.45; with 20 in the bag, +0.65.
pub fn lead(win: &WinModel, spread: f64, bag: usize) -> f64 {
    (spread / (2.0 * win.scale(bag))).tanh()
}

/// The (opponent, tail, upside) weights after the game plan's adjustment for `lead`.
pub fn plan_weights(cfg: &Config, lead: f64) -> (f64, f64, f64) {
    (
        (cfg.w_opp + cfg.plan_opp * lead).max(0.0),
        (cfg.w_tail + cfg.plan_tail * lead).max(0.0),
        cfg.plan_up * (-lead).max(0.0),
    )
}

/// Per-sample objective used to compare candidates while racing.
fn objective(ctx: &Ctx, c: &Cand, opp: i32, next: f64, win: f64) -> f64 {
    let cfg = ctx.cfg;
    match cfg.mode {
        Mode::WinProb => win,
        _ => {
            let mine = if c.an1.is_none() {
                c.e.out_bonus as f64
            } else if cfg.plies >= 2 {
                cfg.w_next * next
            } else {
                c.e.leave_value
            };
            c.e.action.score() as f64 + mine - plan_weights(cfg, ctx.lead).0 * opp as f64
        }
    }
}

/// Simulate all candidates in rounds of 16 samples. After each round, drop any
/// candidate whose paired difference to the leader (same racks, same bags) is
/// more than `race_z` standard errors below zero. Survivors keep sampling, so
/// the budget goes to the close decisions. In win mode a candidate must also be
/// clearly more than `win_tol` behind: a smaller gap counts as a tie, which
/// equity decides, so it must survive to the ranking.
fn race(ctx: &Ctx, cands: Vec<Evaluation>) -> (Vec<Evaluation>, usize) {
    const ROUND: usize = 16;
    const MIN_SAMPLES: usize = 32;
    let cfg = ctx.cfg;
    let n = ctx.opp_racks.len();
    let start = Instant::now();
    let mut cs: Vec<Cand> = cands.into_iter().map(|e| Cand::new(ctx, e)).collect();
    let mut done = 0;
    while done < n {
        let end = (done + ROUND).min(n);
        let live: Vec<usize> = (0..cs.len()).filter(|&i| cs[i].live).collect();
        // Shared reply searches pay off once two or more candidates use them.
        let share = cfg.reuse_replies && !ctx.an0.is_first_move() && live.len() >= 2 && ctx.bag > 2 * RACK_SIZE;
        let bases = if share { reply_bases(ctx, done..end) } else { Vec::new() };
        let results = par_map(&live, cfg.threads, |&ci| {
            (done..end).map(|i| sample(ctx, &cs[ci], i, bases.get(i - done))).collect::<Vec<_>>()
        });
        for (&ci, res) in live.iter().zip(results) {
            for (opp, next, win) in res {
                let o = objective(ctx, &cs[ci], opp, next, win);
                let c = &mut cs[ci];
                c.opp.push(opp);
                c.next.push(next);
                c.win.push(win);
                c.obj.push(o);
            }
        }
        done = end;
        if cfg.race && done >= MIN_SAMPLES && live.len() > 1 {
            let margin = if cfg.mode == Mode::WinProb { cfg.win_tol } else { 0.0 };
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let leader = *live.iter().max_by(|&&a, &&b| mean(&cs[a].obj).total_cmp(&mean(&cs[b].obj))).unwrap();
            let lead_obj = cs[leader].obj.clone();
            for &ci in &live {
                if ci == leader {
                    continue;
                }
                let d: Vec<f64> = cs[ci].obj.iter().zip(&lead_obj).map(|(a, b)| a - b).collect();
                let m = mean(&d);
                let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (d.len() - 1) as f64;
                let se = (var / d.len() as f64).sqrt();
                if m + cfg.race_z * se < -margin {
                    cs[ci].live = false;
                    cs[ci].e.pruned = true;
                }
            }
            if cs.iter().filter(|c| c.live).count() == 1 {
                break;
            }
        }
        if cfg.sim_ms > 0 && start.elapsed() > Duration::from_millis(cfg.sim_ms) {
            break;
        }
    }
    // Paired standard error of each candidate's win% gap to the win% leader.
    let mut gap_se = vec![0.0; cs.len()];
    if cfg.mode == Mode::WinProb {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        if let Some(lead) = (0..cs.len()).filter(|&i| cs[i].live).max_by(|&a, &b| mean(&cs[a].win).total_cmp(&mean(&cs[b].win))) {
            for i in 0..cs.len() {
                let n = cs[i].win.len().min(cs[lead].win.len());
                if i == lead || n < 2 {
                    continue;
                }
                let d: Vec<f64> = (0..n).map(|j| cs[i].win[j] - cs[lead].win[j]).collect();
                let m = mean(&d);
                let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
                gap_se[i] = (var / n as f64).sqrt();
            }
        }
    }
    let evals = cs
        .into_iter()
        .zip(gap_se)
        .map(|(c, se)| {
            let mut e = c.e;
            e.win_gap_se = se;
            let k = c.opp.len().max(1);
            let nf = k as f64;
            let mut replies = c.opp.clone();
            replies.sort_unstable_by(|a, b| b.cmp(a));
            e.samples = c.opp.len();
            e.opp_mean = replies.iter().map(|&s| s as f64).sum::<f64>() / nf;
            let tail_n = ((nf * cfg.tail_frac).ceil() as usize).clamp(1, k);
            e.opp_tail = replies.iter().take(tail_n).map(|&s| s as f64).sum::<f64>() / tail_n as f64;
            e.p_big = replies.iter().filter(|&&s| s >= cfg.big_play).count() as f64 / nf;
            e.win = c.win.iter().sum::<f64>() / nf;
            if c.an1.is_none() {
                return e; // going out: static values stand
            }
            let mine = if cfg.plies >= 2 {
                e.next_mean = c.next.iter().sum::<f64>() / nf;
                let mut nexts = c.next.clone();
                nexts.sort_unstable_by(|a, b| b.total_cmp(a));
                e.next_tail = nexts.iter().take(tail_n).sum::<f64>() / tail_n as f64;
                cfg.w_next * e.next_mean
            } else {
                e.leave_value
            };
            e.my_points = e.action.score() as f64 + mine;
            let (w_opp, w_tail, up) = plan_weights(cfg, ctx.lead);
            e.equity = e.my_points - w_opp * e.opp_mean - w_tail * (e.opp_tail - e.opp_mean);
            if cfg.plies >= 2 {
                e.equity += up * (e.next_tail - e.next_mean);
            }
            e
        })
        .collect();
    (evals, done)
}

/// In win mode: is `e` within noise of the best win% among `best` (see `win_tol`, `win_tie_z`)?
fn win_tied(e: &Evaluation, best: f64, cfg: &Config) -> bool {
    !e.pruned && best - e.win <= (cfg.win_tie_z * e.win_gap_se).max(cfg.win_tol)
}

fn rank(evals: &mut [Evaluation], cfg: &Config) {
    // Candidates dropped by racing go after the survivors.
    match cfg.mode {
        Mode::Weighted => evals.sort_by(|a, b| a.pruned.cmp(&b.pruned).then_with(|| b.equity.total_cmp(&a.equity))),
        Mode::WinProb => {
            // Actions tied with the win% leader (within noise) come first, by
            // equity; then the rest by win%; then those dropped by racing.
            let best = evals.iter().filter(|e| !e.pruned).map(|e| e.win).fold(f64::NEG_INFINITY, f64::max);
            let tier = |e: &Evaluation| if e.pruned { 2 } else if win_tied(e, best, cfg) { 0 } else { 1 };
            evals.sort_by(|a, b| {
                let (ta, tb) = (tier(a), tier(b));
                ta.cmp(&tb).then_with(|| {
                    if ta == 0 {
                        b.equity.total_cmp(&a.equity)
                    } else {
                        b.win.total_cmp(&a.win).then_with(|| b.equity.total_cmp(&a.equity))
                    }
                })
            });
        }
        Mode::Lexicographic { score_tol, opp_tol } => {
            let live = |e: &Evaluation| !e.pruned;
            let best = evals.iter().filter(|e| live(e)).map(|e| e.my_points).fold(f64::NEG_INFINITY, f64::max);
            let tier1 = |e: &Evaluation| live(e) && e.my_points >= best - score_tol;
            let min_opp = evals.iter().filter(|e| tier1(e)).map(|e| e.opp_mean).fold(f64::INFINITY, f64::min);
            let tier = |e: &Evaluation| match (tier1(e), e.opp_mean <= min_opp + opp_tol, live(e)) {
                (true, true, _) => 0,
                (true, false, _) => 1,
                (false, _, true) => 2,
                _ => 3,
            };
            evals.sort_by(|a, b| {
                tier(a)
                    .cmp(&tier(b))
                    .then_with(|| a.opp_tail.total_cmp(&b.opp_tail))
                    .then_with(|| a.opp_mean.total_cmp(&b.opp_mean))
                    .then_with(|| b.my_points.total_cmp(&a.my_points))
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_weights_follow_the_lead() {
        let win = WinModel::default();
        assert_eq!(lead(&win, 0.0, 50), 0.0);
        assert!(lead(&win, 50.0, 20) > lead(&win, 50.0, 80)); // the same lead counts more late
        assert!(lead(&win, -500.0, 0) > -1.0 - 1e-12);
        let off = Config::default();
        assert_eq!(plan_weights(&off, 0.8), (off.w_opp, off.w_tail, 0.0));
        let cfg = Config { plan_opp: 0.25, plan_tail: 0.15, plan_up: 0.25, ..Config::default() };
        let (o, t, u) = plan_weights(&cfg, 1.0);
        assert!((o - 1.0).abs() < 1e-12 && (t - 0.25).abs() < 1e-12 && u == 0.0); // ahead: defend
        let (o, t, u) = plan_weights(&cfg, -1.0);
        assert!((o - 0.5).abs() < 1e-12 && t == 0.0 && (u - 0.25).abs() < 1e-12); // behind: chase
    }

    #[test]
    fn hypergeometric_odds() {
        let mut pool = Rack::default();
        pool.counts[16] = 1;
        pool.counts[0] = 3;
        let odds = letter_odds(&pool);
        assert!(odds.iter().all(|o| (o.p_any - 1.0).abs() < 1e-12));

        let full = Rack { counts: TILE_COUNTS };
        let blank = letter_odds(&full).into_iter().find(|o| o.tile == BLANK).unwrap();
        let exact = 1.0 - (98.0 * 97.0 * 96.0 * 95.0 * 94.0 * 93.0 * 92.0) / (100.0 * 99.0 * 98.0 * 97.0 * 96.0 * 95.0 * 94.0);
        assert!((blank.p_any - exact).abs() < 1e-12);
        assert!((blank.expected - 0.14).abs() < 1e-12);
    }

    #[test]
    fn bag_cycling_deals_every_tile_once_per_cycle() {
        let pool = Rack::parse("AAEEIOUBCDRSTNLLMP?").unwrap(); // 19 tiles: cycles of 3
        let mut rng = Rng::new(3);
        let (racks, bags) = fill(&pool, &vec![Rack::default(); 6], true, &mut rng);
        for (r, b) in racks.iter().zip(&bags) {
            assert_eq!(r.len(), 7);
            assert_eq!(r.plus(&Rack::from_tiles(b)), pool);
        }
        for cyc in racks.chunks(3) {
            // 21 rack slots over 19 tiles: each tile at least once, two twice
            let mut seen = Rack::default();
            cyc.iter().for_each(|r| seen = seen.plus(r));
            assert!((0..27).all(|i| seen.counts[i] >= pool.counts[i]));
            assert_eq!(seen.len(), 21);
        }
        // known kept tiles stay on the rack
        let kept = Rack::parse("EE").unwrap();
        let (racks, bags) = fill(&pool, &vec![kept; 5], true, &mut rng);
        for (r, b) in racks.iter().zip(&bags) {
            assert_eq!(r.len(), 7);
            assert!(r.counts[4] >= 2);
            assert_eq!(r.plus(&Rack::from_tiles(b)), pool);
        }
    }

    #[test]
    fn samples_respect_pool() {
        let full = Rack { counts: TILE_COUNTS };
        let mut rng = Rng::new(7);
        for r in sample_racks(&full, 500, &mut rng) {
            assert_eq!(r.len(), 7);
            assert!((0..27).all(|i| r.counts[i] <= full.counts[i]));
        }
        let mut small = Rack::default();
        small.counts[4] = 3;
        assert_eq!(sample_racks(&small, 50, &mut rng), vec![small]);
    }

    #[test]
    fn win_mode_breaks_noise_ties_by_equity() {
        let cfg = Config { mode: Mode::WinProb, ..Config::default() };
        let mk = |label: &str, win: f64, equity: f64, se: f64| Evaluation {
            action: Action::Exchange(Rack::parse(label).unwrap()),
            leave: Rack::default(),
            leave_value: 0.0,
            static_equity: equity,
            opp_mean: 0.0,
            opp_tail: 0.0,
            p_big: 0.0,
            next_mean: 0.0,
            next_tail: 0.0,
            out_bonus: 0,
            my_points: equity,
            equity,
            upper_bound: false,
            win: win,
            samples: 128,
            pruned: false,
            win_gap_se: se,
        };
        // B is 0.5 points of win% behind A: a tie, so B's higher equity wins.
        let mut v = vec![mk("A", 0.600, 10.0, 0.0), mk("B", 0.595, 20.0, 0.002)];
        rank(&mut v, &cfg);
        assert_eq!(v[0].action.label(), "-B");
        // C is 5 points ahead: a real difference, so C wins despite low equity.
        let mut v = vec![mk("A", 0.600, 10.0, 0.003), mk("B", 0.595, 20.0, 0.003), mk("C", 0.650, 0.0, 0.0)];
        rank(&mut v, &cfg);
        assert_eq!(v[0].action.label(), "-C");
        // A 3-point gap with a 4-point standard error is still noise.
        let mut v = vec![mk("A", 0.650, 0.0, 0.0), mk("B", 0.620, 30.0, 0.04)];
        rank(&mut v, &cfg);
        assert_eq!(v[0].action.label(), "-B");
    }

    #[test]
    fn exchange_subsets() {
        let r = Rack::parse("AAB").unwrap();
        // kept: {}, A, AA, B, AB  (AAB itself excluded)
        assert_eq!(kept_subsets(&r).len(), 5);
        assert_eq!(kept_subsets(&Rack::parse("ABCDEFG").unwrap()).len(), 127);
    }
}

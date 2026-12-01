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

use crate::board::{best_by, best_value, generate_moves, Analysis, Board, Move};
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
    pub big_play: i32,
    pub exchanges: bool,
    /// Infer the opponent's kept tiles from their last play.
    pub infer: bool,
    /// Softness of the inference, in equity points.
    pub infer_tau: f64,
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
    pub mode: Mode,
    pub threads: usize,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            candidates: 15,
            samples: 64,
            plies: 2,
            w_next: 1.0,
            w_opp: 0.5,
            w_tail: 0.25,
            tail_frac: 0.1,
            big_play: 50,
            exchanges: true,
            infer: true,
            infer_tau: 10.0,
            infer_proposals: 4,
            endgame_ms: 2000,
            peg_ms: 3000,
            peg_candidates: 10,
            peg_max_splits: 300,
            mode: Mode::Weighted,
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
    /// Going out with the bag empty: 2 × the opponent's rack.
    pub out_bonus: i32,
    /// Priority 1: score + (leave, or my expected next turn) + going-out bonus.
    pub my_points: f64,
    pub equity: f64,
    /// Endgame search only proved the value is at most `equity`.
    pub upper_bound: bool,
}

pub struct Decision {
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
    pub mv: Move,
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
) -> (Vec<Rack>, Option<f64>) {
    let samples = cfg.samples.max(1);
    if pool.len() <= RACK_SIZE {
        return (vec![*pool], None);
    }
    let Some(last) = opp_last.filter(|_| cfg.infer) else {
        return (sample_racks(pool, samples, rng), None);
    };
    let played = last.mv.used();
    let kept_n = RACK_SIZE.saturating_sub(played.len());
    if kept_n == 0 {
        // They played all 7: nothing was kept, nothing to infer.
        return (sample_racks(pool, samples, rng), None);
    }

    // Propose kept leaves uniformly from the pool and weight each by how
    // consistent their actual play is with holding it.
    let proposals = draw(pool, kept_n, samples * cfg.infer_proposals.max(1), rng);
    let mut uniq: Vec<Rack> = proposals.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let an = Analysis::new(&last.board_before, g);
    let their_eq = last.mv.score as f64;
    let uniq_w = par_map(&uniq, cfg.threads, |kept| {
        let eq_x = their_eq + leaves.value(kept);
        let rack_before = played.plus(kept);
        let best = best_value(g, &an, &rack_before, |m| m.score as f64 + leaves.value(m.leave)).unwrap_or(eq_x);
        (-(best - eq_x).max(0.0) / cfg.infer_tau).exp()
    });
    let wmap: HashMap<Rack, f64> = uniq.into_iter().zip(uniq_w).collect();
    let weights: Vec<f64> = proposals.iter().map(|k| wmap[k]).collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return (sample_racks(pool, samples, rng), None);
    }
    let ess = total * total / weights.iter().map(|w| w * w).sum::<f64>();

    // Systematic resampling of kept leaves, then a fresh uniform draw for the
    // tiles they picked up after playing.
    let rack_size = pool.len().min(RACK_SIZE);
    let step = total / samples as f64;
    let mut target = rng.unit() * step;
    let (mut acc, mut idx) = (0.0, 0);
    let mut racks = Vec::with_capacity(samples);
    for _ in 0..samples {
        while acc + weights[idx] < target && idx + 1 < weights.len() {
            acc += weights[idx];
            idx += 1;
        }
        let kept = proposals[idx];
        let fresh = draw(&pool.minus(&kept), rack_size - kept.len(), 1, rng)[0];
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

struct Ctx<'a> {
    g: &'a Gaddag,
    leaves: &'a LeaveModel,
    board: &'a Board,
    cfg: &'a Config,
    bag: usize,
    opp_racks: Vec<Rack>,
    /// Per opponent rack: the rest of the unseen tiles in a random order (the bag).
    bag_orders: Vec<Vec<usize>>,
}

/// Evaluate my options against the opponent model and rank them.
pub fn decide(
    g: &Gaddag,
    leaves: &LeaveModel,
    board: &Board,
    my_rack: &Rack,
    opp_last: Option<&OppLast>,
    cfg: &Config,
) -> Decision {
    let pool = unseen_pool(board, my_rack);
    let bag = pool.len() - pool.len().min(RACK_SIZE);
    let moves = generate_moves(g, board, my_rack);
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
        let static_equity = action.score() as f64 + leave_value + out_bonus as f64;
        Evaluation {
            action,
            leave,
            leave_value,
            static_equity,
            opp_mean: 0.0,
            opp_tail: 0.0,
            p_big: 0.0,
            next_mean: 0.0,
            out_bonus,
            my_points: static_equity,
            equity: static_equity,
            upper_bound: false,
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
                e
            })
            .collect();
        let how = if sol.solved { "solved".to_string() } else { format!("searched to depth {}", sol.depth) };
        return Decision {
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
        let splits = preendgame::evaluate(g, leaves, board, &pool, &mut pc, cfg);
        pc.sort_by(|a, b| b.equity.total_cmp(&a.equity));
        return Decision {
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
    let (opp_racks, inference_ess) = opponent_racks(g, leaves, &pool, opp_last, cfg, &mut rng);
    let bag_orders = opp_racks
        .iter()
        .map(|r| {
            let mut b = pool.minus(r).tiles();
            rng.shuffle(&mut b);
            b
        })
        .collect();
    let ctx = Ctx { g, leaves, board, cfg, bag, opp_racks, bag_orders };
    let mut evaluations = par_map(&cands, cfg.threads, |e| simulate(&ctx, e.clone()));
    rank(&mut evaluations, cfg.mode);
    Decision {
        evaluations,
        total_moves,
        opp_racks: ctx.opp_racks,
        exact_opponent_rack: bag == 0,
        inference_ess,
        phase: format!("{}-ply simulation", cfg.plies),
    }
}

fn simulate(ctx: &Ctx, mut e: Evaluation) -> Evaluation {
    let (g, leaves, cfg) = (ctx.g, ctx.leaves, ctx.cfg);
    if e.out_bonus > 0 {
        return e; // I go out: the game ends, no reply.
    }
    let board1 = match &e.action {
        Action::Play(m) => ctx.board.with_move(m),
        _ => ctx.board.clone(),
    };
    let an1 = Analysis::new(&board1, g);
    let my_draw = match &e.action {
        Action::Play(_) => (RACK_SIZE - e.leave.len()).min(ctx.bag),
        Action::Exchange(r) => r.len(),
        Action::Pass => 0,
    };
    let bag1 = match &e.action {
        Action::Play(_) => ctx.bag - my_draw,
        _ => ctx.bag,
    };
    let my_stuck = e.leave.value(); // points I lose if the opponent goes out

    let mut replies = Vec::with_capacity(ctx.opp_racks.len());
    let mut nexts = Vec::with_capacity(ctx.opp_racks.len());
    for (i, opp) in ctx.opp_racks.iter().enumerate() {
        // ply 1: opponent's best play by score + leave
        let opp_len = opp.len();
        let reply = best_by(g, &an1, opp, |m| {
            let bag_after = bag1.saturating_sub(opp_len - m.leave.len());
            let out = if bag1 == 0 && m.leave.is_empty() { 2 * my_stuck } else { 0 };
            m.score as f64 + leaves.term(m.leave, bag_after) + out as f64
        });
        let opp_out = bag1 == 0 && reply.as_ref().is_some_and(|(m, _)| m.tiles.len() == opp_len);
        let opp_score = reply.as_ref().map_or(0, |(m, _)| m.score) + if opp_out { my_stuck } else { 0 };
        replies.push(opp_score);

        if cfg.plies >= 2 {
            let next = if opp_out {
                -(my_stuck as f64)
            } else {
                // ply 2: I draw, then play my best by score + leave
                let rack2 = e.leave.plus(&Rack::from_tiles(&ctx.bag_orders[i][..my_draw]));
                let opp_draw = reply.as_ref().map_or(0, |(m, _)| m.tiles.len()).min(bag1);
                let bag2 = bag1 - opp_draw;
                let board2 = match &reply {
                    Some((m, _)) => board1.with_move(m),
                    None => board1.clone(),
                };
                let an2 = Analysis::new(&board2, g);
                let len2 = rack2.len();
                best_value(g, &an2, &rack2, |m| {
                    m.score as f64 + leaves.term(m.leave, bag2.saturating_sub(len2 - m.leave.len()))
                })
                .unwrap_or(0.0)
            };
            nexts.push(next);
        }
    }

    replies.sort_unstable_by(|a, b| b.cmp(a));
    let n = replies.len() as f64;
    e.opp_mean = replies.iter().map(|&s| s as f64).sum::<f64>() / n;
    let tail_n = ((n * cfg.tail_frac).ceil() as usize).clamp(1, replies.len());
    e.opp_tail = replies[..tail_n].iter().map(|&s| s as f64).sum::<f64>() / tail_n as f64;
    e.p_big = replies.iter().filter(|&&s| s >= cfg.big_play).count() as f64 / n;
    let mine = if cfg.plies >= 2 {
        e.next_mean = nexts.iter().sum::<f64>() / n;
        cfg.w_next * e.next_mean
    } else {
        e.leave_value
    };
    e.my_points = e.action.score() as f64 + mine;
    e.equity = e.my_points - cfg.w_opp * e.opp_mean - cfg.w_tail * (e.opp_tail - e.opp_mean);
    e
}

fn rank(evals: &mut [Evaluation], mode: Mode) {
    match mode {
        Mode::Weighted => evals.sort_by(|a, b| b.equity.total_cmp(&a.equity)),
        Mode::Lexicographic { score_tol, opp_tol } => {
            let best = evals.iter().map(|e| e.my_points).fold(f64::NEG_INFINITY, f64::max);
            let tier1 = |e: &Evaluation| e.my_points >= best - score_tol;
            let min_opp = evals.iter().filter(|e| tier1(e)).map(|e| e.opp_mean).fold(f64::INFINITY, f64::min);
            let tier = |e: &Evaluation| match (tier1(e), e.opp_mean <= min_opp + opp_tol) {
                (true, true) => 0,
                (true, false) => 1,
                _ => 2,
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
    fn exchange_subsets() {
        let r = Rack::parse("AAB").unwrap();
        // kept: {}, A, AA, B, AB  (AAB itself excluded)
        assert_eq!(kept_subsets(&r).len(), 5);
        assert_eq!(kept_subsets(&Rack::parse("ABCDEFG").unwrap()).len(), 127);
    }
}

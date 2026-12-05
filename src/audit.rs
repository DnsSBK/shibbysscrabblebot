//! Where does the bot lose points? Compare its decisions with a much deeper reference search.
//!
//! The **reference** plays each option out for `plies` turns (me, opponent, me, opponent):
//! every later turn is the best play by score + leave. The opponent's rack and the bag
//! order come from the unseen tiles, drawn uniformly. The result is the points spread
//! over those turns, plus my last leave minus the opponent's. Every option uses the same
//! racks and bag orders, so the differences between options are less noisy than their
//! values.
//!
//! **Winner's curse:** the option the reference rates best on one set of racks looks
//! better than it really is on those racks. So the reference picks its favourite on one
//! set (`select`). It then compares the favourite with the bot's pick on a *fresh* set
//! (`estimate`), which gives an unbiased loss for that position.
//!
//! `screen` uses the same reference to compare two bot configurations on the same
//! positions:
//! - how often they choose differently;
//! - what each difference is worth by the reference.
//!
//! Only positions where the two bots disagree carry any signal. A few hundred positions
//! therefore say more than a few hundred games, whose results are mostly tile luck.

use crate::board::{best_by, moves_from, score_plus_leave, Analysis, Board};
use crate::game::{play_game, Player, Position};
use crate::gaddag::Gaddag;
use crate::leave::LeaveModel;
use crate::rng::Rng;
use crate::strategy::{decide, kept_subsets, par_map, unseen_pool, Action, Config, Knowledge};
use crate::tiles::*;
use crate::winprob::WinModel;

pub struct RefConfig {
    /// Turns played out, including the option itself (even, so both sides move equally often).
    /// 0 = play to the end of the game and score the final spread (no leave values).
    pub plies: usize,
    /// Draw the opponent's rack from the bot's inferred racks instead of uniformly.
    pub infer: bool,
    /// Plays the reference considers (best by score + leave), plus the bots' picks and 3 exchanges.
    pub candidates: usize,
    /// Racks used to choose the reference's favourite.
    pub select: usize,
    /// Fresh racks used to compare it with the bot's pick.
    pub estimate: usize,
}

/// Play `action` and then `plies - 1` turns of score + leave, for one ordering of
/// the unseen tiles (the opponent's rack is the last 7 of `order`). Returns my
/// points minus theirs, plus my last leave minus theirs.
#[allow(clippy::too_many_arguments)]
pub fn rollout(g: &Gaddag, leaves: &LeaveModel, board: &Board, an0: &Analysis, my_rack: &Rack, action: &Action, order: &[usize], plies: usize, seed: u64) -> f64 {
    let mut bag: Vec<usize> = order.to_vec();
    let mut racks = [*my_rack, Rack::default()];
    for _ in 0..RACK_SIZE {
        if let Some(t) = bag.pop() {
            racks[1].add(t);
        }
    }
    let draw = |rack: &mut Rack, bag: &mut Vec<usize>| {
        while rack.len() < RACK_SIZE {
            match bag.pop() {
                Some(t) => rack.add(t),
                None => break,
            }
        }
    };
    let mut v = 0.0;
    let mut last_leave = [0.0f64; 2];
    let mut board = board.clone();
    let mut an: Option<Analysis> = None; // None = an0 still applies
    let full = plies == 0;
    let mut scoreless = 0;
    // with the bag empty, kept tiles count against you; when the game ends unfinished, so do racks
    let finish = |v: f64, racks: &[Rack; 2]| v - racks[0].value() as f64 + racks[1].value() as f64;

    // ply 0: the option
    match action {
        Action::Play(m) => {
            racks[0] = racks[0].minus(&m.used());
            v += m.score as f64;
            let after = board.with_move(m);
            if full || plies > 1 {
                an = Some(an0.after(&after, g, m));
            }
            board = after;
            let leave = racks[0];
            draw(&mut racks[0], &mut bag);
            last_leave[0] = leaves.term(&leave, bag.len());
            if racks[0].is_empty() && bag.is_empty() {
                return v + 2.0 * racks[1].value() as f64;
            }
        }
        Action::Exchange(r) => {
            scoreless = 1;
            racks[0] = racks[0].minus(r);
            let leave = racks[0];
            draw(&mut racks[0], &mut bag);
            bag.extend(r.tiles());
            Rng::new(seed).shuffle(&mut bag);
            last_leave[0] = leaves.term(&leave, bag.len());
        }
        Action::Pass => {
            scoreless = 1;
            last_leave[0] = leaves.term(&racks[0], bag.len());
        }
    }

    let mut ply = 1;
    while if full { ply < 100 } else { ply < plies } {
        let p = ply % 2;
        let sign = if p == 0 { 1.0 } else { -1.0 };
        let n = racks[p].len();
        let bl = bag.len();
        let cur = an.as_ref().unwrap_or(an0);
        let best = best_by(g, cur, &racks[p], score_plus_leave(|l| leaves.term(l, bl.saturating_sub(n - l.len()))));
        match best {
            None => {
                last_leave[p] = leaves.term(&racks[p], bl);
                scoreless += 1;
                if full && scoreless >= if bag.is_empty() { 2 } else { 6 } {
                    return finish(v, &racks);
                }
            }
            Some((m, _)) => {
                scoreless = 0;
                racks[p] = racks[p].minus(&m.used());
                v += sign * m.score as f64;
                let after = board.with_move(&m);
                if full || ply + 1 < plies {
                    an = Some(cur.after(&after, g, &m));
                }
                board = after;
                let leave = racks[p];
                draw(&mut racks[p], &mut bag);
                last_leave[p] = leaves.term(&leave, bag.len());
                if racks[p].is_empty() && bag.is_empty() {
                    return v + sign * 2.0 * racks[1 - p].value() as f64;
                }
            }
        }
        ply += 1;
    }
    if full {
        return finish(v, &racks);
    }
    v + last_leave[0] - last_leave[1]
}

/// Per-sample rollout values of each action, all on the same `n` orderings of the unseen tiles.
#[allow(clippy::too_many_arguments)]
fn evaluate(g: &Gaddag, leaves: &LeaveModel, board: &Board, an0: &Analysis, rack: &Rack, actions: &[Action], n: usize, plies: usize, opp: &[Rack], seed: u64) -> Vec<Vec<f64>> {
    let pool = unseen_pool(board, rack);
    let mut rng = Rng::new(seed);
    let orders: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            // the opponent's rack is the last 7 tiles of the order
            if opp.is_empty() {
                let mut o = pool.tiles();
                rng.shuffle(&mut o);
                o
            } else {
                let r = opp[(i + rng.below(opp.len())) % opp.len()];
                let mut o = pool.minus(&r).tiles();
                rng.shuffle(&mut o);
                o.extend(r.tiles());
                o
            }
        })
        .collect();
    actions
        .iter()
        .map(|a| orders.iter().enumerate().map(|(i, o)| rollout(g, leaves, board, an0, rack, a, o, plies, seed ^ (i as u64 + 1))).collect())
        .collect()
}

fn describe(rc: &RefConfig) -> String {
    let depth = if rc.plies == 0 { "play-to-the-end".to_string() } else { format!("{}-ply score+leave", rc.plies) };
    format!("{depth} rollouts, {} opponent racks", if rc.infer { "inferred" } else { "uniform" })
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Mean and standard error of `a - b`, paired by sample.
fn paired(a: &[f64], b: &[f64]) -> (f64, f64) {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let m = mean(&d);
    let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (d.len().max(2) - 1) as f64;
    (m, (var / d.len().max(1) as f64).sqrt())
}

/// The reference's candidate options: the best plays by score + leave, the 3 best
/// exchanges, and `extra` (the bots' picks).
fn ref_candidates(g: &Gaddag, leaves: &LeaveModel, an0: &Analysis, rack: &Rack, bag: usize, n: usize, extra: &[Action]) -> Vec<Action> {
    let static_value = |a: &Action| {
        let leave = rack.minus(&a.used());
        let drawn = if matches!(a, Action::Play(_)) { (RACK_SIZE - leave.len()).min(bag) } else { 0 };
        a.score() as f64 + leaves.term(&leave, bag - drawn)
    };
    let mut plays: Vec<(f64, Action)> = moves_from(g, an0, rack).into_iter().map(Action::Play).map(|a| (static_value(&a), a)).collect();
    plays.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out: Vec<Action> = plays.into_iter().take(n).map(|(_, a)| a).collect();
    if bag >= RACK_SIZE {
        let mut xs: Vec<(f64, Action)> =
            kept_subsets(rack).into_iter().map(|k| Action::Exchange(rack.minus(&k))).map(|a| (static_value(&a), a)).collect();
        xs.sort_by(|a, b| b.0.total_cmp(&a.0));
        out.extend(xs.into_iter().take(3).map(|(_, a)| a));
    }
    for a in extra {
        if !out.contains(a) {
            out.push(a.clone());
        }
    }
    out
}

/// Midgame positions (bag >= 7, where the simulation decides) from `games`
/// self-play games of `player` against itself.
pub fn collect_positions(g: &Gaddag, leaves: &LeaveModel, win: &WinModel, player: &Player, games: usize, seed: u64, threads: usize) -> Vec<Position> {
    let player = match player {
        Player::Bot(c) => Player::Bot(Config { threads: 1, ..c.clone() }),
        p => p.clone(),
    };
    let ids: Vec<u64> = (0..games as u64).collect();
    let per_game = par_map(&ids, threads, |&i| {
        let r = play_game(g, [leaves, leaves], [win, win], [&player, &player], seed.wrapping_add(i * 7919), false);
        r.positions.into_iter().filter(|p| p.bag >= RACK_SIZE).collect::<Vec<_>>()
    });
    per_game.into_iter().flatten().collect()
}

/// The bot's pick, the actions it simulated, and the opponent racks it used.
fn pick(g: &Gaddag, leaves: &LeaveModel, win: &WinModel, pos: &Position, cfg: &Config, seed: u64) -> (Action, Vec<Action>, Vec<Rack>) {
    let k = Knowledge { leaves, win, opp_last: pos.opp_last.as_ref(), spread: pos.spread };
    let cfg = Config { threads: 1, seed, ..cfg.clone() };
    let d = decide(g, &k, &pos.board, &pos.rack, &cfg);
    let considered: Vec<Action> = d.evaluations.iter().map(|e| e.action.clone()).collect();
    (considered.first().cloned().unwrap_or(Action::Pass), considered, d.opp_racks)
}

struct Audited {
    bag: usize,
    rack: Rack,
    pick: Action,
    best: Action,
    /// best's estimated value minus pick's, on fresh racks, and its standard error.
    loss: f64,
    se: f64,
    /// The reference favourite was one of the options the bot simulated.
    in_cands: bool,
}

fn bucket_of_bag(bag: usize) -> &'static str {
    match bag {
        50.. => "bag 50+",
        30..=49 => "bag 30-49",
        21..=29 => "bag 21-29",
        _ => "bag 7-20 (win mode)",
    }
}

fn is_bingo(a: &Action) -> bool {
    matches!(a, Action::Play(m) if m.tiles.len() == RACK_SIZE)
}

fn summarise(label: &str, rows: &[&Audited]) {
    if rows.is_empty() {
        return;
    }
    let n = rows.len() as f64;
    let agree = rows.iter().filter(|r| r.pick == r.best).count() as f64;
    let m = rows.iter().map(|r| r.loss).sum::<f64>() / n;
    // spread of the per-position losses plus their own sampling noise
    let sd = (rows.iter().map(|r| (r.loss - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    let big = rows.iter().filter(|r| r.loss > 5.0).count() as f64;
    println!("{label:<34} {:>5} {:>7.0}% {:>8.2} ±{:>5.2} {:>9.1} {:>7.0}%", rows.len(), 100.0 * agree / n, m, sd / n.sqrt(), m * n, 100.0 * big / n);
}

#[allow(clippy::too_many_arguments)]
pub fn audit(g: &Gaddag, leaves: &LeaveModel, win: &WinModel, bot: &Config, rc: &RefConfig, positions: &[Position], games: usize, threads: usize, seed: u64) {
    let idx: Vec<usize> = (0..positions.len()).collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let rows: Vec<Audited> = par_map(&idx, threads, |&i| {
        let pos = &positions[i];
        let s = seed ^ (i as u64).wrapping_mul(0x9E37_79B9);
        let (pick_a, considered, racks) = pick(g, leaves, win, pos, bot, s);
        let opp: &[Rack] = if rc.infer { &racks } else { &[] };
        let an0 = Analysis::new(&pos.board, g);
        let cands = ref_candidates(g, leaves, &an0, &pos.rack, pos.bag, rc.candidates, std::slice::from_ref(&pick_a));
        let sel = evaluate(g, leaves, &pos.board, &an0, &pos.rack, &cands, rc.select, rc.plies, opp, s ^ 1);
        let bi = (0..cands.len()).max_by(|&a, &b| mean(&sel[a]).total_cmp(&mean(&sel[b]))).unwrap();
        let best = cands[bi].clone();
        let (loss, se) = if best == pick_a {
            (0.0, 0.0)
        } else {
            let est = evaluate(g, leaves, &pos.board, &an0, &pos.rack, &[best.clone(), pick_a.clone()], rc.estimate, rc.plies, opp, s ^ 2);
            paired(&est[0], &est[1])
        };
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        // one line per position as it finishes, so a run cut short still leaves data
        eprintln!(
            "row {k}/{} bag {} rack {} bot {} {} ref {} {} loss {:.2} se {:.2} {}",
            positions.len(),
            pos.bag,
            pos.rack,
            pick_a.coord(),
            pick_a.label(),
            best.coord(),
            best.label(),
            loss,
            se,
            if considered.contains(&best) { "simulated" } else { "not-simulated" }
        );
        Audited { bag: pos.bag, rack: pos.rack, in_cands: considered.contains(&best), pick: pick_a, best, loss, se }
    });

    let per_game = rows.len() as f64 / games.max(1) as f64;
    let total: f64 = rows.iter().map(|r| r.loss).sum();
    println!(
        "\n{} midgame positions from {games} games ({per_game:.1} per game). Reference: {}, {} options, {} racks to choose, {} fresh racks to estimate.",
        rows.len(),
        describe(rc),
        rc.candidates,
        rc.select,
        rc.estimate
    );
    println!(
        "Estimated loss against the reference: {:.2} points per decision, so about {:.1} points per game per player (bag >= 7 only).\n",
        total / rows.len().max(1) as f64,
        total / games.max(1) as f64 / 2.0
    );
    println!("{:<34} {:>5} {:>8} {:>8} {:>6} {:>9} {:>8}", "positions", "n", "agree", "loss", "se", "total", ">5 pts");
    let all: Vec<&Audited> = rows.iter().collect();
    summarise("all", &all);
    println!("-- by phase");
    for b in ["bag 50+", "bag 30-49", "bag 21-29", "bag 7-20 (win mode)"] {
        summarise(b, &all.iter().copied().filter(|r| bucket_of_bag(r.bag) == b).collect::<Vec<_>>());
    }
    println!("-- when the bot disagrees, why");
    let dis: Vec<&Audited> = all.iter().copied().filter(|r| r.pick != r.best).collect();
    summarise("favourite not simulated by bot", &dis.iter().copied().filter(|r| !r.in_cands).collect::<Vec<_>>());
    summarise("favourite simulated, ranked lower", &dis.iter().copied().filter(|r| r.in_cands).collect::<Vec<_>>());
    summarise("favourite scores more (bot kept)", &dis.iter().copied().filter(|r| r.best.score() > r.pick.score()).collect::<Vec<_>>());
    summarise("favourite scores less (bot cashed)", &dis.iter().copied().filter(|r| r.best.score() < r.pick.score()).collect::<Vec<_>>());
    summarise("same score (placement/leave)", &dis.iter().copied().filter(|r| r.best.score() == r.pick.score()).collect::<Vec<_>>());
    summarise("bot exchanged", &dis.iter().copied().filter(|r| matches!(r.pick, Action::Exchange(_))).collect::<Vec<_>>());
    summarise("favourite is an exchange", &dis.iter().copied().filter(|r| matches!(r.best, Action::Exchange(_))).collect::<Vec<_>>());
    summarise("favourite is a bingo, pick not", &dis.iter().copied().filter(|r| is_bingo(&r.best) && !is_bingo(&r.pick)).collect::<Vec<_>>());
    println!("-- by rack");
    summarise("blank on rack", &all.iter().copied().filter(|r| r.rack.counts[BLANK] > 0).collect::<Vec<_>>());
    summarise("S on rack", &all.iter().copied().filter(|r| r.rack.counts[18] > 0).collect::<Vec<_>>());
    let vowels = |r: &Rack| (0..26).filter(|&i| crate::leave::is_vowel(i)).map(|i| r.counts[i] as usize).sum::<usize>();
    summarise("0-1 vowels", &all.iter().copied().filter(|r| vowels(&r.rack) <= 1).collect::<Vec<_>>());
    summarise("5+ vowels", &all.iter().copied().filter(|r| vowels(&r.rack) >= 5).collect::<Vec<_>>());
    summarise("Q on rack", &all.iter().copied().filter(|r| r.rack.counts[16] > 0).collect::<Vec<_>>());

    let mut worst: Vec<&Audited> = dis.clone();
    worst.sort_by(|a, b| b.loss.total_cmp(&a.loss));
    println!("\nlargest losses:");
    for r in worst.iter().take(12) {
        println!(
            "  bag {:>2} rack {:<7}  bot {} {}  ({:+.1} ±{:.1})  reference {} {}{}",
            r.bag,
            r.rack.to_string(),
            r.pick.coord(),
            r.pick.label(),
            -r.loss,
            r.se,
            r.best.coord(),
            r.best.label(),
            if r.in_cands { "" } else { "  [not simulated]" }
        );
    }
}

/// How often do two configurations pick differently on the same positions, and
/// which is better when they do?
#[allow(clippy::too_many_arguments)]
pub fn screen(g: &Gaddag, leaves: [&LeaveModel; 2], win: [&WinModel; 2], bots: [&Config; 2], names: [&str; 2], rc: &RefConfig, positions: &[Position], games: usize, threads: usize, seed: u64) {
    let idx: Vec<usize> = (0..positions.len()).collect();
    let rows: Vec<Option<(usize, f64, f64)>> = par_map(&idx, threads, |&i| {
        let pos = &positions[i];
        let s = seed ^ (i as u64).wrapping_mul(0x9E37_79B9);
        let (a, _, racks) = pick(g, leaves[0], win[0], pos, bots[0], s);
        let (b, _, _) = pick(g, leaves[1], win[1], pos, bots[1], s);
        let opp: &[Rack] = if rc.infer { &racks } else { &[] };
        if a == b {
            return None;
        }
        let an0 = Analysis::new(&pos.board, g);
        let est = evaluate(g, leaves[0], &pos.board, &an0, &pos.rack, &[b, a], rc.estimate, rc.plies, opp, s ^ 2);
        let (d, se) = paired(&est[0], &est[1]);
        Some((pos.bag, d, se))
    });
    let n = rows.len() as f64;
    let changed: Vec<(usize, f64, f64)> = rows.into_iter().flatten().collect();
    let k = changed.len() as f64;
    let sum: f64 = changed.iter().map(|r| r.1).sum();
    // per-position mean over all positions (unchanged ones contribute 0)
    let m = sum / n;
    let var = (changed.iter().map(|r| (r.1 - m).powi(2)).sum::<f64>() + (n - k) * m * m) / (n - 1.0).max(1.0);
    let se = (var / n).sqrt();
    let per_game = n / games.max(1) as f64 / 2.0;
    println!("\n{} vs {} on {} midgame positions ({} reference, {} racks per comparison)", names[1], names[0], positions.len(), describe(rc), rc.estimate);
    println!("decisions changed: {} ({:.1}%)", changed.len(), 100.0 * k / n.max(1.0));
    if k > 0.0 {
        let wins = changed.iter().filter(|r| r.1 > 0.0).count();
        println!("when changed: {:+.2} points per changed decision, {} of {} better by the reference", sum / k, wins, changed.len());
    }
    println!(
        "per decision: {:+.3} ± {:.3} points, so about {:+.2} ± {:.2} points per game ({per_game:.1} midgame decisions per player per game)",
        m,
        se,
        m * per_game,
        se * per_game
    );
}

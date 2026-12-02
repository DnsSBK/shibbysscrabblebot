//! Learn leave values from self-play.
//!
//! For each turn where the bag still had tiles, the value of the leave L kept is
//! estimated by what it led to: the same player's next score plus the (current)
//! value of the leave they kept after that, i.e. a TD(0) target
//!     y = next_score + V(next_leave)  ≈  bias + w · features(L).
//! The weights are fitted by ridge regression pulled towards the starting model,
//! so rarely seen features (e.g. two blanks) stay close to the heuristic. Several
//! rounds re-play games with the improved model.

use crate::gaddag::Gaddag;
use crate::game::{play_game, Player};
use crate::leave::{LeaveModel, N_FEATURES};
use crate::strategy::{par_map, Config};
use crate::tiles::index_char;

const N: usize = N_FEATURES + 1; // + bias

pub fn train(g: &Gaddag, mut model: LeaveModel, games: usize, rounds: usize, lambda: f64, cfg: &Config) -> LeaveModel {
    let bot = Player::Bot(Config { plies: 0, threads: 1, mode: crate::strategy::Mode::Weighted, ..cfg.clone() });
    for round in 0..rounds {
        let t = std::time::Instant::now();
        let seeds: Vec<u64> = (0..games as u64).map(|i| cfg.seed ^ (round as u64) << 40 ^ i).collect();
        let histories = par_map(&seeds, cfg.threads, |&s| play_game(g, [&model, &model], [&crate::winprob::WinModel::default(); 2], [&bot, &bot], s, false).history);

        let mut xtx = vec![[0.0f64; N]; N];
        let mut xty = [0.0f64; N];
        let (mut count, mut ysum, mut points) = (0usize, 0.0, 0i64);
        let mut feats = Vec::new();
        for h in &histories {
            points += h.iter().map(|t| t.score as i64).sum::<i64>();
            for p in 0..2 {
                let turns: Vec<_> = h.iter().filter(|t| t.player == p).collect();
                for w in turns.windows(2) {
                    let (t, next) = (w[0], w[1]);
                    if t.bag_after == 0 || t.leave.len() >= RACK_SIZE_PASS {
                        continue;
                    }
                    let y = next.score as f64 + if next.bag_after > 0 { model.value(&next.leave) } else { 0.0 };
                    LeaveModel::features(&t.leave, &mut feats);
                    feats.push((N_FEATURES, 1.0));
                    for &(i, xi) in &feats {
                        xty[i] += xi * y;
                        for &(j, xj) in &feats {
                            xtx[i][j] += xi * xj;
                        }
                    }
                    count += 1;
                    ysum += y;
                }
            }
        }
        // ridge towards the current model; the bias is free
        let mut b = xty;
        for i in 0..N_FEATURES {
            xtx[i][i] += lambda;
            b[i] += lambda * model.w[i];
        }
        xtx[N_FEATURES][N_FEATURES] += 1e-6;
        let w = solve(xtx, b);
        model.w.copy_from_slice(&w[..N_FEATURES]);
        eprintln!(
            "round {}: {games} games, {:.0} pts/game, {count} leaves, mean target {:.1}, bias {:.1}, {:.1?}",
            round + 1,
            points as f64 / games as f64 / 2.0,
            ysum / count.max(1) as f64,
            w[N_FEATURES],
            t.elapsed()
        );
        let singles: Vec<String> = (0..27).map(|t| format!("{}{:+.1}", index_char(t), model.w[t])).collect();
        eprintln!("  single-tile values: {}", singles.join(" "));
    }
    model
}

/// Passing keeps the whole rack; that is not a leave choice, so skip it.
const RACK_SIZE_PASS: usize = crate::tiles::RACK_SIZE;

/// Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<[f64; N]>, mut b: [f64; N]) -> [f64; N] {
    for col in 0..N {
        let piv = (col..N).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for row in col + 1..N {
            let f = a[row][col] / d;
            if f != 0.0 {
                for k in col..N {
                    a[row][k] -= f * a[col][k];
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = [0.0; N];
    for row in (0..N).rev() {
        let s: f64 = (row + 1..N).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    x
}

/// Fit the win-probability model on positions from static-vs-static self-play:
/// after every turn, (mover's spread, tiles in the bag, did the mover win?).
pub fn train_winprob(g: &Gaddag, leaves: &LeaveModel, games: usize, cfg: &Config) -> crate::winprob::WinModel {
    use crate::winprob::{Sample, WinModel};
    let t = std::time::Instant::now();
    let bot = Player::Bot(Config { plies: 0, threads: 1, mode: crate::strategy::Mode::Weighted, endgame_ms: 0, peg_ms: 0, ..cfg.clone() });
    let start = WinModel::default();
    let seeds: Vec<u64> = (0..games as u64).map(|i| cfg.seed ^ 0xA11CE ^ i).collect();
    let results = par_map(&seeds, cfg.threads, |&s| play_game(g, [leaves, leaves], [&start, &start], [&bot, &bot], s, false));
    let mut data = Vec::new();
    for r in &results {
        let outcome = |p: usize| match r.scores[p].cmp(&r.scores[1 - p]) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 0.5,
        };
        let mut pts = [0i32; 2];
        let mut last_leave = [0.0f64; 2];
        for turn in &r.history {
            let p = turn.player;
            pts[p] += turn.score;
            // leave values only while the bag has tiles (afterwards racks are about to be scored as points)
            let my_leave = if turn.bag_after > 0 { leaves.value(&turn.leave) } else { 0.0 };
            last_leave[p] = my_leave;
            let opp_leave = if turn.bag_after > 0 { last_leave[1 - p] } else { 0.0 };
            data.push(Sample { spread: (pts[p] - pts[1 - p]) as f64, my_leave, opp_leave, bag: turn.bag_after, y: outcome(p) });
        }
    }
    let plain = WinModel::fit(&data, &WinModel { wl: 0.0, wo: 0.0, ..start.clone() }, false);
    let fit = WinModel::fit(&data, &plain, true);
    eprintln!(
        "  spread only: log-loss {:.4}; with leaves: {:.4}  (my leave x{:.2}, opponent's leave x{:.2}, opponent average {:+.1})",
        plain.log_loss(&data),
        fit.log_loss(&data),
        fit.wl,
        fit.wo,
        fit.opp_mean
    );
    eprintln!(
        "{games} games, {} positions, {:.1?}: log-loss {:.4} (start) -> {:.4} (fit); always-50% would be {:.4}",
        data.len(),
        t.elapsed(),
        start.log_loss(&data),
        fit.log_loss(&data),
        std::f64::consts::LN_2
    );
    // calibration by predicted probability
    let mut bins = [(0.0f64, 0.0f64, 0usize); 10];
    for &Sample { spread, my_leave, opp_leave, bag, y } in &data {
        let p = fit.after_move_racks(spread, my_leave, opp_leave, bag);
        let k = ((p * 10.0) as usize).min(9);
        bins[k].0 += p;
        bins[k].1 += y;
        bins[k].2 += 1;
    }
    eprintln!("  calibration (predicted -> actual win rate, positions):");
    for (p, y, n) in bins.iter().filter(|b| b.2 > 0) {
        eprintln!("    {:>5.1}% -> {:>5.1}%  ({n})", 100.0 * p / *n as f64, 100.0 * y / *n as f64);
    }
    fit
}

/// Learn superleaves: one value per leave, from static self-play.
///
/// Each turn with tiles left in the bag gives a TD(0) target for the leave L it
/// kept, y = next score + V(next leave), as in `train`. A leave's value is the
/// linear prior plus its mean residual, shrunk towards the prior:
///     V(L) = linear(L) + Σ (y − b − linear(L)) / (n_L + shrink)
/// where b centres the residuals. A rarely seen leave stays near the prior;
/// one seen thousands of times gets its own average. Leaves seen fewer than
/// `min_count` times are left out and use the prior. Each round re-plays games
/// with the improved values, so the targets improve too.
pub fn train_superleaves(
    g: &Gaddag,
    mut model: LeaveModel,
    games: usize,
    rounds: usize,
    shrink: f64,
    min_count: usize,
    cfg: &Config,
) -> LeaveModel {
    use crate::leave::{leave_key, LeaveTable, MAX_LEAVE};
    use std::collections::HashMap;
    let bot = Player::Bot(Config { plies: 0, threads: 1, mode: crate::strategy::Mode::Weighted, endgame_ms: 0, peg_ms: 0, ..cfg.clone() });
    let win = crate::winprob::WinModel::default();
    const CHUNK: usize = 4000;
    for round in 0..rounds {
        let t = std::time::Instant::now();
        // key -> (sum of y − linear, count, a rack with that leave)
        let mut acc: HashMap<u32, (f64, u32, crate::tiles::Rack)> = HashMap::new();
        let (mut total, mut count) = (0.0f64, 0usize);
        let mut done = 0;
        while done < games {
            let n = CHUNK.min(games - done);
            let seeds: Vec<u64> = (0..n as u64).map(|i| cfg.seed ^ (0x5EAF << 32) ^ ((round as u64) << 40) ^ (done as u64 + i)).collect();
            let histories = par_map(&seeds, cfg.threads, |&s| play_game(g, [&model, &model], [&win, &win], [&bot, &bot], s, false).history);
            for h in &histories {
                for p in 0..2 {
                    let turns: Vec<_> = h.iter().filter(|t| t.player == p).collect();
                    for w in turns.windows(2) {
                        let (t, next) = (w[0], w[1]);
                        let len = t.leave.len();
                        if t.bag_after == 0 || len == 0 || len > MAX_LEAVE {
                            continue;
                        }
                        let y = next.score as f64 + if next.bag_after > 0 { model.value(&next.leave) } else { 0.0 };
                        let r = y - model.linear(&t.leave);
                        let e = acc.entry(leave_key(&t.leave)).or_insert((0.0, 0, t.leave));
                        e.0 += r;
                        e.1 += 1;
                        total += r;
                        count += 1;
                    }
                }
            }
            done += n;
        }
        let b = total / count.max(1) as f64;
        let mut table = LeaveTable::default();
        let mut covered = 0usize;
        for (&k, &(sum, n, rack)) in &acc {
            if (n as usize) < min_count {
                continue;
            }
            covered += n as usize;
            let v = model.linear(&rack) + (sum - b * n as f64) / (n as f64 + shrink);
            table.insert(k, v as f32);
        }
        model.table = Some(std::sync::Arc::new(table));
        eprintln!(
            "round {}: {games} games, {count} leaves ({} distinct), {} kept (n >= {min_count}, {:.1}% of samples), offset {b:.1}, {:.1?}",
            round + 1,
            acc.len(),
            model.table.as_ref().unwrap().len(),
            100.0 * covered as f64 / count.max(1) as f64,
            t.elapsed()
        );
        let show: Vec<String> = ["?", "S", "ERS", "ING", "AEINST", "?S", "Q", "QU", "UU", "VV", "IIU", "EEE", "CH", "RT"]
            .iter()
            .map(|s| {
                let r = crate::tiles::Rack::parse(s).unwrap();
                format!("{s} {:+.1} (lin {:+.1}, n {})", model.value(&r), model.linear(&r), acc.get(&leave_key(&r)).map_or(0, |e| e.1))
            })
            .collect();
        eprintln!("  {}", show.join(" | "));
    }
    model
}

/// Learn the board-feature weights (`defence.rs`) from static self-play.
///
/// For every play made with tiles still in the bag, regress the opponent's next
/// score and the mover's own next score on the play's board features, with the
/// board's openness before the play, the bag size and the play's score as
/// controls. A feature's weight is what it costs over those two turns:
/// −(effect on the opponent − effect on the mover). Later rounds re-play with
/// the new weights, so the data reflects a bot that already avoids bad openings.
pub fn train_board(g: &Gaddag, mut model: LeaveModel, games: usize, rounds: usize, lambda: f64, cfg: &Config) -> LeaveModel {
    use crate::defence::{BOARD_NAMES, N_BOARD};
    const K: usize = N_BOARD + 4; // + intercept, openness, bag, own score
    for round in 0..rounds {
        let t = std::time::Instant::now();
        let bot = Player::Bot(Config { plies: 0, threads: 1, mode: crate::strategy::Mode::Weighted, endgame_ms: 0, peg_ms: 0, ..cfg.clone() });
        let seeds: Vec<u64> = (0..games as u64).map(|i| cfg.seed ^ 0xB0A2D ^ (round as u64) << 40 ^ i).collect();
        let histories = par_map(&seeds, cfg.threads, |&s| play_game(g, [&model, &model], [&crate::winprob::WinModel::default(); 2], [&bot, &bot], s, false).history);
        let mut xtx = vec![vec![0.0f64; K]; K];
        let mut xty = [vec![0.0f64; K], vec![0.0f64; K]];
        let mut n = 0usize;
        let mut means = [0.0f64; N_BOARD];
        for h in &histories {
            for i in 0..h.len().saturating_sub(2) {
                let (turn, opp, me) = (&h[i], &h[i + 1], &h[i + 2]);
                let Some((f, open)) = turn.board_feats else { continue };
                if turn.bag_after == 0 {
                    continue;
                }
                let mut x = vec![0.0; K];
                x[..N_BOARD].copy_from_slice(&f);
                x[N_BOARD] = 1.0;
                x[N_BOARD + 1] = open as f64 / 10.0;
                x[N_BOARD + 2] = turn.bag_after as f64 / 10.0;
                x[N_BOARD + 3] = turn.score as f64 / 10.0;
                let ys = [opp.score as f64, me.score as f64];
                for a in 0..K {
                    for b in 0..K {
                        xtx[a][b] += x[a] * x[b];
                    }
                    for k in 0..2 {
                        xty[k][a] += x[a] * ys[k];
                    }
                }
                for j in 0..N_BOARD {
                    means[j] += f[j];
                }
                n += 1;
            }
        }
        for a in 0..N_BOARD {
            xtx[a][a] += lambda;
        }
        let b_opp = solve_vec(xtx.clone(), xty[0].clone());
        let b_me = solve_vec(xtx, xty[1].clone());
        for j in 0..N_BOARD {
            model.board[j] = -(b_opp[j] - b_me[j]);
        }
        eprintln!("round {}: {games} games, {n} plays, {:.1?}", round + 1, t.elapsed());
        for j in 0..N_BOARD {
            eprintln!(
                "  {:<10} mean {:5.2}/play  opp {:+5.2}  me {:+5.2}  -> weight {:+5.2}",
                BOARD_NAMES[j],
                means[j] / n.max(1) as f64,
                b_opp[j],
                b_me[j],
                model.board[j]
            );
        }
        eprintln!(
            "  controls (opp/me): openness/10 {:+.2}/{:+.2}  bag/10 {:+.2}/{:+.2}  score/10 {:+.2}/{:+.2}",
            b_opp[N_BOARD + 1], b_me[N_BOARD + 1], b_opp[N_BOARD + 2], b_me[N_BOARD + 2], b_opp[N_BOARD + 3], b_me[N_BOARD + 3]
        );
    }
    model
}

fn solve_vec(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    x
}

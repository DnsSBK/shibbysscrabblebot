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
    let bot = Player::Bot(Config { plies: 0, threads: 1, ..cfg.clone() });
    for round in 0..rounds {
        let t = std::time::Instant::now();
        let seeds: Vec<u64> = (0..games as u64).map(|i| cfg.seed ^ (round as u64) << 40 ^ i).collect();
        let histories = par_map(&seeds, cfg.threads, |&s| play_game(g, [&model, &model], [&bot, &bot], s, false).history);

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

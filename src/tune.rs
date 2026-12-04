//! SPSA parameter tuning by self-play, as Stockfish tunes its parameters on fishtest.
//!
//! Each iteration perturbs every parameter at once by ±c (a random sign each),
//! plays a pair of games (same tiles, seats swapped) between the "+" and "−"
//! versions, and moves every parameter towards the side that scored more:
//!
//!     θ_i += lr · c_i · (pair margin / σ) · Δ_i
//!
//! where σ is a running estimate of the spread of pair margins, so `lr` is free
//! of units. One pair of games estimates the gradient for every parameter at
//! once, which is what makes SPSA cheap. Iterations run in parallel and are
//! applied as they finish (asynchronous, like fishtest). The answer is the
//! average of θ over the second half of the run, which smooths out the noise.

use crate::game::{play_game, Player};
use crate::gaddag::Gaddag;
use crate::leave::LeaveModel;
use crate::rng::Rng;
use crate::strategy::Config;
use crate::winprob::WinModel;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub value: f64,
    /// Perturbation size.
    pub c: f64,
    pub min: f64,
    pub max: f64,
}

/// Parameters `tune` knows how to set, with their allowed ranges.
pub const TUNABLE: &[(&str, f64, f64)] = &[
    ("w_opp", 0.0, 2.0),
    ("w_tail", 0.0, 2.0),
    ("w_next", 0.0, 2.0),
    ("tau", 1.0, 50.0),
    ("tail_frac", 0.02, 0.5),
    ("race_z", 1.0, 6.0),
    ("win_tol", 0.0, 0.1),
    ("win_bag", 0.0, 86.0),
    ("plan_opp", -1.0, 1.0),
    ("plan_tail", -1.0, 1.0),
    ("plan_up", 0.0, 2.0),
];

pub fn get(cfg: &Config, name: &str) -> f64 {
    match name {
        "w_opp" => cfg.w_opp,
        "w_tail" => cfg.w_tail,
        "w_next" => cfg.w_next,
        "tau" => cfg.infer_tau,
        "tail_frac" => cfg.tail_frac,
        "race_z" => cfg.race_z,
        "win_tol" => cfg.win_tol,
        "win_bag" => cfg.win_bag as f64,
        "plan_opp" => cfg.plan_opp,
        "plan_tail" => cfg.plan_tail,
        "plan_up" => cfg.plan_up,
        _ => panic!("unknown parameter {name}"),
    }
}

pub fn set(cfg: &mut Config, name: &str, v: f64) {
    match name {
        "w_opp" => cfg.w_opp = v,
        "w_tail" => cfg.w_tail = v,
        "w_next" => cfg.w_next = v,
        "tau" => cfg.infer_tau = v,
        "tail_frac" => cfg.tail_frac = v,
        "race_z" => cfg.race_z = v,
        "win_tol" => cfg.win_tol = v,
        "win_bag" => cfg.win_bag = v.round().max(0.0) as usize,
        "plan_opp" => cfg.plan_opp = v,
        "plan_tail" => cfg.plan_tail = v,
        "plan_up" => cfg.plan_up = v,
        _ => panic!("unknown parameter {name}"),
    }
}

/// Parse `name[:start]:c,...`. Without a start value, the bot's current value is used.
pub fn parse_params(spec: &str, base: &Config) -> Result<Vec<Param>, String> {
    spec.split(',')
        .map(|p| {
            let f: Vec<&str> = p.trim().split(':').collect();
            let name = f[0];
            let &(_, min, max) = TUNABLE
                .iter()
                .find(|t| t.0 == name)
                .ok_or_else(|| format!("unknown parameter {name}; tunable: {}", TUNABLE.iter().map(|t| t.0).collect::<Vec<_>>().join(", ")))?;
            let num = |x: &str| x.parse::<f64>().map_err(|_| format!("bad number {x:?} in {p:?}"));
            let (value, c) = match f.as_slice() {
                [_, c] => (get(base, name), num(c)?),
                [_, v, c] => (num(v)?, num(c)?),
                _ => return Err(format!("expected name[:start]:c, got {p:?}")),
            };
            if c <= 0.0 {
                return Err(format!("{name}: c must be positive"));
            }
            Ok(Param { name: name.to_string(), value: value.clamp(min, max), c, min, max })
        })
        .collect()
}

fn with_values(base: &Config, params: &[Param], values: &[f64]) -> Config {
    let mut c = base.clone();
    for (p, &v) in params.iter().zip(values) {
        set(&mut c, &p.name, v.clamp(p.min, p.max));
    }
    c
}

/// Run `iters` SPSA iterations; returns the tuned values (averaged over the second half).
#[allow(clippy::too_many_arguments)]
pub fn spsa(
    g: &Gaddag,
    leaves: &LeaveModel,
    win: &WinModel,
    base: &Config,
    mut params: Vec<Param>,
    iters: usize,
    lr: f64,
    parallel: usize,
    seed: u64,
) -> Vec<Param> {
    let k = params.len();
    let state = Mutex::new((params.iter().map(|p| p.value).collect::<Vec<f64>>(), 50.0f64));
    let next = AtomicUsize::new(0);
    let (tx, rx) = mpsc::channel::<(usize, Vec<f64>, f64)>();
    let mut sums = vec![0.0; k];
    let mut n_avg = 0usize;
    let mut done = 0usize;
    let mut sq_sum = 0.0;
    println!("SPSA: {iters} iterations (2 games each), lr {lr}, {parallel} at once");
    println!("start: {}", params.iter().map(|p| format!("{} {:.3} (c {})", p.name, p.value, p.c)).collect::<Vec<_>>().join(", "));

    std::thread::scope(|scope| {
        for _ in 0..parallel.max(1) {
            let tx = tx.clone();
            let (next, state, params) = (&next, &state, &params);
            scope.spawn(move || loop {
                let it = next.fetch_add(1, Ordering::Relaxed);
                if it >= iters {
                    break;
                }
                let theta = state.lock().unwrap().0.clone();
                let mut rng = Rng::new(seed ^ (0x5A5A + it as u64 * 7919));
                let delta: Vec<f64> = (0..k).map(|_| if rng.below(2) == 0 { -1.0 } else { 1.0 }).collect();
                let plus: Vec<f64> = (0..k).map(|i| theta[i] + params[i].c * delta[i]).collect();
                let minus: Vec<f64> = (0..k).map(|i| theta[i] - params[i].c * delta[i]).collect();
                let bp = Player::Bot(with_values(base, params, &plus));
                let bm = Player::Bot(with_values(base, params, &minus));
                let game_seed = seed.wrapping_add(500_000 + it as u64);
                let r1 = play_game(g, [leaves, leaves], [win, win], [&bp, &bm], game_seed, false);
                let r2 = play_game(g, [leaves, leaves], [win, win], [&bm, &bp], game_seed, false);
                let margin = ((r1.scores[0] - r1.scores[1]) + (r2.scores[1] - r2.scores[0])) as f64 / 2.0;
                if tx.send((it, delta, margin)).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        for (it, delta, margin) in rx {
            done += 1;
            sq_sum += margin * margin;
            let mut st = state.lock().unwrap();
            // running RMS of pair margins (prior of 50 points, weight 10)
            st.1 = ((sq_sum + 10.0 * 50.0 * 50.0) / (done as f64 + 10.0)).sqrt();
            let sigma = st.1;
            for i in 0..k {
                let p = &params[i];
                st.0[i] = (st.0[i] + lr * p.c * (margin / sigma) * delta[i]).clamp(p.min, p.max);
            }
            if done > iters / 2 {
                for i in 0..k {
                    sums[i] += st.0[i];
                }
                n_avg += 1;
            }
            println!(
                "iter {:>4} (#{:>4}): margin {:+6.1}  sigma {:5.1}  {}",
                done,
                it + 1,
                margin,
                sigma,
                params.iter().zip(&st.0).map(|(p, v)| format!("{} {:.3}", p.name, v)).collect::<Vec<_>>().join("  ")
            );
        }
    });

    let last = state.into_inner().unwrap().0;
    for i in 0..k {
        params[i].value = if n_avg > 0 { sums[i] / n_avg as f64 } else { last[i] };
    }
    params
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_set_params() {
        let base = Config::default();
        let ps = parse_params("w_opp:0.2, tau:12:3", &base).unwrap();
        assert_eq!((ps[0].value, ps[0].c), (base.w_opp, 0.2));
        assert_eq!((ps[1].value, ps[1].c), (12.0, 3.0));
        let c = with_values(&base, &ps, &[5.0, 0.0]);
        assert_eq!(c.w_opp, 2.0); // clamped to the allowed range
        assert_eq!(c.infer_tau, 1.0);
        assert!(parse_params("nonsense:1", &base).is_err());
        for &(name, lo, _) in TUNABLE {
            let mut c = base.clone();
            set(&mut c, name, lo + 1.0);
            assert_eq!(get(&c, name), lo + 1.0, "{name}");
        }
    }
}

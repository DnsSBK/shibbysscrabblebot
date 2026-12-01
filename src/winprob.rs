//! Win probability from the spread and the tiles left (like Quackle's
//! championship player, or WDL evaluation in chess engines).
//!
//! Model, from the view of the player who has just moved (opponent to move):
//!     P(win) = 1 / (1 + exp(-(spread + c) / (s0 + s1 * sqrt(bag))))
//! - `c`: the cost of the opponent moving next, in points;
//! - `s0 + s1 * sqrt(bag)`: how much the spread can still swing, which grows with
//!   the number of turns left (about proportional to the tiles in the bag).
//!
//! `fit` estimates (c, s0, s1) by maximum likelihood on positions from self-play
//! (`train-winprob`). Values are saved as a one-line text file.

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq)]
pub struct WinModel {
    pub c: f64,
    pub s0: f64,
    pub s1: f64,
}

impl Default for WinModel {
    /// Fitted on ENABLE self-play (`winprob/enable.txt`); see README.
    fn default() -> Self {
        WinModel { c: -15.41, s0: 12.46, s1: 4.39 }
    }
}

impl WinModel {
    #[inline]
    fn scale(&self, bag: usize) -> f64 {
        (self.s0 + self.s1 * (bag as f64).sqrt()).max(1e-3)
    }

    /// P(win) for a player who has just moved, `spread` ahead, with `bag` tiles left.
    #[inline]
    pub fn after_move(&self, spread: f64, bag: usize) -> f64 {
        1.0 / (1.0 + (-(spread + self.c) / self.scale(bag)).exp())
    }

    /// P(win) for the player about to move.
    #[inline]
    pub fn to_move(&self, spread: f64, bag: usize) -> f64 {
        1.0 - self.after_move(-spread, bag)
    }

    pub fn save(&self) -> String {
        let mut s = String::from("# scrabble-bot win model: P = 1/(1+exp(-(spread+c)/(s0+s1*sqrt(bag))))\n");
        let _ = writeln!(s, "winprob {:.4} {:.4} {:.4}", self.c, self.s0, self.s1);
        s
    }

    pub fn load(text: &str) -> Result<WinModel, String> {
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split_whitespace().collect();
            if let ["winprob", c, s0, s1] = f.as_slice() {
                let p = |x: &str| x.parse::<f64>().map_err(|_| format!("bad number {x:?}"));
                return Ok(WinModel { c: p(c)?, s0: p(s0)?, s1: p(s1)? });
            }
            return Err(format!("cannot parse {line:?}"));
        }
        Err("no winprob line".into())
    }

    /// Mean log-loss of the model on (spread, bag, outcome in {0, 0.5, 1}).
    pub fn log_loss(&self, data: &[(f64, usize, f64)]) -> f64 {
        let eps = 1e-12;
        data.iter()
            .map(|&(s, b, y)| {
                let p = self.after_move(s, b).clamp(eps, 1.0 - eps);
                -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
            })
            .sum::<f64>()
            / data.len().max(1) as f64
    }

    /// Maximum-likelihood fit by Adam on the log-loss gradient.
    pub fn fit(data: &[(f64, usize, f64)], start: &WinModel) -> WinModel {
        let mut th = [start.c, start.s0, start.s1];
        let (mut m, mut v) = ([0.0; 3], [0.0; 3]);
        let (lr, b1, b2) = (0.05, 0.9, 0.999);
        let n = data.len().max(1) as f64;
        for step in 1..=3000 {
            let mut grad = [0.0; 3];
            for &(s, b, y) in data {
                let sb = (b as f64).sqrt();
                let scale = (th[1] + th[2] * sb).max(1e-3);
                let z = (s + th[0]) / scale;
                let p = 1.0 / (1.0 + (-z).exp());
                let e = p - y; // d loss / d z
                grad[0] += e / scale;
                grad[1] += -e * z / scale;
                grad[2] += -e * z * sb / scale;
            }
            for k in 0..3 {
                let gk = grad[k] / n;
                m[k] = b1 * m[k] + (1.0 - b1) * gk;
                v[k] = b2 * v[k] + (1.0 - b2) * gk * gk;
                let mh = m[k] / (1.0 - b1.powi(step));
                let vh = v[k] / (1.0 - b2.powi(step));
                th[k] -= lr * mh / (vh.sqrt() + 1e-8);
            }
            th[1] = th[1].max(0.5);
            th[2] = th[2].max(0.0);
        }
        WinModel { c: th[0], s0: th[1], s1: th[2] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape() {
        let w = WinModel::default();
        assert!(w.after_move(150.0, 50) > 0.9);
        assert!(w.after_move(-150.0, 50) < 0.1);
        // the same lead is worth more late in the game
        assert!(w.after_move(30.0, 0) > w.after_move(30.0, 80));
        // to_move and after_move are mirror images
        assert!((w.to_move(12.0, 20) + w.after_move(-12.0, 20) - 1.0).abs() < 1e-12);
        assert_eq!(WinModel::load(&w.save()).unwrap().c, w.c);
    }

    #[test]
    fn fit_recovers_parameters() {
        let truth = WinModel { c: -8.0, s0: 10.0, s1: 6.0 };
        let mut rng = crate::rng::Rng::new(3);
        let data: Vec<(f64, usize, f64)> = (0..40_000)
            .map(|_| {
                let bag = rng.below(87);
                let s = (rng.unit() - 0.5) * 300.0;
                let y = if rng.unit() < truth.after_move(s, bag) { 1.0 } else { 0.0 };
                (s, bag, y)
            })
            .collect();
        let fit = WinModel::fit(&data, &WinModel::default());
        assert!((fit.c - truth.c).abs() < 2.0, "{fit:?}");
        assert!((fit.s0 - truth.s0).abs() < 2.5, "{fit:?}");
        assert!((fit.s1 - truth.s1).abs() < 1.0, "{fit:?}");
    }
}

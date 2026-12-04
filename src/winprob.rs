//! Win probability from the spread and the tiles left (like Quackle's
//! championship player, or WDL evaluation in chess engines).
//!
//! Model, from the view of the player who has just moved (opponent to move):
//!     P(win) = 1 / (1 + exp(-(spread + c) / (s0 + s1 * sqrt(bag))))
//! - `c`: the cost of the opponent moving next, in points;
//! - `s0 + s1 * sqrt(bag)`: how much the spread can still swing, which grows with
//!   the number of turns left (about proportional to the tiles in the bag).
//!
//! **Racks.** The spread alone ignores what each side holds. The full model adds
//! the leave values, each with its own weight:
//!     spread → spread + wl · (my leave value) − wo · (opponent's last leave value)
//! `wl = 1, wo = 0` (the defaults) is the spread-plus-equity model used before.
//! The opponent's leave is the part of their rack known in the simulation (what
//! they kept from their reply); `opp_mean` is its average, used when it is unknown.
//!
//! `fit` estimates (c, s0, s1, wl, wo) by maximum likelihood on positions from
//! self-play (`train-winprob`). Values are saved as a short text file.

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq)]
pub struct WinModel {
    pub c: f64,
    pub s0: f64,
    pub s1: f64,
    /// Weight of the mover's leave value.
    pub wl: f64,
    /// Weight of the opponent's (last kept) leave value.
    pub wo: f64,
    /// Average opponent leave value, for when it is unknown.
    pub opp_mean: f64,
}

/// One training position, from the view of the player who has just moved.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub spread: f64,
    pub my_leave: f64,
    pub opp_leave: f64,
    pub bag: usize,
    /// 1 = win, 0.5 = tie, 0 = loss.
    pub y: f64,
}

impl Default for WinModel {
    /// Fitted on ENABLE self-play (`winprob/enable.txt`); see README.
    fn default() -> Self {
        WinModel { c: -15.41, s0: 12.46, s1: 4.39, wl: 1.0, wo: 0.0, opp_mean: 0.0 }
    }
}

impl WinModel {
    /// How far the spread can still swing with `bag` tiles left, in points.
    #[inline]
    pub fn scale(&self, bag: usize) -> f64 {
        (self.s0 + self.s1 * (bag as f64).sqrt()).max(1e-3)
    }

    /// P(win) for a player who has just moved, `spread` ahead, with `bag` tiles left.
    #[inline]
    pub fn after_move(&self, spread: f64, bag: usize) -> f64 {
        1.0 / (1.0 + (-(spread + self.c) / self.scale(bag)).exp())
    }

    /// P(win) for a player who has just moved, given the points spread (without
    /// leaves), their leave value and the opponent's last leave value.
    #[inline]
    /// With the bag empty, "leaves" are tiles about to be scored as points, which
    /// the fit never saw (it zeroes them there), so they count at face value.
    pub fn after_move_racks(&self, spread: f64, my_leave: f64, opp_leave: f64, bag: usize) -> f64 {
        if bag == 0 {
            return self.after_move(spread + my_leave, 0);
        }
        self.after_move(spread + self.wl * my_leave - self.wo * opp_leave, bag)
    }

    /// Whether leave weights were fitted (otherwise leaves count as points).
    pub fn has_racks(&self) -> bool {
        self.wl != 1.0 || self.wo != 0.0
    }

    /// P(win) for the player about to move.
    #[inline]
    pub fn to_move(&self, spread: f64, bag: usize) -> f64 {
        1.0 - self.after_move(-spread, bag)
    }

    pub fn save(&self) -> String {
        let mut s = String::from("# scrabble-bot win model: P = 1/(1+exp(-(spread+c)/(s0+s1*sqrt(bag))))\n");
        let _ = writeln!(s, "winprob {:.4} {:.4} {:.4}", self.c, self.s0, self.s1);
        if self.has_racks() {
            let _ = writeln!(s, "# spread -> spread + wl*my_leave - wo*opp_leave; opp_mean = average opponent leave");
            let _ = writeln!(s, "racks {:.4} {:.4} {:.4}", self.wl, self.wo, self.opp_mean);
        }
        s
    }

    pub fn load(text: &str) -> Result<WinModel, String> {
        let mut m = None;
        let p = |x: &str| x.parse::<f64>().map_err(|_| format!("bad number {x:?}"));
        let mut racks = None;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                ["winprob", c, s0, s1] => m = Some(WinModel { c: p(c)?, s0: p(s0)?, s1: p(s1)?, ..WinModel::default() }),
                ["racks", wl, wo, om] => racks = Some((p(wl)?, p(wo)?, p(om)?)),
                _ => return Err(format!("cannot parse {line:?}")),
            }
        }
        let mut m = m.ok_or("no winprob line")?;
        if let Some((wl, wo, om)) = racks {
            (m.wl, m.wo, m.opp_mean) = (wl, wo, om);
        }
        Ok(m)
    }

    /// Mean log-loss of the model on samples.
    pub fn log_loss(&self, data: &[Sample]) -> f64 {
        let eps = 1e-12;
        data.iter()
            .map(|d| {
                let p = self.after_move_racks(d.spread, d.my_leave, d.opp_leave, d.bag).clamp(eps, 1.0 - eps);
                -(d.y * p.ln() + (1.0 - d.y) * (1.0 - p).ln())
            })
            .sum::<f64>()
            / data.len().max(1) as f64
    }

    /// Maximum-likelihood fit by Adam on the log-loss gradient. With `racks`
    /// false only (c, s0, s1) move and the leave weights keep their start values.
    pub fn fit(data: &[Sample], start: &WinModel, racks: bool) -> WinModel {
        let mut th = [start.c, start.s0, start.s1, start.wl, start.wo];
        let np = if racks { 5 } else { 3 };
        let (mut m, mut v) = ([0.0; 5], [0.0; 5]);
        let (lr, b1, b2) = (0.05, 0.9, 0.999);
        let n = data.len().max(1) as f64;
        for step in 1..=3000 {
            let mut grad = [0.0; 5];
            for d in data {
                let sb = (d.bag as f64).sqrt();
                let scale = (th[1] + th[2] * sb).max(1e-3);
                let z = (d.spread + th[3] * d.my_leave - th[4] * d.opp_leave + th[0]) / scale;
                let p = 1.0 / (1.0 + (-z).exp());
                let e = p - d.y; // d loss / d z
                grad[0] += e / scale;
                grad[1] += -e * z / scale;
                grad[2] += -e * z * sb / scale;
                grad[3] += e * d.my_leave / scale;
                grad[4] += -e * d.opp_leave / scale;
            }
            for k in 0..np {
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
        let opp_mean = if racks { data.iter().map(|d| d.opp_leave).sum::<f64>() / n } else { start.opp_mean };
        WinModel { c: th[0], s0: th[1], s1: th[2], wl: th[3], wo: th[4], opp_mean }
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
        let truth = WinModel { c: -8.0, s0: 10.0, s1: 6.0, wl: 0.6, wo: 0.8, opp_mean: 0.0 };
        let mut rng = crate::rng::Rng::new(3);
        let data: Vec<Sample> = (0..40_000)
            .map(|_| {
                let bag = rng.below(87);
                let spread = (rng.unit() - 0.5) * 300.0;
                let (my_leave, opp_leave) = ((rng.unit() - 0.5) * 40.0, (rng.unit() - 0.5) * 40.0);
                let y = if rng.unit() < truth.after_move_racks(spread, my_leave, opp_leave, bag) { 1.0 } else { 0.0 };
                Sample { spread, my_leave, opp_leave, bag, y }
            })
            .collect();
        let fit = WinModel::fit(&data, &WinModel::default(), true);
        assert!((fit.c - truth.c).abs() < 2.0, "{fit:?}");
        assert!((fit.s0 - truth.s0).abs() < 2.5, "{fit:?}");
        assert!((fit.s1 - truth.s1).abs() < 1.0, "{fit:?}");
        assert!((fit.wl - truth.wl).abs() < 0.15, "{fit:?}");
        assert!((fit.wo - truth.wo).abs() < 0.15, "{fit:?}");
        let back = WinModel::load(&fit.save()).unwrap();
        assert!((back.wo - fit.wo).abs() < 1e-3);
    }
}

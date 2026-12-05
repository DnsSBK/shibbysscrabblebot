//! Self-play between bots, with the turn history needed to train leave values.

use crate::board::{generate_moves, Board};
use crate::gaddag::Gaddag;
use crate::leave::LeaveModel;
use crate::rng::Rng;
use crate::strategy::{decide, Action, Config, Disagreement, Knowledge, OppAction, OppLast};
use crate::winprob::WinModel;
use crate::tiles::*;

#[derive(Clone)]
pub enum Player {
    /// Always plays the top-scoring move; never exchanges.
    Greedy,
    /// `decide` with this config (`plies = 0` is a static score + leave bot).
    Bot(Config),
}

impl Player {
    pub fn name(&self) -> String {
        let c = match self {
            Player::Greedy => return "greedy".into(),
            Player::Bot(c) => c,
        };
        let mut n = if c.plies == 0 { "static".to_string() } else { format!("sim{}", c.plies) };
        for (off, tag) in [
            (c.endgame_ms == 0, "+noend"),
            (c.peg_ms == 0, "+nopeg"),
            (!c.infer, "+noinfer"),
            (c.infer && c.infer_exchanges, "+xinfer"),
            (!c.exchanges, "+noexch"),
            (c.mode == crate::strategy::Mode::Weighted && c.plies > 0, "+weighted"),
            (!c.race && c.plies > 0, "+norace"),
            (c.cycle && c.plies > 0, "+cycle"),
        ] {
            if off {
                n += tag;
            }
        }
        if c.plies > 0 {
            n += &format!("+s{}+c{}", c.samples, c.candidates);
        }
        let d = Config::default();
        let win_extra = if c.mode == crate::strategy::Mode::WinProb { [(c.win_bag as f64, d.win_bag as f64, "winbag"), (c.win_tol, d.win_tol, "wintol")] } else { [(0.0, 0.0, ""), (0.0, 0.0, "")] };
        for (v, dv, tag) in [(c.w_opp, d.w_opp, "wopp"), (c.w_tail, d.w_tail, "wtail"), (c.w_next, d.w_next, "wnext"), (c.infer_tau, d.infer_tau, "tau"), (c.tail_frac, d.tail_frac, "tailfrac"), (c.race_z, d.race_z, "racez"), (c.plan_opp, d.plan_opp, "planopp"), (c.plan_tail, d.plan_tail, "plantail"), (c.plan_up, d.plan_up, "planup"), (c.late_bag as f64, d.late_bag as f64, "late")].into_iter().chain(win_extra) {
            if v != dv {
                n += &format!("+{tag}{v}");
            }
        }
        n
    }

    /// Only uses what a real player can see: the board, its rack and the opponent's last play.
    /// The chosen action, plus a log record for bots: (bag, spread, disagreement).
    fn choose(&self, g: &Gaddag, k: &Knowledge, board: &Board, rack: &Rack, turn_seed: u64) -> (Option<Action>, Option<DecisionLog>) {
        match self {
            Player::Greedy => (generate_moves(g, board, rack).into_iter().next().map(Action::Play), None),
            Player::Bot(cfg) => {
                let cfg = Config { seed: cfg.seed ^ turn_seed, ..cfg.clone() };
                let d = decide(g, k, board, rack, &cfg);
                let log = DecisionLog { bag: d.bag, spread: d.spread, disagreement: d.disagreement };
                (d.evaluations.into_iter().next().map(|e| e.action), Some(log))
            }
        }
    }
}

pub struct Turn {
    pub player: usize,
    pub score: i32,
    /// Tiles kept after the action, before drawing.
    pub leave: Rack,
    /// Bag size after the player drew.
    pub bag_after: usize,
    /// Board features (`defence.rs`) of the play and how open the board was before it.
    pub board_feats: Option<([f64; crate::defence::N_BOARD], usize)>,
}

#[derive(Clone, Debug)]
pub struct DecisionLog {
    pub bag: usize,
    pub spread: i32,
    pub disagreement: Option<Disagreement>,
}

/// A position as the player to move saw it (for `audit.rs`).
#[derive(Clone)]
pub struct Position {
    pub board: Board,
    pub rack: Rack,
    pub opp_last: Option<OppLast>,
    pub spread: i32,
    /// Tiles in the bag.
    pub bag: usize,
}

pub struct GameResult {
    pub scores: [i32; 2],
    /// Every position a player faced, before it moved.
    pub positions: Vec<Position>,
    pub history: Vec<Turn>,
    /// (seat, log) for every bot decision.
    pub decisions: Vec<(usize, DecisionLog)>,
}

fn refill(rack: &mut Rack, bag: &mut Vec<usize>) {
    while rack.len() < RACK_SIZE {
        match bag.pop() {
            Some(t) => rack.add(t),
            None => break,
        }
    }
}

/// `leaves[i]` is the leave model player `i` uses.
/// `win[i]` is the win model player `i` uses.
pub fn play_game(g: &Gaddag, leaves: [&LeaveModel; 2], win: [&WinModel; 2], players: [&Player; 2], seed: u64, verbose: bool) -> GameResult {
    let mut rng = Rng::new(seed);
    let mut bag: Vec<usize> = (0..27).flat_map(|i| std::iter::repeat_n(i, TILE_COUNTS[i] as usize)).collect();
    rng.shuffle(&mut bag);
    let mut board = Board::new();
    let mut racks = [Rack::default(); 2];
    let mut scores = [0i32; 2];
    refill(&mut racks[0], &mut bag);
    refill(&mut racks[1], &mut bag);
    let mut last_play: [Option<OppLast>; 2] = [None, None];
    let mut history = Vec::new();
    let mut decisions = Vec::new();
    let mut positions = Vec::new();
    let mut scoreless = 0;
    let mut turn = 0usize;

    loop {
        let p = turn % 2;
        let before = racks[p];
        let seed_t = seed.wrapping_mul(31).wrapping_add(turn as u64);
        positions.push(Position { board: board.clone(), rack: racks[p], opp_last: last_play[1 - p].clone(), spread: scores[p] - scores[1 - p], bag: bag.len() });
        let k = Knowledge { leaves: leaves[p], win: win[p], opp_last: last_play[1 - p].as_ref(), spread: scores[p] - scores[1 - p] };
        let (mut action, log) = players[p].choose(g, &k, &board, &racks[p], seed_t);
        if let Some(l) = log {
            decisions.push((p, l));
        }
        if matches!(action, Some(Action::Exchange(_))) && bag.len() < RACK_SIZE {
            action = None; // illegal: fewer than 7 in the bag
        }
        last_play[p] = None;
        let board_feats = match &action {
            Some(Action::Play(m)) => Some((crate::defence::features(&board, m), crate::defence::openness(&board))),
            _ => None,
        };
        match &action {
            Some(Action::Play(m)) => {
                last_play[p] = Some(OppLast { board_before: board.clone(), action: OppAction::Play(m.clone()) });
                board.place(m);
                scores[p] += m.score;
                racks[p] = racks[p].minus(&m.used());
                scoreless = 0;
            }
            Some(Action::Exchange(r)) => {
                last_play[p] = Some(OppLast { board_before: board.clone(), action: OppAction::Exchange(r.len()) });
                racks[p] = racks[p].minus(r);
                scoreless += 1;
            }
            None | Some(Action::Pass) => scoreless += 1,
        }
        let leave = racks[p];
        refill(&mut racks[p], &mut bag);
        if let Some(Action::Exchange(r)) = &action {
            bag.extend(r.tiles()); // returned after drawing
            rng.shuffle(&mut bag);
        }
        history.push(Turn { player: p, score: action.as_ref().map_or(0, |a| a.score()), leave, bag_after: bag.len(), board_feats });
        if verbose {
            let what = match &action {
                None | Some(Action::Pass) => "pass".to_string(),
                Some(a) => a.to_string(),
            };
            println!("P{} {:<7} {:<8} {}   [{}-{}]", p + 1, players[p].name(), before, what, scores[0], scores[1]);
        }
        if racks[p].is_empty() {
            let left = racks[1 - p].value();
            scores[p] += left;
            scores[1 - p] -= left;
            if verbose {
                println!("P{} goes out, +{left} from P{}'s {}", p + 1, 2 - p, racks[1 - p]);
            }
            break;
        }
        // Six scoreless turns end the game; with the bag empty nothing changes
        // between passes, so two in a row is equivalent (and what the solver assumes).
        if scoreless >= 6 || (bag.is_empty() && scoreless >= 2) {
            for i in 0..2 {
                scores[i] -= racks[i].value();
            }
            break;
        }
        turn += 1;
    }
    if verbose {
        println!("{board}");
        println!("Final: P1 {} - P2 {}", scores[0], scores[1]);
    }
    GameResult { scores, positions, history, decisions }
}

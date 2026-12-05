//! Scrabble bot CLI.
//!
//! ```text
//! scrabble-bot <words.txt> demo         [--rack RETAINS]
//! scrabble-bot <words.txt> analyze      --board board.txt --rack AEINRST? [--opp-last "8H Q(U)IET"]
//! scrabble-bot <words.txt> moves        --board board.txt --rack AEINRST?
//! scrabble-bot <words.txt> selfplay     [--games 10] [--a sim2] [--b greedy] [--verbose]
//! scrabble-bot <words.txt> train-leaves [--games 2000] [--rounds 3] [--out leaves.txt]
//! scrabble-bot <words.txt> tune         --a sim2 --params w_opp:0.2,w_tail:0.15 [--iters 300]
//! ```

mod audit;
mod board;
mod defence;
mod gaddag;
mod game;
mod leave;
mod endgame;
mod preendgame;
mod rng;
mod strategy;
mod tiles;
mod train;
mod tune;
mod winprob;

use board::{Board, Move};
use gaddag::Gaddag;
use game::{play_game, Player};
use leave::LeaveModel;
use std::time::Instant;
use strategy::{decide, empirical_odds, letter_odds, unseen_pool, Config, Knowledge, LetterOdds, Mode, OppAction, OppLast};
use winprob::WinModel;
use tiles::{index_char, sq_from_char, Rack, EMPTY};

const USAGE: &str = "\
usage: scrabble-bot <words.txt> <command> [options]

commands:
  demo                    rank opening moves for --rack (default RETAINS)
  analyze                 rank moves for --rack on --board <file>
  moves                   list every legal move for --rack on --board (coord word score)
  selfplay                bot --a vs bot --b, alternating who starts
  train-leaves            learn leave values from self-play, write them to --out
  train-superleaves       learn a value for every common leave (on top of --leaves), write to --out
  train-board             learn what opening premium squares costs (board features) on top of --leaves, write to --out
  train-winprob           fit the win-probability model from self-play, write it to --out
  audit                   where bot --a loses points: its midgame decisions in --games self-play
                          games against a deeper reference search (see --ref-*)
  screen                  how often bot --b decides differently from --a on those positions, and
                          what the changes are worth by the reference (a quick test before selfplay);
                          --b may list several specs, comma-separated
  tune                    SPSA-tune parameters of bot --a by self-play (see --params)

position:
  --rack STR              your rack, '?' = blank
  --board FILE            15 rows of 15 cells: letters = tiles (lowercase = blank), '.' = empty
  --opp-last \"POS WORD\"   the opponent's last play, already on --board, for rack inference
                          (\"-N\" = they exchanged N tiles);
                          8H = across from row 8 col H, H8 = down. Letters that were
                          already on the board before it go in parentheses: \"8D Q(U)IET\"
  --top N                 actions to print (default 15)

strategy:
  --plies 0|1|2           0 = score + leave, 1 = + opponent reply, 2 = + my next turn (default 2)
  --leaves FILE           leave values from train-leaves (default: built-in heuristic)
  --samples N             max opponent racks per decision (default 128; racing stops early)
  --candidates N          actions to simulate (default 15, plus top-3 by score and 2 exchanges)
  --w-next X              weight on my expected next turn (default 1.0)
  --w-opp X               weight on the opponent's expected reply (default 0.75)
  --w-tail X              weight on the opponent's big-play tail (default 0.1)
  --tail-frac X           worst fraction of racks in the tail (default 0.1)
  --big N                 reply score counted as a big play (default 50)
  --plan                  score-aware weights: weigh the opponent more when ahead (w_opp + 0.25·lead,
                          w_tail + 0.15·lead) and reward my own big-play chances when behind
                          (0.25·behind·(best 10% of my next turns − my average)); lead in [-1, 1]
                          compares --spread with how much the game can still swing
  --cycle                 bag cycling: deal sampled racks and draws from rotations of one shuffle
  --late-bag N            play every simulated line to the end once the bag has <= N tiles (default 0, off)
  --no-exchanges          never consider exchanging
  --no-infer              ignore the opponent's last play when sampling their rack
  --tau X                 inference softness in points (default 10)
  --endgame-ms N          endgame search time when the bag is empty (default 2000)
  --peg-ms N              pre-endgame solver time with 1-6 tiles in the bag (default 3000)
  --peg-candidates N      plays the pre-endgame solver evaluates (default 10, + top-3 by score + pass)
  --no-endgame, --no-peg  turn those solvers off
  --mode win|weighted|lexi  win probability late in the game (default; equity before --win-bag),
                          weighted equity throughout, or strict priority order
  --spread N              your score minus the opponent's before this move (for win%; default 0)
  --win-bag N             win mode only once the bag has <= N tiles; equity before (default 20)
  --win-tol X             win% gaps below X are ties, broken by equity (default 0.01)
  --win-tie-z X           ... as are gaps within X paired standard errors (default 1)
  --winprob FILE          win-probability model from train-winprob (default: built-in fit)
  --no-reuse              search every candidate's replies from scratch (same result, slower)
  --no-race               simulate every candidate for all samples (no early dropping)
  --race-z X              drop a candidate X standard errors behind the leader (default 3)
  --sim-ms N              stop simulating after N ms (default: no limit)
  --score-tol X           lexi: keep actions within X points of the best (default 3)
  --opp-tol X             lexi: then within X of the lowest expected reply (default 2)

audit / screen:
  --ref-plies N           turns the reference plays out, the option included, scored as spread +
                          leaves; 0 = to the end of the game, scoring the final spread
                          (default: 0 for screen, 4 for audit)
  --ref-uniform           draw the opponent's rack uniformly, not from the bot's inference
  --ref-cands N           plays the reference considers, plus 3 exchanges and the bots' picks (default 25)
  --ref-select N          racks the reference uses to pick its favourite (default 200)
  --ref-estimate N        fresh racks to compare the favourite with the bot's pick (default 400)

self-play / training:
  --games N               games (selfplay default 10, train-leaves default 2000)
  --a SPEC, --b SPEC      TYPE[+MOD...]: TYPE = greedy | static | sim1 | sim2,
                          MOD = noend | nopeg | noinfer | xinfer | noexch | weighted | norace |
                          s<N> (max samples, e.g. s64) | c<N> (candidates) | wopp<X> | wtail<X> | wnext<X> |
                          winbag<N> | wintol<X> | tau<X> | tailfrac<X> | racez<X> |
                          plan (score-aware weights: defend when ahead, chase big plays when behind;
                          planopp<X> | plantail<X> | planup<X> set its parts)
                          (defaults sim2 vs greedy)
  --parallel N            games played at once (default: all cores; cores are shared out)
  --sprt ELO0,ELO1        stop early once a sequential probability ratio test decides
                          whether a is ELO1 (not ELO0) stronger; --games is the cap (default 2000)
  --sprt-points M0,M1     the same test on the average points margin per game instead of
                          wins (decides about 6x sooner for changes meant to score more;
                          not for win mode, which gives up points to win more often)
  --sprt-alpha X          SPRT error rates alpha = beta (default 0.05)
  --leaves-b FILE         leave model for bot b (bot a uses --leaves)
  --winprob-b FILE        win model for bot b (bot a uses --winprob)
  --start N               selfplay: begin at game N of --games (resume an interrupted run)
  --from-bag N            selfplay: start each pair of games from a position with <= N tiles in the
                          bag, reached by --gen bots (default static); both games of a pair continue
                          the same position with seats swapped. For changes that only act late.
  --max-spread S          with --from-bag: skip positions with a bigger score gap (default 80)
  --verbose               print every move
  --params SPEC           tune: name[:start]:c,... where c is the perturbation size; names:
                          w_opp w_tail w_next tau tail_frac race_z win_tol win_bag
                          plan_opp plan_tail plan_up
  --iters N               tune: iterations, 2 games each (default 200)
  --lr X                  tune: learning rate (default 0.1)
  --rounds N              train-leaves rounds (default 3)
  --shrink X              train-superleaves: samples the linear prior counts as (default 30)
  --min-count N           train-superleaves: keep leaves seen at least N times (default 3)
  --lambda X              train-leaves ridge strength towards the prior (default 200)
  --out FILE              train-leaves output (default leaves.txt)

general:
  --threads N             worker threads (default: all cores)
  --seed N                RNG seed
  --max-words N           use a random subset of the word list
";

struct Args {
    rest: Vec<String>,
}

impl Args {
    fn flag(&mut self, name: &str) -> bool {
        if let Some(i) = self.rest.iter().position(|a| a == name) {
            self.rest.remove(i);
            true
        } else {
            false
        }
    }

    fn value<T: std::str::FromStr>(&mut self, name: &str) -> Option<T> {
        let i = self.rest.iter().position(|a| a == name)?;
        if i + 1 >= self.rest.len() {
            die(&format!("{name} needs a value"));
        }
        let v = self.rest.remove(i + 1);
        self.rest.remove(i);
        Some(v.parse().unwrap_or_else(|_| die(&format!("bad value for {name}: {v}"))))
    }
}

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}\n\n{USAGE}");
    std::process::exit(2);
}

fn main() {
    let mut args = Args { rest: std::env::args().skip(1).collect() };
    if args.rest.len() < 2 || args.flag("--help") || args.flag("-h") {
        print!("{USAGE}");
        return;
    }

    let mut cfg = Config::default();
    if let Some(v) = args.value("--samples") { cfg.samples = v; }
    if let Some(v) = args.value("--candidates") { cfg.candidates = v; }
    if let Some(v) = args.value("--plies") { cfg.plies = v; }
    if let Some(v) = args.value("--w-next") { cfg.w_next = v; }
    if let Some(v) = args.value("--w-opp") { cfg.w_opp = v; }
    if let Some(v) = args.value("--w-tail") { cfg.w_tail = v; }
    if let Some(v) = args.value("--tail-frac") { cfg.tail_frac = v; }
    if let Some(v) = args.value("--big") { cfg.big_play = v; }
    if let Some(v) = args.value("--tau") { cfg.infer_tau = v; }
    if let Some(v) = args.value("--threads") { cfg.threads = v; }
    if let Some(v) = args.value("--seed") { cfg.seed = v; }
    if args.flag("--cycle") { cfg.cycle = true; }
    if let Some(v) = args.value("--late-bag") { cfg.late_bag = v; }
    if args.flag("--plan") { (cfg.plan_opp, cfg.plan_tail, cfg.plan_up) = (0.25, 0.15, 0.25); }
    if args.flag("--no-exchanges") { cfg.exchanges = false; }
    if args.flag("--no-infer") { cfg.infer = false; }
    if let Some(v) = args.value("--endgame-ms") { cfg.endgame_ms = v; }
    if let Some(v) = args.value("--peg-ms") { cfg.peg_ms = v; }
    if let Some(v) = args.value("--peg-candidates") { cfg.peg_candidates = v; }
    if args.flag("--no-endgame") { cfg.endgame_ms = 0; }
    if args.flag("--no-peg") { cfg.peg_ms = 0; }
    let parallel: usize = args.value("--parallel").unwrap_or(cfg.threads);
    let sprt: Option<String> = args.value("--sprt");
    let sprt_points: Option<String> = args.value("--sprt-points");
    let sprt_alpha: f64 = args.value("--sprt-alpha").unwrap_or(0.05);
    if cfg.plies > 2 {
        die("--plies must be 0, 1 or 2");
    }
    let score_tol = args.value("--score-tol").unwrap_or(3.0);
    let opp_tol = args.value("--opp-tol").unwrap_or(2.0);
    match args.value::<String>("--mode").as_deref() {
        None => {}
        Some("weighted") => cfg.mode = Mode::Weighted,
        Some("lexi") | Some("lexicographic") => cfg.mode = Mode::Lexicographic { score_tol, opp_tol },
        Some("win") | Some("winprob") => cfg.mode = Mode::WinProb,
        Some(m) => die(&format!("unknown mode {m}")),
    }
    let leaves = match args.value::<String>("--leaves") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
            LeaveModel::load(&text).unwrap_or_else(|e| die(&format!("{path}: {e}")))
        }
        None => LeaveModel::default(),
    };
    let win = match args.value::<String>("--winprob") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
            WinModel::load(&text).unwrap_or_else(|e| die(&format!("{path}: {e}")))
        }
        None => WinModel::default(),
    };
    let spread: i32 = args.value("--spread").unwrap_or(0);
    if args.flag("--no-race") { cfg.race = false; }
    if args.flag("--no-reuse") { cfg.reuse_replies = false; }
    if let Some(v) = args.value("--race-z") { cfg.race_z = v; }
    if let Some(v) = args.value("--sim-ms") { cfg.sim_ms = v; }
    if let Some(v) = args.value("--win-bag") { cfg.win_bag = v; }
    if let Some(v) = args.value("--win-tol") { cfg.win_tol = v; }
    if let Some(v) = args.value("--win-tie-z") { cfg.win_tie_z = v; }
    let win_b = match args.value::<String>("--winprob-b") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
            WinModel::load(&text).unwrap_or_else(|e| die(&format!("{path}: {e}")))
        }
        None => win.clone(),
    };
    let leaves_b = match args.value::<String>("--leaves-b") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
            LeaveModel::load(&text).unwrap_or_else(|e| die(&format!("{path}: {e}")))
        }
        None => leaves.clone(),
    };
    let max_words: Option<usize> = args.value("--max-words");
    let rack_arg: Option<String> = args.value("--rack");
    let board_arg: Option<String> = args.value("--board");
    let opp_last_arg: Option<String> = args.value("--opp-last");
    let top: usize = args.value("--top").unwrap_or(15);
    let games: Option<usize> = args.value("--games");
    let start: usize = args.value("--start").unwrap_or(1);
    let from_bag: Option<usize> = args.value("--from-bag");
    let max_spread: i32 = args.value("--max-spread").unwrap_or(80);
    let gen_type: String = args.value("--gen").unwrap_or_else(|| "static".into());
    let a_type: String = args.value("--a").unwrap_or_else(|| "sim2".into());
    let b_arg: Option<String> = args.value("--b");
    let args_had_b = b_arg.is_some();
    let b_type: String = b_arg.unwrap_or_else(|| "greedy".into());
    let rounds: usize = args.value("--rounds").unwrap_or(3);
    let lambda: f64 = args.value("--lambda").unwrap_or(200.0);
    let out: String = args.value("--out").unwrap_or_else(|| "leaves.txt".into());
    let verbose = args.flag("--verbose");
    let shrink: f64 = args.value("--shrink").unwrap_or(30.0);
    let min_count: usize = args.value("--min-count").unwrap_or(3);
    let params_arg: Option<String> = args.value("--params");
    let iters: usize = args.value("--iters").unwrap_or(200);
    let lr: f64 = args.value("--lr").unwrap_or(0.1);
    let ref_plies: Option<usize> = args.value("--ref-plies");
    let mut rc = audit::RefConfig {
        plies: ref_plies.unwrap_or(4),
        infer: !args.flag("--ref-uniform"),
        candidates: args.value("--ref-cands").unwrap_or(25),
        select: args.value("--ref-select").unwrap_or(200),
        estimate: args.value("--ref-estimate").unwrap_or(400),
    };

    let words_path = args.rest.remove(0);
    let command = args.rest.remove(0);
    if command == "screen" && ref_plies.is_none() {
        // screen compares only 2 options per position, so it can afford to play to the end
        rc.plies = 0;
    }
    if let Some(extra) = args.rest.first() {
        die(&format!("unexpected argument {extra}"));
    }

    let text = std::fs::read_to_string(&words_path).unwrap_or_else(|e| die(&format!("{words_path}: {e}")));
    let mut words: Vec<&str> = text.lines().map(str::trim).filter(|w| !w.is_empty()).collect();
    if let Some(n) = max_words {
        rng::Rng::new(0).shuffle(&mut words);
        words.truncate(n);
    }
    let t = Instant::now();
    let g = Gaddag::build(words.iter().copied());
    eprintln!(
        "GADDAG: {} words, {} nodes, {:.1} MB, built in {:.2?}",
        g.word_count,
        g.node_count(),
        g.memory_bytes() as f64 / 1e6,
        t.elapsed()
    );

    let load_board = |cmd: &str| -> Board {
        let path = board_arg.clone().unwrap_or_else(|| die(&format!("{cmd} needs --board")));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
        Board::parse(&text).unwrap_or_else(|e| die(&e))
    };
    match command.as_str() {
        "demo" => {
            let rack = parse_rack(rack_arg.as_deref().unwrap_or("RETAINS"));
            report(&g, &Knowledge { leaves: &leaves, win: &win, opp_last: None, spread }, &Board::new(), &rack, &cfg, top);
        }
        "analyze" => {
            let board = load_board("analyze");
            let rack = parse_rack(&rack_arg.unwrap_or_else(|| die("analyze needs --rack")));
            let last = opp_last_arg.map(|n| parse_opp_last(&g, &board, &n).unwrap_or_else(|e| die(&e)));
            // an exchange given explicitly is meant to be used
            let cfg = Config { infer_exchanges: true, ..cfg.clone() };
            report(&g, &Knowledge { leaves: &leaves, win: &win, opp_last: last.as_ref(), spread }, &board, &rack, &cfg, top);
        }
        "moves" => {
            let board = load_board("moves");
            let rack = parse_rack(&rack_arg.unwrap_or_else(|| die("moves needs --rack")));
            for m in board::generate_moves(&g, &board, &rack) {
                println!("{} {} {}", m.coord(), m.word_string(), m.score);
            }
        }
        "selfplay" => {
            let parallel = if verbose { 1 } else { parallel.max(1) };
            // cores are split between concurrent games
            let inner = Config { threads: (cfg.threads / parallel).max(1), ..cfg.clone() };
            let a = player(&a_type, &inner);
            let b = player(&b_type, &inner);
            if sprt.is_some() && sprt_points.is_some() {
                die("use --sprt or --sprt-points, not both");
            }
            let points = sprt_points.is_some();
            let sprt = sprt.or(sprt_points).map(|s| {
                let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                match v.as_slice() {
                    [e0, e1] if e1 > e0 => Sprt { elo0: *e0, elo1: *e1, alpha: sprt_alpha, beta: sprt_alpha, points },
                    _ => die("--sprt/--sprt-points need H0,H1 with H1 > H0, e.g. --sprt 0,20 or --sprt-points 0,4"),
                }
            });
            let games = games.unwrap_or(if sprt.is_some() { 2000 } else { 10 });
            let from = from_bag.map(|bag| FromPos { bag, max_spread, gen: player(&gen_type, &inner) });
            selfplay(&g, [&leaves, &leaves_b], [&win, &win_b], [&a, &b], start.max(1) - 1, games, cfg.seed, verbose, parallel, sprt, from.as_ref());
        }
        "audit" | "screen" => {
            let a = player(&a_type, &cfg);
            let games = games.unwrap_or(12);
            let t = Instant::now();
            let positions = audit::collect_positions(&g, &leaves, &win, &a, games, cfg.seed, cfg.threads);
            eprintln!("collected {} midgame positions from {games} games of {} in {:.0?}", positions.len(), a.name(), t.elapsed());
            let bot = |p: &Player| match p {
                Player::Bot(c) => c.clone(),
                Player::Greedy => die("audit and screen need bots, not greedy"),
            };
            if command == "audit" {
                audit::audit(&g, &leaves, &win, &bot(&a), &rc, &positions, games, cfg.threads, cfg.seed);
            } else {
                if !args_had_b {
                    die("screen needs --b, the configuration to compare with --a");
                }
                // several comma-separated --b specs are screened on the same positions
                for spec in b_type.split(',') {
                    let b = player(spec, &cfg);
                    audit::screen(&g, [&leaves, &leaves_b], [&win, &win_b], [&bot(&a), &bot(&b)], [&a.name(), &b.name()], &rc, &positions, games, cfg.threads, cfg.seed);
                }
            }
            eprintln!("done in {:.0?}", t.elapsed());
        }
        "tune" => {
            let parallel = parallel.max(1);
            let inner = Config { threads: (cfg.threads / parallel).max(1), ..cfg.clone() };
            let base = match player(&a_type, &inner) {
                Player::Bot(c) => c,
                Player::Greedy => die("tune needs a bot with parameters, e.g. --a sim2"),
            };
            let spec = params_arg.unwrap_or_else(|| die("tune needs --params, e.g. --params w_opp:0.2,w_tail:0.15"));
            let params = tune::parse_params(&spec, &base).unwrap_or_else(|e| die(&e));
            let tuned = tune::spsa(&g, &leaves, &win, &base, params, iters, lr, parallel, cfg.seed);
            println!(
                "\ntuned (mean of the second half): {}",
                tuned.iter().map(|p| format!("{} {:.3}", p.name, p.value)).collect::<Vec<_>>().join(", ")
            );
            println!(
                "verify with: selfplay --a {a_type}{} --b {a_type} --sprt-points 0,3",
                tuned.iter().map(|p| format!("+{}{}", p.name.replace('_', ""), (p.value * 1000.0).round() / 1000.0)).collect::<String>()
            );
        }
        "train-superleaves" => {
            let model = train::train_superleaves(&g, leaves, games.unwrap_or(100_000), rounds, shrink, min_count, &cfg);
            std::fs::write(&out, model.save()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            eprintln!("wrote {out}");
        }
        "train-winprob" => {
            let model = train::train_winprob(&g, &leaves, games.unwrap_or(4000), &cfg);
            let out = if out == "leaves.txt" { "winprob.txt".to_string() } else { out };
            std::fs::write(&out, model.save()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            eprintln!("fitted {model:?}; wrote {out}");
        }
        "train-board" => {
            let model = train::train_board(&g, leaves, games.unwrap_or(20_000), rounds, lambda, &cfg);
            std::fs::write(&out, model.save()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            eprintln!("wrote {out}");
        }
        "train-leaves" => {
            let model = train::train(&g, leaves, games.unwrap_or(2000), rounds, lambda, &cfg);
            std::fs::write(&out, model.save()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            eprintln!("wrote {out}");
        }
        c => die(&format!("unknown command {c}")),
    }
}

/// `TYPE[+MOD...]`: greedy | static | sim1 | sim2, with modifiers
/// noend (no endgame search), nopeg (no pre-endgame solver), noinfer, noexch.
fn player(spec: &str, cfg: &Config) -> Player {
    let mut parts = spec.split('+');
    let mut c = cfg.clone();
    match parts.next().unwrap_or("") {
        "greedy" => return Player::Greedy,
        "static" => c.plies = 0,
        "sim1" => c.plies = 1,
        "sim2" | "sim" => c.plies = 2,
        k => die(&format!("unknown player type {k} (greedy|static|sim1|sim2)")),
    }
    for m in parts {
        match m {
            "noend" => c.endgame_ms = 0,
            "nopeg" => c.peg_ms = 0,
            "noinfer" => c.infer = false,
            "noxinfer" => c.infer_exchanges = false,
            "xinfer" => c.infer_exchanges = true,
            "noexch" => c.exchanges = false,
            "win" => c.mode = Mode::WinProb,
            "weighted" => c.mode = Mode::Weighted,
            m if m.starts_with("winbag") && m[6..].parse::<usize>().is_ok() => c.win_bag = m[6..].parse().unwrap(),
            m if m.starts_with("wintol") && m[6..].parse::<f64>().is_ok() => c.win_tol = m[6..].parse().unwrap(),
            m if m.starts_with("wopp") && m[4..].parse::<f64>().is_ok() => c.w_opp = m[4..].parse().unwrap(),
            m if m.starts_with("wtail") && m[5..].parse::<f64>().is_ok() => c.w_tail = m[5..].parse().unwrap(),
            m if m.starts_with("wnext") && m[5..].parse::<f64>().is_ok() => c.w_next = m[5..].parse().unwrap(),
            m if m.starts_with("tailfrac") && m[8..].parse::<f64>().is_ok() => c.tail_frac = m[8..].parse().unwrap(),
            m if m.starts_with("tau") && m[3..].parse::<f64>().is_ok() => c.infer_tau = m[3..].parse().unwrap(),
            m if m.starts_with("racez") && m[5..].parse::<f64>().is_ok() => c.race_z = m[5..].parse().unwrap(),
            m if m.starts_with('s') && m[1..].parse::<usize>().is_ok() => c.samples = m[1..].parse().unwrap(),
            m if m.starts_with('c') && m[1..].parse::<usize>().is_ok() => c.candidates = m[1..].parse().unwrap(),
            // score-aware weights with the starting values (see Config::plan_opp)
            "plan" => (c.plan_opp, c.plan_tail, c.plan_up) = (0.25, 0.15, 0.25),
            m if m.starts_with("planopp") && m[7..].parse::<f64>().is_ok() => c.plan_opp = m[7..].parse().unwrap(),
            m if m.starts_with("plantail") && m[8..].parse::<f64>().is_ok() => c.plan_tail = m[8..].parse().unwrap(),
            m if m.starts_with("planup") && m[6..].parse::<f64>().is_ok() => c.plan_up = m[6..].parse().unwrap(),
            "cycle" => c.cycle = true,
            m if m.starts_with("late") && m[4..].parse::<usize>().is_ok() => c.late_bag = m[4..].parse().unwrap(),
            "norace" => c.race = false,
            "noreuse" => c.reuse_replies = false,
            _ => die(&format!("unknown player modifier {m} (noend|nopeg|noinfer|noexch|win|weighted|norace|s<N>|c<N>|wopp<X>|wtail<X>|wnext<X>|winbag<N>|wintol<X>|tau<X>|tailfrac<X>|racez<X>|plan|planopp<X>|plantail<X>|planup<X>|cycle|late<N>)")),
        }
    }
    Player::Bot(c)
}

fn parse_rack(s: &str) -> Rack {
    let r = Rack::parse(s).unwrap_or_else(|e| die(&e));
    if r.len() > tiles::RACK_SIZE {
        die("rack has more than 7 tiles");
    }
    r
}

/// Parse "8H Q(U)IET" for a play that is already on `board`; returns the board
/// before it and the play itself (with its score, recomputed and validated).
fn parse_opp_last(g: &Gaddag, board: &Board, notation: &str) -> Result<OppLast, String> {
    let bad = || format!("cannot parse --opp-last {notation:?}; expected e.g. \"8H Q(U)IET\" or \"-5\" (exchanged 5)");
    if let Some(n) = notation.trim().strip_prefix('-') {
        let n: usize = n.parse().map_err(|_| bad())?;
        if !(1..=tiles::RACK_SIZE).contains(&n) {
            return Err(bad());
        }
        return Ok(OppLast { board_before: board.clone(), action: OppAction::Exchange(n) });
    }
    let mut it = notation.split_whitespace();
    let (coord, word) = (it.next().ok_or_else(bad)?, it.next().ok_or_else(bad)?);
    let horizontal = coord.starts_with(|c: char| c.is_ascii_digit());
    let digits: String = coord.chars().filter(|c| c.is_ascii_digit()).collect();
    let letters: Vec<char> = coord.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let (Ok(row1), [col_ch]) = (digits.parse::<usize>(), letters.as_slice()) else { return Err(bad()) };
    let col = (col_ch.to_ascii_uppercase() as u8).wrapping_sub(b'A') as usize;
    if !(1..=board::SIZE).contains(&row1) || col >= board::SIZE {
        return Err(bad());
    }
    let (mut r, mut c) = (row1 - 1, col);
    let mut before = board.clone();
    let mut used = Rack::default();
    let mut through = false;
    for ch in word.chars() {
        match ch {
            '(' => { through = true; continue; }
            ')' => { through = false; continue; }
            _ => {}
        }
        if r >= board::SIZE || c >= board::SIZE {
            return Err(format!("--opp-last runs off the board: {notation}"));
        }
        let sq = board.grid[r][c];
        if sq == EMPTY {
            return Err(format!("--opp-last: square {}{} is empty on the board", r + 1, (b'A' + c as u8) as char));
        }
        if !through && ch != '.' {
            let want = sq_from_char(ch).ok_or_else(bad)?;
            if want != sq {
                return Err(format!("--opp-last: board has {} at {}{}, not {ch}", tiles::sq_char(sq), r + 1, (b'A' + c as u8) as char));
            }
            before.grid[r][c] = EMPTY;
            used.add(tiles::sq_rack_index(sq));
        }
        if horizontal { c += 1 } else { r += 1 }
    }
    if used.is_empty() {
        return Err("--opp-last places no new tiles".into());
    }
    let placed: Vec<(usize, usize, u8)> = (0..board::SIZE)
        .flat_map(|r| (0..board::SIZE).map(move |c| (r, c)))
        .filter(|&(r, c)| before.grid[r][c] != board.grid[r][c])
        .map(|(r, c)| (r, c, board.grid[r][c]))
        .collect();
    let mv: Move = board::generate_moves(g, &before, &used)
        .into_iter()
        .find(|m| {
            let mut t = m.tiles.clone();
            t.sort();
            t == placed
        })
        .ok_or_else(|| format!("--opp-last {notation:?} is not a legal play on the board before it"))?;
    Ok(OppLast { board_before: before, action: OppAction::Play(mv) })
}

fn print_odds(title: &str, mut odds: Vec<LetterOdds>) {
    odds.sort_by(|a, b| b.p_any.total_cmp(&a.p_any));
    println!("{title}  (tile: P(holds >=1), expected count)");
    for chunk in odds.chunks(6) {
        let line: Vec<String> = chunk
            .iter()
            .map(|o| format!("{}: {:>5.1}% {:.2}", index_char(o.tile), 100.0 * o.p_any, o.expected))
            .collect();
        println!("  {}", line.join("   "));
    }
}

fn report(g: &Gaddag, k: &Knowledge, board: &Board, rack: &Rack, cfg: &Config, top: usize) {
    let last = k.opp_last;
    println!("{board}");
    println!("Rack: {rack}");
    if let Some(l) = last {
        match &l.action {
            OppAction::Play(mv) => println!("Opponent's last play: {} {} for {} (used {})", mv.coord(), mv.word_string(), mv.score, mv.used()),
            OppAction::Exchange(n) => println!("Opponent's last turn: exchanged {n}"),
        }
    }
    let pool = unseen_pool(board, rack);
    println!("\nUnseen tiles ({}): {pool}", pool.len());
    print_odds("Opponent rack odds, uniform", letter_odds(&pool));

    let t = Instant::now();
    let d = decide(g, k, board, rack, cfg);
    if let Some(ess) = d.inference_ess {
        print_odds(
            &format!("Opponent rack odds, inferred from their last play (effective sample size {ess:.0})"),
            empirical_odds(&d.opp_racks),
        );
    }
    let sim = if d.phase.starts_with("endgame") || d.phase.starts_with("pre-endgame") || cfg.plies > 0 {
        d.phase.clone() + if d.exact_opponent_rack && !d.phase.starts_with("endgame") { " (opponent rack known)" } else { "" }
    } else {
        "static evaluation only".to_string()
    };
    println!("\n{} legal moves; {} options; {sim}; {:.2?}", d.total_moves, d.evaluations.len(), t.elapsed());
    if k.spread != 0 || cfg.mode == Mode::WinProb {
        println!("Spread before this move: {:+} (win% uses it)", k.spread);
    }
    println!(
        "\n{:>3} {:>4} {:<15} {:>5} {:>8} {:>7} {:>8} {:>8} {:>7} {:>6} {:>5} {:>7}",
        "#", "pos", "play", "score", "leave", "next", "opp avg", "opp tail", "P(big)", "win%", "n", "equity"
    );
    for (i, e) in d.evaluations.iter().take(top).enumerate() {
        let bonus = if e.out_bonus > 0 { format!("  (+{} out)", e.out_bonus) } else { String::new() };
        let next = if cfg.plies >= 2 && e.samples > 0 && !d.phase.contains("endgame") { format!("{:.1}", e.next_mean) } else { "-".into() };
        let n = if e.pruned { format!("{}x", e.samples) } else { e.samples.to_string() };
        println!(
            "{:>3} {:>4} {:<15} {:>5} {:>8} {:>7} {:>8.1} {:>8.1} {:>6.1}% {:>5.1}% {:>5} {:>7}{bonus}",
            i + 1,
            e.action.coord(),
            e.action.label(),
            e.action.score(),
            if e.leave.is_empty() { "-".to_string() } else { format!("{}{:+.0}", e.leave, e.leave_value) },
            next,
            e.opp_mean,
            e.opp_tail,
            100.0 * e.p_big,
            100.0 * e.win,
            n,
            format!("{}{:.1}", if e.upper_bound { "<=" } else { "" }, e.equity)
        );
    }
    if d.evaluations.iter().any(|e| e.pruned) {
        println!("(n ending in x: dropped early by racing, statistically worse than the leader)");
    }
    match d.evaluations.first() {
        Some(best) => println!("\nRecommended: {} {} for {}", best.action.coord(), best.action.label(), best.action.score()),
        None => println!("\nNo legal play or exchange: pass."),
    }
}

/// Sequential probability ratio test on paired games (same tiles, seats swapped),
/// as in Stockfish's fishtest: H0 "A is elo0 stronger" vs H1 "A is elo1 stronger".
#[derive(Clone, Copy)]
struct Sprt {
    elo0: f64,
    elo1: f64,
    alpha: f64,
    beta: f64,
    /// Test the average points margin per game (elo0/elo1 are then in points).
    points: bool,
}

fn elo_to_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

fn score_to_elo(s: f64) -> f64 {
    let s = s.clamp(1e-6, 1.0 - 1e-6);
    -400.0 * (1.0 / s - 1.0).log10()
}

impl Sprt {
    fn bounds(&self) -> (f64, f64) {
        ((self.beta / (1.0 - self.alpha)).ln(), ((1.0 - self.beta) / self.alpha).ln())
    }

    /// Log-likelihood ratio from per-pair results: scores in [0, 1] (normal
    /// approximation of the pentanomial model, as used by fishtest), or with
    /// `points`, the pair's average margin (a normal model with estimated variance).
    fn llr(&self, pairs: &[f64]) -> f64 {
        let n = pairs.len() as f64;
        if pairs.len() < 2 {
            return 0.0;
        }
        let mean = pairs.iter().sum::<f64>() / n;
        let var = pairs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        if var <= 0.0 {
            return 0.0;
        }
        let (s0, s1) = if self.points { (self.elo0, self.elo1) } else { (elo_to_score(self.elo0), elo_to_score(self.elo1)) };
        n * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)
    }
}

/// Where `--from-bag` games start.
struct FromPos {
    bag: usize,
    max_spread: i32,
    gen: Player,
}

/// The starting position of pair `pair` for `--from-bag`: games of `from.gen`
/// against itself (the A side's leave and win models), stopped at the first
/// turn with at most `from.bag` tiles in the bag; games that end sooner or
/// stop with a gap over `from.max_spread` are skipped for the next seed.
fn start_position(g: &Gaddag, leaves: &LeaveModel, win: &WinModel, from: &FromPos, seed: u64, pair: usize) -> game::Snapshot {
    for attempt in 0u64.. {
        let s = seed.wrapping_add(1000 + pair as u64) ^ attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let (_, snap) = game::play_from(g, [leaves, leaves], [win, win], [&from.gen, &from.gen], game::Snapshot::new_game(s), s, false, Some(from.bag));
        if let Some(snap) = snap.filter(|sn| (sn.scores[0] - sn.scores[1]).abs() <= from.max_spread && !sn.bag.is_empty()) {
            return snap;
        }
    }
    unreachable!()
}

/// Plays games `first..games` (0-based) on `parallel` threads. Game `i` uses the
/// tile sequence of pair `i / 2`, with seats swapped between the two games of a
/// pair, so an interrupted run resumes with `--start` and luck largely cancels.
#[allow(clippy::too_many_arguments)]
fn selfplay(
    g: &Gaddag,
    leaves: [&LeaveModel; 2],
    win: [&WinModel; 2],
    bots: [&Player; 2],
    first: usize,
    games: usize,
    seed: u64,
    verbose: bool,
    parallel: usize,
    sprt: Option<Sprt>,
    from: Option<&FromPos>,
) {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;

    let (na, nb) = (bots[0].name(), bots[1].name());
    let next = AtomicUsize::new(first);
    let stop = AtomicBool::new(false);
    let (tx, rx) = mpsc::channel::<(usize, i32, i32, usize, Vec<game::DecisionLog>)>();
    let t = Instant::now();
    if let Some(s) = &sprt {
        let (lo, hi) = s.bounds();
        let unit = if s.points { "points/game" } else { "elo" };
        println!("SPRT: H0 {} vs H1 {} {unit} (alpha=beta={}), stop when LLR <= {lo:.2} or >= {hi:.2}", s.elo0, s.elo1, s.alpha);
    }

    let (mut wins, mut losses, mut ties) = (0, 0, 0);
    let mut margins: Vec<f64> = Vec::new();
    let (mut a_total, mut b_total) = (0i64, 0i64);
    let mut half: HashMap<usize, (f64, f64)> = HashMap::new();
    let mut pairs: Vec<f64> = Vec::new();
    let mut pair_margins: Vec<f64> = Vec::new();
    let mut verdict: Option<String> = None;
    let mut a_logs: Vec<game::DecisionLog> = Vec::new();

    std::thread::scope(|scope| {
        for _ in 0..parallel {
            let tx = tx.clone();
            let (next, stop) = (&next, &stop);
            scope.spawn(move || loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= games {
                    break;
                }
                let a_first = i % 2 == 0;
                let players = if a_first { [bots[0], bots[1]] } else { [bots[1], bots[0]] };
                let models = if a_first { [leaves[0], leaves[1]] } else { [leaves[1], leaves[0]] };
                if verbose {
                    println!("\n=== Game {} ({} is P{}) ===", i + 1, bots[0].name(), if a_first { 1 } else { 2 });
                }
                let wins = if a_first { [win[0], win[1]] } else { [win[1], win[0]] };
                let pair_seed = seed.wrapping_add(1000 + (i / 2) as u64);
                let r = match from {
                    None => play_game(g, models, wins, players, pair_seed, verbose),
                    Some(f) => {
                        let snap = start_position(g, leaves[0], win[0], f, seed, i / 2);
                        game::play_from(g, models, wins, players, snap, pair_seed, verbose, None).0
                    }
                };
                let (a, b) = if a_first { (r.scores[0], r.scores[1]) } else { (r.scores[1], r.scores[0]) };
                let a_seat = if a_first { 0 } else { 1 };
                let logs = r.decisions.into_iter().filter(|(p, _)| *p == a_seat).map(|(_, l)| l).collect();
                if tx.send((i, a, b, r.history.len(), logs)).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        for (i, a, b, turns, logs) in rx {
            if verdict.is_some() {
                continue; // games already in flight when the test stopped
            }
            a_logs.extend(logs);
            a_total += a as i64;
            b_total += b as i64;
            margins.push((a - b) as f64);
            let score = match a.cmp(&b) {
                std::cmp::Ordering::Greater => { wins += 1; 1.0 }
                std::cmp::Ordering::Less => { losses += 1; 0.0 }
                std::cmp::Ordering::Equal => { ties += 1; 0.5 }
            };
            let mut line = format!("game {:>4}: {na} {a:>4}  {nb} {b:>4}  ({:+})  {turns} turns", i + 1, a - b);
            let margin = (a - b) as f64;
            match half.remove(&(i / 2)) {
                Some((other, other_margin)) => {
                    pairs.push((score + other) / 2.0);
                    pair_margins.push((margin + other_margin) / 2.0);
                }
                None => {
                    half.insert(i / 2, (score, margin));
                }
            }
            if let Some(s) = &sprt {
                let llr = s.llr(if s.points { &pair_margins } else { &pairs });
                let (lo, hi) = s.bounds();
                line += &format!("   LLR {llr:+.2} [{lo:.2}, {hi:.2}]");
                let unit = if s.points { "points per game" } else { "Elo" };
                if llr >= hi {
                    verdict = Some(format!("H1 accepted: {na} is at least ~{} {unit} stronger than {nb}", s.elo1));
                } else if llr <= lo {
                    verdict = Some(format!("H0 accepted: {na} is not ~{} {unit} stronger than {nb}", s.elo1));
                }
                if verdict.is_some() {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            println!("{line}");
        }
    });

    let n = margins.len().max(1) as f64;
    let mean = margins.iter().sum::<f64>() / n;
    let sd = (margins.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    println!(
        "\n{na} vs {nb}: {wins}-{losses}-{ties} | avg {:.1} vs {:.1} | margin {mean:+.1} ± {:.1} (1 s.e.) | {:.1?}",
        a_total as f64 / n,
        b_total as f64 / n,
        sd / n.sqrt(),
        t.elapsed()
    );
    if !pairs.is_empty() {
        let np = pairs.len() as f64;
        let pm = pairs.iter().sum::<f64>() / np;
        let pse = (pairs.iter().map(|x| (x - pm).powi(2)).sum::<f64>() / np).sqrt() / np.sqrt();
        println!(
            "score {:.1}% over {} pairs -> Elo {:+.0} (95% CI {:+.0} to {:+.0})",
            100.0 * pm,
            pairs.len(),
            score_to_elo(pm),
            score_to_elo(pm - 1.96 * pse),
            score_to_elo(pm + 1.96 * pse)
        );
    }
    if pair_margins.len() >= 2 {
        let np = pair_margins.len() as f64;
        let m = pair_margins.iter().sum::<f64>() / np;
        let se = (pair_margins.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (np - 1.0)).sqrt() / np.sqrt();
        println!("paired margin {m:+.1} points/game (95% CI {:+.1} to {:+.1})", m - 1.96 * se, m + 1.96 * se);
    }
    print_disagreements(&na, &a_logs);
    match (sprt, verdict) {
        (_, Some(v)) => println!("SPRT: {v}"),
        (Some(_), None) => println!("SPRT: no decision within {games} games"),
        _ => {}
    }
}

/// Where a win-mode bot chose differently from weighted equity, by game phase
/// and score gap: how often, the equity it gave up and the win% it thought it gained.
fn print_disagreements(name: &str, logs: &[game::DecisionLog]) {
    if !logs.iter().any(|l| l.disagreement.is_some()) {
        return;
    }
    let bag_bucket = |b: usize| match b {
        0 => 0,
        1..=6 => 1,
        7..=20 => 2,
        21..=50 => 3,
        _ => 4,
    };
    let gap_bucket = |s: i32| match s.abs() {
        0..=24 => 0,
        25..=74 => 1,
        _ => 2,
    };
    let bag_names = ["bag 0", "bag 1-6", "bag 7-20", "bag 21-50", "bag 51+"];
    let gap_names = ["|spread| <25", "|spread| 25-74", "|spread| 75+"];
    // (decisions, disagreements, equity cost sum, win gain sum)
    let mut t = [[(0usize, 0usize, 0.0f64, 0.0f64); 3]; 5];
    for l in logs {
        let c = &mut t[bag_bucket(l.bag)][gap_bucket(l.spread)];
        c.0 += 1;
        if let Some(d) = &l.disagreement {
            c.1 += 1;
            c.2 += d.equity_cost;
            c.3 += d.win_gain;
        }
    }
    println!("\n{name}: decisions where win% and weighted equity chose differently");
    println!("  {:<10} {:<15} {:>9} {:>9} {:>14} {:>12}", "phase", "score gap", "decisions", "differ", "equity cost", "win% gain");
    for (bi, row) in t.iter().enumerate() {
        for (gi, &(n, k, cost, gain)) in row.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let (c, w) = if k > 0 { (cost / k as f64, 100.0 * gain / k as f64) } else { (0.0, 0.0) };
            println!(
                "  {:<10} {:<15} {:>9} {:>8.1}% {:>14.2} {:>11.2}%",
                bag_names[bi], gap_names[gi], n, 100.0 * k as f64 / n as f64, c, w
            );
        }
    }
    let k = logs.iter().filter(|l| l.disagreement.is_some()).count();
    let cost: f64 = logs.iter().filter_map(|l| l.disagreement.as_ref()).map(|d| d.equity_cost).sum();
    println!("  total: {k} of {} decisions differ; {:.2} equity given up per game-decision on average", logs.len(), cost / logs.len() as f64);
}

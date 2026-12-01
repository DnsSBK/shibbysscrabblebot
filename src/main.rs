//! Scrabble bot CLI.
//!
//! ```text
//! scrabble-bot <words.txt> demo         [--rack RETAINS]
//! scrabble-bot <words.txt> analyze      --board board.txt --rack AEINRST? [--opp-last "8H Q(U)IET"]
//! scrabble-bot <words.txt> moves        --board board.txt --rack AEINRST?
//! scrabble-bot <words.txt> selfplay     [--games 10] [--a sim2] [--b greedy] [--verbose]
//! scrabble-bot <words.txt> train-leaves [--games 2000] [--rounds 3] [--out leaves.txt]
//! ```

mod board;
mod gaddag;
mod game;
mod leave;
mod rng;
mod strategy;
mod tiles;
mod train;

use board::{Board, Move};
use gaddag::Gaddag;
use game::{play_game, Player};
use leave::LeaveModel;
use std::time::Instant;
use strategy::{decide, empirical_odds, letter_odds, unseen_pool, Config, LetterOdds, Mode, OppLast};
use tiles::{index_char, sq_from_char, Rack, EMPTY};

const USAGE: &str = "\
usage: scrabble-bot <words.txt> <command> [options]

commands:
  demo                    rank opening moves for --rack (default RETAINS)
  analyze                 rank moves for --rack on --board <file>
  moves                   list every legal move for --rack on --board (coord word score)
  selfplay                bot --a vs bot --b, alternating who starts
  train-leaves            learn leave values from self-play, write them to --out

position:
  --rack STR              your rack, '?' = blank
  --board FILE            15 rows of 15 cells: letters = tiles (lowercase = blank), '.' = empty
  --opp-last \"POS WORD\"   the opponent's last play, already on --board, for rack inference.
                          8H = across from row 8 col H, H8 = down. Letters that were
                          already on the board before it go in parentheses: \"8D Q(U)IET\"
  --top N                 actions to print (default 15)

strategy:
  --plies 0|1|2           0 = score + leave, 1 = + opponent reply, 2 = + my next turn (default 2)
  --leaves FILE           leave values from train-leaves (default: built-in heuristic)
  --samples N             opponent racks sampled per decision (default 64)
  --candidates N          actions to simulate (default 15, plus top-3 by score and 2 exchanges)
  --w-next X              weight on my expected next turn (default 1.0)
  --w-opp X               weight on the opponent's expected reply (default 0.5)
  --w-tail X              weight on the opponent's big-play tail (default 0.25)
  --tail-frac X           worst fraction of racks in the tail (default 0.1)
  --big N                 reply score counted as a big play (default 50)
  --no-exchanges          never consider exchanging
  --no-infer              ignore the opponent's last play when sampling their rack
  --tau X                 inference softness in points (default 10)
  --mode weighted|lexi    weighted equity (default) or strict priority order
  --score-tol X           lexi: keep actions within X points of the best (default 3)
  --opp-tol X             lexi: then within X of the lowest expected reply (default 2)

self-play / training:
  --games N               games (selfplay default 10, train-leaves default 2000)
  --a TYPE, --b TYPE      greedy | static | sim1 | sim2 (defaults sim2 vs greedy)
  --leaves-b FILE         leave model for bot b (bot a uses --leaves)
  --start N               selfplay: begin at game N of --games (resume an interrupted run)
  --verbose               print every move
  --rounds N              train-leaves rounds (default 3)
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
    if args.flag("--no-exchanges") { cfg.exchanges = false; }
    if args.flag("--no-infer") { cfg.infer = false; }
    if cfg.plies > 2 {
        die("--plies must be 0, 1 or 2");
    }
    let score_tol = args.value("--score-tol").unwrap_or(3.0);
    let opp_tol = args.value("--opp-tol").unwrap_or(2.0);
    match args.value::<String>("--mode").as_deref() {
        None | Some("weighted") => cfg.mode = Mode::Weighted,
        Some("lexi") | Some("lexicographic") => cfg.mode = Mode::Lexicographic { score_tol, opp_tol },
        Some(m) => die(&format!("unknown mode {m}")),
    }
    let leaves = match args.value::<String>("--leaves") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
            LeaveModel::load(&text).unwrap_or_else(|e| die(&format!("{path}: {e}")))
        }
        None => LeaveModel::default(),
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
    let a_type: String = args.value("--a").unwrap_or_else(|| "sim2".into());
    let b_type: String = args.value("--b").unwrap_or_else(|| "greedy".into());
    let rounds: usize = args.value("--rounds").unwrap_or(3);
    let lambda: f64 = args.value("--lambda").unwrap_or(200.0);
    let out: String = args.value("--out").unwrap_or_else(|| "leaves.txt".into());
    let verbose = args.flag("--verbose");

    let words_path = args.rest.remove(0);
    let command = args.rest.remove(0);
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
            report(&g, &leaves, &Board::new(), &rack, None, &cfg, top);
        }
        "analyze" => {
            let board = load_board("analyze");
            let rack = parse_rack(&rack_arg.unwrap_or_else(|| die("analyze needs --rack")));
            let last = opp_last_arg.map(|n| parse_opp_last(&g, &board, &n).unwrap_or_else(|e| die(&e)));
            report(&g, &leaves, &board, &rack, last.as_ref(), &cfg, top);
        }
        "moves" => {
            let board = load_board("moves");
            let rack = parse_rack(&rack_arg.unwrap_or_else(|| die("moves needs --rack")));
            for m in board::generate_moves(&g, &board, &rack) {
                println!("{} {} {}", m.coord(), m.word_string(), m.score);
            }
        }
        "selfplay" => {
            let a = player(&a_type, &cfg);
            let b = player(&b_type, &cfg);
            selfplay(&g, [&leaves, &leaves_b], [&a, &b], start.max(1) - 1, games.unwrap_or(10), cfg.seed, verbose);
        }
        "train-leaves" => {
            let model = train::train(&g, leaves, games.unwrap_or(2000), rounds, lambda, &cfg);
            std::fs::write(&out, model.save()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            eprintln!("wrote {out}");
        }
        c => die(&format!("unknown command {c}")),
    }
}

fn player(kind: &str, cfg: &Config) -> Player {
    match kind {
        "greedy" => Player::Greedy,
        "static" => Player::Bot(Config { plies: 0, ..cfg.clone() }),
        "sim1" => Player::Bot(Config { plies: 1, ..cfg.clone() }),
        "sim2" | "sim" => Player::Bot(Config { plies: 2, ..cfg.clone() }),
        k => die(&format!("unknown player type {k} (greedy|static|sim1|sim2)")),
    }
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
    let bad = || format!("cannot parse --opp-last {notation:?}; expected e.g. \"8H Q(U)IET\"");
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
    Ok(OppLast { board_before: before, mv })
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

fn report(g: &Gaddag, leaves: &LeaveModel, board: &Board, rack: &Rack, last: Option<&OppLast>, cfg: &Config, top: usize) {
    println!("{board}");
    println!("Rack: {rack}");
    if let Some(l) = last {
        println!("Opponent's last play: {} {} for {} (used {})", l.mv.coord(), l.mv.word_string(), l.mv.score, l.mv.used());
    }
    let pool = unseen_pool(board, rack);
    println!("\nUnseen tiles ({}): {pool}", pool.len());
    print_odds("Opponent rack odds, uniform", letter_odds(&pool));

    let t = Instant::now();
    let d = decide(g, leaves, board, rack, last, cfg);
    if let Some(ess) = d.inference_ess {
        print_odds(
            &format!("Opponent rack odds, inferred from their last play (effective sample size {ess:.0})"),
            empirical_odds(&d.opp_racks),
        );
    }
    let sim = if cfg.plies == 0 {
        "static evaluation only".to_string()
    } else {
        format!(
            "simulated {} ply against {} opponent rack{}",
            cfg.plies,
            d.opp_racks.len(),
            if d.exact_opponent_rack { " (exact: bag is empty)" } else { "s" }
        )
    };
    println!("\n{} legal moves; {} options {sim} in {:.2?}", d.total_moves, d.evaluations.len(), t.elapsed());
    println!(
        "\n{:>3} {:>4} {:<15} {:>5} {:>8} {:>7} {:>8} {:>8} {:>7} {:>7}",
        "#", "pos", "play", "score", "leave", "next", "opp avg", "opp tail", "P(big)", "equity"
    );
    for (i, e) in d.evaluations.iter().take(top).enumerate() {
        let bonus = if e.out_bonus > 0 { format!("  (+{} out)", e.out_bonus) } else { String::new() };
        let next = if cfg.plies >= 2 { format!("{:.1}", e.next_mean) } else { "-".into() };
        println!(
            "{:>3} {:>4} {:<15} {:>5} {:>8} {:>7} {:>8.1} {:>8.1} {:>6.1}% {:>7.1}{bonus}",
            i + 1,
            e.action.coord(),
            e.action.label(),
            e.action.score(),
            if e.leave.is_empty() { "-".to_string() } else { format!("{}{:+.0}", e.leave, e.leave_value) },
            next,
            e.opp_mean,
            e.opp_tail,
            100.0 * e.p_big,
            e.equity
        );
    }
    match d.evaluations.first() {
        Some(best) => println!("\nRecommended: {} {} for {}", best.action.coord(), best.action.label(), best.action.score()),
        None => println!("\nNo legal play or exchange: pass."),
    }
}

/// Plays games `first..games` (0-based), so an interrupted run can be resumed with the same seeds.
fn selfplay(g: &Gaddag, leaves: [&LeaveModel; 2], bots: [&Player; 2], first: usize, games: usize, seed: u64, verbose: bool) {
    let (na, nb) = (bots[0].name(), bots[1].name());
    let (mut wins, mut losses, mut ties) = (0, 0, 0);
    let mut margins = Vec::new();
    let (mut a_total, mut b_total) = (0i64, 0i64);
    let t = Instant::now();
    for i in first..games {
        // Each tile sequence is played twice with seats swapped, which cancels
        // most of the luck of the draw.
        let a_first = i % 2 == 0;
        let players = if a_first { [bots[0], bots[1]] } else { [bots[1], bots[0]] };
        let models = if a_first { [leaves[0], leaves[1]] } else { [leaves[1], leaves[0]] };
        let game_seed = seed.wrapping_add(1000 + (i / 2) as u64);
        if verbose {
            println!("\n=== Game {} ({na} is P{}) ===", i + 1, if a_first { 1 } else { 2 });
        }
        let r = play_game(g, models, players, game_seed, verbose);
        let (a, b) = if a_first { (r.scores[0], r.scores[1]) } else { (r.scores[1], r.scores[0]) };
        a_total += a as i64;
        b_total += b as i64;
        margins.push((a - b) as f64);
        match a.cmp(&b) {
            std::cmp::Ordering::Greater => wins += 1,
            std::cmp::Ordering::Less => losses += 1,
            std::cmp::Ordering::Equal => ties += 1,
        }
        println!("game {:>3}: {na} {a:>4}  {nb} {b:>4}  ({:+})  {} turns", i + 1, a - b, r.history.len());
    }
    let n = games.saturating_sub(first).max(1) as f64;
    let mean = margins.iter().sum::<f64>() / n;
    let sd = (margins.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    println!(
        "\n{na} vs {nb}: {wins}-{losses}-{ties} | avg {:.1} vs {:.1} | margin {mean:+.1} ± {:.1} (1 s.e.) | {:.1?}",
        a_total as f64 / n,
        b_total as f64 / n,
        sd / n.sqrt(),
        t.elapsed()
    );
}

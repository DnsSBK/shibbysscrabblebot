#!/usr/bin/env python3
"""Pool STATS lines (from scripts/stats.sh, one per run or machine) given on stdin or as files.

Prints the pooled paired margin, win share, Elo and the SPRT log-likelihood ratio
(same normal approximation of the pentanomial model as `selfplay --sprt`)."""
import math, sys, fileinput

ELO0, ELO1 = 0.0, 15.0
if len(sys.argv) > 1 and sys.argv[1].startswith("--sprt="):
    ELO0, ELO1 = map(float, sys.argv.pop(1)[7:].split(","))

tot = dict(pairs=0, msum=0.0, msq=0.0, ssum=0.0, ssq=0.0, wins=0, losses=0, draws=0)
for line in fileinput.input():
    if not line.startswith("STATS"):
        continue
    f = line.split()[1:]
    for k, v in zip(f[::2], f[1::2]):
        tot[k] += float(v)
n = tot["pairs"]
if n < 2:
    sys.exit("need at least 2 pairs")
m = tot["msum"] / n
mse = math.sqrt((tot["msq"] / n - m * m) / (n - 1))
s = tot["ssum"] / n
svar = tot["ssq"] / n - s * s
sse = math.sqrt(svar / n)
elo = lambda p: -400 * math.log10(1 / min(max(p, 1e-6), 1 - 1e-6) - 1)
score = lambda e: 1 / (1 + 10 ** (-e / 400))
s0, s1 = score(ELO0), score(ELO1)
llr = n * (s1 - s0) * (2 * s - s0 - s1) / (2 * svar) if svar > 0 else 0.0
lo, hi = math.log(0.05 / 0.95), math.log(0.95 / 0.05)
print(f"games {int(tot['wins'] + tot['losses'] + tot['draws'])}: {int(tot['wins'])}-{int(tot['losses'])}-{int(tot['draws'])}, {int(n)} pairs")
print(f"paired margin {m:+.2f} ± {mse:.2f} points/game (95% CI {m - 1.96 * mse:+.1f} to {m + 1.96 * mse:+.1f})")
print(f"pair score {100 * s:.1f}% ± {100 * sse:.1f} -> Elo {elo(s):+.0f} (95% CI {elo(s - 1.96 * sse):+.0f} to {elo(s + 1.96 * sse):+.0f})")
verdict = "H1 accepted" if llr >= hi else "H0 accepted" if llr <= lo else "no decision"
print(f"SPRT {ELO0:g},{ELO1:g}: LLR {llr:+.2f} [{lo:.2f}, {hi:.2f}] -> {verdict}")

#!/bin/bash
# Paired summary of selfplay output files (games 2k-1 and 2k share tiles, seats swapped).
# Prints one STATS line with sufficient statistics, so runs on different machines
# can be pooled with scripts/pool.py:
#   STATS pairs N msum M msq Q ssum S ssq T wins W losses L draws D
# where m = a pair's average margin and s = its score (1 win, 0.5 draw, 0 loss, averaged).
grep -h '^game' "$@" | sed -E 's/^game +([0-9]+):.*\(([+-]?[0-9]+)\).*/\1 \2/' | awk '
{ d[$1] = $2; if ($2 > 0) w++; else if ($2 < 0) l++; else t++ }
END {
  for (k in d) if (k % 2 == 1 && ((k + 1) in d)) {
    m = (d[k] + d[k+1]) / 2; s = ((d[k] > 0) + (d[k] == 0) / 2 + (d[k+1] > 0) + (d[k+1] == 0) / 2) / 2
    n++; ms += m; mq += m * m; ss += s; sq += s * s
  }
  printf "STATS pairs %d msum %.1f msq %.1f ssum %.2f ssq %.4f wins %d losses %d draws %d\n", n, ms, mq, ss, sq, w + 0, l + 0, t + 0
}'

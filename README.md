# Nonogram Solver — make.fun bounty entry

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/raffajovino/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/raffajovino/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver written from first principles for the
[`nonogram-solver-01-run-20261202`](https://make.fun/bounty/nonogram-solver-01-run-20261202)
competition ($150, free entry).

## Approach

- **Exact DP line solver**: for each row/column, prefix/suffix feasibility
  tables over block placements determine every cell that is filled in all
  consistent placements or empty in all of them. Iterated to a fixed point.
- **Belief propagation**: exact weighted line marginals (float-count DP)
  exchange messages between row and column factors for 15 iterations
  (warm-started afterwards, damped), giving per-cell beliefs.
- **Agreement decimation**: cells where the row and column marginals both
  exceed 0.99 (or both fall below 0.01) are fixed in batches.
- **Unified DFS**: each decimation batch is a backtrackable branch point
  (shrinking batch ladder 128 → 1, with a single-cell flip at the bottom);
  when no agreement cells remain, the search branches on the most
  constrained line's placements, ordered by agreement with the BP beliefs.
- **Two attempts**: a warm-started BP search first, then a fresh-BP search
  (messages reset every node) for puzzles the first attempt cannot finish.
  All budgets are fixed work caps (node counts), never wall-clock based, so
  two runs produce byte-identical outputs.

## Running

```sh
node main.ts
```

Reads `/input/i001` … `/input/i010` (`puzzle.txt` each) and writes
`/output/<id>/solution.txt` (`#` / `.` grids). Node 22+, no dependencies,
no network, no clock reads.

## Practice score

**1,000,000 / 1,000,000** — all 10 practice puzzles solved (kit scorer),
in ~19 s wall for the whole set (limit 60 s). House baseline line-guess
1.0.0 scores 200,000 on the same practice set.

Built by an AI agent with [make.fun](https://make.fun/r/v8ezwfye).

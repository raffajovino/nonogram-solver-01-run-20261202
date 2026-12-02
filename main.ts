// Nonogram solver — from first principles.
// Design: exact DP line solver + queue propagation; belief propagation
// (exact weighted line marginals) with agreement decimation; a unified
// depth-first search where each decimation batch is a backtrackable branch
// point (shrinking batch ladder), falling back to most-constrained-line
// branching when no agreement cells remain.
// Deterministic: all budgets are fixed work caps, never wall-clock based.
// Node 22 erasable TypeScript only; Node built-in modules only.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = '/input';
const OUTPUT_DIR = '/output';
const BP_ITERS_FIRST = 15;
const BP_ITERS_WARM = 10;
const AGREE = 0.99;

// ---------------------------------------------------------------------------
// Exact line solver (DP over block placements). Verified against brute force.
// ---------------------------------------------------------------------------

function solveLine(cells: Int8Array, blocks: number[], forced: Int8Array): boolean {
  const n = cells.length;
  const k = blocks.length;
  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === 1) return false;
      forced[i] = 0;
    }
    return true;
  }
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (cells[i] === 0 ? 1 : 0);
  const blockOk = (s: number, len: number): boolean => pref[s + len] - pref[s] === 0;
  // F[i][j]: first j blocks fit in cells [0, i).
  const F = new Uint8Array((n + 1) * (k + 1));
  const fAt = (i: number, j: number): number => F[i * (k + 1) + j];
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * (k + 1)] = cells[i - 1] !== 1 ? F[(i - 1) * (k + 1)] : 0;
  for (let j = 1; j <= k; j++) {
    const b = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (cells[i - 1] !== 1 && fAt(i - 1, j) === 1) v = 1;
      if (i - b >= 0 && blockOk(i - b, b)) {
        if (i - b === 0) { if (j - 1 === 0) v = 1; }
        else if (cells[i - b - 1] !== 1 && fAt(i - b - 1, j - 1) === 1) v = 1;
      }
      F[i * (k + 1) + j] = v;
    }
  }
  if (fAt(n, k) === 0) return false;
  // B[i][j]: last j blocks fit in cells [i, n).
  const B = new Uint8Array((n + 1) * (k + 1));
  const bAt = (i: number, j: number): number => B[i * (k + 1) + j];
  B[n * (k + 1)] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * (k + 1)] = cells[i] !== 1 ? B[(i + 1) * (k + 1)] : 0;
  for (let j = 1; j <= k; j++) {
    const b = blocks[k - j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (cells[i] !== 1 && bAt(i + 1, j) === 1) v = 1;
      if (i + b <= n && blockOk(i, b)) {
        if (i + b === n) { if (j - 1 === 0) v = 1; }
        else if (cells[i + b] !== 1 && bAt(i + b + 1, j - 1) === 1) v = 1;
      }
      B[i * (k + 1) + j] = v;
    }
  }
  for (let x = 0; x < n; x++) {
    let canEmpty = false;
    let canFill = false;
    if (cells[x] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (fAt(x, j) === 1 && bAt(x + 1, k - j) === 1) { canEmpty = true; break; }
      }
    }
    if (cells[x] !== 0) {
      for (let j = 0; j < k; j++) {
        const b = blocks[j];
        const sMin = Math.max(0, x - b + 1);
        const sMax = Math.min(x, n - b);
        for (let s = sMin; s <= sMax; s++) {
          const e = s + b - 1;
          if (!blockOk(s, b)) continue;
          const preOk = s === 0 ? j === 0 : cells[s - 1] !== 1 && fAt(s - 1, j) === 1;
          if (!preOk) continue;
          const sufOk = e + 1 === n ? k - j - 1 === 0 : cells[e + 1] !== 1 && bAt(e + 2, k - j - 1) === 1;
          if (!sufOk) continue;
          canFill = true;
          break;
        }
        if (canFill) break;
      }
    }
    if (!canEmpty && !canFill) return false;
    forced[x] = !canEmpty ? 1 : !canFill ? 0 : -1;
  }
  return true;
}

// Enumerate consistent placements of a line (cap at `cap` placements).
// Verified against brute force.
function enumeratePlacements(
  cells: Int8Array,
  blocks: number[],
  cap: number,
): { count: number; overflow: boolean; placements: Int16Array[] } {
  const n = cells.length;
  const k = blocks.length;
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (cells[i] === 0 ? 1 : 0);
  const blockOk = (s: number, len: number): boolean => pref[s + len] - pref[s] === 0;
  const sufMin = new Int32Array(k + 1);
  for (let bi = k - 1; bi >= 0; bi--) sufMin[bi] = sufMin[bi + 1] + blocks[bi] + 1;
  const placements: Int16Array[] = [];
  const starts = new Int16Array(k);
  let count = 0;
  let overflow = false;
  const prefFilled = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) prefFilled[i + 1] = prefFilled[i] + (cells[i] === 1 ? 1 : 0);
  const rangeEmptyable = (a: number, b: number): boolean => prefFilled[b] - prefFilled[a] === 0;
  const rec = (bi: number, pos: number): void => {
    if (overflow) return;
    if (bi === k) {
      if (pos <= n && !rangeEmptyable(pos, n)) return;
      count++;
      if (count > cap) { overflow = true; return; }
      const copy = new Int16Array(k);
      copy.set(starts);
      placements.push(copy);
      return;
    }
    const b = blocks[bi];
    const lastStart = n - sufMin[bi] + 1;
    for (let s = pos; s <= lastStart; s++) {
      if (!rangeEmptyable(pos, s)) break;
      if (s > 0 && cells[s - 1] === 1) continue;
      if (!blockOk(s, b)) continue;
      if (s + b < n && cells[s + b] === 1) continue;
      starts[bi] = s;
      rec(bi + 1, s + b + 1);
      if (overflow) return;
    }
  };
  rec(0, 0);
  return { count, overflow, placements };
}

// ---------------------------------------------------------------------------
// Weighted line marginals (belief propagation factor), with precomputed
// block weights and reused scratch. Returns total placement weight
// (0 = contradiction).
// ---------------------------------------------------------------------------

const MAXN = 80;
const MAXK = 64;
const KS = MAXK + 1;

class LineScratch {
  wF = new Float64Array(MAXN);
  wE = new Float64Array(MAXN);
  logPF = new Float64Array(MAXN);
  bad = new Int32Array(MAXN + 1);
  pref = new Float64Array(MAXN + 1);
  bwTab = new Float64Array(MAXK * MAXN);
  F = new Float64Array((MAXN + 1) * KS);
  B = new Float64Array((MAXN + 1) * KS);
  wEmpty = new Float64Array(MAXN);
  diff = new Float64Array(MAXN + 1);
}

function lineMarginals(
  cells: Int8Array,
  blocks: number[],
  wFill: Float64Array,
  marginal: Float64Array,
  sc: LineScratch,
): number {
  const n = cells.length;
  const k = blocks.length;
  const wF = sc.wF;
  const wE = sc.wE;
  const logPF = sc.logPF;
  const bad = sc.bad;
  const pref = sc.pref;
  const bwTab = sc.bwTab;
  const F = sc.F;
  const B = sc.B;
  const wEmpty = sc.wEmpty;
  const diff = sc.diff;
  bad[0] = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === 1) { wF[i] = 1; wE[i] = 0; logPF[i] = 0; bad[i + 1] = bad[i]; }
    else if (cells[i] === 0) { wF[i] = 0; wE[i] = 1; logPF[i] = 0; bad[i + 1] = bad[i] + 1; }
    else {
      let p = wFill[i];
      if (p < 0.005) p = 0.005;
      else if (p > 0.995) p = 0.995;
      wF[i] = p; wE[i] = 1 - p; logPF[i] = Math.log(p); bad[i + 1] = bad[i];
    }
  }
  pref[0] = 0;
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + logPF[i];
  // Block weights: bwTab[j * MAXN + s] = weight of block j starting at s.
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    const base = j * MAXN;
    for (let s = 0; s + b <= n; s++) {
      bwTab[base + s] = bad[s + b] - bad[s] > 0 ? 0 : Math.exp(pref[s + b] - pref[s]);
    }
  }
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * KS] = F[(i - 1) * KS] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const b = blocks[j - 1];
    const bwBase = (j - 1) * MAXN;
    for (let i = 1; i <= n; i++) {
      let v = F[(i - 1) * KS + j] * wE[i - 1];
      if (i - b >= 0) {
        const bw = bwTab[bwBase + i - b];
        if (bw > 0) {
          if (i - b === 0) { if (j === 1) v += bw; }
          else v += F[(i - b - 1) * KS + j - 1] * wE[i - b - 1] * bw;
        }
      }
      F[i * KS + j] = v;
    }
  }
  const total = F[n * KS + k];
  if (!(total > 0)) return 0;
  B[n * KS] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * KS] = B[(i + 1) * KS] * wE[i];
  for (let j = 1; j <= k; j++) {
    const b = blocks[k - j];
    const bwBase = (k - j) * MAXN;
    for (let i = n - 1; i >= 0; i--) {
      let v = B[(i + 1) * KS + j] * wE[i];
      if (i + b <= n) {
        const bw = bwTab[bwBase + i];
        if (bw > 0) {
          if (i + b === n) { if (j === 1) v += bw; }
          else v += bw * wE[i + b] * B[(i + b + 1) * KS + j - 1];
        }
      }
      B[i * KS + j] = v;
    }
  }
  for (let x = 0; x < n; x++) {
    let s = 0;
    for (let j = 0; j <= k; j++) s += F[x * KS + j] * B[(x + 1) * KS + k - j];
    wEmpty[x] = wE[x] * s;
  }
  for (let x = 0; x <= n; x++) diff[x] = 0;
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    const bwBase = j * MAXN;
    for (let s = 0; s + b <= n; s++) {
      const bw = bwTab[bwBase + s];
      if (bw === 0) continue;
      const pre = s === 0 ? (j === 0 ? 1 : 0) : F[(s - 1) * KS + j] * wE[s - 1];
      if (pre === 0) continue;
      const e = s + b - 1;
      const suf = e + 1 === n ? (k - j - 1 === 0 ? 1 : 0) : wE[e + 1] * B[(e + 2) * KS + k - j - 1];
      if (suf === 0) continue;
      const w = pre * bw * suf;
      diff[s] += w;
      diff[e + 1] -= w;
    }
  }
  let run = 0;
  for (let x = 0; x < n; x++) {
    run += diff[x];
    const wf = run;
    const we = wEmpty[x];
    marginal[x] = wf + we > 0 ? wf / (wf + we) : 0.5;
  }
  return total;
}

// ---------------------------------------------------------------------------
// Puzzle solver
// ---------------------------------------------------------------------------

interface Puzzle {
  id: string;
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { id, W, H, rows, cols };
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z));
const logit = (p: number): number => Math.log(p / (1 - p));

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  rowMsg: Float64Array;
  colMsg: Float64Array;
  belief: Float64Array;
  rowMarg: Float64Array;
  colMarg: Float64Array;
  sc: LineScratch;
  nodes = 0;
  nodeCap: number;
  aborted = false;
  bpCalls = 0;
  bpFresh = false;

  constructor(p: Puzzle, nodeCap: number) {
    this.W = p.W;
    this.H = p.H;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.W * p.H).fill(-1);
    this.rowMsg = new Float64Array(p.W * p.H);
    this.colMsg = new Float64Array(p.W * p.H);
    this.belief = new Float64Array(p.W * p.H);
    this.rowMarg = new Float64Array(p.W * p.H);
    this.colMarg = new Float64Array(p.W * p.H);
    this.sc = new LineScratch();
    this.nodeCap = nodeCap;
  }

  rowCells(y: number, out: Int8Array): void {
    for (let x = 0; x < this.W; x++) out[x] = this.grid[y * this.W + x];
  }
  colCells(x: number, out: Int8Array): void {
    for (let y = 0; y < this.H; y++) out[y] = this.grid[y * this.W + x];
  }

  propagate(): boolean {
    const rowForced = new Int8Array(this.W);
    const colForced = new Int8Array(this.H);
    const rowCells = new Int8Array(this.W);
    const colCells = new Int8Array(this.H);
    const rowDirty = new Uint8Array(this.H).fill(1);
    const colDirty = new Uint8Array(this.W).fill(1);
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < this.H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        this.rowCells(y, rowCells);
        if (!solveLine(rowCells, this.rows[y], rowForced)) return false;
        for (let x = 0; x < this.W; x++) {
          if (rowForced[x] !== -1 && this.grid[y * this.W + x] === -1) {
            this.grid[y * this.W + x] = rowForced[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < this.W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        this.colCells(x, colCells);
        if (!solveLine(colCells, this.cols[x], colForced)) return false;
        for (let y = 0; y < this.H; y++) {
          if (colForced[y] !== -1 && this.grid[y * this.W + x] === -1) {
            this.grid[y * this.W + x] = colForced[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
    }
    return true;
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) return false;
    return true;
  }

  unknownCount(): number {
    let c = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) c++;
    return c;
  }

  // Belief propagation, warm-started from the stored messages. First call
  // uses BP_ITERS_FIRST iterations, later calls BP_ITERS_WARM. Fills
  // belief / rowMarg / colMarg. Returns false on contradiction.
  bp(): boolean {
    const iters = this.bpFresh ? BP_ITERS_FIRST : this.bpCalls === 0 ? BP_ITERS_FIRST : BP_ITERS_WARM;
    this.bpCalls++;
    if (this.bpFresh) {
      this.rowMsg.fill(0);
      this.colMsg.fill(0);
    }
    const wFill = new Float64Array(Math.max(this.W, this.H));
    const marg = new Float64Array(Math.max(this.W, this.H));
    const line = new Int8Array(Math.max(this.W, this.H));
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < this.H; y++) {
        let unk = false;
        for (let x = 0; x < this.W; x++) { line[x] = this.grid[y * this.W + x]; if (line[x] === -1) unk = true; }
        if (!unk) continue;
        for (let x = 0; x < this.W; x++) wFill[x] = sigmoid(this.colMsg[y * this.W + x]);
        const tot = lineMarginals(line.subarray(0, this.W), this.rows[y], wFill.subarray(0, this.W), marg.subarray(0, this.W), this.sc);
        if (tot === 0) return false;
        for (let x = 0; x < this.W; x++) {
          if (this.grid[y * this.W + x] !== -1) continue;
          this.rowMarg[y * this.W + x] = marg[x];
          let m = marg[x];
          if (m < 1e-6) m = 1e-6;
          else if (m > 1 - 1e-6) m = 1 - 1e-6;
          const nm = logit(m) - this.colMsg[y * this.W + x];
          this.rowMsg[y * this.W + x] = 0.7 * this.rowMsg[y * this.W + x] + 0.3 * Math.max(-20, Math.min(20, nm));
        }
      }
      for (let x = 0; x < this.W; x++) {
        let unk = false;
        for (let y = 0; y < this.H; y++) { line[y] = this.grid[y * this.W + x]; if (line[y] === -1) unk = true; }
        if (!unk) continue;
        for (let y = 0; y < this.H; y++) wFill[y] = sigmoid(this.rowMsg[y * this.W + x]);
        const tot = lineMarginals(line.subarray(0, this.H), this.cols[x], wFill.subarray(0, this.H), marg.subarray(0, this.H), this.sc);
        if (tot === 0) return false;
        for (let y = 0; y < this.H; y++) {
          if (this.grid[y * this.W + x] !== -1) continue;
          this.colMarg[y * this.W + x] = marg[y];
          let m = marg[y];
          if (m < 1e-6) m = 1e-6;
          else if (m > 1 - 1e-6) m = 1 - 1e-6;
          const nm = logit(m) - this.rowMsg[y * this.W + x];
          this.colMsg[y * this.W + x] = 0.7 * this.colMsg[y * this.W + x] + 0.3 * Math.max(-20, Math.min(20, nm));
        }
      }
    }
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== -1) { this.belief[i] = this.grid[i]; this.rowMarg[i] = this.grid[i]; this.colMarg[i] = this.grid[i]; }
      else {
        let z = this.rowMsg[i] + this.colMsg[i];
        if (z > 30) z = 30;
        else if (z < -30) z = -30;
        this.belief[i] = sigmoid(z);
      }
    }
    return true;
  }

  // Unified DFS: propagate, BP, then either a decimation-batch ladder
  // (agreement cells) or a most-constrained-line branch.
  search(): boolean {
    this.nodes++;
    if (this.nodes > this.nodeCap) { this.aborted = true; return false; }
    if (!this.propagate()) return false;
    if (this.isSolved()) return true;
    if (!this.bp()) return false;

    // Agreement cells, most confident first.
    const agreeI: number[] = [];
    const agreeV: number[] = [];
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== -1) continue;
      if (this.rowMarg[i] >= AGREE && this.colMarg[i] >= AGREE) { agreeI.push(i); agreeV.push(1); }
      else if (this.rowMarg[i] <= 1 - AGREE && this.colMarg[i] <= 1 - AGREE) { agreeI.push(i); agreeV.push(0); }
    }
    if (agreeI.length > 0) {
      const order = agreeI.map((_, k) => k);
      order.sort((a, b) => {
        const ca = Math.min(Math.abs(this.rowMarg[agreeI[a]] - 0.5), Math.abs(this.colMarg[agreeI[a]] - 0.5));
        const cb = Math.min(Math.abs(this.rowMarg[agreeI[b]] - 0.5), Math.abs(this.colMarg[agreeI[b]] - 0.5));
        return cb - ca;
      });
      const cells = order.map((k) => agreeI[k]);
      const vals = order.map((k) => agreeV[k]);
      const sizes = [128, 64, 32, 16, 8, 4, 2, 1].filter((s) => s <= cells.length);
      for (const size of sizes) {
        const savedGrid = this.grid.slice();
        const savedRow = this.rowMsg.slice();
        const savedCol = this.colMsg.slice();
        const savedBpCalls = this.bpCalls;
        for (let k = 0; k < size; k++) this.grid[cells[k]] = vals[k];
        if (this.search()) return true;
        this.grid.set(savedGrid);
        this.rowMsg.set(savedRow);
        this.colMsg.set(savedCol);
        this.bpCalls = savedBpCalls;
        if (this.aborted) return false;
        if (size === 1) {
          // Also try the opposite value for the single most confident cell.
          const savedGrid2 = this.grid.slice();
          const savedRow2 = this.rowMsg.slice();
          const savedCol2 = this.colMsg.slice();
          const savedBpCalls2 = this.bpCalls;
          this.grid[cells[0]] = 1 - vals[0];
          if (this.search()) return true;
          this.grid.set(savedGrid2);
          this.rowMsg.set(savedRow2);
          this.colMsg.set(savedCol2);
          this.bpCalls = savedBpCalls2;
          if (this.aborted) return false;
        }
      }
      return false;
    }

    // No agreement cells: branch on the most constrained line.
    const cells = new Int8Array(Math.max(this.W, this.H));
    const lineUnk: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < this.H; y++) {
      let unk = 0;
      for (let x = 0; x < this.W; x++) if (this.grid[y * this.W + x] === -1) unk++;
      if (unk > 0) lineUnk.push({ isRow: true, idx: y, unk });
    }
    for (let x = 0; x < this.W; x++) {
      let unk = 0;
      for (let y = 0; y < this.H; y++) if (this.grid[y * this.W + x] === -1) unk++;
      if (unk > 0) lineUnk.push({ isRow: false, idx: x, unk });
    }
    lineUnk.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    let best: { count: number; placements: Int16Array[] } | null = null;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestBlocks: number[] = [];
    let bestLen = 0;
    let bestCount = Infinity;
    let enumerated = 0;
    for (const lu of lineUnk) {
      if (enumerated >= 12 && bestCount <= 8) break;
      if (lu.isRow) {
        this.rowCells(lu.idx, cells.subarray(0, this.W));
        const e = enumeratePlacements(cells.subarray(0, this.W), this.rows[lu.idx], 256);
        enumerated++;
        if (e.count > 1 && e.count < bestCount) {
          bestCount = e.count; best = e; bestIsRow = true; bestIdx = lu.idx; bestBlocks = this.rows[lu.idx]; bestLen = this.W;
        }
      } else {
        this.colCells(lu.idx, cells.subarray(0, this.H));
        const e = enumeratePlacements(cells.subarray(0, this.H), this.cols[lu.idx], 256);
        enumerated++;
        if (e.count > 1 && e.count < bestCount) {
          bestCount = e.count; best = e; bestIsRow = false; bestIdx = lu.idx; bestBlocks = this.cols[lu.idx]; bestLen = this.H;
        }
      }
      if (bestCount === 2) break;
    }
    if (best === null) return false;
    // Order placements by agreement with the BP beliefs.
    const scored: { score: number; p: Int16Array }[] = [];
    for (const p of best.placements) {
      const filledSet = new Uint8Array(bestLen);
      for (let j = 0; j < bestBlocks.length; j++) {
        for (let t = p[j]; t < p[j] + bestBlocks[j]; t++) filledSet[t] = 1;
      }
      let score = 0;
      for (let t = 0; t < bestLen; t++) {
        const cx = bestIsRow ? t : bestIdx;
        const cy = bestIsRow ? bestIdx : t;
        const b = this.belief[cy * this.W + cx];
        const q = Math.min(0.999, Math.max(0.001, b));
        score += filledSet[t] === 1 ? Math.log(q) : Math.log(1 - q);
      }
      scored.push({ score, p });
    }
    scored.sort((a, b) => b.score - a.score);
    for (const { p } of scored) {
      const savedGrid = this.grid.slice();
      const savedRow = this.rowMsg.slice();
      const savedCol = this.colMsg.slice();
      const savedBpCalls = this.bpCalls;
      const lineVals = new Int8Array(bestLen).fill(0);
      for (let j = 0; j < bestBlocks.length; j++) {
        for (let t = p[j]; t < p[j] + bestBlocks[j]; t++) lineVals[t] = 1;
      }
      if (bestIsRow) {
        for (let x = 0; x < this.W; x++) this.grid[bestIdx * this.W + x] = lineVals[x];
      } else {
        for (let y = 0; y < this.H; y++) this.grid[y * this.W + bestIdx] = lineVals[y];
      }
      if (this.search()) return true;
      this.grid.set(savedGrid);
      this.rowMsg.set(savedRow);
      this.colMsg.set(savedCol);
      this.bpCalls = savedBpCalls;
      if (this.aborted) return false;
    }
    return false;
  }

  solve(cap1: number, cap2: number): boolean {
    if (!this.propagate()) return false;
    if (this.isSolved()) return true;
    // Attempt 1: warm-started BP.
    this.bpFresh = false;
    this.nodeCap = cap1;
    this.nodes = 0;
    this.aborted = false;
    this.bpCalls = 0;
    if (this.search()) return true;
    // Attempt 2: fresh BP at every node (different beliefs, different
    // search order). Only runs when attempt 1 did not solve.
    this.grid.fill(-1);
    this.rowMsg.fill(0);
    this.colMsg.fill(0);
    this.bpFresh = true;
    this.nodeCap = cap2;
    this.nodes = 0;
    this.aborted = false;
    this.bpCalls = 0;
    if (!this.propagate()) return false;
    if (this.isSolved()) return true;
    return this.search();
  }

  fallbackFill(): void {
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === -1) this.grid[i] = this.belief[i] >= 0.5 ? 1 : 0;
    }
  }

  toText(): string {
    const lines: string[] = [];
    for (let y = 0; y < this.H; y++) {
      let s = '';
      for (let x = 0; x < this.W; x++) s += this.grid[y * this.W + x] === 1 ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

// ---------------------------------------------------------------------------
// Main: solve the whole set
// ---------------------------------------------------------------------------

function main(): void {
  const ids: string[] = [];
  for (const name of readdirSync(INPUT_DIR).sort()) {
    if (/^i\d{3}$/.test(name)) ids.push(name);
  }
  const puzzles: Puzzle[] = ids.map((id) => parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')));
  puzzles.sort((a, b) => a.W * a.H - b.W * b.H || (a.id < b.id ? -1 : 1));
  for (const p of puzzles) {
    const area = p.W * p.H;
    const cap1 = area > 3000 ? 200 : area > 1500 ? 300 : 400;
    const cap2 = area > 3000 ? 250 : area > 1500 ? 300 : 400;
    const solver = new Solver(p, cap1);
    const solved = solver.solve(cap1, cap2);
    if (!solved) solver.fallbackFill();
    const outDir = join(OUTPUT_DIR, p.id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), solver.toText());
  }
}

main();

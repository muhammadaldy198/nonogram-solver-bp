// Nonogram solver: exact line DP propagation + probing + bounded DFS.
// Deterministic: budgets are work counters, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Line solver: cells Int8Array (-1 unknown, 0 empty, 1 filled), clue block lengths.
// Returns null on contradiction, else Int8Array of forced values (-1 = still free).
function solveLine(cells, clue) {
  const n = cells.length, K = clue.length;
  const ff = new Int32Array(n + 1), fe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    ff[i + 1] = ff[i] + (cells[i] === 1 ? 1 : 0);
    fe[i + 1] = fe[i] + (cells[i] === 0 ? 1 : 0);
  }
  const noFilled = (a, b) => ff[b] - ff[a] === 0;
  const noEmpty = (a, b) => fe[b] - fe[a] === 0;
  // F[k][i]: first k blocks placed within cells [0,i), rest empty.
  const F = [];
  for (let k = 0; k <= K; k++) F.push(new Uint8Array(n + 1));
  for (let i = 0; i <= n; i++) F[0][i] = noFilled(0, i) ? 1 : 0;
  for (let k = 1; k <= K; k++) {
    const len = clue[k - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && F[k][i - 1] && cells[i - 1] !== 1) v = 1;
      const s = i - len;
      if (!v && s >= 0 && noEmpty(s, i)) {
        if (s === 0) v = k === 1 ? 1 : 0;
        else if (cells[s - 1] !== 1 && F[k - 1][s - 1]) v = 1;
      }
      F[k][i] = v;
    }
  }
  if (!F[K][n]) return null;
  // B[k][i]: blocks k..K-1 (0-based k) placed within cells [i,n), rest empty.
  const B = [];
  for (let k = 0; k <= K; k++) B.push(new Uint8Array(n + 1));
  for (let i = 0; i <= n; i++) B[K][i] = noFilled(i, n) ? 1 : 0;
  for (let k = K - 1; k >= 0; k--) {
    const len = clue[k];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && B[k][i + 1] && cells[i] !== 1) v = 1;
      const e = i + len;
      if (!v && e <= n && noEmpty(i, e)) {
        if (e === n) v = k === K - 1 ? 1 : 0;
        else if (cells[e] !== 1 && B[k + 1][e + 1]) v = 1;
      }
      B[k][i] = v;
    }
  }
  const canFill = new Uint8Array(n), canEmpty = new Uint8Array(n);
  for (let k = 0; k < K; k++) {
    const len = clue[k];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const leftOk = s === 0 ? k === 0 : (cells[s - 1] !== 1 && F[k][s - 1]);
      const rightOk = e === n ? k === K - 1 : (cells[e] !== 1 && B[k + 1][e + 1]);
      if (leftOk && rightOk) for (let j = s; j < e; j++) canFill[j] = 1;
    }
  }
  for (let j = 0; j < n; j++) {
    if (cells[j] === 1) continue;
    for (let k = 0; k <= K; k++) if (F[k][j] && B[k][j + 1]) { canEmpty[j] = 1; break; }
  }
  const out = new Int8Array(n);
  for (let j = 0; j < n; j++) {
    if (canFill[j] && !canEmpty[j]) out[j] = 1;
    else if (canEmpty[j] && !canFill[j]) out[j] = 0;
    else if (!canFill[j] && !canEmpty[j]) return null;
    else out[j] = -1;
  }
  return out;
}

// Fill probability per cell from placement counting (log-domain DP).
function lineMarginal(cells, clue, prior) {
  const n = cells.length, K = clue.length, NEG = -1e100;
  const ff = new Int32Array(n + 1), fe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    ff[i + 1] = ff[i] + (cells[i] === 1 ? 1 : 0);
    fe[i + 1] = fe[i] + (cells[i] === 0 ? 1 : 0);
  }
  const pw = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pw[i + 1] = pw[i] + (prior ? prior[i] : 0);
  const ladd = (a, b) => a === NEG ? b : b === NEG ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
  const F = lineMarginal.F, B = lineMarginal.B;
  for (let k = 0; k <= K; k++) { F[k].fill(NEG); B[k].fill(NEG); }
  for (let i = 0; i <= n; i++) F[0][i] = ff[i] === 0 ? 0 : NEG;
  for (let k = 1; k <= K; k++) {
    const len = clue[k - 1];
    for (let i = 0; i <= n; i++) {
      let v = NEG;
      if (i > 0 && cells[i - 1] !== 1) v = ladd(v, F[k][i - 1]);
      const st = i - len;
      if (st >= 0 && fe[i] - fe[st] === 0) {
        const wsum = pw[i] - pw[st];
        if (st === 0) { if (k === 1) v = ladd(v, wsum); }
        else if (cells[st - 1] !== 1) v = ladd(v, F[k - 1][st - 1] + wsum);
      }
      F[k][i] = v;
    }
  }
  const total = F[K][n];
  if (total === NEG) return null;
  for (let i = 0; i <= n; i++) B[K][i] = ff[n] - ff[i] === 0 ? 0 : NEG;
  for (let k = K - 1; k >= 0; k--) {
    const len = clue[k];
    for (let i = n; i >= 0; i--) {
      let v = NEG;
      if (i < n && cells[i] !== 1) v = ladd(v, B[k][i + 1]);
      const e = i + len;
      if (e <= n && fe[e] - fe[i] === 0) {
        const wsum = pw[e] - pw[i];
        if (e === n) { if (k === K - 1) v = ladd(v, wsum); }
        else if (cells[e] !== 1) v = ladd(v, B[k + 1][e + 1] + wsum);
      }
      B[k][i] = v;
    }
  }
  const prob = new Float64Array(n);
  for (let k = 0; k < K; k++) {
    const len = clue[k];
    for (let st = 0; st + len <= n; st++) {
      const e = st + len;
      if (fe[e] - fe[st] !== 0) continue;
      const wsum = pw[e] - pw[st];
      const left = st === 0 ? (k === 0 ? wsum : NEG) : (cells[st - 1] !== 1 ? F[k][st - 1] + wsum : NEG);
      const right = e === n ? (k === K - 1 ? 0 : NEG) : (cells[e] !== 1 ? B[k + 1][e + 1] : NEG);
      if (left === NEG || right === NEG) continue;
      const wgt = Math.exp(left + right - total);
      for (let j = st; j < e; j++) prob[j] += wgt;
    }
  }
  return prob;
}

lineMarginal.F = Array.from({ length: 64 }, () => new Float64Array(128));
lineMarginal.B = Array.from({ length: 64 }, () => new Float64Array(128));

class Puzzle {
  constructor(w, h, rowClues, colClues) {
    this.w = w; this.h = h; this.rowClues = rowClues; this.colClues = colClues;
  }
  // Propagate in place; dirty rows/cols as Sets of indices. Returns false on contradiction.
  propagate(g, dirtyRows, dirtyCols) {
    const { w, h } = this;
    const line = new Int8Array(Math.max(w, h));
    while (dirtyRows.size || dirtyCols.size) {
      while (dirtyRows.size) {
        const r = dirtyRows.values().next().value; dirtyRows.delete(r);
        for (let c = 0; c < w; c++) line[c] = g[r * w + c];
        const res = solveLine(line.subarray(0, w), this.rowClues[r]);
        if (!res) return false;
        for (let c = 0; c < w; c++) if (res[c] !== -1 && g[r * w + c] === -1) {
          g[r * w + c] = res[c]; dirtyCols.add(c);
        }
      }
      while (dirtyCols.size) {
        const c = dirtyCols.values().next().value; dirtyCols.delete(c);
        for (let r = 0; r < h; r++) line[r] = g[r * w + c];
        const res = solveLine(line.subarray(0, h), this.colClues[c]);
        if (!res) return false;
        for (let r = 0; r < h; r++) if (res[r] !== -1 && g[r * w + c] === -1) {
          g[r * w + c] = res[r]; dirtyRows.add(r);
        }
      }
    }
    return true;
  }
  allDirty() {
    return [new Set(Array.from({ length: this.h }, (_, i) => i)),
            new Set(Array.from({ length: this.w }, (_, i) => i))];
  }
  unknowns(g) { let u = 0; for (const v of g) if (v === -1) u++; return u; }
  // Probe unknown cells: assign each value, propagate, merge agreements / fix contradictions.
  probe(g, budget) {
    let changed = true, rounds = 0;
    while (changed && rounds < 3 && budget.probes > 0) {
      changed = false; rounds++;
      const cand = [];
      for (let i = 0; i < g.length; i++) if (g[i] === -1) cand.push(i);
      // Prefer cells in lines with few unknowns (most constrained first).
      const rowU = new Int32Array(this.h), colU = new Int32Array(this.w);
      for (const i of cand) { rowU[(i / this.w) | 0]++; colU[i % this.w]++; }
      cand.sort((a, b) => (rowU[(a / this.w) | 0] + colU[a % this.w]) -
                           (rowU[(b / this.w) | 0] + colU[b % this.w]) || a - b);
      for (const i of cand) {
        if (budget.probes <= 0) break;
        if (g[i] !== -1) continue;
        budget.probes--;
        const r = (i / this.w) | 0, c = i % this.w;
        const results = [];
        for (const v of [1, 0]) {
          const copy = Int8Array.from(g); copy[i] = v;
          const ok = this.propagate(copy, new Set([r]), new Set([c]));
          results.push(ok ? copy : null);
        }
        if (!results[0] && !results[1]) return false;
        if (!results[0] || !results[1]) {
          const keep = results[0] || results[1];
          for (let j = 0; j < g.length; j++) if (g[j] === -1 && keep[j] !== -1) { g[j] = keep[j]; changed = true; }
          continue;
        }
        for (let j = 0; j < g.length; j++) {
          if (g[j] === -1 && results[0][j] !== -1 && results[0][j] === results[1][j]) {
            g[j] = results[0][j]; changed = true;
          }
        }
      }
      if (changed) {
        const [dr, dc] = this.allDirty();
        if (!this.propagate(g, dr, dc)) return false;
      }
    }
    return true;
  }

  decimate(g, rounds = 6, batchDiv = 25, thr = 1.8) {
    const line = new Int8Array(Math.max(this.w, this.h));
    const prior = new Float64Array(Math.max(this.w, this.h));
    const rMsg = new Float64Array(g.length), cMsg = new Float64Array(g.length);
    const clamp = (x) => Math.max(-9, Math.min(9, x));
    for (let iter = 0; iter < 120; iter++) {
      const [dr, dc] = this.allDirty();
      if (!this.propagate(g, dr, dc)) return false;
      const unknown = this.unknowns(g);
      if (unknown === 0) return true;
      for (let round = 0; round < rounds; round++) {
        for (let r = 0; r < this.h; r++) {
          for (let c = 0; c < this.w; c++) { line[c] = g[r * this.w + c]; prior[c] = cMsg[r * this.w + c]; }
          const p = lineMarginal(line.subarray(0, this.w), this.rowClues[r], prior);
          if (!p) return false;
          for (let c = 0; c < this.w; c++) {
            if (g[r * this.w + c] !== -1) continue;
            const post = Math.log(Math.max(1e-12, Math.min(1 - 1e-12, p[c])) / Math.max(1e-12, 1 - Math.min(1 - 1e-12, p[c])));
            const msg = clamp(post - prior[c]);
            rMsg[r * this.w + c] = clamp(0.5 * rMsg[r * this.w + c] + 0.5 * msg);
          }
        }
        for (let c = 0; c < this.w; c++) {
          for (let r = 0; r < this.h; r++) { line[r] = g[r * this.w + c]; prior[r] = rMsg[r * this.w + c]; }
          const p = lineMarginal(line.subarray(0, this.h), this.colClues[c], prior);
          if (!p) return false;
          for (let r = 0; r < this.h; r++) {
            if (g[r * this.w + c] !== -1) continue;
            const post = Math.log(Math.max(1e-12, Math.min(1 - 1e-12, p[r])) / Math.max(1e-12, 1 - Math.min(1 - 1e-12, p[r])));
            const msg = clamp(post - prior[r]);
            cMsg[r * this.w + c] = clamp(0.5 * cMsg[r * this.w + c] + 0.5 * msg);
          }
        }
      }
      const cand = [];
      for (let i = 0; i < g.length; i++) if (g[i] === -1) cand.push(i);
      cand.sort((a, b) => Math.abs(rMsg[b] + cMsg[b]) - Math.abs(rMsg[a] + cMsg[a]) || a - b);
      const batch = Math.max(1, Math.ceil(unknown / batchDiv));
      let fixed = 0;
      for (const i of cand) {
        if (fixed >= batch) break;
        if (Math.abs(rMsg[i] + cMsg[i]) < thr && fixed > 0) break;
        g[i] = rMsg[i] + cMsg[i] >= 0 ? 1 : 0; fixed++;
      }
      if (!fixed) { const i = cand[0]; g[i] = rMsg[i] + cMsg[i] >= 0 ? 1 : 0; }
    }
    return this.unknowns(g) === 0;
  }
  search(g, budget) {
    if (budget.nodes-- <= 0) return null;
    const [dr, dc] = this.allDirty();
    if (!this.propagate(g, dr, dc)) return null;
    if (!this.probe(g, budget)) return null;
    if (this.unknowns(g) === 0) return g;
    // Branch on unknown cell in most-constrained line; try value matching line density.
    const rowU = new Int32Array(this.h), colU = new Int32Array(this.w);
    const rowF = new Int32Array(this.h), colF = new Int32Array(this.w);
    for (let i = 0; i < g.length; i++) {
      const r = (i / this.w) | 0, c = i % this.w;
      if (g[i] === -1) { rowU[r]++; colU[c]++; }
      else if (g[i] === 1) { rowF[r]++; colF[c]++; }
    }
    let best = -1, bestScore = 1e9;
    for (let i = 0; i < g.length; i++) if (g[i] === -1) {
      const s = rowU[(i / this.w) | 0] + colU[i % this.w];
      if (s < bestScore) { bestScore = s; best = i; }
    }
    const r = (best / this.w) | 0, c = best % this.w;
    const rowNeed = this.rowClues[r].reduce((a, b) => a + b, 0) - rowF[r];
    const colNeed = this.colClues[c].reduce((a, b) => a + b, 0) - colF[c];
    const pFill = (rowNeed / Math.max(1, rowU[r]) + colNeed / Math.max(1, colU[c])) / 2;
    const order = pFill >= 0.5 ? [1, 0] : [0, 1];
    for (const v of order) {
      const copy = Int8Array.from(g); copy[best] = v;
      const got = this.search(copy, budget);
      if (got) return got;
      if (budget.nodes <= 0) return null;
    }
    return null;
  }
  solve() {
    const g = new Int8Array(this.w * this.h).fill(-1);
    const area = this.w * this.h;
    const budget = { nodes: area > 2500 ? 25 : 800, probes: area > 2500 ? 60 : 400 };
    let got = null;
    for (const [rounds, batchDiv, thr] of [[8, 40, 2.2]]) {
      const dg = Int8Array.from(g);
      if (this.decimate(dg, rounds, batchDiv, thr) && this.unknowns(dg) === 0) { got = dg; break; }
    }
    if (!got) got = this.search(g, budget);
    const final = got || g;
    const rows = [];
    for (let r = 0; r < this.h; r++) {
      let s = '';
      for (let c = 0; c < this.w; c++) s += final[r * this.w + c] === 1 ? '#' : '.';
      rows.push(s);
    }
    return rows.join('\n') + '\n';
  }
}

for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const parse = (s) => { const a = s.trim().split(/\s+/).map(Number); return a.length === 1 && a[0] === 0 ? [] : a; };
  const rowClues = lines.slice(1, 1 + h).map(parse);
  const colClues = lines.slice(1 + h, 1 + h + w).map(parse);
  const out = new Puzzle(w, h, rowClues, colClues).solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out);
}

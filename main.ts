// Nonogram solver: exact line DP propagation, BP decimation, min-conflicts repair, probing + bounded DFS.
// Second decimation pass uses a smaller batch; its grid seeds the repair search.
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

// Fill probability per cell: forward-backward over clue automaton.
const autoCache = new WeakMap();
function automaton(clue) {
  let a = autoCache.get(clue);
  if (a) return a;
  const K = clue.length;
  // states: A_k = k (0..K); C_k = K+1+k; B states after that
  const trans = [];
  const add = () => { trans.push([]); return trans.length - 1; };
  for (let k = 0; k <= K; k++) add();
  for (let k = 0; k < K; k++) add();
  const bId = clue.map((len) => {
    const ids = [];
    for (let t = 1; t < len; t++) ids.push(add());
    return ids;
  });
  for (let k = 0; k < K; k++) {
    trans[k].push([k, 0]); // A_k empty stays
    const len = clue[k];
    trans[k].push([len === 1 ? K + 1 + k : bId[k][0], 1]);
    trans[K + 1 + k].push([k + 1, 0]); // C_k empty separator
    for (let t = 1; t < len; t++) {
      trans[bId[k][t - 1]].push([t + 1 === len ? K + 1 + k : bId[k][t], 1]);
    }
  }
  trans[K].push([K, 0]);
  const tStart = new Int32Array(trans.length + 1);
  let tn = 0;
  for (let i = 0; i < trans.length; i++) { tStart[i] = tn; tn += trans[i].length; }
  tStart[trans.length] = tn;
  const tNext = new Int32Array(tn), tFill = new Uint8Array(tn);
  for (let i = 0; i < trans.length; i++) trans[i].forEach(([ns, f], j) => { tNext[tStart[i] + j] = ns; tFill[tStart[i] + j] = f; });
  a = { tStart, tNext, tFill, S: trans.length, accept: [K, ...(K ? [K + K] : [])] };
  autoCache.set(clue, a);
  return a;
}
const probBuf = new Float64Array(128);
const alphaBuf = new Float64Array(129 * 160);
const betaBuf = new Float64Array(129 * 160);
function lineMarginal(cells, clue, prior) {
  const n = cells.length;
  const { tStart, tNext, tFill, S, accept } = automaton(clue);
  const A = alphaBuf, B = betaBuf;
  for (let s = 0; s < S; s++) A[s] = 0;
  A[0] = 1;
  for (let i = 0; i < n; i++) {
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) A[nxt + s] = 0;
    const wf = Math.exp(prior ? prior[i] : 0);
    const cell = cells[i];
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const v = A[cur + s];
      if (!v) continue;
      for (let ti = tStart[s]; ti < tStart[s + 1]; ti++) {
        const fill = tFill[ti];
        if (fill ? cell === 0 : cell === 1) continue;
        const add = v * (fill ? wf : 1);
        A[nxt + tNext[ti]] += add; sum += add;
      }
    }
    if (!sum) return null;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) A[nxt + s] *= inv;
  }
  const last = n * S;
  for (let s = 0; s < S; s++) B[last + s] = 0;
  for (const s of accept) B[last + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cur = i * S, nxt = (i + 1) * S;
    const wf = Math.exp(prior ? prior[i] : 0);
    const cell = cells[i];
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      for (let ti = tStart[s]; ti < tStart[s + 1]; ti++) {
        const fill = tFill[ti];
        if (fill ? cell === 0 : cell === 1) continue;
        v += (fill ? wf : 1) * B[nxt + tNext[ti]];
      }
      B[cur + s] = v; sum += v;
    }
    if (!sum) return null;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) B[cur + s] *= inv;
  }
  const prob = probBuf;
  for (let i = 0; i < n; i++) {
    const cur = i * S, nxt = (i + 1) * S;
    const wf = Math.exp(prior ? prior[i] : 0);
    const cell = cells[i];
    let sf = 0, se = 0;
    for (let s = 0; s < S; s++) {
      const v = A[cur + s];
      if (!v) continue;
      for (let ti = tStart[s]; ti < tStart[s + 1]; ti++) {
        const fill = tFill[ti];
        if (fill ? cell === 0 : cell === 1) continue;
        if (fill) sf += v * wf * B[nxt + tNext[ti]]; else se += v * B[nxt + tNext[ti]];
      }
    }
    if (sf + se === 0) return null;
    prob[i] = sf / (sf + se);
  }
  return prob;
}

const lineForced = {};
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

  decimate(g, rounds, batchDiv, thr) {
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
      this.lastLogit = Float64Array.from(rMsg.map((v, i) => v + cMsg[i]));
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

  // Min flips to satisfy clue, and per-cell forced costs out0/out1.
  lineForced(cells, clue, out0, out1) {
    const n = cells.length, K = clue.length, INF = 1e9;
    const F = lineForced.F, B = lineForced.B, pref = lineForced.pref;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + cells[i];
    for (let i = 0; i <= n; i++) F[0][i] = pref[i];
    for (let k = 1; k <= K; k++) {
      const L = clue[k - 1];
      for (let i = 0; i <= n; i++) {
        let best = INF;
        if (i > 0) best = Math.min(best, F[k][i - 1] + cells[i - 1]);
        const st = i - L;
        if (st >= 0) {
          const block = L - (pref[i] - pref[st]);
          if (st === 0) { if (k === 1) best = Math.min(best, block); }
          else best = Math.min(best, F[k - 1][st - 1] + cells[st - 1] + block);
        }
        F[k][i] = best;
      }
    }
    for (let i = 0; i <= n; i++) B[K][i] = pref[n] - pref[i];
    for (let k = K - 1; k >= 0; k--) {
      const L = clue[k];
      for (let i = n; i >= 0; i--) {
        let best = INF;
        if (i < n) best = Math.min(best, B[k][i + 1] + cells[i]);
        const e = i + L;
        if (e <= n) {
          const block = L - (pref[e] - pref[i]);
          if (e === n) { if (k === K - 1) best = Math.min(best, block); }
          else best = Math.min(best, block + cells[e] + B[k + 1][e + 1]);
        }
        B[k][i] = best;
      }
    }
    for (let j = 0; j < n; j++) {
      let m = INF;
      for (let k = 0; k <= K; k++) m = Math.min(m, F[k][j] + B[k][j + 1]);
      out0[j] = m + cells[j];
      out1[j] = INF;
    }
    for (let k = 0; k < K; k++) {
      const L = clue[k];
      for (let st = 0; st + L <= n; st++) {
        const e = st + L;
        const left = st === 0 ? (k === 0 ? 0 : INF) : F[k][st - 1] + cells[st - 1];
        const right = e === n ? (k === K - 1 ? 0 : INF) : cells[e] + B[k + 1][e + 1];
        const cost = left + (L - (pref[e] - pref[st])) + right;
        for (let j = st; j < e; j++) if (cost < out1[j]) out1[j] = cost;
      }
    }
    return F[K][n];
  }
  repair(g0, maxSteps, seed) {
    const { w, h } = this;
    const g = new Int8Array(g0.length);
    for (let i = 0; i < g.length; i++) g[i] = g0[i] !== -1 ? g0[i] : (this.lastLogit && this.lastLogit[i] >= 0 ? 1 : 0);
    const rowF0 = new Int32Array(g.length), rowF1 = new Int32Array(g.length);
    const colF0 = new Int32Array(g.length), colF1 = new Int32Array(g.length);
    const rowCost = new Int32Array(h), colCost = new Int32Array(w);
    const line = new Int8Array(Math.max(w, h));
    const tmp0 = new Int32Array(Math.max(w, h)), tmp1 = new Int32Array(Math.max(w, h));
    const calcRow = (r) => {
      for (let c = 0; c < w; c++) line[c] = g[r * w + c];
      rowCost[r] = this.lineForced(line.subarray(0, w), this.rowClues[r], tmp0, tmp1);
      for (let c = 0; c < w; c++) { rowF0[r * w + c] = tmp0[c]; rowF1[r * w + c] = tmp1[c]; }
    };
    const calcCol = (c) => {
      for (let r = 0; r < h; r++) line[r] = g[r * w + c];
      colCost[c] = this.lineForced(line.subarray(0, h), this.colClues[c], tmp0, tmp1);
      for (let r = 0; r < h; r++) { colF0[r * w + c] = tmp0[r]; colF1[r * w + c] = tmp1[r]; }
    };
    let total = 0;
    for (let r = 0; r < h; r++) { calcRow(r); total += rowCost[r]; }
    for (let c = 0; c < w; c++) { calcCol(c); total += colCost[c]; }
    let sd = seed >>> 0;
    const rnd = () => { sd = (sd * 1664525 + 1013904223) >>> 0; return sd / 4294967296; };
    const tabu = new Int32Array(g.length).fill(-1);
    let bestTotal = total, best = Int8Array.from(g), sinceImprove = 0;
    const flip = (i) => {
      const r = (i / w) | 0, c = i % w;
      total -= rowCost[r] + colCost[c];
      g[i] ^= 1;
      calcRow(r); calcCol(c);
      total += rowCost[r] + colCost[c];
    };
    for (let step = 0; step < maxSteps && total > 0; step++) {
      let pick = -1, isRow = true, seen = 0;
      for (let r = 0; r < h; r++) if (rowCost[r] > 0) { seen++; if (rnd() < 1 / seen) { pick = r; isRow = true; } }
      for (let c = 0; c < w; c++) if (colCost[c] > 0) { seen++; if (rnd() < 1 / seen) { pick = c; isRow = false; } }
      if (pick < 0) break;
      const len = isRow ? w : h;
      let bestCell = -1, bestDelta = 1e9;
      for (let t = 0; t < len; t++) {
        const r = isRow ? pick : t, c = isRow ? t : pick, i = r * w + c;
        const nr = g[i] ? rowF0[i] : rowF1[i];
        const nc = g[i] ? colF0[i] : colF1[i];
        let delta = (nr - rowCost[r]) + (nc - colCost[c]);
        if (tabu[i] > step && total + delta > 0) delta += 2;
        if (delta < bestDelta || (delta === bestDelta && rnd() < 0.3)) { bestDelta = delta; bestCell = i; }
      }
      let i = bestCell;
      if (rnd() < 0.04) {
        const t = (rnd() * len) | 0;
        i = isRow ? pick * w + t : t * w + pick;
      }
      flip(i);
      tabu[i] = step + 12;
      if (total < bestTotal) { bestTotal = total; best = Int8Array.from(g); sinceImprove = 0; }
      else if (++sinceImprove > 3000) {
        g.set(best);
        total = 0;
        for (let r = 0; r < h; r++) { calcRow(r); total += rowCost[r]; }
        for (let c = 0; c < w; c++) { calcCol(c); total += colCost[c]; }
        sinceImprove = 0;
        for (let k = 0; k < 10; k++) flip((rnd() * g.length) | 0);
      }
    }
    return total === 0 ? g : null;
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
    const budget = { nodes: area > 2500 ? 5 : 800, probes: area > 2500 ? 20 : 400 };
    let got = null;
    const repairSteps = Math.min(area > 2500 ? 50000 : 30000, repairBudget.left);
    const dg1 = Int8Array.from(g);
    if (this.decimate(dg1, 2, 40, 2.2) && this.unknowns(dg1) === 0) got = dg1;
    if (!got) {
      const dg2 = Int8Array.from(g);
      if (this.decimate(dg2, 2, 120, 2.2) && this.unknowns(dg2) === 0) got = dg2;
      else { got = this.repair(dg2, repairSteps, 12345); repairBudget.left -= repairSteps; }
    }
    if (!got && repairBudget.left > 0) { const st = Math.min(repairSteps, repairBudget.left); got = this.repair(dg1, st, 67890); repairBudget.left -= st; }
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

lineForced.pref = new Int32Array(129);
lineForced.F = Array.from({ length: 64 }, () => new Int32Array(129));
lineForced.B = Array.from({ length: 64 }, () => new Int32Array(129));
const repairBudget = { left: 95000 };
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

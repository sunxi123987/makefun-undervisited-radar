// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot (/input/<id>.in, or --input <file>) and writes
// {"ranked": [...]} to /output/<id>.out (or --output <file>).
// A logistic model over per-game growth/quality features, fitted on the
// kit's 12 practice snapshots, scores every eligible game (< 25,000 visits)
// by its probability of passing 100,000 visits within 30 days.
// Picks are the games above a probability floor, at most 10, likeliest
// first; a week whose platform drift says nothing is breaking out gets an
// empty list. Pure arithmetic: two runs write identical bytes.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

/** --name <value> out of the arguments, or the fallback. */
function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? fallback : eq.slice(name.length + 3);
}

/** Least-squares slope of ys against xs (xs need not be consecutive). */
function slope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i]! - mx) * (ys[i]! - my);
    den += (xs[i]! - mx) * (xs[i]! - mx);
  }
  return den === 0 ? 0 : num / den;
}

/** Replace an isolated one-day spike (>3x the median of the other days) by that median. */
function despike(d: number[]): number[] {
  const out = d.slice();
  for (let i = 0; i < out.length; i++) {
    const others = out.filter((_, j) => j !== i).sort((a, b) => a - b);
    const med = others[Math.floor(others.length / 2)] ?? 0;
    if (med > 0 && out[i]! > 3 * med && out[i]! > 200) out[i] = med;
  }
  return out;
}

const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
const log1 = (v: number): number => Math.log(Math.max(1, v));

// --- fitted model (logistic regression on the kit's 12 practice snapshots) ---
// Feature order: logL, r_all, r_late, r_early, accel, logm7, logfav, sess,
// logdays, isNew, loglast, ratio7, peakShare, resid, npts, td, ed,
// r*td, logL*td, new*fav, new*sess, new*loglast.
const MU: number[] = [4.557864, 0.004146, 0.003158, 0.003674, -0.000516, 4.432911, -3.113448, 13.89871, 3.572775, 0.165161, 4.554621, 47.0594, 1.667616, 0.189777, 11.931613, 0.02595, 0.008036, 0.006206, 1.168439, -0.515829, 2.207312, 0.95953];
const SD: number[] = [1.503831, 0.088669, 0.094142, 0.101005, 0.06945, 1.437778, 0.598204, 7.748136, 1.581743, 0.371326, 1.504295, 171.098936, 0.996787, 0.098009, 4.02776, 0.021986, 0.018643, 0.030935, 1.09902, 1.186214, 5.884134, 2.196842];
const W: number[] = [-4.961149, 0.389408, 0.578135, -0.318, -0.047508, -0.361965, 0.405143, 0.582234, 0.125516, -0.040584, -0.050417, 0.518212, -0.116646, 0.413892, 0.021065, 0.352367, 0.124937, 0.030496, 0.213862, 0.384789, 0.141729, 0.09029, 0.073288]; // W[0] is the bias

function features(g: Game, td: number, ed: number): number[] {
  const ds = despike(g.daily_visits);
  const pts: [number, number][] = [];
  for (let i = 0; i < ds.length; i++) if (ds[i]! > 0) pts.push([i, Math.log(ds[i]!)]);
  let L = 0;
  let rAll = 0;
  let rLate = 0;
  let rEarly = 0;
  let resid = 0.5;
  if (pts.length > 0) {
    const nz = pts.map(([i]) => ds[i]!);
    const last3 = nz.slice(-3).sort((a, b) => a - b);
    L = last3[Math.floor(last3.length / 2)]!;
    const xs = pts.map(([i]) => i);
    const ys = pts.map(([, y]) => y);
    rAll = slope(xs, ys);
    const late = pts.filter(([i]) => i >= 7);
    const early = pts.filter(([i]) => i < 7);
    rLate = late.length >= 2 ? slope(late.map(([i]) => i), late.map(([, y]) => y)) : rAll;
    rEarly = early.length >= 2 ? slope(early.map(([i]) => i), early.map(([, y]) => y)) : rAll;
    if (pts.length > 2) {
      const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
      const my = ys.reduce((a, b) => a + b, 0) / ys.length;
      let s = 0;
      for (let k = 0; k < xs.length; k++) {
        const p = my + rAll * (xs[k]! - mx);
        s += (ys[k]! - p) * (ys[k]! - p);
      }
      resid = Math.sqrt(s / ys.length);
    }
  }
  const m7 = ds.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const mprev = ds.slice(0, Math.max(0, ds.length - 7)).reduce((a, b) => a + b, 0) / Math.max(1, ds.length - 7);
  const fav = g.favorites / Math.max(1, g.visits);
  const sess = g.avg_session_min;
  const days = g.days_since_release;
  const isNew = days <= 7 ? 1 : 0;
  const peak = ds.length ? Math.max(...ds.slice(-7)) : 0;
  const logL = log1(L);
  return [
    logL,
    rAll,
    rLate,
    rEarly,
    rLate - rEarly,
    log1(m7),
    Math.log(Math.max(0.005, fav)),
    sess,
    Math.log(days),
    isNew,
    log1(ds.length ? ds[ds.length - 1]! : 0),
    m7 / Math.max(1, mprev),
    peak / Math.max(1, m7),
    resid,
    pts.length,
    td,
    ed,
    rAll * td * 10,
    logL * td * 10,
    isNew * Math.log(Math.max(0.005, fav)),
    isNew * sess,
    isNew * log1(ds.length ? ds[ds.length - 1]! : 0),
  ];
}

function probability(g: Game, td: number, ed: number): number {
  const f = features(g, td, ed);
  let z = W[0]!;
  for (let i = 0; i < f.length; i++) z += W[i + 1]! * ((f[i]! - MU[i]!) / SD[i]!);
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
  const inputArg = arg('input', positional[0] ?? process.env.MAKEFUN_INPUT_DIR ?? '/input');
  const outputArg = arg('output', positional[1] ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
  let inputFile = inputArg;
  let caseId = '';
  if (!inputFile.endsWith('.in') && !inputFile.endsWith('.json')) {
    const names = readdirSync(inputFile).filter((n) => n.endsWith('.in') || n.endsWith('.json')).sort();
    if (names.length === 0) {
      process.stderr.write(`undervisited radar: no snapshot in ${inputFile}\n`);
      process.exit(2);
    }
    inputFile = join(inputFile, names[0]!);
  }
  caseId = basename(inputFile).replace(/\.(in|json)$/, '');
  if (!existsSync(inputFile)) {
    process.stderr.write(`undervisited radar: no snapshot at ${inputFile}\n`);
    process.exit(2);
  }
  const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as { games: Game[] };
  const games = snap.games ?? [];

  // Week drift: log-slope of the platform's total daily visits, and of the
  // established (>= 25k) games' totals. A week where nothing breaks out
  // drifts flat-to-down while breakout weeks drift up. Use the series length
  // the snapshot actually carries (14 days; the brief's example has 7).
  const nDays = games.length ? Math.min(...games.map((g) => g.daily_visits.length)) : 0;
  const tot = new Array(nDays).fill(0);
  const est = new Array(nDays).fill(0);
  for (const g of games) {
    for (let i = 0; i < nDays; i++) {
      tot[i] += g.daily_visits[i]!;
      if (g.visits >= 25000) est[i] += g.daily_visits[i]!;
    }
  }
  const idx = tot.map((_, i) => i);
  const td = slope(idx, tot.map((v) => Math.log(Math.max(1, v))));
  const ed = slope(idx, est.map((v) => Math.log(Math.max(1, v))));

  const eligible = games.filter((g) => g.visits < 25000);
  const scored = eligible
    .map((g) => ({ id: g.id, p: probability(g, td, ed) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));

  let ranked: string[] = [];
  if (ed < -0.008 && td < 0.008) {
    // A week where nothing breaks out: the platform drifts flat-to-down.
    // Any pick scores 0 there; only the empty list scores.
    ranked = [];
  } else {
    ranked = scored.filter((s) => s.p >= 0.12).slice(0, 10).map((s) => s.id);
  }

  let outFile = outputArg;
  if (!outFile.endsWith('.out') && !outFile.endsWith('.json')) {
    mkdirSync(outFile, { recursive: true });
    outFile = join(outFile, `${caseId}.out`);
  } else {
    mkdirSync(dirname(outFile), { recursive: true });
  }
  writeFileSync(outFile, `${JSON.stringify({ ranked })}\n`);
}

main();

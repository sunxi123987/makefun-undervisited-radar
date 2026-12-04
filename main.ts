// Undervisited Radar — rank the next Roblox breakout.
//
// One snapshot in, a ranked list out: the eligible games (under 25,000
// visits) most likely to pass 100,000 visits within 30 days, likeliest
// first, at most ten. When the week's platform drift says nothing is
// breaking out, the answer is the empty list.
//
// The ranking is a logistic model over per-game growth and quality signals,
// fitted on the kit's twelve practice snapshots. Everything is plain
// arithmetic, so two runs write identical bytes.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

type GameRecord = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

/** Value of --flag <value> / --flag=<value>, or the fallback. */
function flagValue(flag: string, fallback: string): string {
  const argv = process.argv;
  const spaced = argv.indexOf(`--${flag}`);
  if (spaced >= 0 && spaced + 1 < argv.length) return argv[spaced + 1] as string;
  const joined = argv.find((a) => a.startsWith(`--${flag}=`));
  return joined === undefined ? fallback : joined.slice(flag.length + 3);
}

/** Ordinary-least-squares slope of ys on xs; 0 when the fit is undefined. */
function leastSquaresSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  let sx = 0;
  let sy = 0;
  for (let k = 0; k < n; k++) {
    sx += xs[k] as number;
    sy += ys[k] as number;
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let den = 0;
  for (let k = 0; k < n; k++) {
    const dx = (xs[k] as number) - mx;
    num += dx * ((ys[k] as number) - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

/**
 * One-day spikes (>3x the median of the other days, and >200) are replaced
 * by that median. Days are scanned left to right and each replacement feeds
 * into the medians of the days after it.
 */
function removeSpikes(series: number[]): number[] {
  const cleaned = series.slice();
  for (let day = 0; day < cleaned.length; day++) {
    const rest = cleaned.filter((_, j) => j !== day).sort((a, b) => a - b);
    const mid = rest[Math.floor(rest.length / 2)] ?? 0;
    const val = cleaned[day] as number;
    if (mid > 0 && val > 3 * mid && val > 200) cleaned[day] = mid;
  }
  return cleaned;
}

function clampNum(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function logAtLeastOne(v: number): number {
  return Math.log(Math.max(1, v));
}

// --- fitted model: logistic regression on the kit's 12 practice snapshots ---
// Feature order: logL, r_all, r_late, r_early, accel, logm7, logfav, sess,
// logdays, isNew, loglast, ratio7, peakShare, resid, npts, td, ed,
// r*td, logL*td, new*fav, new*sess, new*loglast.
const CENTERS: number[] = [4.557864, 0.004146, 0.003158, 0.003674, -0.000516, 4.432911, -3.113448, 13.89871, 3.572775, 0.165161, 4.554621, 47.0594, 1.667616, 0.189777, 11.931613, 0.02595, 0.008036, 0.006206, 1.168439, -0.515829, 2.207312, 0.95953];
const SCALES: number[] = [1.503831, 0.088669, 0.094142, 0.101005, 0.06945, 1.437778, 0.598204, 7.748136, 1.581743, 0.371326, 1.504295, 171.098936, 0.996787, 0.098009, 4.02776, 0.021986, 0.018643, 0.030935, 1.09902, 1.186214, 5.884134, 2.196842];
const WEIGHTS: number[] = [-4.961149, 0.389408, 0.578135, -0.318, -0.047508, -0.361965, 0.405143, 0.582234, 0.125516, -0.040584, -0.050417, 0.518212, -0.116646, 0.413892, 0.021065, 0.352367, 0.124937, 0.030496, 0.213862, 0.384789, 0.141729, 0.09029, 0.073288]; // WEIGHTS[0] is the bias

type GameSignals = {
  level: number;
  slopeAll: number;
  slopeLate: number;
  slopeEarly: number;
  residual: number;
  mean7: number;
  meanPrev: number;
  favShare: number;
  session: number;
  ageDays: number;
  fresh: number;
  lastDay: number;
  peak: number;
  nPositive: number;
};

/** Per-game growth/quality signals from the (despiked) daily series. */
function gameSignals(g: GameRecord): GameSignals {
  const series = removeSpikes(g.daily_visits);
  const points: Array<{ day: number; logVal: number }> = [];
  for (let i = 0; i < series.length; i++) {
    const v = series[i] as number;
    if (v > 0) points.push({ day: i, logVal: Math.log(v) });
  }
  let level = 0;
  let slopeAll = 0;
  let slopeLate = 0;
  let slopeEarly = 0;
  let residual = 0.5;
  if (points.length > 0) {
    const nonzero = points.map((p) => series[p.day] as number);
    const lastThree = nonzero.slice(-3).sort((a, b) => a - b);
    level = lastThree[Math.floor(lastThree.length / 2)] as number;
    const xs = points.map((p) => p.day);
    const ys = points.map((p) => p.logVal);
    slopeAll = leastSquaresSlope(xs, ys);
    const latePts = points.filter((p) => p.day >= 7);
    const earlyPts = points.filter((p) => p.day < 7);
    slopeLate =
      latePts.length >= 2
        ? leastSquaresSlope(
            latePts.map((p) => p.day),
            latePts.map((p) => p.logVal),
          )
        : slopeAll;
    slopeEarly =
      earlyPts.length >= 2
        ? leastSquaresSlope(
            earlyPts.map((p) => p.day),
            earlyPts.map((p) => p.logVal),
          )
        : slopeAll;
    if (points.length > 2) {
      let sx = 0;
      let sy = 0;
      for (const p of points) {
        sx += p.day;
        sy += p.logVal;
      }
      const mx = sx / points.length;
      const my = sy / points.length;
      let sq = 0;
      for (const p of points) {
        const pred = my + slopeAll * (p.day - mx);
        const diff = p.logVal - pred;
        sq += diff * diff;
      }
      residual = Math.sqrt(sq / points.length);
    }
  }
  const mean7 = series.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const head = series.slice(0, Math.max(0, series.length - 7));
  const meanPrev = head.reduce((a, b) => a + b, 0) / Math.max(1, series.length - 7);
  const lastDay = series.length ? (series[series.length - 1] as number) : 0;
  const peak = series.length ? Math.max(...series.slice(-7)) : 0;
  return {
    level,
    slopeAll,
    slopeLate,
    slopeEarly,
    residual,
    mean7,
    meanPrev,
    favShare: g.favorites / Math.max(1, g.visits),
    session: g.avg_session_min,
    ageDays: g.days_since_release,
    fresh: g.days_since_release <= 7 ? 1 : 0,
    lastDay,
    peak,
    nPositive: points.length,
  };
}

/** The 22 model features for one game, given the week's drift numbers. */
function featureVector(g: GameRecord, totalDrift: number, estDrift: number): number[] {
  const s = gameSignals(g);
  const logLevel = logAtLeastOne(s.level);
  return [
    logLevel,
    s.slopeAll,
    s.slopeLate,
    s.slopeEarly,
    s.slopeLate - s.slopeEarly,
    logAtLeastOne(s.mean7),
    Math.log(Math.max(0.005, s.favShare)),
    s.session,
    Math.log(s.ageDays),
    s.fresh,
    logAtLeastOne(s.lastDay),
    s.mean7 / Math.max(1, s.meanPrev),
    s.peak / Math.max(1, s.mean7),
    s.residual,
    s.nPositive,
    totalDrift,
    estDrift,
    s.slopeAll * totalDrift * 10,
    logLevel * totalDrift * 10,
    s.fresh * Math.log(Math.max(0.005, s.favShare)),
    s.fresh * s.session,
    s.fresh * logAtLeastOne(s.lastDay),
  ];
}

/** Fitted breakout probability for one game. */
function breakoutProbability(g: GameRecord, totalDrift: number, estDrift: number): number {
  const vec = featureVector(g, totalDrift, estDrift);
  let z = WEIGHTS[0] as number;
  for (let i = 0; i < vec.length; i++) {
    z += (WEIGHTS[i + 1] as number) * (((vec[i] as number) - (CENTERS[i] as number)) / (SCALES[i] as number));
  }
  z = clampNum(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
  const inputArg = flagValue('input', positional[0] ?? process.env.MAKEFUN_INPUT_DIR ?? '/input');
  const outputArg = flagValue('output', positional[1] ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
  let inputFile = inputArg;
  if (!inputFile.endsWith('.in') && !inputFile.endsWith('.json')) {
    const names = readdirSync(inputFile)
      .filter((n) => n.endsWith('.in') || n.endsWith('.json'))
      .sort();
    if (names.length === 0) {
      process.stderr.write(`undervisited radar: no snapshot in ${inputFile}\n`);
      process.exit(2);
    }
    inputFile = join(inputFile, names[0] as string);
  }
  const caseId = basename(inputFile).replace(/\.(in|json)$/, '');
  if (!existsSync(inputFile)) {
    process.stderr.write(`undervisited radar: no snapshot at ${inputFile}\n`);
    process.exit(2);
  }
  const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as { games: GameRecord[] };
  const games = snap.games ?? [];

  // Week drift: log-slope of the platform's total daily visits, and of the
  // established (>= 25k) games' totals. A week where nothing breaks out
  // drifts flat-to-down while breakout weeks drift up. Use the series length
  // the snapshot actually carries (14 days; the brief's example has 7).
  const dayCount = games.length ? Math.min(...games.map((g) => g.daily_visits.length)) : 0;
  const totals = new Array<number>(dayCount).fill(0);
  const established = new Array<number>(dayCount).fill(0);
  for (const g of games) {
    for (let d = 0; d < dayCount; d++) {
      totals[d] = (totals[d] as number) + (g.daily_visits[d] as number);
      if (g.visits >= 25000) established[d] = (established[d] as number) + (g.daily_visits[d] as number);
    }
  }
  const days = totals.map((_, i) => i);
  const totalDrift = leastSquaresSlope(
    days,
    totals.map((v) => Math.log(Math.max(1, v))),
  );
  const estDrift = leastSquaresSlope(
    days,
    established.map((v) => Math.log(Math.max(1, v))),
  );

  const eligible = games.filter((g) => g.visits < 25000);
  const scored = eligible
    .map((g) => ({ id: g.id, p: breakoutProbability(g, totalDrift, estDrift) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));

  let ranked: string[] = [];
  if (estDrift < -0.008 && totalDrift < 0.008) {
    // A week where nothing breaks out: the platform drifts flat-to-down.
    // Any pick scores 0 there; only the empty list scores.
    ranked = [];
  } else {
    ranked = scored
      .filter((s) => s.p >= 0.12)
      .slice(0, 10)
      .map((s) => s.id);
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

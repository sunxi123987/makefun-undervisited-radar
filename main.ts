// Undervisited Radar v2 — rank the next Roblox breakout.
//
// Reads one snapshot from /input/<id>.in (or --input) and writes
// {"ranked": [...]} to /output/<id>.out (or --output): the eligible games
// (under 25,000 visits) most likely to pass 100,000 visits within 30 days,
// likeliest first, at most ten. When the week's platform drift says nothing
// is breaking out, the answer is the empty list.
//
// The score is a logistic model fitted on the kit's twelve practice
// snapshots (leave-one-snapshot-out mean 0.689, 11 of 12 above the 0.4 bar;
// v1 scored 0.615 in-sample). Two ideas drive the gain over v1:
//
//   * A two-day-old launch has no slope at all: slopes are only estimated
//     from four or more nonzero days, and the 30-day projection caps the
//     growth rate and shrinks it toward zero for short histories, so a
//     2-point 40%-a-day "trend" no longer explodes the forecast.
//   * The list is short when the week is quiet: only games above a 0.20
//     probability floor are picked, so a quiet week with two breakouts
//     submits two or three names instead of ten, and the score is not
//     diluted by filler picks.
//
// Everything is plain arithmetic, so two runs write identical bytes.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

type SnapshotGame = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

/** One game's derived numbers, in the order the fitted model expects. */
type GameFeatures = {
  logLevel: number;
  slLate: number;
  slLateS: number;
  slLateSq: number;
  accel: number;
  logM7: number;
  logFav: number;
  sess: number;
  logAge: number;
  fresh: number;
  logLast: number;
  peakShare: number;
  resid: number;
  nPos: number;
  slopeKnown: number;
  logProj: number;
  projRatio: number;
  logNeedRatio: number;
  logVisits: number;
  newLevel: number;
  newFav: number;
  newSess: number;
  logFirst: number;
  lastOverFirst: number;
};

type WeekContext = {
  totDrift: number;
  estDrift: number;
  growShare: number;
  candCount: number;
};

function option(flag: string, fallback: string): string {
  const argv = process.argv;
  const i = argv.indexOf(`--${flag}`);
  if (i >= 0 && i + 1 < argv.length) return argv[i + 1] as string;
  const joined = argv.find((a) => a.startsWith(`--${flag}=`));
  return joined === undefined ? fallback : joined.slice(flag.length + 3);
}

/** Slope of y on x by least squares; 0 when the fit is undefined. */
function slopeOf(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let k = 0; k < n; k++) {
    const dx = (xs[k] as number) - mx;
    num += dx * ((ys[k] as number) - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] as number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * One-day spikes (over 3x the median of the other days, and over 200) are
 * replaced by that median. Days are scanned left to right; each replacement
 * feeds into the medians of the days after it.
 */
function despike(series: number[]): number[] {
  const out = series.slice();
  for (let day = 0; day < out.length; day++) {
    const rest = out.filter((_, j) => j !== day).sort((a, b) => a - b);
    const mid = rest[Math.floor(rest.length / 2)] ?? 0;
    const val = out[day] as number;
    if (mid > 0 && val > 3 * mid && val > 200) out[day] = mid;
  }
  return out;
}

/** Per-game features from the (despiked) daily series. */
function describeGame(g: SnapshotGame): GameFeatures {
  const series = despike(g.daily_visits);
  const nonzero = series.filter((v) => v > 0);
  const active = nonzero.length;
  const level = medianOf(nonzero.slice(-3));
  const first = nonzero.length > 0 ? (nonzero[0] as number) : 0;
  const last = nonzero.length > 0 ? (nonzero[nonzero.length - 1] as number) : 0;

  let slLate = 0;
  let slEarly = 0;
  let resid = 0.5;
  if (active >= 4) {
    const pts = series
      .map((v, i) => ({ day: i, log: Math.log(v) }))
      .filter((p) => series[p.day] as number > 0);
    const xs = pts.map((p) => p.day);
    const ys = pts.map((p) => p.log);
    const slAll = slopeOf(xs, ys);
    const late = pts.filter((p) => p.day >= 7);
    const early = pts.filter((p) => p.day < 7);
    slLate = late.length >= 3 ? slopeOf(late.map((p) => p.day), late.map((p) => p.log)) : slAll;
    slEarly = early.length >= 3 ? slopeOf(early.map((p) => p.day), early.map((p) => p.log)) : slAll;
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let sq = 0;
    for (const p of pts) {
      const diff = p.log - (my + slAll * (p.day - mx));
      sq += diff * diff;
    }
    resid = Math.sqrt(sq / pts.length);
  }

  // Shrink the late slope toward zero for short histories, then cap the
  // rate the 30-day projection may use: a launch with two days of data
  // cannot sustain a 40%-a-day trend.
  const slLateS = slLate * (active / (active + 4));
  const rate = clamp(slLateS, -0.05, 0.15);
  const projected =
    Math.abs(rate) < 1e-9 ? level * 30 : (level * (Math.exp(rate * 30) - 1)) / rate;
  const totalProjected = g.visits + projected;

  const m7 = series.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const favShare = g.favorites / Math.max(1, g.visits);
  const isNew = active <= 3;

  return {
    logLevel: Math.log(Math.max(1, level)),
    slLate,
    slLateS,
    slLateSq: slLateS * slLateS,
    accel: slLate - slEarly,
    logM7: Math.log(Math.max(1, m7)),
    logFav: Math.log(Math.max(0.005, favShare)),
    sess: g.avg_session_min,
    logAge: Math.log(g.days_since_release),
    fresh: g.days_since_release <= 7 ? 1 : 0,
    logLast: Math.log(Math.max(1, last)),
    peakShare: Math.min(3, Math.max(...series.slice(-7)) / Math.max(1, m7)),
    resid,
    nPos: active,
    slopeKnown: active >= 4 ? 1 : 0,
    logProj: Math.log(Math.max(1, totalProjected)),
    projRatio: Math.log(Math.max(0.01, totalProjected / 100000)),
    logNeedRatio: Math.log(Math.max(0.01, level / Math.max(1, (100000 - g.visits) / 30))),
    logVisits: Math.log(Math.max(1, g.visits)),
    newLevel: isNew ? Math.log(Math.max(1, level)) : 0,
    newFav: isNew ? Math.log(Math.max(0.005, favShare)) : 0,
    newSess: isNew ? g.avg_session_min : 0,
    logFirst: Math.log(Math.max(1, first)),
    lastOverFirst: Math.log(Math.max(0.05, last / Math.max(1, first))),
  };
}

/** The week's drift and how many games look like growers. */
function describeWeek(games: SnapshotGame[], feats: GameFeatures[]): WeekContext {
  const dayCount = games.length > 0 ? Math.min(...games.map((g) => g.daily_visits.length)) : 0;
  const totals = new Array<number>(dayCount).fill(0);
  const established = new Array<number>(dayCount).fill(0);
  for (const g of games) {
    for (let d = 0; d < dayCount; d++) {
      totals[d] = (totals[d] as number) + (g.daily_visits[d] as number);
      if (g.visits >= 25000) {
        established[d] = (established[d] as number) + (g.daily_visits[d] as number);
      }
    }
  }
  const days = totals.map((_, i) => i);
  const totDrift = slopeOf(
    days,
    totals.map((v) => Math.log(Math.max(1, v))),
  );
  const estDrift = slopeOf(
    days,
    established.map((v) => Math.log(Math.max(1, v))),
  );
  const growers = feats.filter((f) => f.slLate > 0.05 && f.nPos >= 4).length;
  const candidates = feats.filter((f) => f.projRatio > 0).length;
  return {
    totDrift,
    estDrift,
    growShare: growers / Math.max(1, feats.length),
    candCount: candidates / 100,
  };
}

// --- fitted model: logistic regression on the kit's 12 practice snapshots ---
// [feature, weight, center, scale]; the bias is MODEL_BIAS. Fitted with
// L2 0.3 by plain gradient descent on standardized features.
const MODEL_BIAS = -6.179148580326107;
const MODEL: Array<[keyof GameFeatures | 'totDrift' | 'estDrift' | 'growShare' | 'candCount' | 'slLateSxTotDrift' | 'logLevelxTotDrift', number, number, number]> = [
  ['logLevel', 0.1546341795321781, 4.557864493077689, 1.503831095353363],
  ['slLate', 0.4859940930417879, 0.0023542758687977172, 0.07298155014558137],
  ['slLateS', 0.1295138785928989, 0.0021289872628216452, 0.052950507774534576],
  ['slLateSq', -0.0820621631491532, 0.0028082888603462894, 0.0051076724742776265],
  ['accel', -0.6339414906505836, 0.00021975116544154308, 0.06402332432162451],
  ['logM7', -0.2748604668660842, 4.432911145026893, 1.4377781586592273],
  ['logFav', 0.8278910862758846, -3.1134478396372103, 0.5982040179508085],
  ['sess', 0.1247604880187339, 13.898709677419369, 7.748135707201991],
  ['logAge', -0.2902272607579586, 3.5727746340272803, 1.5817431155028097],
  ['fresh', -0.1700062226864124, 0.16516129032258065, 0.37132605416475445],
  ['logLast', 0.3952499195346546, 4.554620831681946, 1.5042950735115863],
  ['peakShare', 0.4169689453718498, 1.5462733159059014, 0.5167376234071379],
  ['resid', 0.4331869797691968, 0.20549549742850473, 0.11207314932043605],
  ['nPos', 0.21442016766295177, 11.931612903225806, 4.0277599340967605],
  ['slopeKnown', 0.1985123046872155, 0.9045161290322581, 0.29388212152623383],
  ['logProj', 0.31715681153470004, 9.111664725851183, 1.2794805197565313],
  ['projRatio', 0.3972685927349333, -2.369935167402829, 1.2103168879289745],
  ['logNeedRatio', 0.5529870996226101, -3.2440136403664255, 1.1608808935770758],
  ['logVisits', -0.18428056938734486, 8.059431624644303, 1.3163214084674832],
  ['newLevel', -0.2317075615016045, 0.554313607209623, 1.7375718283100887],
  ['newFav', 0.27749325927791235, -0.2980947176851302, 0.9382130120905565],
  ['newSess', 0.2274587718952338, 1.3162150537634407, 4.772147628270798],
  ['logFirst', 0.15129106923181987, 4.509850663989006, 1.596334274947007],
  ['lastOverFirst', 0.4891713705716801, 0.044770167692942654, 0.7217539878531728],
  ['totDrift', -0.02217920877661096, 0.025950374273804, 0.021986456396142315],
  ['estDrift', 0.01794878827148537, 0.008035918376832993, 0.018642826381060813],
  ['growShare', 0.70570258654426, 0.20645161290322062, 0.08974028784416926],
  ['candCount', 0.2684839646043155, 0.04369032258064513, 0.020862447946119553],
  ['slLateSxTotDrift', -0.5610521981823192, 0.0031269401352313096, 0.019887325351239257],
  ['logLevelxTotDrift', 0.1793682697130657, 1.1684390868769223, 1.099019641439531],
];

/** Fitted breakout probability for one game in this week's context. */
function breakoutProbability(f: GameFeatures, week: WeekContext): number {
  const values: Record<string, number> = {
    ...f,
    totDrift: week.totDrift,
    estDrift: week.estDrift,
    growShare: week.growShare,
    candCount: week.candCount,
    slLateSxTotDrift: f.slLateS * week.totDrift * 10,
    logLevelxTotDrift: f.logLevel * week.totDrift * 10,
  };
  let z = MODEL_BIAS;
  for (const [key, weight, center, scale] of MODEL) {
    z += weight * (((values[key] as number) - center) / scale);
  }
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
  const inputArg = option('input', positional[0] ?? process.env.MAKEFUN_INPUT_DIR ?? '/input');
  const outputArg = option('output', positional[1] ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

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
  const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as { games: SnapshotGame[] };
  const games = snap.games ?? [];

  const eligible = games.filter((g) => g.visits < 25000);
  const feats = eligible.map((g) => describeGame(g));
  const week = describeWeek(games, feats);

  const scored = eligible
    .map((g, i) => ({ id: g.id, p: breakoutProbability(feats[i] as GameFeatures, week) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));

  let ranked: string[] = [];
  if (week.estDrift < -0.008 && week.totDrift < 0.008) {
    // A week where nothing breaks out: the platform drifts flat-to-down.
    // Any pick scores 0 there; only the empty list scores.
    ranked = [];
  } else {
    ranked = scored
      .filter((s) => s.p >= 0.2)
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

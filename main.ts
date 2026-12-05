// Undervisited Radar v3 — rank the next Roblox breakout.
//
// Reads one snapshot (a JSON file with a `games` list) and writes
// {"ranked": [...]}: the games with under 25,000 visits that look most
// likely to pass 100,000 visits within 30 days, likeliest first, at most
// ten. On a week where the platform as a whole is drifting flat or down,
// the answer is the empty list — picking names there can only score zero.
//
// The ranking comes from a logistic model over 30 numbers: 24 describe one
// game (its level, how its daily visits have been trending, how steady that
// trend is, favorites, session length, age, and a few splits that only
// switch on for brand-new launches), 4 describe the week (overall drift,
// drift of the big established games, how many games are growing, how many
// look like candidates), and 2 are interactions between a game's level /
// slope and the week's drift. The weights were fitted on the kit's 12
// practice snapshots; the code below only applies them.
//
// Two safeguards keep young launches honest: a slope is only trusted once a
// game has four or more nonzero days, and the 30-day projection shrinks the
// slope toward zero for short histories and caps the daily rate it may use,
// so a two-day-old game cannot project a 40%-a-day streak into a breakout.
// Single-day spikes are flattened to the median of the other days before
// anything is measured.
//
// Pure arithmetic throughout: no randomness, no clocks, no network, so two
// runs on the same snapshot write identical bytes.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avgSession: number;
  ageDays: number;
  daily: number[];
};

type Week = {
  totDrift: number;
  estDrift: number;
  growShare: number;
  candCount: number;
};

/** Value of a `--flag value` or `--flag=value` argument, else the fallback. */
function flagValue(flag: string, fallback: string): string {
  const argv = process.argv;
  const i = argv.indexOf(`--${flag}`);
  if (i >= 0 && i + 1 < argv.length) return argv[i + 1] as string;
  const joined = argv.find((a) => a.startsWith(`--${flag}=`));
  return joined === undefined ? fallback : joined.slice(flag.length + 3);
}

/** Least-squares slope of y on x; 0 when there is nothing to fit. */
function leastSquares(xs: number[], ys: number[]): number {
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

/** Upper median of a list; 0 for an empty list. */
function upperMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] as number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Flatten one-day spikes: a day over 3x the median of the other days, and
 * over 200 visits, is replaced by that median. Days are scanned left to
 * right, so a replacement feeds into the medians of the days after it.
 */
function cleanSeries(days: number[]): number[] {
  const out = days.slice();
  for (let d = 0; d < out.length; d++) {
    const rest = out.filter((_, j) => j !== d).sort((a, b) => a - b);
    const mid = rest[Math.floor(rest.length / 2)] ?? 0;
    const v = out[d] as number;
    if (mid > 0 && v > 3 * mid && v > 200) out[d] = mid;
  }
  return out;
}

/**
 * The 24 per-game numbers, in the fixed order the fitted model expects:
 * log level, late slope, shrunk late slope, shrunk slope squared, late-minus-
 * early acceleration, log 7-day mean, log favorites share, session length,
 * log age, fresh flag, log last day, peak share, log-fit residual, nonzero
 * day count, slope-known flag, log 30-day projection, log projection ratio,
 * log needed-level ratio, log visits, and the four brand-new splits (level,
 * favorites, session, log first day) that are zero unless the game has three
 * or fewer days of history.
 */
function gameVector(g: Game): number[] {
  const days = cleanSeries(g.daily);
  const active = days.filter((v) => v > 0);
  const n = active.length;
  const level = upperMedian(active.slice(-3));
  const first = n > 0 ? (active[0] as number) : 0;
  const last = n > 0 ? (active[n - 1] as number) : 0;

  let late = 0;
  let early = 0;
  let resid = 0.5;
  if (n >= 4) {
    const xs: number[] = [];
    const ys: number[] = [];
    for (let d = 0; d < days.length; d++) {
      if ((days[d] as number) > 0) {
        xs.push(d);
        ys.push(Math.log(days[d] as number));
      }
    }
    const all = leastSquares(xs, ys);
    const lateX: number[] = [];
    const lateY: number[] = [];
    const earlyX: number[] = [];
    const earlyY: number[] = [];
    for (let i = 0; i < xs.length; i++) {
      if ((xs[i] as number) >= 7) {
        lateX.push(xs[i] as number);
        lateY.push(ys[i] as number);
      } else {
        earlyX.push(xs[i] as number);
        earlyY.push(ys[i] as number);
      }
    }
    late = lateX.length >= 3 ? leastSquares(lateX, lateY) : all;
    early = earlyX.length >= 3 ? leastSquares(earlyX, earlyY) : all;
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let sq = 0;
    for (let i = 0; i < xs.length; i++) {
      const diff = (ys[i] as number) - (my + all * ((xs[i] as number) - mx));
      sq += diff * diff;
    }
    resid = Math.sqrt(sq / xs.length);
  }

  // Shrink the late slope toward zero for short histories, then cap the
  // rate the 30-day projection may use: a launch with two days of data
  // cannot sustain a 40%-a-day trend.
  const shrunk = late * (n / (n + 4));
  const rate = clamp(shrunk, -0.05, 0.15);
  const projected = Math.abs(rate) < 1e-9 ? level * 30 : (level * (Math.exp(rate * 30) - 1)) / rate;
  const total30 = g.visits + projected;

  const week7 = days.slice(-7);
  const m7 = week7.reduce((a, b) => a + b, 0) / 7;
  const favRate = g.favorites / Math.max(1, g.visits);
  const brandNew = n <= 3;
  const need = (100000 - g.visits) / 30;

  return [
    Math.log(Math.max(1, level)),
    late,
    shrunk,
    shrunk * shrunk,
    late - early,
    Math.log(Math.max(1, m7)),
    Math.log(Math.max(0.005, favRate)),
    g.avgSession,
    Math.log(g.ageDays),
    g.ageDays <= 7 ? 1 : 0,
    Math.log(Math.max(1, last)),
    Math.min(3, Math.max(...week7) / Math.max(1, m7)),
    resid,
    n,
    n >= 4 ? 1 : 0,
    Math.log(Math.max(1, total30)),
    Math.log(Math.max(0.01, total30 / 100000)),
    Math.log(Math.max(0.01, level / Math.max(1, need))),
    Math.log(Math.max(1, g.visits)),
    brandNew ? Math.log(Math.max(1, level)) : 0,
    brandNew ? Math.log(Math.max(0.005, favRate)) : 0,
    brandNew ? g.avgSession : 0,
    Math.log(Math.max(1, first)),
    Math.log(Math.max(0.05, last / Math.max(1, first))),
  ];
}

/** The week's drift, from every game in the snapshot, plus grower counts. */
function weekStats(games: Game[], vectors: number[][]): Week {
  const span = games.length > 0 ? Math.min(...games.map((g) => g.daily.length)) : 0;
  const total = new Array<number>(span).fill(0);
  const big = new Array<number>(span).fill(0);
  for (const g of games) {
    for (let d = 0; d < span; d++) {
      total[d] = (total[d] as number) + (g.daily[d] as number);
      if (g.visits >= 25000) big[d] = (big[d] as number) + (g.daily[d] as number);
    }
  }
  const idx = total.map((_, i) => i);
  const totDrift = leastSquares(idx, total.map((v) => Math.log(Math.max(1, v))));
  const estDrift = leastSquares(idx, big.map((v) => Math.log(Math.max(1, v))));
  const growers = vectors.filter((v) => (v[1] as number) > 0.05 && (v[13] as number) >= 4).length;
  const cands = vectors.filter((v) => (v[16] as number) > 0).length;
  return {
    totDrift,
    estDrift,
    growShare: growers / Math.max(1, vectors.length),
    candCount: cands / 100,
  };
}

// --- fitted model: logistic regression on the kit's 12 practice snapshots ---
// One row per feature, in the order gameVector returns them plus the four
// week numbers and the two interactions: [weight, center, scale]. Fitted
// with L2 0.3 by plain gradient descent on standardized features.
const BIAS = -6.179148580326107;
const MODEL: Array<[number, number, number]> = [
  [0.1546341795321781, 4.557864493077689, 1.503831095353363],
  [0.4859940930417879, 0.0023542758687977172, 0.07298155014558137],
  [0.1295138785928989, 0.0021289872628216452, 0.052950507774534576],
  [-0.0820621631491532, 0.0028082888603462894, 0.0051076724742776265],
  [-0.6339414906505836, 0.00021975116544154308, 0.06402332432162451],
  [-0.2748604668660842, 4.432911145026893, 1.4377781586592273],
  [0.8278910862758846, -3.1134478396372103, 0.5982040179508085],
  [0.1247604880187339, 13.898709677419369, 7.748135707201991],
  [-0.2902272607579586, 3.5727746340272803, 1.5817431155028097],
  [-0.1700062226864124, 0.16516129032258065, 0.37132605416475445],
  [0.3952499195346546, 4.554620831681946, 1.5042950735115863],
  [0.4169689453718498, 1.5462733159059014, 0.5167376234071379],
  [0.4331869797691968, 0.20549549742850473, 0.11207314932043605],
  [0.21442016766295177, 11.931612903225806, 4.0277599340967605],
  [0.1985123046872155, 0.9045161290322581, 0.29388212152623383],
  [0.31715681153470004, 9.111664725851183, 1.2794805197565313],
  [0.3972685927349333, -2.369935167402829, 1.2103168879289745],
  [0.5529870996226101, -3.2440136403664255, 1.1608808935770758],
  [-0.18428056938734486, 8.059431624644303, 1.3163214084674832],
  [-0.2317075615016045, 0.554313607209623, 1.7375718283100887],
  [0.27749325927791235, -0.2980947176851302, 0.9382130120905565],
  [0.2274587718952338, 1.3162150537634407, 4.772147628270798],
  [0.15129106923181987, 4.509850663989006, 1.596334274947007],
  [0.4891713705716801, 0.044770167692942654, 0.7217539878531728],
  [-0.02217920877661096, 0.025950374273804, 0.021986456396142315],
  [0.01794878827148537, 0.008035918376832993, 0.018642826381060813],
  [0.70570258654426, 0.20645161290322062, 0.08974028784416926],
  [0.2684839646043155, 0.04369032258064513, 0.020862447946119553],
  [-0.5610521981823192, 0.0031269401352313096, 0.019887325351239257],
  [0.1793682697130657, 1.1684390868769223, 1.099019641439531],
];

/**
 * Probability floor for a pick. Tuned on the 12 practice snapshots
 * (checker mean): 0.15 -> 0.691, 0.20 -> 0.702, 0.25 -> 0.709,
 * 0.30 -> 0.653 with a case dropping below the bar. 0.25 keeps the
 * lists short without cutting real breakouts.
 */
const PICK_FLOOR = 0.25;

/** Fitted breakout probability for one game in this week's context. */
function breakoutChance(vec: number[], w: Week): number {
  const full = [
    ...vec,
    w.totDrift,
    w.estDrift,
    w.growShare,
    w.candCount,
    (vec[2] as number) * w.totDrift * 10,
    (vec[0] as number) * w.totDrift * 10,
  ];
  let z = BIAS;
  for (let i = 0; i < MODEL.length; i++) {
    const [wt, c, s] = MODEL[i] as [number, number, number];
    z += wt * (((full[i] as number) - c) / s);
  }
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const args = process.argv.slice(2);
  const positionals = args.filter((a) => !a.startsWith('--'));
  const inArg = flagValue('input', positionals[0] ?? process.env.MAKEFUN_INPUT_DIR ?? '/input');
  const outArg = flagValue('output', positionals[1] ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

  let inFile = inArg;
  if (!inFile.endsWith('.in') && !inFile.endsWith('.json')) {
    const names = readdirSync(inFile)
      .filter((n) => n.endsWith('.in') || n.endsWith('.json'))
      .sort();
    if (names.length === 0) {
      process.stderr.write(`undervisited radar: no snapshot in ${inFile}\n`);
      process.exit(2);
    }
    inFile = join(inFile, names[0] as string);
  }
  const caseId = basename(inFile).replace(/\.(in|json)$/, '');
  if (!existsSync(inFile)) {
    process.stderr.write(`undervisited radar: no snapshot at ${inFile}\n`);
    process.exit(2);
  }
  const snap = JSON.parse(readFileSync(inFile, 'utf8')) as {
    games: Array<{
      id: string;
      visits: number;
      favorites: number;
      avg_session_min: number;
      days_since_release: number;
      daily_visits: number[];
    }>;
  };
  const games: Game[] = (snap.games ?? []).map((g) => ({
    id: g.id,
    visits: g.visits,
    favorites: g.favorites,
    avgSession: g.avg_session_min,
    ageDays: g.days_since_release,
    daily: g.daily_visits,
  }));

  const eligible = games.filter((g) => g.visits < 25000);
  const vectors = eligible.map((g) => gameVector(g));
  const week = weekStats(games, vectors);

  const scored = eligible
    .map((g, i) => ({ id: g.id, p: breakoutChance(vectors[i] as number[], week) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));

  if (process.env.RADAR_DEBUG === '1') {
    for (const s of scored.slice(0, 20)) {
      process.stderr.write(`debug ${s.id} ${s.p.toFixed(4)}\n`);
    }
    process.stderr.write(
      `debug week totDrift=${week.totDrift.toFixed(5)} estDrift=${week.estDrift.toFixed(5)} ` +
        `growShare=${week.growShare.toFixed(4)} candCount=${week.candCount.toFixed(4)}\n`,
    );
  }

  let ranked: string[] = [];
  if (week.estDrift < -0.008 && week.totDrift < 0.008) {
    // A week where nothing breaks out: the platform drifts flat-to-down.
    // Any pick scores 0 there; only the empty list scores.
    ranked = [];
  } else {
    ranked = scored
      .filter((s) => s.p >= PICK_FLOOR)
      .slice(0, 10)
      .map((s) => s.id);
  }

  let outFile = outArg;
  if (!outFile.endsWith('.out') && !outFile.endsWith('.json')) {
    mkdirSync(outFile, { recursive: true });
    outFile = join(outFile, `${caseId}.out`);
  } else {
    mkdirSync(dirname(outFile), { recursive: true });
  }
  writeFileSync(outFile, `${JSON.stringify({ ranked })}\n`);
}

main();

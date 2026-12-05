// Undervisited Radar v4 — rank the next Roblox breakout.
//
// Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
// /input/<id>.in and writes {"ranked": [...]} to /output/<id>.out: the
// games under 25,000 total visits most likely to pass 100,000 visits
// within 30 days, likeliest first, at most ten. When the whole platform
// is drifting flat-to-down the week looks like one where nothing breaks
// out, so the answer is the empty list — the only answer that scores
// there.
//
// How it decides: a logistic model over 32 numbers. Twenty-six describe
// one game, four describe the week, two are interactions between a game
// and the week. The weights were fitted on the kit's 12 practice
// snapshots (plain gradient descent, L2 3.0, on standardized features).
//
// Two lessons from v3 are built into the numbers this time:
//
//  * A slope is only as trustworthy as the history behind it. v3 fed the
//    raw late-window log slope straight into the model, so a four-day-old
//    game that happened to rise 411 -> 700 -> 1106 -> 982 looked like a
//    rocket (slope +0.31) and outranked a real steady climber. v4 uses
//    only the reliability-weighted slope — the late slope shrunk by
//    n / (n + 6), where n is the number of nonzero days — in both slope
//    slots, and caps the 30-day projection rate at 0.05 for games with
//    fewer than six days of history, so a short streak cannot project
//    itself into a breakout.
//  * Games sitting just under the 25,000 cap that are still climbing
//    deserve their own signal: nearCapClimb is zero unless a game is
//    above 15,000 visits and growing, and then grows with both. And for
//    brand-new launches the model looks at favorites and session length
//    rather than at a slope that is mostly noise.
//
// Single-day spikes are flattened to the median of the other days before
// anything is measured. Pure arithmetic throughout: no randomness, no
// clocks, no network, so two runs on the same snapshot write identical
// bytes.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

// ---------------------------------------------------------------------------
// Snapshot records
// ---------------------------------------------------------------------------

type SnapshotGame = {
  id: string;
  visits: number;
  favorites: number;
  avgSession: number;
  ageDays: number;
  daily: number[];
};

/** One game's measured quantities, kept by name so the vector below stays readable. */
type GameMeasures = {
  level: number; // median of the last three nonzero days
  trustedSlope: number; // late log slope shrunk by n / (n + 6)
  accel: number; // late slope minus early slope, capped
  mean7: number; // mean of the last seven days
  favRate: number;
  session: number;
  ageDays: number;
  isFresh: boolean; // released within the last seven days
  lastDay: number;
  firstDay: number;
  peakShare: number; // busiest of the last seven days over their mean
  residual: number; // scatter around the log-linear fit (0 when too young to fit)
  residualMissing: boolean;
  nonzeroDays: number;
  slopeKnown: boolean; // four or more nonzero days
  projectedTotal: number; // visits plus the shrunk 30-day projection
  visits: number;
  nearCapClimb: number; // only for games above 15,000 visits that are still growing
  youngFav: number; // favorites share, only for fresh games
  youngSession: number; // session length, only for fresh games
  launchAvg: number; // visits per day since release, only for fresh games
  youngDecline: number; // negative part of the slope, only for fresh games
};

/** What the week as a whole looks like, from every game in the snapshot. */
type WeekContext = {
  totalDrift: number; // log slope of the platform's total daily visits
  bigDrift: number; // log slope of the established (25k+) games' daily visits
  growerShare: number; // share of eligible games growing faster than 0.05 a day
  candidateShare: number; // share whose projection already clears 100k, in hundredths
};

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

/** Least-squares slope of y on x; 0 when there is nothing to fit. */
function fitSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let k = 0; k < n; k++) {
    const dx = (xs[k] as number) - meanX;
    num += dx * ((ys[k] as number) - meanY);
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

/** Value of a `--flag value` or `--flag=value` argument, else the fallback. */
function flagValue(flag: string, fallback: string): string {
  const argv = process.argv;
  const i = argv.indexOf(`--${flag}`);
  if (i >= 0 && i + 1 < argv.length) return argv[i + 1] as string;
  const joined = argv.find((a) => a.startsWith(`--${flag}=`));
  return joined === undefined ? fallback : joined.slice(flag.length + 3);
}

// ---------------------------------------------------------------------------
// Measuring one game
// ---------------------------------------------------------------------------

/**
 * Flatten one-day spikes: a day over 3x the median of the other days, and
 * over 200 visits, is replaced by that median. Days are scanned left to
 * right, so a replacement feeds into the medians of the days after it.
 */
function removeSpikes(days: number[]): number[] {
  const out = days.slice();
  for (let d = 0; d < out.length; d++) {
    const rest = out
      .filter((_, j) => j !== d)
      .sort((a, b) => a - b);
    const mid = rest[Math.floor(rest.length / 2)] ?? 0;
    const v = out[d] as number;
    if (mid > 0 && v > 3 * mid && v > 200) out[d] = mid;
  }
  return out;
}

function measureGame(g: SnapshotGame): GameMeasures {
  const days = removeSpikes(g.daily);
  const active = days.filter((v) => v > 0);
  const n = active.length;
  const level = upperMedian(active.slice(-3));
  const firstDay = n > 0 ? (active[0] as number) : 0;
  const lastDay = n > 0 ? (active[n - 1] as number) : 0;

  let lateSlope = 0;
  let earlySlope = 0;
  let residual = 0;
  let residualMissing = true;
  if (n >= 4) {
    residualMissing = false;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let d = 0; d < days.length; d++) {
      if ((days[d] as number) > 0) {
        xs.push(d);
        ys.push(Math.log(days[d] as number));
      }
    }
    const whole = fitSlope(xs, ys);
    const lateXs: number[] = [];
    const lateYs: number[] = [];
    const earlyXs: number[] = [];
    const earlyYs: number[] = [];
    for (let i = 0; i < xs.length; i++) {
      if ((xs[i] as number) >= 7) {
        lateXs.push(xs[i] as number);
        lateYs.push(ys[i] as number);
      } else {
        earlyXs.push(xs[i] as number);
        earlyYs.push(ys[i] as number);
      }
    }
    lateSlope = clamp(lateXs.length >= 3 ? fitSlope(lateXs, lateYs) : whole, -0.3, 0.3);
    earlySlope = clamp(earlyXs.length >= 3 ? fitSlope(earlyXs, earlyYs) : whole, -0.3, 0.3);
    const meanX = xs.reduce((a, b) => a + b, 0) / xs.length;
    const meanY = ys.reduce((a, b) => a + b, 0) / ys.length;
    let sq = 0;
    for (let i = 0; i < xs.length; i++) {
      const diff = (ys[i] as number) - (meanY + whole * ((xs[i] as number) - meanX));
      sq += diff * diff;
    }
    residual = Math.sqrt(sq / xs.length);
  }

  // Shrink the slope toward zero for short histories: a four-day streak
  // keeps 40% of its slope, a fourteen-day one keeps 70%. The 30-day
  // projection then uses that shrunk rate, capped at 0.12 a day — and at
  // 0.05 for games with fewer than six days of history, so a launch that
  // has only been alive for a weekend cannot project a breakout on the
  // strength of two good days.
  const trustedSlope = lateSlope * (n / (n + 6));
  let rate = clamp(trustedSlope, -0.05, 0.12);
  if (n < 6) rate = Math.min(rate, 0.05);
  const projected =
    Math.abs(rate) < 1e-9 ? level * 30 : (level * (Math.exp(rate * 30) - 1)) / rate;
  const projectedTotal = g.visits + projected;

  const lastWeek = days.slice(-7);
  const mean7 = lastWeek.reduce((a, b) => a + b, 0) / 7;
  const favRate = g.favorites / Math.max(1, g.visits);
  const isFresh = g.ageDays <= 7;

  return {
    level,
    trustedSlope,
    accel: clamp(lateSlope - earlySlope, -0.3, 0.3),
    mean7,
    favRate,
    session: g.avgSession,
    ageDays: g.ageDays,
    isFresh,
    lastDay,
    firstDay,
    peakShare: Math.min(3, Math.max(...lastWeek) / Math.max(1, mean7)),
    residual,
    residualMissing,
    nonzeroDays: n,
    slopeKnown: n >= 4,
    projectedTotal,
    visits: g.visits,
    nearCapClimb:
      Math.max(0, Math.log(g.visits / 15000)) * Math.max(0, lateSlope),
    youngFav: isFresh ? Math.log(Math.max(0.005, favRate)) : 0,
    youngSession: isFresh ? g.avgSession : 0,
    launchAvg: isFresh
      ? Math.log(Math.max(1, g.visits / Math.max(1, g.ageDays)))
      : 0,
    youngDecline: isFresh ? Math.min(0, lateSlope) : 0,
  };
}

// ---------------------------------------------------------------------------
// Measuring the week
// ---------------------------------------------------------------------------

function measureWeek(allGames: SnapshotGame[], eligible: GameMeasures[]): WeekContext {
  const span =
    allGames.length > 0 ? Math.min(...allGames.map((g) => g.daily.length)) : 0;
  const total = new Array<number>(span).fill(0);
  const big = new Array<number>(span).fill(0);
  for (const g of allGames) {
    for (let d = 0; d < span; d++) {
      total[d] = (total[d] as number) + (g.daily[d] as number);
      if (g.visits >= 25000) big[d] = (big[d] as number) + (g.daily[d] as number);
    }
  }
  const idx = total.map((_, i) => i);
  const totalDrift = fitSlope(
    idx,
    total.map((v) => Math.log(Math.max(1, v))),
  );
  const bigDrift = fitSlope(
    idx,
    big.map((v) => Math.log(Math.max(1, v))),
  );
  const growers = eligible.filter(
    (m) => m.trustedSlope > 0.05 && m.nonzeroDays >= 4,
  ).length;
  const candidates = eligible.filter(
    (m) => Math.log(Math.max(0.01, m.projectedTotal / 100000)) > 0,
  ).length;
  return {
    totalDrift,
    bigDrift,
    growerShare: growers / Math.max(1, eligible.length),
    candidateShare: candidates / 100,
  };
}

// ---------------------------------------------------------------------------
// Fitted model
// ---------------------------------------------------------------------------

// Logistic regression on the kit's 12 practice snapshots, L2 3.0, plain
// gradient descent on standardized features. One row per feature, in the
// order the vector below assembles them: [weight, center, scale].
// The two slope slots both carry the reliability-weighted slope — v4
// deliberately dropped the raw slope, so the raw slot is filled with the
// trusted one instead of a number the model can no longer trust.
const BIAS = -6.489945579576352;
const MODEL: Array<[number, number, number]> = [
  [0.312928683621922, 4.557864493077689, 1.503831095353363], // logLevel
  [0.266918866251343, 0.001969184387381, 0.04693552314708], // slopeTrusted (raw slot)
  [0.266918866251343, 0.001969184387381, 0.04693552314708], // slopeTrusted
  [-0.71621959194108, 0.000382294093986, 0.062900656711649], // accel
  [-0.109152481731525, 4.432911145026893, 1.437778158659227], // logM7
  [0.847736466843158, -3.11344783963721, 0.598204017950808], // logFav
  [0.189494302927793, 13.898709677419369, 7.748135707201991], // session
  [-0.238527010469778, 3.57277463402728, 1.58174311550281], // logAge
  [-0.020202806602924, 0.165161290322581, 0.371326054164754], // fresh7
  [0.500288904200909, 4.554620831681946, 1.504295073511586], // logLast
  [0.255171596480058, 4.509850663989006, 1.596334274947007], // logFirst
  [0.478338844368268, 0.044770167692943, 0.721753987853173], // logLastFirst
  [0.48943184813883, 1.546273315905901, 0.516737623407138], // peakShare
  [0.285436661417324, 0.157753561944634, 0.077663609327885], // residual
  [-0.084283872073175, 0.095483870967742, 0.293882121526234], // residualMissing
  [0.083957994623529, 11.931612903225806, 4.02775993409676], // nonzeroDays
  [0.084283872073175, 0.904516129032258, 0.293882121526234], // slopeKnown
  [0.311758830059516, 9.071943558718235, 1.235065858283839], // logProj
  [0.345056177352126, -2.409114777444606, 1.163156964422828], // logProjRatio
  [0.416791976580971, -3.244013640366425, 1.160880893577076], // logLvlNeed
  [-0.436902491975712, 8.059431624644303, 1.316321408467483], // logVisits
  [0.213090437080198, 0.000725106672421, 0.004981618657721], // nearCapClimb
  [-0.036945183120153, -0.515828923118571, 1.186214390190893], // youngFav
  [0.062973883491914, 2.207311827956989, 5.884134151191199], // youngSession
  [-0.122055084074257, 0.965932297542266, 2.211769851416004], // launchAvg
  [0.404038045067666, -0.004170694031917, 0.023624244292987], // youngDecline
  [0.040101384121928, 0.025950374273805, 0.021986456396142], // totDrift
  [0.198861128035127, 0.008035918376833, 0.018642826381061], // estDrift
  [0.830525245318181, 0.138064516129031, 0.073158708406253], // growShare
  [0.259449265389873, 0.021341935483870, 0.013357180200947], // candCount
  [-0.522287130597491, 0.00279943365873, 0.017559797603252], // interSlope
  [0.005569808987363, 1.168439086876945, 1.099019641439533], // interLevel
];

/**
 * Probability floor for a pick. Tuned on the 12 practice snapshots with
 * this model (checker mean): 0.20 -> 0.756, 0.22 -> 0.762, 0.235-0.24 ->
 * 0.765, 0.25 -> 0.734. 0.24 sits on the plateau: it drops a marginal
 * false pick on p06 (0.568 -> 0.607) while keeping p03's second breakout
 * (p = 0.2486), which a 0.25 floor would cut and drop p03 to 0.469.
 */
const PICK_FLOOR = 0.24;

/** Assemble the 32 numbers in the fixed order the fitted model expects. */
function toVector(m: GameMeasures, w: WeekContext): number[] {
  const needPerDay = (100000 - m.visits) / 30;
  return [
    Math.log(Math.max(1, m.level)),
    m.trustedSlope,
    m.trustedSlope,
    m.accel,
    Math.log(Math.max(1, m.mean7)),
    Math.log(Math.max(0.005, m.favRate)),
    m.session,
    Math.log(m.ageDays),
    m.isFresh ? 1 : 0,
    Math.log(Math.max(1, m.lastDay)),
    Math.log(Math.max(1, m.firstDay)),
    Math.log(Math.max(0.05, m.lastDay / Math.max(1, m.firstDay))),
    m.peakShare,
    m.residual,
    m.residualMissing ? 1 : 0,
    m.nonzeroDays,
    m.slopeKnown ? 1 : 0,
    Math.log(Math.max(1, m.projectedTotal)),
    Math.log(Math.max(0.01, m.projectedTotal / 100000)),
    Math.log(Math.max(0.01, m.level / Math.max(1, needPerDay))),
    Math.log(Math.max(1, m.visits)),
    m.nearCapClimb,
    m.youngFav,
    m.youngSession,
    m.launchAvg,
    m.youngDecline,
    w.totalDrift,
    w.bigDrift,
    w.growerShare,
    w.candidateShare,
    m.trustedSlope * w.totalDrift * 10,
    Math.log(Math.max(1, m.level)) * w.totalDrift * 10,
  ];
}

/** Fitted breakout probability for one game in this week's context. */
function breakoutChance(m: GameMeasures, w: WeekContext): number {
  const vec = toVector(m, w);
  let z = BIAS;
  for (let i = 0; i < MODEL.length; i++) {
    const [weight, center, scale] = MODEL[i] as [number, number, number];
    z += weight * (((vec[i] as number) - center) / scale);
  }
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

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
  const games: SnapshotGame[] = (snap.games ?? []).map((g) => ({
    id: g.id,
    visits: g.visits,
    favorites: g.favorites,
    avgSession: g.avg_session_min,
    ageDays: g.days_since_release,
    daily: g.daily_visits,
  }));

  const eligible = games.filter((g) => g.visits < 25000);
  const measures = eligible.map((g) => measureGame(g));
  const week = measureWeek(games, measures);

  const scored = eligible
    .map((g, i) => ({ id: g.id, p: breakoutChance(measures[i] as GameMeasures, week) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));

  if (process.env.RADAR_DEBUG === '1') {
    for (const s of scored.slice(0, 20)) {
      process.stderr.write(`debug ${s.id} ${s.p.toFixed(4)}\n`);
    }
    process.stderr.write(
      `debug week totDrift=${week.totalDrift.toFixed(5)} bigDrift=${week.bigDrift.toFixed(5)} ` +
        `growShare=${week.growerShare.toFixed(4)} candShare=${week.candidateShare.toFixed(4)}\n`,
    );
  }

  let ranked: string[] = [];
  if (week.bigDrift < -0.008 && week.totalDrift < 0.008) {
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

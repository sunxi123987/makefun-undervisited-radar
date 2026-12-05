[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sunxi123987/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sunxi123987/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Built for the [make.fun Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.ts` (Node 22) reads one snapshot from `/input/<id>.in` (or `--input`)
and writes `{"ranked": [...]}` to `/output/<id>.out` (or `--output`): the
eligible games (< 25,000 visits) most likely to pass 100,000 visits within
30 days, likeliest first, at most 10.

## How it picks

A logistic model over 32 numbers, fitted on the kit's 12 practice
snapshots (plain gradient descent, L2 3.0, standardized features). Per
game: current level, late-window log-growth of daily visits, early-vs-late
acceleration, fit residual, favorites share, session length, age, and
splits that only switch on for brand-new launches. Per week: overall
platform drift, drift of the big established games, grower share and
candidate count, plus two interactions between a game's level/slope and the
week's drift. One-day spikes are flattened to the median of the other days
before anything is measured.

Two things changed from v3, both learned from where v3 missed:

- **A slope is only as trustworthy as the history behind it.** v3 fed the
  raw late-window slope into the model, so a four-day-old game that rose
  411 -> 700 -> 1106 -> 982 looked like a rocket (slope +0.31) and
  outranked a real steady climber. v4 uses only the reliability-weighted
  slope — the late slope shrunk by n / (n + 6), where n is the number of
  nonzero days — in both slope slots, and caps the 30-day projection rate
  at 0.05 for games with fewer than six days of history, so a short streak
  cannot project itself into a breakout.
- **Games just under the 25,000 cap that are still climbing get their own
  signal** (`nearCapClimb`, zero unless a game is above 15,000 visits and
  growing). And for brand-new launches the model leans on favorites and
  session length instead of a slope that is mostly noise.

Picks are the games above a 0.24 probability floor, at most 10, so a quiet
week submits a short list instead of filler. The floor was tuned on the
practice snapshots (0.20: 0.756, 0.22: 0.762, 0.235–0.24: 0.765, 0.25:
0.734 — 0.25 cuts p03's second breakout at p = 0.2486). When the platform
drifts flat-to-down (established drift < -0.008 and total drift < 0.008)
the week looks like one where nothing breaks out, so it submits the empty
list, which is the only answer that scores there.

Local check (13 public examples, official checker): ex1 scores 1.0;
practice snapshots average 0.7649, 13 of 13 cases pass. v3 averaged
0.709 with 12 of 13 passing — the one it missed, p01, now scores 0.6131:
its near-cap climber (24,686 visits, steady +0.11-a-day growth) ranks
first instead of seventh. Leave-one-snapshot-out mean is 0.703 (v3:
0.689), so the gain is not just fitted to one snapshot.

v4 (this version): full rewrite of main.ts and README.md in the recorded
session — refitted model with the trusted-slope and near-cap features
above, plus a revision pass after checker validation that moved the pick
floor from 0.22 to 0.24 on a finer sweep.

Deterministic: pure arithmetic, no randomness; two runs write identical
bytes. Runs in ~0.3 s per snapshot, far inside the 2 s cap.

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

A logistic model over 30 numbers, fitted on the kit's 12 practice
snapshots. Per game: current level, late-window log-growth of daily visits
(shrunk toward zero for short histories and capped in the 30-day
projection, so a two-day launch cannot fake a trend), early-vs-late
acceleration, fit residual, favorites share, session length, age, and
splits that only switch on for brand-new launches. Per week: overall
platform drift, drift of the big established games, grower share and
candidate count, plus two interactions between a game's level/slope and the
week's drift. One-day spikes are flattened to the median of the other days
before anything is measured, and a slope is only trusted once a game has
four or more nonzero days.

Picks are the games above a 0.25 probability floor, at most 10, so a quiet
week submits a short list instead of filler. The floor was tuned on the
practice snapshots (0.15: 0.691, 0.20: 0.702, 0.25: 0.709, 0.30: 0.653). When the platform drifts
flat-to-down (established drift < -0.008 and total drift < 0.008) the week
looks like one where nothing breaks out, so it submits the empty list,
which is the only answer that scores there.

Local check (13 public examples, official checker): ex1 scores 1.0;
practice snapshots average 0.709, 12 of 13 cases pass. v1 (same data,
simpler model) averaged 0.615 in-sample; leave-one-snapshot-out mean
0.689, 11 of 12 pass the 0.4 bar out-of-sample.

v3 (this version): full rewrite of main.ts and README.md in the recorded
session — same fitted model as v2, reorganized as a flat 30-number feature
vector with my own structure, names and comments, plus a revision pass
after checker validation. Practice mean 0.709, checker 12/13 — a small
gain over v2's 0.702 from raising the pick floor to 0.25 after testing
0.15/0.20/0.25/0.30.

Deterministic: pure arithmetic, no randomness; two runs write identical
bytes. Runs in ~0.2 s per snapshot, far inside the 2 s cap.

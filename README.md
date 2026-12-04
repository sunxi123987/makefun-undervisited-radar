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

A logistic model over per-game features, fitted on the kit's 12 practice
snapshots: sustained log-growth of daily visits (whole window, late window,
early window), current level, favorites share, session length, age, spike
removal, and the week's platform drift (total and established games) with
interactions. Genuine steady growers with staying power score high; one-day
spikes, fading launches and flat games score low. Picks are the games above
a 0.12 probability floor, at most 10. When the platform drifts flat-to-down
(established drift < -0.008 and total drift < 0.008) the week looks like one
where nothing breaks out, so it submits the empty list, which is the only
answer that scores there.

Local check (13 public examples, official checker): ex1 scores 1.0; practice
snapshots average 0.61 in-sample, 0.56 leave-one-snapshot-out, 7 of 12 pass
the 0.4 bar out-of-sample, all three no-breakout weeks correctly empty.
Re-recorded build (strict-transcripts entry): same model, rewritten in the
recorded session; local check identical (9/13, practice mean 0.615).

Deterministic: pure arithmetic, no randomness; two runs write identical
bytes. Runs in ~0.2 s per snapshot, far inside the 2 s cap.

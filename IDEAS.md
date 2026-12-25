# Ideas ledger

Every idea this project has had: what happened to it, and why. Sections:
[kept](#kept), [parked](#parked), [not tried yet](#not-tried-yet),
[where the original list went](#where-the-original-list-went).

**How things are scored.** Hide a fifth of all games, rate players on the
rest, predict every hidden possession from who was on the floor; repeat five
times. Scores are log-likelihood gains ("points" below) over knowing only the
season, home court and score. The full model gets **12,469**; plain RAPM gets
**8,798**. The ± is one standard error, clustered by game. A gap under two
standard errors is noise. Measured December 2026 on 1996-97 to 2025-26.

## Kept

| Idea | Effect | Notes |
|---|---|---|
| **Box score as the starting guess** | 1,098 worse without it | Stats come from our own play-by-play. They explain most of offence and little of defence: the spread left unexplained falls from 2.5 to 0.8 points on offence, 2.2 to 1.4 on defence. |
| **Learning from other seasons** | 901 worse without it | A player's level drifts from year to year instead of resetting. Neighbouring seasons also steady his box stats, which fixed five-game seasons reading as a collapse (Curry's 2019-20). |
| **Correcting for the score** | 344 ± 23 worse without it | Teams ease off with a lead. Also the main cure for underrated stars: a top-15 player comes out 0.62 points too low without it, 0.18 with it. |
| **Forgiving three-point luck, defence only** | +78 ± 12 | Half of each three's luck is removed. For offence it does nothing, and it makes stars look worse. |
| **Overlap of high-usage scorers** | +38 ± 8 | Lineups full of shot-takers score less than the sum of their parts: -0.25 points per 100 per squared SD, 8 SE from zero. Simulated leagues with no overlap give -0.01 ± 0.03. Moves regulars by at most about 0.25. |
| **Two-phase fitting** | see above | The idea survives in two places: box score and other seasons first, lineups second; and measuring overlap first, then refitting without it. |
| **One shared aging curve** | +42 on fit, +94 ± 7 when forecasting | Same curve for everyone. |
| **Settings learned from data** | - | Five numbers, by maximum likelihood. Replaces `tune`. |
| **Own parser** | no games dropped | The `pbpstats` route lost 10-27% of games in some seasons when run without its web fallbacks. |


## Parked

| Idea | What happened |
|---|---|
| **Original two-phase** (fit, then refit toward the first fit) | 13% worse than plain RAPM with one penalty for both phases. With both penalties tuned it is 0.6% better (+20 ± 8 over 12 seasons). It reuses the same games, so the second phase learns nothing new: it is plain RAPM with a different penalty. It also does not fix stars, who stay about 1.1 points too low. |
| **Personal aging curves** | Worse in every version: a personal trend per player (-10 to -177), faster change when young (-3 to -58) or old (0 to -3). His box score already traces his career. |
| **Looser shrinkage for stars** (Student-t prior) | +83 on the games it learned from, +5 ± 3 on hidden ones, +0.6 ± 0.8 for top-five stars. Code kept in `model.star_scales`. |
| **Original superteam terms** (`--interactions`) | The sign-limited version set itself to zero in all six seasons tested, and predicted worse than plain (191 vs 278). Unrestricted: 94. |
| **Down-weighting garbage time** | 274 at half weight and 266 at zero, against 278 for plain RAPM. |
| **Up-weighting playoffs** | 275 at 1.5x, against 278. |
| **Season decay weight** | Replaced by drifting skill, which does the same job with a learned rate. |
| **Luck on free throws** | +8 ± 8. |
| **Luck on twos** | Much worse (-559 ± 43 together with the others). Making twos is skill. |
| **All of the three-point luck, not half** | -173 ± 35. |
| **Height** | No gain once blocks and rebounds are in. |
| **`pbpstats`, live scraping of stats.nba.com** | Slow, fragile, and the old endpoint no longer serves new seasons. |

Garbage time, playoffs and the superteam terms were tested with the original
code on single seasons (one split each), so those are smaller tests than the
rest.

## Not tried yet

Roughly in order of how promising they look.

1. **Next-season projections as a product.** `evaluate.project` already makes
   them for testing. They run about 20% too spread out, so they need pulling
   in before anyone reads them.
2. **Good offence against good defence.** When both are strong the attack does
   a little worse than the sum says (-0.22 ± 0.04). Real, unexplained, not in
   the model.
3. **Shooting next to rebounding.** The two seem to help each other
   (+0.10 ± 0.04). Suggestive only: many pairs were looked at.
4. **Player-tracking stats** (drives, touches, contested shots; 2013-14 on).
   The likeliest way to see more of defence. Needs data from NBA.com.
5. **Rest, travel and altitude.** Needs game dates joined on.
6. **Drift within a season**, so a February rating is not a season average.
7. **Role-aware overlap**, such as two rim-bound big men.
8. **College and overseas numbers** for rookies.

## Where the original list went

The first version's README ended with this to-do list.

| Original item | Now |
|---|---|
| 1. Null calibration for curvature signs | Done, in `curvature.py`. Testing on hidden games removes the bias, and simulated leagues confirm it. |
| 2. Learn the garbage-time rule | Not needed: replaced by the score correction, which has its own fourth-quarter term. |
| 3. Own box scores from play-by-play | Done. |
| 4. Nested hold-out for `tune` | `tune` is gone. The settings come from likelihood, not from the scoring games. |
| 5. Richer interaction terms | Partly: 14 nonlinear terms tested, one kept. Role-aware ones are untried. |
| 6. Luck adjustment | Done: defence, threes, half strength. |
| 7. Parallel parsing | Done: all 30 seasons in about three minutes on four cores. |
| 8. Aging curve in the prior | Done as a shared curve; personal curves parked. |
| Experiment 4: LeBron and KG with stacked stars | Answered. Overlap is real, but LeBron's Miami seasons move by 0.02 or less. Garnett's 2003-04 rates among the very best seasons on record. |
| Experiment 5: can defence have synergy? | Weak hint for rim protectors (+0.09 ± 0.03), too small to act on. |

## Caveats worth remembering

- The overlap strength and the luck strength were chosen using the same hidden
  games that score them. Each is a single number and the gains are many
  standard errors, but the exact sizes may be slightly flattering.
- Ratings describe what happened in a role. They are not trade values.
- A player who always shares the floor with the same teammate is hard to
  separate from him; that is what a wide ± means.
- Play-in games are missing from the data source.

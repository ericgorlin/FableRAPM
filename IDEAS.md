# Ideas ledger

Every idea this project has had: what happened to it, and why. Sections:
[kept](#kept), [parked](#parked), [not tried yet](#not-tried-yet),
[where the original list went](#where-the-original-list-went).

**How things are scored.** Hide a fifth of all games, rate players on the
rest, predict every hidden possession from who was on the floor; repeat five
times. Scores ("points" below) are log-likelihood gains over knowing only the
season, home court and score. On the box version the full model gets **12,447**;
plain RAPM gets **8,772**. The ± is one standard error, clustered by game. A gap under two
standard errors is noise. Measured December 2026 on 1996-97 to 2025-26.

## Kept

| Idea | Effect | Notes |
|---|---|---|
| **Box score as the starting guess** | 1,111 ± 56 worse without it | Stats come from our own play-by-play. They explain most of offence and little of defence: the spread left unexplained falls from 2.5 to 0.7 points on offence, 2.1 to 1.4 on defence. |
| **Learning from other seasons** | 890 ± 47 worse without it | A player's level drifts from year to year instead of resetting. Neighbouring seasons also steady his box stats, which fixed five-game seasons reading as a collapse (Curry's 2019-20). |
| **Correcting for the score** | 363 ± 23 worse without it | Teams ease off with a lead. Also the main cure for underrated stars: a top-15 player comes out 0.64 points too low without it, 0.19 with it. (This counts better player ratings only, not what the score itself predicts.) |
| **Forgiving three-point luck, defence only** | +79 ± 11 | Half of each three's luck is removed. Costs about 0.1 on how the top five are rated. |
| **Overlap of high-usage scorers** | +39 ± 8 | Lineups full of shot-takers score less than the sum of their parts: -0.25 points per 100 per squared SD, 8 SE from zero. Simulated leagues with no overlap give +0.01 ± 0.01. Moves regulars by at most about 0.25. |
| **A separate playoff rating** | star boost 1.5 ± 0.4 points | The ten best players gain 0.64 on offence and 0.86 on defence beyond their rating, fading out by the 30th. Measured on hidden playoff games; the same test finds only 0.2 in the regular season. Predicts playoffs a little better in seasons it was not measured on (+5.7 ± 3.8). Worth re-checking as seasons are added: on 2016-17 onward alone it comes out at 0.8 ± 0.7, and the last four seasons each lean the other way (about ± 2 each). |
| **His own playoff record** | +4 ± 2 on playoff games; +9 ± 5 with the star boost | Everyone gets a personal playoff adjustment, heavily shrunk. Individual "risers" are a much weaker signal than being a star. |
| **Playoff-specific lead and home effects** | - | A ten-point lead costs 1.6 points per 100 in the playoffs against 2.5 in the regular season; home court is worth 5.0 against 3.7. |
| **Tracking and hustle stats** | about +0.7% when forecasting | Deflections, contested shots, loose balls, charges, screens, drives, touches, passes, shots defended. Kept on a short leash: ten times less freedom than box stats. Deflections alone give nearly half the gain. |
| **Two versions that never mix** | - | Tracking exists from 2016-17, so that version is fitted on those seasons only. |
| **Season in progress** | - | 2026-27 comes from SportsDataverse, refreshed daily. |
| **One shared aging curve** | +98 ± 7 when forecasting | Same curve for everyone. |
| **Settings learned from data** | - | Five numbers, by maximum likelihood. Replaces `tune`. |
| **Own parser** | no games dropped | The `pbpstats` route lost 10-27% of games in some seasons when run without its web fallbacks. |

## Parked

| Idea | What happened |
|---|---|
| **Counting playoff games extra** | On hidden playoff games: +3 ± 1.5 at 1.5x, +5 ± 3 at 2x, -8 ± 9 at 5x. On all games: -3 ± 4, -20 ± 8, -294 ± 26. The separate playoff rating answers the question directly. |
| **Learning the star boost inside the model** | Doubled it (1.2 instead of 0.5 per five points of rating) and spread it over everyone above average, because a rating and the playoff possessions behind it share the same luck. Hence the measured constant. |
| **Rebound chances and box-outs** | Season totals of things that only happen after a miss, so they leak results. With them, tracking looked worth 2.9% on hidden games while making forecasts worse. |
| **Giving tracking stats full freedom** | -82 ± 14 when forecasting: 30 extra weights, many near-duplicates. |
| **Original two-phase** (fit, then refit toward the first fit) | 13% worse than plain RAPM with one penalty for both phases. With each phase's penalty tuned it is 0.6% better (+20 ± 8 over 12 seasons). It reuses the same games, so the second phase learns nothing new: it is plain RAPM with a differently shaped penalty. It also does not fix stars: over those seasons a top-15 player stays 1.1 points too low, against 0.8 for plain RAPM and 0.1 to 0.3 for the new model (all ± 0.2). |
| **Last season's RAPM as the prior** | 8% better than plain RAPM (9,460). A good idea, overtaken by letting skill drift across all seasons. |
| **Personal aging curves** | A small personal trend helps by +13 ± 4, about 0.1%, at four times the cost; a larger one hurts (-43 ± 17). Letting skill move faster when young: +6 ± 2. When old: +1 ± 1. A box score already traces a career, so little is left to explain. |
| **Looser shrinkage for stars** (Student-t prior) | +10 ± 3 overall and +0.7 ± 0.8 for top-five stars. Real but too small to justify. Code kept in `model.star_scales`. |
| **Original superteam terms** (`--interactions`) | The sign-limited version set itself to zero in all six seasons tested, and predicted worse than plain (191 vs 278). Unrestricted: 94. |
| **Down-weighting garbage time** | 274 at half weight and 266 at zero, against 278 for plain RAPM. |
| **Up-weighting playoffs** | 275 at 1.5x, against 278. |
| **Season decay weight** | Replaced by drifting skill, which does the same job with a learned rate. |
| **All of the three-point luck, not half** | On defence only: +1 ± 24, no gain. On both sides, before the last round of fixes: -173 ± 35. |
| **Three-point luck on offence** | -12 ± 13, and stars look worse. |
| **Luck on free throws** | +8 ± 8, before the last round of fixes. |
| **Luck on twos** | Much worse (-559 ± 43 together with the others, before the last round of fixes). Making twos is skill. |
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
2. **Playmakers next to scorers.** Lineups heavy in both do worse than the sum
   (-0.21 ± 0.04). Probably the same effect as the scorer overlap, seen from
   another angle; not tested together.
3. **Good offence against good defence.** When both are strong the attack does
   a little worse than the sum says (-0.21 ± 0.04). Unexplained, not in the
   model.
4. **Shooting next to rebounding.** The two seem to help each other
   (+0.10 ± 0.04). Suggestive only: many pairs were looked at.
5. **Shot quality allowed and matchup data.** The tracking stats in use are
   volumes; who guarded whom, and how good the shots were, is untouched.
6. **Rest, travel and altitude.** Needs game dates joined on.
7. **Drift within a season**, so a February rating is not a season average.
8. **Role-aware overlap**, such as two rim-bound big men.
9. **College and overseas numbers** for rookies.

## Where the original list went

The first version's README ended with this to-do list.

| Original item | Now |
|---|---|
| 1. Null calibration for curvature signs | Done, in `curvature.py`. Testing on hidden games removes the bias, and simulated leagues confirm it. |
| 2. Learn the garbage-time rule | Not needed: replaced by the score correction, which has its own fourth-quarter term. |
| 3. Own box scores from play-by-play | Done. |
| 4. Nested hold-out for `tune` | `tune` is gone. The prior settings come from likelihood rather than from comparing scores on hidden games. |
| 5. Richer interaction terms | Partly: 14 nonlinear terms tested, one kept. Role-aware ones are untried. |
| 6. Luck adjustment | Done: defence, threes, half strength. |
| 7. Parallel parsing | Done: all 30 seasons in about two minutes on four cores. |
| 8. Aging curve in the prior | Done as a shared curve; personal curves parked. |
| Player-tracking features for the prior | Done, in the tracking version. |
| Experiment 3: which prior is best? | Box score plus other seasons, by a wide margin. |
| Experiment 4: LeBron and KG with stacked stars | Answered. Overlap is real, but LeBron's Miami seasons move by 0.02 or less. Garnett's 2003-04 rates among the very best seasons on record. |
| Experiment 5: can defence have synergy? | No sign of it. Stacking rim protectors hints at the opposite, slightly diminishing returns (0.09 ± 0.03 more points allowed). |

## Caveats worth remembering

- **Error bars** were checked on about 20,000 hidden results from 2016-17 on: misses
  were as wide as claimed (ratio 0.99), if anything a touch narrower.
- **A player's playoff "team result"** belongs to all five players on the floor and is
  mostly luck. It is shown to explain the rating, not as a rating.
- The five prior settings, the overlap strength and the luck strength were set
  using all seasons, including the hidden games that score them. Relearning
  the settings without those games changed totals by about 1% in spot checks,
  and the gains are many standard errors, but exact sizes may be slightly
  flattering.
- Ratings describe what happened in a role. They are not trade values.
- A player who always shares the floor with the same teammate is hard to
  separate from him; that is what a wide ± means.
- Play-in games and three 2019-20 regular-season games are missing from the
  data source.

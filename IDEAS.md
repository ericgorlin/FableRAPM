# Ideas ledger

Every idea this project has had: what happened to it, and why. Sections:
[kept](#kept), [parked](#parked), [not tried yet](#not-tried-yet),
[where the original list went](#where-the-original-list-went).

**How things are scored.** Hide a fifth of all games, rate players on the
rest, predict every hidden possession from who was on the floor; repeat five
times. Scores ("points" below) are log-likelihood gains over knowing only the
season, home court and score. On the box version the full model gets **12,407**;
plain RAPM gets **8,772**. The ± is one standard error, clustered by game. A gap under two
standard errors is noise. Measured December 2026 on 1996-97 to 2025-26.

## Kept

| Idea | Effect | Notes |
|---|---|---|
| **Box score as the starting guess** | 1,070 ± 55 worse without it | Stats come from our own play-by-play. They explain most of offence and little of defence: the spread left unexplained falls from 2.5 to 0.7 points on offence, 2.1 to 1.4 on defence. |
| **Learning from other seasons** | 907 ± 47 worse without it | A player's level drifts from year to year instead of resetting. Neighbouring seasons also steady his box stats, which fixed five-game seasons reading as a collapse (Curry's 2019-20). |
| **Correcting for the score** | 368 ± 23 worse without it | Teams ease off with a lead. Also the main cure for underrated stars: a top-15 player comes out 0.64 points too low without it, 0.19 with it. (This counts better player ratings only, not what the score itself predicts.) |
| **Forgiving three-point luck, defence only** | +82 ± 11 | Half of each three's luck is removed. Costs about 0.1 on how the top five are rated. |
| **Overlap of high-usage scorers** ("there is only one ball") | +38 ± 8 | Lineups full of shot-takers score less than the sum of their parts: -0.25 points per 100 per squared SD, 8 SE from zero. Simulated leagues with no overlap give +0.01 ± 0.01. Moves regulars by at most about 0.25. What costs a lineup is needing the ball, not being good: stacking high-*value* offensive players costs nothing (-0.02 ± 0.03). |
| **A separate playoff rating** | good players gain about 13% ± 6% of their rating | Measured on hidden playoff games of all 30 seasons. A +10 player plays like +11.3; below-average players neither gain nor lose. A first pass rates everyone, the second applies the gain. Noisy season to season: six-season blocks range from -3% to +32%. |
| **His own playoff record** | +4 ± 2 on playoff games | Everyone gets a personal playoff adjustment, heavily shrunk: a typical regular moves 0.1 and hardly anyone more than 0.7. Re-tested with looser settings, which predicted hidden playoff games worse: 629 as is, 628 at 2.5 times the freedom, 620 at 5 times, 597 at 10 times, 626 with none. |
| **Career ratings** (`careers.py`) | - | Average, peak season, best five years in a row, best five of any, and wins added over the ninth or tenth man (who rates -2; 32 points make a win). The seasons were already fitted together, so a weighted average of them is the model's own best estimate. The ± needs the shared errors between seasons, which are worked out exactly. |
| **Wins added, in total and per game** | - | For seasons as well as careers. Per game leaves out games a player seems to have been hurt in: a regular gone for good before the fourth quarter with under half his usual playing time, about 2% of regulars' games. |
| **Playoff-specific lead and home effects** | - | A ten-point lead costs 1.6 points per 100 in the playoffs against 2.5 in the regular season; home court is worth 5.0 against 3.7. |
| **Tracking and hustle stats** | about +0.7% when forecasting | Deflections, contested shots, loose balls, charges, screens, drives, touches, passes, shots defended. Kept on a short leash: ten times less freedom than box stats. Deflections alone give nearly half the gain. |
| **Two versions that never mix** | - | Tracking exists from 2016-17, so that version is fitted on those seasons only. |
| **Season in progress** | - | 2026-27 comes from SportsDataverse, refreshed daily. |
| **A shared aging curve, for forecasts only** | +98 ± 7 when forecasting | A season that has not been played has no box scores, so something has to say what a year of age does. Not used in any rating: see Parked. |
| **Settings learned from data** | - | Five numbers, by maximum likelihood. Replaces `tune`. |
| **Own parser** | no games dropped | The `pbpstats` route lost 10-27% of games in some seasons when run without its web fallbacks. |

## Parked

| Idea | What happened |
|---|---|
| **Counting playoff games extra** | On hidden playoff games: +3 ± 1.5 at 1.5x, +5 ± 3 at 2x, -8 ± 9 at 5x. On all games: -3 ± 4, -20 ± 8, -294 ± 26. The separate playoff rating answers the question directly. |
| **Learning the playoff gain inside the model** | Doubled it, because a rating and the playoff possessions behind it share the same luck. Hence a constant measured on hidden games. |
| **A cutoff for who counts as a star** | The first version gave the top 11 regulars +1.5, fading out by the 30th. A hand-drawn line. The smooth rule predicts hidden playoff games about as well (-3 ± 2, with the cutoff having been chosen on the same games). |
| **Rebound chances and box-outs** | Season totals of things that only happen after a miss, so they leak results. With them, tracking looked worth 2.9% on hidden games while making forecasts worse. |
| **Giving tracking stats full freedom** | -82 ± 14 when forecasting: 30 extra weights, many near-duplicates. |
| **Original two-phase** (fit, then refit toward the first fit) | 13% worse than plain RAPM with one penalty for both phases; 0.6% better with each tuned (+20 ± 8 over 12 seasons). Passes over the same games are epochs of training: more of them means less regularization, not more knowledge. For a direction the data measure with strength d, one pass keeps d/(d+λ) of the raw signal and two keep 1-(λ/(d+λ))², the same as one pass with penalty λ²/(d+2λ). So shrinkage fades faster for players who play more, whether they are good or lucky. Stars stay 1.1 points too low, against 0.8 for plain RAPM and 0.1 to 0.3 for the new model (all ± 0.2). A second pass pays only if the first changes what it is asked: see the playoff gain and scorer overlap above. |
| **Last season's RAPM as the prior** | 8% better than plain RAPM (9,460). A good idea, overtaken by letting skill drift across all seasons. |
| **One aging curve for everybody, in the ratings** | Removed. It predicted hidden games of 2016-17 on barely better (13 ± 7 of 3,875) while marking down everyone under 22 and everyone over 37, by about 0.6 on average and up to 1.6. Each player's own box scores and lineup results trace his career instead. |
| **Personal aging curves** | A small personal trend helps by +13 ± 4, about 0.1%, at four times the cost; a larger one hurts (-43 ± 17). Letting skill move faster when young: +6 ± 2. When old: +1 ± 1. A box score already traces a career, so little is left to explain. |
| **One number per career** | The box score does all the year-to-year work and lineups add a single constant for the whole career. Fits worse than letting that part drift: log-likelihood -91 with neighbouring seasons' box scores blended in, -255 with each season's alone. Close, but players change in ways a box score misses. A constant plus drift is untested. |
| **Player form within a season** | Letting every player's level move between tenths of the season helps on hidden games of the same season (+47 ± 8 on offence, +26 ± 7 on defence), but looking only backwards it barely predicts his next tenth (+3.5 ± 1.7 at the best of nine settings) and not the rest of the season (-2 ± 2). Mostly his team's form, see below. |
| **Team form within a season** | It is teams that run hot and cold: one effect per team, side and tenth of the season beats one per player (+53 ± 10 on offence, +49 ± 9 on defence, 600 numbers a season instead of thousands). It lasts a little: looking only backwards, +7.7 ± 2.8 on the next tenth. But it does not make players better rated: re-rating them with team form removed changes hidden games by +6 ± 5 and next-season forecasts by 0 ± 4. So it is not in the ratings. Probably also what looked like pair chemistry. |
| **Reining in extreme stats** | The worry: nobody else has Wembanyama's stat line, so a straight-line formula may overshoot. Cutting every rate off at 3, 2.5 or 2 SD makes hidden games worse (-5 ± 3, -14 ± 5, -31 ± 7): extreme stats earn their credit. Capping only the bonus for very high usage gains +3 ± 2 to +5 ± 4, within noise; dropping it costs -10 ± 5. Left alone. |
| **Pair chemistry** | Rate individuals first, then give every pair of teammates its own effect. Within a season it helps on hidden games (+21 ± 6 of 3,863 on offence, nothing on defence). But it does not last: last season's pair effects do not predict this season's at all (-4 ± 4), and carrying them over adds nothing (+0.6 ± 1.6), across about 700 pairs a season. So it is something about that season, not two players who bring out the best in each other. |
| **Looser shrinkage for stars** (Student-t prior) | +10 ± 3 overall and +0.7 ± 0.8 for top-five stars. Real but too small to justify. Code kept in `model.star_scales`. |
| **Original superteam terms** (`--interactions`) | The sign-limited version set itself to zero in all six seasons tested, and predicted worse than plain (191 vs 278). Unrestricted: 94. |
| **Down-weighting garbage time** | 274 at half weight and 266 at zero, against 278 for plain RAPM. |
| **Up-weighting playoffs** | 275 at 1.5x, against 278. |
| **Time decay** (recent possessions count more) | The standard recipe for "how good is he now". Ours asks "how good was he then", so it looks both ways in time, and lets a player's level drift at a learned rate instead of picking a half-life. Benchmark, looking only backwards from mid-season, 2019-20 on: ridge RAPM on this and the three seasons before, best of six half-lives and three penalties, scores 561 on the next tenth of the season and 2,055 on the rest of it. Ours scores 693 and 2,573, or 610 and 2,242 without box scores. Half-lives of two years or more did best; under a year is clearly worse. |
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
7. **Predicting tonight's game** from ratings plus team form, which does carry over
   for about eight games.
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

- **How many free numbers?** In the tracking version there are 10,994 regular
  ratings (offence and defence for 5,497 player-seasons), but the prior ties
  them together so tightly that they use up only about 930 effective degrees of
  freedom, under one per player. Playoff extras add 4,378 more and use 23.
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

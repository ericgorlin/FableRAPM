# FableRAPM

Ratings for every NBA player since 1996-97, from one question: **how much does
his team outscore opponents when he is on the floor, once the other nine
players are accounted for?**

The statistic is called RAPM (regularised adjusted plus-minus). Ratings are in
points per 100 possessions compared with an average player, split into offence
and defence, for the regular season and for a playoff setting.

The aim is **how good was he**, not how good he will be. So a season's rating
uses the years on both sides of it, and past ratings can move as new games come
in. Time-decay RAPM, which only looks back, answers the other question.

There are two versions, and they never share data:

| Version | Seasons | Uses |
|---|---|---|
| `tracking` (default) | 2016-17 on | lineups, box scores, deflections and other tracking stats |
| `box` | 1996-97 on | lineups and box scores |

- **Every season since 1996-97, including the one in progress**, refreshed
  daily. More than 38,000 games and 7 million possessions, none lost to parsing. The
  ten players on the floor are worked out for every possession, and checked
  against the NBA's official box scores.
- **Better than plain RAPM at predicting games it has never seen**: by 49% in
  the tracking version and 41% in the box version. At forecasting a whole
  future season from the past, by 75% and 55%.
- **Every rating has a ±**, and the design choices that matter were tested on
  hidden games. [IDEAS.md](IDEAS.md) lists what was kept, what was parked, and
  why.

## Quick start

Python 3.10 or newer.

```bash
pip install -e .
```

```bash
fablerapm all
```

That downloads about 400 MB, parses 30 seasons, checks them, fits the model
and builds the web page. Expect 20 to 30 minutes on a laptop, most of it
spent on the page. Then:

```bash
fablerapm top 2025-26
```

```bash
fablerapm top 2024-25 --games playoffs
```

```bash
fablerapm top 2024-25 --games both --playoff-weight 50 --lower-bound 10
```

```bash
fablerapm top ever --by def --version box
```

```bash
fablerapm careers --version box
```

```bash
fablerapm player steph curry
```

```bash
fablerapm matchup "Steph Curry@2016-17, Klay Thompson@2016-17, Durant@2016-17, Iguodala@2016-17, Draymond Green@2016-17"
```

Open `explorer/index.html` for the interactive version (your own build lands in
`data/results/explorer/`): the
sortable tables of seasons and careers, career curves, and a switch for each adjustment. Every
combination of switches is a real refit.

To refresh the season in progress:

```bash
fablerapm update
```

A name shared by two players needs a season (`fablerapm player "mike
james@2017-18" --version box`).

## What comes out

`data/results/ratings_tracking.csv` and `ratings_box.csv`, one row per player per
season:

| Column | Meaning |
|---|---|
| `orapm`, `drapm`, `rapm` | offence, defence, total. Higher is better in all three |
| `orapm_sd`, `drapm_sd`, `rapm_sd` | the ±. By the model's own reckoning, the true value is within it about two times in three |
| `p_best` | chance he was the league's best that season, among regulars |
| `playoff_orapm`, `playoff_drapm`, `playoff_rapm` and their `_sd` | his level in the playoffs. Not playoff results alone: what we would expect of him there, moved by how he has done |
| `playoff_lift`, `playoff_record` | the two parts of that: the usual gain for someone that good, and his own playoff results |
| `playoff_result`, `playoff_result_se` | how much better or worse than expected his team did with him on the floor in the playoffs. Mostly luck, as the error shows |
| `playoff_..._cov` | how much error the regular and playoff ratings share, for putting a ± on a mix of the two |
| `playoff_off_poss`, `playoff_def_poss` | playoff possessions that season (also included in `off_poss`, `def_poss`) |
| `box_orapm`, `box_drapm` | the starting guess, before looking at lineups |
| `plain_orapm`, `plain_drapm`, `plain_rapm` | ordinary single-season RAPM, for comparison |
| `points_added` | rating times possessions played |
| `full_games`, `full_poss`, `full_playoff_games`, `full_playoff_poss` | games he finished and the possessions in them, for wins per game |
| `left_early` | games left out of those: a regular gone for good before the fourth quarter with under half his usual playing time, usually hurt |

`careers_tracking.csv` and `careers_box.csv` hold one row per player and `span`:
`career` is everything he played in that version, `peak` his single best
season, `row` his best five years in a row, `any` his five best seasons
wherever they fall. The rating columns are the same, as possession-weighted averages. Wins
added, in total or per game, are worked out from them (`careers.wins`, and
`ratings.season_wins` for single seasons).

`data/results/model_*.json` have the learned settings and box-score weights.

## How it works

1. **Parse** (`events.py`, `parse.py`). Three different raw feeds become one
   event stream, then a small state machine turns it into possessions, each
   with ten players and the points scored. Free throws are credited to
   whoever was on the floor for the foul.
2. **Starting guess** (`boxprior.py`). Shots, assists, steals, blocks and role
   suggest how good each player is, plus deflections, contested shots,
   drives and the like in the tracking version. His neighbouring seasons are
   blended in, so five games before an injury do not define a year.
3. **Lineup results** (`model.py`). One Bayesian model covers all seasons of a version.
   Each player's true level drifts from year to year, and possessions pull it
   away from the starting guess. How much to trust each source is learned.
   Seasons inform each other in both directions, so a past rating uses
   hindsight and the latest one can still shift.
4. **Corrections** (`evaluate.fit_model`). Playing with a lead, opponents'
   three-point luck, and lineups with too many shot-takers.
5. **Playoff rating** (`evaluate.playoff_ratings`). Above-average players
   gain about 13% of their rating in the playoffs. Everyone
   also gets a personal adjustment from his own playoff possessions, trusted
   only as far as their number allows.

The model is exact, not simulated. Players only interact within a season and
seasons only connect through the same player, so 7 million possessions reduce
to 30 linked blocks of about 1,000 unknowns that solve in seconds.
`tests/test_model.py` checks the shortcut against the textbook formula.

## Can you trust it?

`fablerapm validate` compares the parse with the NBA's official box scores,
player by player and game by game:

| Check | Result over 30 seasons |
|---|---|
| Regular-season and playoff games present | all but three, from 2019-20 |
| Points, assists, rebounds and so on match | at least 99.0%, usually above 99.8% |
| Plus-minus matches exactly | 92 to 97% of player-games, by season |
| Plus-minus within 2 points | at least 99.0%, usually 99.7% |

Most plus-minus gaps come from the free-throw rule above, not from wrong
lineups. The table leaves out games with technical free throws, which the
official number counts and this one does not. Separately, parsing 2023-24 from
two independent feeds gives the same ten players on more than 99.7% of possessions.

The ± was tested too: on hidden games of 2016-17 to 2025-26, players missed
their predicted results by as much as the ± says they should (ratio 0.99, where
1 is perfect), stars and playoff games included.

`fablerapm evaluate` reruns the comparison with other methods:

| Method | Unseen games | Unseen playoff games | A whole future season |
|---|---|---|---|
| **Tracking version, 2016-17 on** | **149** | **131** | **175** |
| Same, without tracking stats | 147 | 130 | 172 |
| Same, without any stats | 130 | 125 | 146 |
| Plain RAPM | 100 | 100 | 100 (125 using three seasons) |

| Method | Unseen games | Unseen playoff games | A whole future season |
|---|---|---|---|
| **Box version, 1996-97 on** | **142** | **139** | **155** |
| Same, without any stats | 129 | 134 | 142 |
| Stats only, no lineups | 113 | 104 | - |
| RAPM leaning on last season | 108 | 110 | - |
| Plain RAPM | 100 | 100 | 100 (121 using three seasons) |

The two tables cover different seasons, so do not compare across them. The
tracking gain on unseen games is slightly flattering, because season totals of
deflections and the like include the hidden games; about 0.7% is the fair
figure, from forecasts.

Plain RAPM is set to 100 in each column. It gets the home-court and score
corrections here too, so this is a fair fight. A few global settings were
learned from all seasons; see the caveats in [IDEAS.md](IDEAS.md).

## Limits

- It measures impact in the role a player had, not talent in a vacuum.
- Teammates who always play together are hard to tell apart. Look at the ±.
- Defence is less certain than offence, because box scores barely see it.
- A playoff rating is mostly the regular rating plus a sensible nudge. Playoff
  samples are small, and few players have enough to say more than that. Lists
  of playoff ratings only include people who played in them.
- The season in progress moves around, early on especially.
- The four to seven play-in games each year since 2020 are missing from the
  source, as are three regular-season games from 2019-20.
- `top`, the web page and `p_best` leave out players with little playing time.

## Data

Data: [SportsDataverse](https://sportsdataverse.org), CC BY 4.0, for tracking and
hustle stats, rosters, official box scores and the season in progress
([releases](https://github.com/sportsdataverse/sportsdataverse-data)).

Play-by-play up to 2025-26 comes from
[shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) and player names
from [nba_api](https://github.com/swar/nba_api). Everything is
stored under `data/`, which git ignores; set `FABLERAPM_DATA_DIR` or pass
`--data-dir` to move it.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

They run offline in under 30 seconds: hand-written plays for each possession
rule, real games from all three feeds, the solver against brute force, and a
made-up league pushed through the whole pipeline.

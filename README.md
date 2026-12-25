# FableRAPM

Ratings for every NBA player since 1996-97, from one question: **how much does
his team outscore opponents when he is on the floor, once the other nine
players are accounted for?**

The statistic is called RAPM (regularised adjusted plus-minus). Ratings are in
points per 100 possessions compared with an average player, split into offence
and defence.

- **37,983 games, 7.2 million possessions, no games lost to parsing.** The
  ten players on the floor are worked out for every possession, and checked
  against the NBA's official box scores.
- **42% better than plain RAPM at predicting games it has never seen**, and
  53% better at predicting a whole future season from the past.
- **Every rating has an honest ±**, and every design choice was tested on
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
and builds the web page. Expect 10 to 15 minutes on a laptop, about half of it
spent on the page. Then:

```bash
fablerapm top 2025-26
```

```bash
fablerapm top ever --by def
```

```bash
fablerapm player steph curry
```

```bash
fablerapm matchup "Curry@2016-17, Klay Thompson@2016-17, Durant@2016-17, Iguodala@2016-17, Draymond Green@2016-17"
```

Open `data/results/explorer/index.html` for the interactive version: the
player list, career curves, and a switch for each adjustment. Every
combination of switches is a real refit.

To add the current season's games so far (needs access to `cdn.nba.com`):

```bash
fablerapm update
```

`update` follows the NBA's public live feed but has not been run against the
real server yet, because it was unreachable from where this was built.

## What comes out

`data/results/ratings.csv`, one row per player per season:

| Column | Meaning |
|---|---|
| `orapm`, `drapm`, `rapm` | offence, defence, total. Higher is better in all three |
| `orapm_sd`, `drapm_sd`, `rapm_sd` | the ±. The true value is within it about two times in three |
| `p_best` | chance he was the league's best that season, among regulars |
| `box_orapm`, `box_drapm` | the starting guess, before looking at lineups |
| `plain_orapm`, `plain_drapm`, `plain_rapm` | ordinary single-season RAPM, for comparison |
| `points_added` | rating times possessions played |

`data/results/model.json` has the learned settings and box-score weights.

## How it works

1. **Parse** (`events.py`, `parse.py`). Three different raw feeds become one
   event stream, then a small state machine turns it into possessions, each
   with ten players and the points scored. Free throws are credited to
   whoever was on the floor for the foul.
2. **Starting guess** (`boxprior.py`). Shots, assists, steals, blocks, role
   and age suggest how good each player is. His neighbouring seasons are
   blended in, so five games before an injury do not define a year.
3. **Lineup results** (`model.py`). One Bayesian model covers all 30 seasons.
   Each player's true level drifts from year to year, and possessions pull it
   away from the starting guess. How much to trust each source is learned.
4. **Corrections** (`evaluate.fit_model`). Playing with a lead, opponents'
   three-point luck, and lineups with too many shot-takers.

The model is exact, not simulated. Players only interact within a season and
seasons only connect through the same player, so 7 million possessions reduce
to 30 linked blocks of about 1,000 unknowns that solve in seconds.
`tests/test_model.py` checks the shortcut against the textbook formula.

## Can you trust it?

`fablerapm validate` compares the parse with the NBA's official box scores,
player by player and game by game:

| Check | Result over 30 seasons |
|---|---|
| Regular-season and playoff games present | all of them |
| Points, assists, rebounds and so on match | at least 97.8%, usually above 99.8% |
| Plus-minus matches exactly | about 95% of player-games |
| Plus-minus within 2 points | at least 99.0%, usually 99.7% |

Most plus-minus gaps come from the free-throw rule above, not from wrong
lineups. The table leaves out games with technical free throws, which the
official number counts and this one does not. Separately, parsing 2023-24 from
two independent feeds gives the same ten players on 99.97% of possessions.

`fablerapm evaluate` reruns the comparison with other methods:

| Method | Unseen games | A whole future season |
|---|---|---|
| **Full model** | **142** | **153** |
| Full model without box scores | not rerun | 141 |
| Box score only | 113 | - |
| RAPM leaning on last season | 108 | - |
| Plain RAPM | 100 | 100 (121 using three seasons) |
| Original two-phase RAPM | 87 | - |

Plain RAPM is set to 100 in each column. It gets the home-court and score
corrections here too, so this is a fair fight.

## Limits

- It measures impact in the role a player had, not talent in a vacuum.
- Teammates who always play together are hard to tell apart. Look at the ±.
- Defence is less certain than offence, because box scores barely see it.
- The seven or so play-in games each year are missing from the source.

## Data

Play-by-play comes from [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data),
birth dates and official box scores from
[sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data), and
player names from [nba_api](https://github.com/swar/nba_api). Everything is
stored under `data/`, which git ignores; set `FABLERAPM_DATA_DIR` or pass
`--data-dir` to move it.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

They run offline in under 30 seconds: hand-written plays for each possession
rule, real games from all three feeds, the solver against brute force, and a
made-up league pushed through the whole pipeline.

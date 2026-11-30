# World Cup 2026: what really wins matches?

**Shot quality, not possession, drives results — and models built on group-stage data alone correctly called 75% of the knockout ties.**

An econometric working paper on all 104 matches of the 2026 FIFA World Cup, built in **Python (pandas, statsmodels)** and replicated in **Stata**.
📄 Full paper: [`FWC2026_Research_Paper.pdf`](FWC2026_Research_Paper.pdf)

---

## Question
Which performance indicators actually drive match results — and can early-tournament data forecast what happens later?
It's the same question a business asks about *quality* versus *volume* metrics (e.g. qualified pipeline vs. number of calls).

## Data
- Match statistics for **all 104 matches** (48 teams, ~80 variables per match)
- Reshaped into **208 team-match rows** (one row per team per match)
- Shoot-out winners added manually for drawn knockout ties

## What I did
1. **Audited the raw data before any modelling** — and found scraping errors:

   | Variable | Issue found | Action |
   |---|---|---|
   | `fouls_home/away` | Identical to accurate passes in 100% of rows | Dropped |
   | `big_chances_home/away` | Identical to box touches in 100% of rows | Dropped |
   | `corners_home/away` | Many missing / implausible values | Dropped |
   | Passes, crosses, duels… | Stored as text, e.g. `"467 (90%)"` | Split into count + % |

2. **Cleaned and reshaped** the data with a reusable script (team-match panel, numeric fields, outcome variables).
3. **Modelled goals and results:** OLS / Poisson goal models, logit and ordered-logit outcome models, clustered by match.
4. **Back-tested out of sample:** fitted models on the 72 group-stage matches only, then predicted the 32 knockout ties they had never seen.

## Key findings
- **75% of knockout ties predicted correctly** (24 of 32) by group-stage-only models, vs. 50% for a coin flip
- **Expected goals (xG) explains 48%** of goal variation vs. **40%** for raw shot counts; xG slope ≈ 1.06 (not significantly different from 1)
- **Possession has no effect once shot quality is controlled for** — even though winners averaged 56.2% vs 43.8% possession
- **+49% odds** of a better result for each extra shot on target relative to the opponent

## Visuals
| Back-test on knockout ties | Possession by result | Goals vs. xG |
|---|---|---|
| ![Back-test](backtest_knockouts.png) | ![Possession](possession_by_result.png) | ![Goals vs xG](goals_vs_xg.png) |

### More charts
| Tournament overview | Winning combination | Spain team profile |
|---|---|---|
| ![Overview](TournamentOverview.png) | ![Winning combo](TournamentWinningCombo.png) | ![Spain](Spain_Team_Profile.png) |

## Tools
Python (pandas, statsmodels, matplotlib) · Stata (replication of all models) · Excel

## Files
| File | Description |
|---|---|
| `FWC2026_Research_Paper.pdf` | Full working paper (17 pages) |
| `analysis.py` | Cleaning, reshaping, models and figures |
| `FWC_2026_analysis.do` | Stata replication of all models |
| `sample_match_stats.csv` | 20-row sample of the dataset (structure only) |
| `*.png` | Charts used in this README |

## How to run
```bash
pip install -r requirements.txt
python analysis.py
```
*Note: the full raw dataset is not included (third-party source); a small sample shows the structure.*

## Business takeaway
Measure **quality** before **volume**. Possession, like call counts or page views, looks important in raw numbers but disappears once you control for what actually creates value.

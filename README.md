# Baseball Aptitude Scores

**Live site: https://quinnpramsay.github.io/sat-baseball/**

An SAT-style rating for every MLB hitter and pitcher, 2021–2026, on a 0–1000 scale.

The SAT doesn't count right answers. It uses **item response theory (IRT)**: every
question has a measured difficulty, and your score is the ability that best explains
which questions you got right. Two students who took different test forms get
comparable scores. This project applies the same idea to baseball:

| SAT | Here |
|---|---|
| Test-taker | Hitter (or pitcher) |
| Question | A plate appearance against a pitcher **archetype** (or, for pitchers, a hitter archetype), not one specific opponent |
| Different test forms | Different schedules, parks, teams and situations |
| Answer key | **Graded Contact** (below) |
| Section scores | Contact, eye, barrels, solid contact, flares, within-grade edge |
| Score range | Score ± one standard error |

## How it works

1. **Question bank.** Pitcher-seasons are clustered (Gaussian mixture, BIC) into 40
   archetypes (24 RHP, 16 LHP) on height, release height and side, extension, arm
   angle, pitch mix, and fastball / breaking ball / offspeed velocity, spin and
   movement. Hitter-seasons are clustered into 26 archetypes on chase and zone-swing
   rate, whiff rate, exit velocity, launch angle, ground-ball and pull rate.
2. **Answer key: Graded Contact.** The same rules for hitters and pitchers, six
   sections per plate appearance (see the next section).
3. **Model.** A Rasch model per section, fit by penalized likelihood with an
   empirical-Bayes ability prior. Controls are estimated and then set to neutral:
   season, the 24 base-out states, times through the order, park, opposing team,
   catcher and umpire. RHP and LHP tests are linked through switch-hitter archetypes.
4. **Total score.** Expected wOBA on one standard test form (the league-wide
   archetype mix) in a neutral environment, scaled so an average regular
   (300+ PA/BF) is 500 and the most extreme player-season lands 25 points inside the
   scale. That works out to about 92 points per standard deviation for hitters and
   96 for pitchers.

## Graded Contact

Most stats grade a plate appearance by its result. Once the ball is in play, the
result depends heavily on fielders, the park and luck. Graded Contact grades the
contact itself, in two layers:

1. Strikeout? 2. Walk or HBP? (graded as they happened)
3. Barrel? 4. Solid? 5. Flare or burner? Otherwise weak. (**layer 1: the contact
   grade**, from Statcast's exit velocity / launch angle classes)
6. Better than its grade? (**layer 2**: the ball's xwOBA against the average ball in
   the same grade; a 112 mph barrel at 26° averages 1.99 xwOBA, a 98 mph barrel at
   32° averages 0.78)

The model learns, separately for hitters and pitchers, how much each layer is skill.
For hitters both layers count; for pitchers the grade carries almost all of it. Each
grade is worth its league-average xwOBA shifted by the player's within-grade edge.

| Graded Contact | Hitters | Pitchers |
|---|---|---|
| Odd vs even games, full-season reliability | 0.766 | 0.703 |
| Same player, next season (r) | 0.700 | 0.562 |
| Predicts next season (avg r with wOBA, xwOBA, RE24/PA) | 0.605 | 0.459 |
| Tracks home-park run level (r, want ≈ 0) | −0.020 | 0.046 |

### Optimal section weights

The total starts from each section's run value and then learns how much each section
counts (`src/section_weights.py`): one half of a player's games (odd/even) is used to
predict his actual wOBA in the other half. Same method for hitters and pitchers, each
with its own fitted weights. Effective share of the total:

| Section | Hitters | Pitchers |
|---|---|---|
| Strikeouts | 28% | 51% |
| Walks / HBP | 15% | 14% |
| Barrels | 32% | 15% |
| Solid contact | 9% | 8% |
| Flares / weak contact | 3% | 9% |
| Within-grade edge | 13% | 4% |

Against the run-value total alone: reliability +0.032 / +0.045 (hitters / pitchers),
next-season stability +0.032 / +0.045, next-season prediction +0.000 / +0.015 (CI
+0.001 to +0.029). Official scores: reliability 0.798 / 0.748, stability 0.731 / 0.607.

## How Graded Contact was chosen

### First build: true outcomes (v1)

Players with 300+ PA / batters faced in both seasons compared.

| Test | Hitters: score | Hitters: raw wOBA | Pitchers: score | Pitchers: raw wOBA |
|---|---|---|---|---|
| Odd vs even games, full-season reliability | **0.598** | 0.498 | **0.540** | 0.532 |
| Same player, next season (r) | **0.556** | 0.451 | **0.492** | 0.365 |
| Predicts next season's actual wOBA (r) | **0.486** | 0.451 | **0.408** | 0.365 (FIP-style 0.378) |
| Tracks home-park run level (r, want ≈ 0) | **−0.025** | 0.169 | **0.056** | 0.331 |

Section reliability: contact 0.90 / 0.81 (hitters / pitchers), eye 0.80 / 0.71,
power 0.79 / 0.33, hitting 0.39 / 0.15, gap 0.36 / 0.17. The ball-in-play sections
are mostly noise under true outcomes, which is the motivation for the next
experiment.

### Six ways to grade the same test

The same test graded six ways, always with one definition of success for hitters
and pitchers (`src/answer_keys.py`, `src/make_ensemble.py`), compared on the same
players by `src/compare.py` with 95% bootstrap intervals:

| | True (v1) | Contact quality | Expected (xwOBA) | RE24 | **Graded Contact** | Average of contact + expected |
|---|---|---|---|---|---|---|
| Hitters: reliability | 0.598 | 0.759 | 0.747 | 0.545 | **0.766** | 0.759 |
| Hitters: next-season stability | 0.556 | 0.688 | 0.681 | 0.530 | **0.700** | 0.690 |
| Hitters: prediction (avg of wOBA, xwOBA, RE24) | 0.514 | 0.577 | 0.597 | 0.521 | **0.605** | 0.595 |
| Pitchers: reliability | 0.540 | **0.717** | 0.646 | 0.388 | 0.703 | 0.692 |
| Pitchers: next-season stability | 0.492 | **0.587** | 0.529 | 0.306 | 0.562 | 0.565 |
| Pitchers: prediction (avg) | 0.420 | **0.472** | 0.453 | 0.314 | 0.459 | 0.466 |

**Graded Contact** is best of all six for hitters
(prediction +0.028 over contact quality, CI 0.016 to 0.040) and close behind contact
quality for pitchers (reliability −0.014, CI −0.028 to −0.002; prediction −0.013, CI
−0.027 to 0.002). It beats raw season xwOBA for hitters (prediction +0.026, CI 0.013 to
0.038) and on pitcher stability (+0.072, CI 0.036 to 0.108). RE24 is worst. Every
version is park-neutral (|r| ≤ 0.06), against 0.17 to 0.33 for raw wOBA.

## Next

- Defense and baserunning sections, weighted by their importance relative to hitting.
- 2PL slopes and the number of archetypes chosen by held-out fit.

## Running it

```
git clone https://github.com/quinnpramsay/sat-baseball && cd sat-baseball
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/download.py 2021 2026   # Statcast pitch data, ~1 hour
./run.sh                                     # archetypes, Graded Contact scoring, validation
./serve                                      # open the website at http://localhost:8000
```

`./serve` launches the website locally (`web/`). The leaderboard ranks players by the total
or by any one section ("Rank by"), filters by team, and has a Teams view: each team's
hitters and pitchers graded as a group, ranked by percentile among the 30 teams. Hitting =
hitters' scores weighted by PA for that team. Pitching = the rotation and the bullpen graded
separately (each weighted by batters faced within it; starts count toward the rotation,
relief outings toward the bullpen, openers count as starters), then averaged. Links: `?view=teams`, `?rank=barrel`,
`?view=teams&rank=p:contact`, or `#teams` / `#pitchers`. `python src/build_artifact.py`
packages the site into `results/artifact/` for the shareable Claude artifact. Pages: scores and reports (`index.html`), how the answer
key was tested (`testing.html`) and the undervalued-players test (`undervalued.html`). It builds
the player data into `web/data/` from your local results the first time, and again
whenever the scores change. `./serve 8080` uses another port.

`./rerun_all.sh` re-scores and re-validates every answer key and rebuilds the
comparison (about 2–3 hours).

Raw Statcast data and the full results/ folder stay on your machine and are not part of this
repository. Only the site's derived score files (`web/data/`) are committed, so GitHub Pages can
serve the site; it redeploys automatically when anything in `web/` changes on main.

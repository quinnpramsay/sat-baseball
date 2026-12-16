# Baseball Aptitude Scores

**Live site: https://quinnpramsay.github.io/sat-baseball/**

An SAT-style rating for every MLB hitter and pitcher, 2021–2026, on a 0–1000 scale, plus
Triple-A players on the same scale, linked through bridge players.

The SAT doesn't count right answers. It uses **item response theory (IRT)**: every
question has a measured difficulty, and your score is the ability that best explains
which questions you got right. Two students who took different test forms get
comparable scores. This project applies the same idea to baseball:

| SAT | Here |
|---|---|
| Test-taker | Hitter (or pitcher) |
| Question | A plate appearance against a pitcher **archetype** (or, for pitchers, a hitter archetype), not one specific opponent |
| Different test forms | Different schedules, parks, teams and situations |
| Answer key | Hitters: **the xwOBA outcome**, each PA's xwOBA. Pitchers: **xFIP**, each PA's xFIP weight (below) |
| Sections | One: the answer is a single number, no levels |
| Score range | Score ± one standard error |

## How it works

1. **Question bank.** Pitcher-seasons are clustered (Gaussian mixture, BIC) into 40
   archetypes (24 RHP, 16 LHP) on height, release height and side, extension, arm
   angle, pitch mix, and fastball / breaking ball / offspeed velocity, spin and
   movement. Hitter-seasons are clustered into 26 archetypes on chase and zone-swing
   rate, whiff rate, exit velocity, launch angle, ground-ball and pull rate.
2. **Answer keys.** One number per plate appearance. Hitters, the xwOBA outcome:
   strikeout 0, walk / HBP its wOBA value (0.70), ball in play Statcast's xwOBA.
   Pitchers, xFIP: strikeout −2, walk / HBP +3, fly ball 13 × league HR/FB, other
   balls in play 0. Same model, questions, controls and no-pull rule for both.
3. **Model.** A Rasch model per section, fit by penalized likelihood with an
   empirical-Bayes ability prior. Controls are estimated and then set to neutral:
   season, the 24 base-out states, times through the order, park, opposing team,
   catcher and umpire. RHP and LHP tests are linked through switch-hitter archetypes.
4. **Total score.** Expected wOBA on one standard test form (the league-wide
   archetype mix) in a neutral environment, scaled so an average regular
   (300+ PA/BF) is 500: about 93 points per standard deviation for hitters and
   96 for pitchers.
5. **Scoring rule.** No pull toward the average once a test is complete (100+ PA/BF).
   Under 100 the score keeps the pull and the site shows it in grey. See below.

## The answer keys (v10, official): xwOBA for hitters, xFIP for pitchers

Every plate appearance answers one question, with one number:

* **Hitters: the xwOBA outcome** (`answer_keys.py` key `xwoba`). Strikeout 0, walk or HBP its
  wOBA value, ball in play Statcast's expected wOBA from exit velocity and launch angle
  (untracked batted balls, 0.35%, left out). Enters the model as a fraction of 2.1.
* **Pitchers: xFIP** (key `xfip`). The plate appearance's share of
  13·FB·lgHR/FB + 3·(BB+HBP) − 2·K: strikeout −2, walk or HBP +3, fly ball 13 × MLB HR/FB for
  the season (fly balls = Statcast fly balls + popups + any home run; HR/FB 12.7–14.9%), grounder
  or liner 0. Enters the model as (weight + 2) / 5. The same values grade Triple-A.

One quasi-binomial Rasch model per test (`score.py --key xwoba`, `score.py --key xfip --side
pitcher`), same archetype questions and environment controls. The total is the expected answer
per plate appearance on the standard test, on the 0–1000 scale; complete tests are re-scored
with no pull (`src/no_pull.py`, `src/official.py`). The site also shows each score as the stat:
xwOBA, or xFIP = 4.196 BF per inning × weight per BF + 3.15 (FanGraphs constant), so the
average comes out at 4.12.

Why xFIP for pitchers: v9 graded pitchers by xwOBA allowed, and it failed the
measurability test (a pitcher's own unpulled xwOBA allowed predicted his next season worse
than league average; log-loss change −1.8 × 10⁻⁴). xFIP passes (+2.0).

| Complete tests → next MLB season, r of score with next… | wOBA | xwOBA | xFIP |
|---|---|---|---|
| Hitters, v7 (Graded Contact, pulled) | .489 | .623 | |
| Hitters, **v10 (xwOBA outcome)** | **.480** | **.611** | |
| Pitchers, v7 | .363 | .413 | .422 |
| Pitchers, v9 (xwOBA allowed) | .295 | .342 | .320 |
| Pitchers, **v10 (xFIP)** | **.281** | **.336** | **.491** |

Odd vs even games: hitters .555; pitchers .531 (v9 .339, v8 .568, v7 .563). For pitchers, v10
best predicts next season's xFIP and is weakest on next season's actual wOBA allowed: xFIP leaves
out contact quality, which is noisy but not all luck.

## Graded Contact (v5–v8, the previous answer key)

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

### No pull once the test is complete (v8, on Graded Contact)

The Rasch fit pulls every player toward the average, more for small samples. The official
rule (`src/no_pull.py`, applied by `src/official.py`): a complete test (100+ PA or batters
faced) is re-scored from the player's own answers, with questions and environment held at
their calibrated values and no pull. Incomplete tests keep the pull and are shown in grey.

Removing the pull from all six sections does not work: for pitchers the contact sections
are mostly luck, and unpulled they pin many pitchers at 0 or 1000. So a section counts only
if a player's own unpulled result in one season predicts his next season's answers on that
section better than "league average" does (log loss, same rule for both sides; ×10⁴):

| Section | Hitters | Pitchers |
|---|---|---|
| Strikeouts | +75.5 kept | +19.8 kept |
| Walks / HBP | +27.0 kept | +7.8 kept |
| Barrels | +74.9 kept | −16.3 dropped |
| Solid contact | −6.7 dropped | −19.4 dropped |
| Flares | −17.0 dropped | −19.4 dropped |
| Within-grade edge | −0.1 dropped | −1.2 dropped |

Dropped sections count as average for everyone, so pitchers are scored on strikeouts and
walks. The kept sections' weights are learned as before (`src/section_weights.py` method:
one half of a player's games predicts his actual wOBA in the other half, halves scored
without the pull). Effective share of the total: hitters strikeouts 33%, walks 20%, barrels
47%; pitchers strikeouts 78%, walks 22%.

The cost of no pull, complete tests predicting the next MLB season (correlation of total
score with next-season wOBA): hitters 0.489 (v7, pulled) → 0.459 (v8); pitchers 0.363 →
0.339. Odd/even reliability: hitters 0.641 → 0.597, pitchers 0.563 → 0.568. v7 (six
sections, pulled) is kept in `results/` for comparison.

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

## Minor leagues

Triple-A players take the same test: the same archetype questions, the same Graded Contact
key, the same 0–1000 scale and scoring rule. Every Triple-A game from 2023 is included; in
2022 only the Pacific Coast League parks and Charlotte tracked batted balls, so the other 2022
games (no exit velocity or launch angle) are left out. Baseball Savant tracks no other level
except the Single-A Florida State League; with Double-A and High-A untracked, Single-A would
be linked across a gap by very few bridge players, so it is not scored.

Minor-league questions are easier (a Triple-A pitcher is not as tough as an MLB pitcher of the
same archetype) and the environment differs (ball, parks, automated strike zone). Both are
measured through **bridge players**, the journeymen who play in MLB and Triple-A in the same
season (`src/minors.py`, engine `src/irt_bridge.py`):

- A bridge pitcher is a calibrated question for hitters. His own difficulty is measured against
  MLB hitters whose scores are fixed, so the Triple-A hitters he faces are measured against a
  known question. Bridge hitters do the same for pitchers.
- Bridge players also carry their MLB evidence into Triple-A, which measures how hard
  Triple-A opponents are.
- Every Triple-A opponent gets his own difficulty; season, park, team, catcher and umpire
  effects are estimated and removed. Everything calibrated on MLB stays fixed, so **MLB
  scores do not change**.

About half of Triple-A plate appearances involve a bridge player. Each player-season gets a
Triple-A score from his Triple-A plate appearances only, by the MLB rule (no pull at 100+,
pulled toward the MLB average below), so the same answers give the same score in Triple-A or MLB.

Tested by predicting bridge players' and call-ups' actual MLB results from their Triple-A
scores (`src/validate_minors.py`; full tables on the testing page). Gap = actual minus predicted
xwOBA, in scale points (positive: score too low):

| Held-out bridge players, same season | Hitters | Pitchers |
|---|---|---|
| Triple-A score, official rule | −22 | −30 |
| Their own MLB score (in-sample) | −29 | −35 |
| Naive: Triple-A PAs treated as MLB | −161 | −91 |

A Triple-A score reads bridge players about as well as their own MLB score does; without the
bridge they would be badly overrated. Call-ups who earn 150+ the next season beat their scores
(hitters +74, pitchers +38), more than MLB part-timers picked the same way (+40, +32).

## Next

- Defense and baserunning sections, weighted by their importance relative to hitting.
- 2PL slopes and the number of archetypes chosen by held-out fit.

## Running it

```
git clone https://github.com/quinnpramsay/sat-baseball && cd sat-baseball
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/download.py 2021 2026   # Statcast pitch data, ~1 hour
./run.sh                                     # archetypes, Graded Contact scoring, validation
./run_minors.sh                              # Triple-A on the same scale (~3 hours)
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

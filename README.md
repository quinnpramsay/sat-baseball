# Baseball Aptitude Scores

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
| Section scores | Contact, eye, power, hitting, gap |
| Score range | Score ± one standard error |

## How it works

1. **Question bank.** Pitcher-seasons are clustered (Gaussian mixture, BIC) into 40
   archetypes (24 RHP, 16 LHP) on height, release height and side, extension, arm
   angle, pitch mix, and fastball / breaking ball / offspeed velocity, spin and
   movement. Hitter-seasons are clustered into 26 archetypes on chase and zone-swing
   rate, whiff rate, exit velocity, launch angle, ground-ball and pull rate.
2. **Answer key (v1).** The true outcome of each plate appearance, split into five
   sections: contact (K), eye (BB/HBP), power (HR), hitting (hit on ball in play) and
   gap (XBH on non-HR hit).
3. **Model.** A Rasch model per section, fit by penalized likelihood with an
   empirical-Bayes ability prior. Controls are estimated and then set to neutral:
   season, the 24 base-out states, times through the order, park, opposing team,
   catcher and umpire. RHP and LHP tests are linked through switch-hitter archetypes.
4. **Total score.** Expected wOBA on one standard test form (the league-wide
   archetype mix) in a neutral environment, scaled so an average regular
   (300+ PA/BF) is 500 and the most extreme player-season lands 25 points inside the
   scale. That works out to about 97 points per standard deviation.

## Results (v1, true outcomes)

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

## Answer-key experiment

The same test graded four ways (`src/answer_keys.py`), compared on the same
players by `src/compare.py` with 95% bootstrap intervals:

| | True outcomes (v1) | Contact quality | Expected outcomes | RE24 |
|---|---|---|---|---|
| Hitters: reliability | 0.598 | **0.759** | 0.747 | 0.545 |
| Hitters: next-season stability | 0.556 | **0.688** | 0.681 | 0.530 |
| Hitters: prediction (avg of wOBA, xwOBA, RE24) | 0.514 | 0.577 | **0.597** | 0.521 |
| Pitchers: reliability | 0.540 | **0.717** | 0.646 | 0.388 |
| Pitchers: next-season stability | 0.492 | **0.587** | 0.529 | 0.306 |
| Pitchers: prediction (avg) | 0.420 | **0.472** | 0.453 | 0.314 |

- **Pitchers: contact quality** wins every test (reliability +0.071 over expected, CI 0.052 to 0.094).
- **Hitters: expected outcomes** predicts next season best (+0.020 over contact quality,
  CI 0.005 to 0.036); reliability and stability are a tie. It also beats raw season
  xwOBA (prediction +0.018, CI 0.009 to 0.028), which v1 did not.
- **RE24** is worst: base-out sequencing adds luck, especially for pitchers.
- Every key is park-neutral (|r| ≤ 0.06), against 0.17 to 0.33 for raw wOBA.

## Next

- Adopt the winners: expected outcomes for hitters, contact quality for pitchers.
- Defense and baserunning sections, weighted by their importance relative to hitting.
- 2PL slopes and the number of archetypes chosen by held-out fit.

## Running it

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/download.py 2021 2026   # Statcast pitch data, ~1 hour
./run.sh                                     # archetypes, scoring, validation
```

Data and results are kept locally and are not part of this repository.

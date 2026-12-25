# SAT-style baseball ratings: plan and decisions

Goal: give every MLB hitter and pitcher a 0-1000 score that measures how good
they are the way the SAT measures a student: with Item Response Theory, so the
score does not depend on which "test form" (schedule, park, team, situation)
the player happened to get.

## Decisions (agreed 2026-12-01)

| Question | Decision |
|---|---|
| Seasons | 2021-2026, regular season |
| Score unit | one score per player-season, equated across years |
| What's tested (v1) | hitting and pitching only |
| Answer key (v1) | **true outcomes** of each plate appearance |
| Scale | 0-1000, average regular = 500, every score has a +/- band and a percentile |
| Hitters vs pitchers | two separate tests, each on its own 0-1000 scale |
| Small samples | everyone is scored; < 100 PA/BF flagged "incomplete test"; pitchers' own PAs excluded |
| Archetype features | hand, height, release height, release side, extension, arm angle, pitch mix, velo, spin, movement |

## Decisions (v11, 2026-12-25)

| Question | Decision |
|---|---|
| Answer key | **wOBA** for hitters and pitchers, one fixed set of weights (MLB 2021-26 pooled) for every season and level |
| Question | archetype + park (venue, all seasons) + temperature + wind (+ humidity if supplied) |
| Across years | seasons equated through returning players (consecutive seasons linked in the fit) |
| Across levels | MLB, Triple-A and Double-A in one bridge model; Double-A from Stats API play-by-play |

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 0 | `src/download.py`, `src/players.py`, `src/umpires.py`, `src/weather.py` | Statcast pitch data, player bios, home-plate umpires, park and game weather |
| 0 | `src/prepare.py` | one slim pitch table; pitch families; drops position players pitching |
| 1 | `src/archetypes.py` | pitcher archetypes = hitters' questions |
| 1 | `src/batter_archetypes.py` | batter archetypes = pitchers' questions |
| 2-5 | `src/score.py` | answer key, IRT fit, standard form, 0-1000 scale |
| 6 | `src/validate.py` | reliability, stability, prediction, fairness |

## Model notes

- Five sections per test (sequential tree over each PA): contact (K), eye (BB/HBP),
  power (HR), hitting (hit on balls in play), gap (XBH on non-HR hits).
- Rasch (1-parameter) IRT per section. Free 2PL slopes were unstable on real data
  (pitcher-walk slopes ranged 0.03-3.6), so 2PL is an experiment, not the default.
- Environment controls are estimated and then set to neutral: season, 24 base-out
  states, times through the order, park-season, opposing team-season,
  catcher-season and umpire (contact and eye sections).
- RHP and LHP questions are linked through switch-hitter archetypes (always the
  platoon edge, so the same question for both hands). Hitters are linked the same
  way, since switch hitters face both sides.
- Composite = expected wOBA on one standard form (league-wide archetype mix,
  2021-2026 pooled) at a neutral environment, converted to 0-1000.

## Deferred (user asked to keep these for later)

1. **Answer-key experiments**: after the true-outcome build, compare
   (a) contact quality (EV/LA), (b) expected outcomes (xwOBA-type), and
   (c) RE24 ("24 outcomes": run value by base-out state), using the validation
   suite to pick the best.
2. **Defense and baserunning**: add them as new sections later, then scale
   them by their importance relative to hitting when they're combined into the composite.

## Other experiments to try

- 2PL with strong slope shrinkage vs Rasch, judged on held-out log-likelihood.
- Number of archetypes picked by held-out predictive fit instead of BIC.
- Bat-tracking features (2024+) for batter archetypes.

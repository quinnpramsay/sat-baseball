"""Build the testing page (web/testing.html) from the result CSVs."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES.parent / "web" / "testing.html"
KEYS = ["true", "contact", "expected", "re24", "graded", "ensemble", "weighted"]
NAME = {"true": "True outcomes (v1)", "contact": "Contact quality", "expected": "Expected outcomes",
        "re24": "RE24 run value", "graded": "Graded Contact", "ensemble": "Ensemble (average)",
        "weighted": "Graded Contact, weighted",
        "raw xwoba": "Raw season xwOBA"}
SHORT = {"true": "True", "contact": "Contact", "expected": "Expected", "re24": "RE24", "graded": "Graded", "weighted": "Weighted",
         "ensemble": "Average", "raw xwoba": "Raw xwOBA"}
METRICS = [("reliability", "Reliability (odd vs even games)"), ("stability", "Same player, next season"),
           ("predict woba", "Predicts next-season wOBA"), ("predict xwoba", "Predicts next-season xwOBA"),
           ("predict re24", "Predicts next-season RE24/PA"), ("predict avg", "Prediction, average of 3"),
           ("park r", "Tracks home-park run level")]
TAGS = {"true": "v1_true_outcomes", "contact": "v2_contact_quality", "expected": "v3_expected_outcomes",
        "re24": "v4_re24", "graded": "v5_graded_contact",
        "weighted": "v7_graded_weighted"}

comp = pd.read_csv(RES / "comparison.csv")
diffs = pd.read_csv(RES / "comparison_diffs.csv")


def val(side, who, metric):
    r = comp[(comp["side"] == side) & (comp["measure"] == who) & (comp["metric"] == metric)]
    return None if r.empty else r.iloc[0]


def fmt(x):
    return f"{x:.3f}".replace("-", "−")


def main_table(side):
    cols = KEYS + ["raw xwoba"]
    head = "".join(f'<th class="num">{SHORT[c]}</th>' for c in cols)
    body = []
    for m, label in METRICS:
        vals = {c: val(side, c, m) for c in cols}
        keyvals = {c: vals[c]["value"] for c in KEYS}
        best = (min(keyvals, key=lambda c: abs(keyvals[c])) if m == "park r"
                else max(keyvals, key=keyvals.get))
        cells = []
        for c in cols:
            v = vals[c]
            if v is None:
                cells.append('<td class="num dim">—</td>')
                continue
            cls = "num best" if c == best else ("num base" if c == "raw xwoba" else "num")
            ci = f'<span class="ci">{fmt(v["lo"])}–{fmt(v["hi"])}</span>' if m == "reliability" else ""
            cells.append(f'<td class="{cls}">{fmt(v["value"])}{ci}</td>')
        body.append(f"<tr><th scope=\"row\">{label}</th>{''.join(cells)}</tr>")
    n_yy = int(val(side, "true", "stability")["n"])
    n_rel = int(val(side, "true", "reliability")["n"])
    n_pk = int(val(side, "true", "park r")["n"])
    unit = "PA" if side == "hitter" else "batters faced"
    note = (f"{n_rel:,} player-seasons with 150+ {unit} in each half for reliability; {n_yy:,} pairs of "
            f"consecutive seasons with 300+ {unit} for stability and prediction; {n_pk:,} player-seasons for park.")
    return (f'<div class="tablebox"><table><thead><tr><th>Test</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div><p class="muted">{note}</p>')


def diff_table(side, vs, keys, metrics):
    rows = []
    for k in keys:
        cells = []
        for m, _ in metrics:
            r = diffs[(diffs["side"] == side) & (diffs["key"] == k) & (diffs["vs"] == vs) & (diffs["metric"] == m)]
            if r.empty:
                cells.append('<td class="num dim">—</td>')
                continue
            r = r.iloc[0]
            better = r["diff"] < 0 if m == "park r" else r["diff"] > 0
            sig = (r["lo"] > 0 or r["hi"] < 0)
            tag = ("win" if better else "loss") if sig else "tie"
            cells.append(f'<td class="num {tag}">{"+" if r["diff"] >= 0 else ""}{fmt(r["diff"])}'
                         f'<span class="ci">{fmt(r["lo"])} to {fmt(r["hi"])}</span></td>')
        rows.append(f'<tr><th scope="row">{NAME[k]}</th>{"".join(cells)}</tr>')
    head = "".join(f'<th class="num">{lab}</th>' for _, lab in metrics)
    return (f'<div class="tablebox"><table><thead><tr><th>Key</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def section_rel():
    rows = []
    order = [("true", ["power", "hitting", "gap"]), ("contact", ["barrel", "solid", "flare"]),
             ("expected", ["xbbe"]), ("graded", ["within"]), ("re24", ["re24"])]
    lab = {"power": "HR", "hitting": "Hit on ball in play", "gap": "XBH on hit", "barrel": "Barrel",
           "solid": "Solid contact", "flare": "Flare / burner", "xbbe": "xwOBA on contact", "re24": "Run value",
           "within": "xwOBA beyond contact class"}
    for k, secs in order:
        r = pd.read_csv(RES / f"reliability_{TAGS[k]}.csv")
        for s in secs:
            h = r[(r["side"] == "hitter") & (r["measure"] == f"{s}_score")]["full_reliability"].iloc[0]
            p = r[(r["side"] == "pitcher") & (r["measure"] == f"{s}_score")]["full_reliability"].iloc[0]
            rows.append(f'<tr><td>{NAME[k]}</td><td>{lab[s]}</td><td class="num">{fmt(h)}</td>'
                        f'<td class="num">{fmt(p)}</td></tr>')
    return ('<div class="tablebox"><table><thead><tr><th>Key</th><th>Batted-ball section</th>'
            '<th class="num">Hitters</th><th class="num">Pitchers</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def v(side, who, m):
    return fmt(val(side, who, m)["value"])


DIFF_METRICS = [("reliability", "Reliability"), ("stability", "Next season"), ("predict avg", "Prediction avg"),
                ("park r", "Park |r|")]

html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which Answer Key Grades Best</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: single reading column of findings, verdict first, then evidence tables. Same answer-sheet identity as the score report. */
:root {{
  --paper: #f3eee2; --sheet: #fbf8f1; --ink: #26231d; --muted: #675f52; --rule: #ddd4c2;
  --accent: #24466b; --accent-soft: rgba(36,70,107,.11); --loss: #a3432b; --loss-soft: rgba(163,67,43,.10);
  color-scheme: light;
  --font-display: "Archivo", "Helvetica Neue", Arial, sans-serif;
  --font-body: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}}
* {{ box-sizing: border-box; }}
html {{ accent-color: var(--accent); caret-color: var(--accent); scrollbar-color: #c8bea9 var(--paper); }}
::selection {{ background: rgba(36,70,107,.18); color: var(--ink); }}
a {{ color: var(--accent); text-underline-offset: 3px; }}
body {{ background: var(--paper); color: var(--ink); font-family: var(--font-body); font-size: 16px; line-height: 1.55; margin: 0; }}
.wrap {{ max-width: 980px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 32px 56px; display: grid; gap: 36px; }}
.eyebrow {{ font-size: 14px; font-weight: 600; color: var(--ink); margin: 0 0 6px; }}
.meta {{ margin: 10px 0 0; font-size: 14px; color: var(--muted); }}
h1 {{ font-family: var(--font-display); font-weight: 800; font-size: clamp(32px, 5vw, 46px); line-height: 1.02; letter-spacing: -0.015em; margin: 32px 0 12px; text-wrap: balance; }}
h2 {{ font-family: var(--font-display); font-weight: 700; font-size: 22px; margin: 0 0 10px; text-wrap: balance; }}
p {{ max-width: 68ch; margin: 0 0 10px; }}
.lede {{ color: var(--muted); }}
.verdict {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
.v {{ background: var(--sheet); border: 1px solid var(--rule); border-radius: 8px; padding: 16px; min-width: 0; }}
.v .who {{ font-size: 13px; font-weight: 600; color: var(--muted); margin-bottom: 8px; }}
.v .pick {{ font-family: var(--font-display); font-weight: 800; font-size: 22px; line-height: 1.15; margin: 0 0 4px; color: var(--accent); }}
.v.drop .pick {{ color: var(--loss); }}
.v p {{ font-size: 14px; margin: 0; }}
.keys {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; }}
.keys div {{ min-width: 0; }}
.keys b {{ display: block; font-family: var(--font-display); font-size: 16px; margin-bottom: 2px; }}
.keys span {{ font-size: 14px; color: var(--muted); }}
.tablebox {{ overflow-x: auto; border: 1px solid var(--rule); border-radius: 8px; background: var(--sheet); }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 14px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: top; white-space: nowrap; }}
thead th {{ font: 500 11px var(--font-mono); letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }}
tbody th {{ font-weight: 500; }}
tr:last-child th, tr:last-child td {{ border-bottom: 0; }}
.num {{ text-align: right; }}
.best {{ background: var(--accent-soft); color: var(--accent); font-weight: 600; }}
.base {{ color: var(--muted); }}
.dim {{ color: var(--muted); }}
.win {{ color: var(--accent); font-weight: 600; }}
.loss {{ color: var(--loss); font-weight: 600; }}
.tie {{ color: var(--muted); }}
.ci {{ display: block; font: 11px var(--font-mono); color: var(--muted); font-weight: 400; }}
.muted {{ color: var(--muted); font-size: 13px; margin-top: 8px; }}
.two {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 24px; }}
.two > div {{ min-width: 0; }}
ul {{ padding-left: 20px; margin: 0; display: grid; gap: 8px; max-width: 70ch; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--muted); margin-bottom: 8px; }}
.site-nav {{ display: flex; flex-wrap: wrap; gap: 6px 22px; padding-top: 18px; font: 500 14px var(--font-body); }}
.site-nav a {{ color: var(--muted); text-decoration: none; padding-bottom: 3px; border-bottom: 2px solid transparent; }}
.site-nav a:hover {{ color: var(--ink); }}
.site-nav a[aria-current="page"] {{ color: var(--accent); border-bottom-color: var(--accent); }}
</style>
</head>
<body>
<div class="wrap">
<nav class="site-nav" aria-label="Site"><a href="index.html">Scores</a><a href="testing.html" aria-current="page">How it was tested</a><a href="undervalued.html">Undervalued players</a></nav>
<header>
  <h1>Which Answer Key Grades Best</h1>
  <p class="lede">The same test (40 pitcher archetypes, 26 hitter archetypes, the same environment controls) was graded six ways (plus an optimally weighted version of Graded Contact), always with one definition of success shared by hitters and pitchers. Each version was refit on odd and even games separately, then checked against the following season on the same players, with 95% bootstrap intervals on every difference.</p>
</header>

<section class="verdict" aria-label="Verdict">
  <div class="v"><div class="pick">Graded Contact, weighted</div><div class="who">The official score</div>
    <p>Graded Contact's six sections, with each section's weight in the total learned from the data. Most reliable and most stable on both sides (reliability {v('hitter','weighted','reliability')} / {v('pitcher','weighted','reliability')}); for pitchers it also predicts next season best of all seven ({v('pitcher','weighted','predict avg')}).</p></div>
  <div class="v"><div class="pick">Graded Contact</div><div class="who">The answer key, before weighting</div>
    <p>Contact class plus xwOBA within the class. Best of all six for hitters (reliability {v('hitter','graded','reliability')}, prediction {v('hitter','graded','predict avg')}) and close behind contact quality for pitchers (reliability {v('pitcher','graded','reliability')} vs {v('pitcher','contact','reliability')}).</p></div>
  <div class="v drop"><div class="pick">RE24 and averaging</div><div class="who">Dropped</div>
    <p>RE24 is worst everywhere. Averaging the contact and expected scores is never best on either side.</p></div>
</section>

<section>
  <h2>The seven versions</h2>
  <div class="keys">
    <div><b>True outcomes (v1)</b><span>What happened: K, walk/HBP, HR, hit on a ball in play, extra bases.</span></div>
    <div><b>Contact quality</b><span>K and walks as v1. Batted balls graded by Statcast contact class: barrel, solid, flare/burner, or weak/topped/under.</span></div>
    <div><b>Expected outcomes</b><span>K and walks as v1. Each batted ball graded by its xwOBA from exit velocity and launch angle.</span></div>
    <div><b>RE24 run value</b><span>One section: the change in run expectancy across the 24 base-out states, plus runs scored.</span></div>
    <div><b>Graded Contact</b><span>Contact quality's barrel, solid and flare sections, plus one more: each ball's xwOBA compared with the average for its contact class. A 112 mph barrel beats a 98 mph barrel. Each test learns how much of that detail is skill.</span></div>
    <div><b>Graded Contact, weighted</b><span>Same answer key and sections. Starting from the run-value total, the weights on each section are learned from how well they predict the player's actual wOBA in his other half of games. Same method for hitters and pitchers; each side gets its own fitted weights.</span></div>
    <div><b>Ensemble (average)</b><span>The contact-quality and expected-outcomes scores averaged 50/50, the same for everyone. No new model.</span></div>
  </div>
</section>

<section>
  <h2>Hitters</h2>
  <div class="legend"><span>Highlighted: best of the seven versions.</span><span>Raw season xwOBA shown for reference.</span><span>Park row: closer to 0 is fairer.</span></div>
  {main_table('hitter')}
</section>

<section>
  <h2>Pitchers</h2>
  <div class="legend"><span>Correlations flipped so higher is better (a high score means few runs allowed).</span></div>
  {main_table('pitcher')}
</section>

<section>
  <h2>Gain over v1, with 95% intervals</h2>
  <div class="legend"><span class="win">Green: significantly better</span><span class="loss">Red: significantly worse</span><span>Grey: interval includes zero</span></div>
  <div class="two">
    <div><p class="eyebrow">Hitters</p>{diff_table('hitter', 'true', ['contact', 'expected', 're24', 'graded', 'ensemble', 'weighted'], DIFF_METRICS)}</div>
    <div><p class="eyebrow">Pitchers</p>{diff_table('pitcher', 'true', ['contact', 'expected', 're24', 'graded', 'ensemble', 'weighted'], DIFF_METRICS)}</div>
  </div>
</section>

<section class="two">
  <div>
    <h2>Optimal weights vs run-value weights</h2>
    <p>Positive means the weighted total is ahead. Weights for the reliability test come from other players only.</p>
    <p class="eyebrow">Hitters</p>{diff_table('hitter', 'graded', ['weighted'], DIFF_METRICS)}
    <p class="eyebrow" style="margin-top:14px">Pitchers</p>{diff_table('pitcher', 'graded', ['weighted'], DIFF_METRICS)}
    <h2 style="margin-top:28px">Head to head: Graded Contact vs its two parts</h2>
    <p>Positive means Graded Contact is ahead.</p>
    <p class="eyebrow">Hitters</p>{diff_table('hitter', 'contact', ['graded'], DIFF_METRICS).replace('<th scope="row">Graded Contact</th>', '<th scope="row">vs contact</th>')}{diff_table('hitter', 'expected', ['graded'], DIFF_METRICS).replace('<th scope="row">Graded Contact</th>', '<th scope="row">vs expected</th>')}
    <p class="eyebrow" style="margin-top:14px">Pitchers</p>{diff_table('pitcher', 'contact', ['graded'], DIFF_METRICS).replace('<th scope="row">Graded Contact</th>', '<th scope="row">vs contact</th>')}{diff_table('pitcher', 'expected', ['graded'], DIFF_METRICS).replace('<th scope="row">Graded Contact</th>', '<th scope="row">vs expected</th>')}
  </div>
  <div>
    <h2>Against raw season xwOBA</h2>
    <p>Raw xwOBA is the strongest simple stat here, so it is the real bar. v1 lost to it for hitters (prediction {fmt(diffs.query("side=='hitter' and key=='true' and vs=='raw xwoba' and metric=='predict avg'")['diff'].iloc[0])}). Graded Contact clears it:</p>
    <p class="eyebrow">Hitters</p>{diff_table('hitter', 'raw xwoba', ['graded'], DIFF_METRICS[1:3])}
    <p class="eyebrow" style="margin-top:14px">Pitchers</p>{diff_table('pitcher', 'raw xwoba', ['graded'], DIFF_METRICS[1:3])}
    <p class="muted">Raw xwOBA also follows the home park (r {v('hitter','raw xwoba','park r')} hitters, {v('pitcher','raw xwoba','park r')} pitchers); the model scores do not.</p>
  </div>
</section>

<section class="two">
  <div>
    <h2>Why it comes out this way</h2>
    <ul>
      <li><b>Results on balls in play are mostly luck and defense.</b> Under v1 the hit-on-ball-in-play section has reliability {fmt(pd.read_csv(RES/'reliability_v1_true_outcomes.csv').query("side=='pitcher' and measure=='hitting_score'")['full_reliability'].iloc[0])} for pitchers. Grading the contact itself removes that noise.</li>
      <li><b>Hitters own their exit velocity.</b> The fine-grained xwOBA grade keeps that skill, so expected outcomes predicts hitters best.</li>
      <li><b>Pitchers mostly control the type of contact, not its exact speed.</b> Exact EV against a pitcher is mostly noise, and the coarse contact classes average it out.</li>
      <li><b>Graded Contact keeps both.</b> Its contact-class sections carry what pitchers control, and its within-class section carries the extra exit-velocity skill hitters own. For pitchers the within-class section is mostly noise (reliability {fmt(pd.read_csv(RES/'reliability_v5_graded_contact.csv').query("side=='pitcher' and measure=='within_score'")['full_reliability'].iloc[0])}), which is the small price they pay against pure contact quality.</li>
      <li><b>RE24 adds sequencing.</b> A single with the bases loaded is worth more than one with them empty, but who comes up in those spots is luck. That noise drowns the skill, worst of all for pitchers.</li>
      <li><b>Strikeouts and walks are graded the same way in every version except RE24</b> (reliability about 0.90 / 0.81 for K and 0.80 / 0.71 for walks), so every difference above comes from how batted balls are graded.</li>
    </ul>
  </div>
  <div>
    <h2>Batted-ball section reliability</h2>
    {section_rel()}
    <p class="muted">Odd vs even games, stepped up to a full season.</p>
  </div>
</section>

<section>
  <h2>Caveats</h2>
  <ul>
    <li>Park fairness does not separate the keys: every version is within ±0.06 of zero, against 0.17–0.33 for raw wOBA.</li>
    <li>Prediction is judged on three targets because each key has a built-in edge on one of them (expected outcomes on next-season xwOBA, for example). The average of the three is the fair summary, and the picks above hold on actual next-season wOBA alone.</li>
    <li>RE24 here sums Statcast run-expectancy changes over each plate appearance, so it also includes steals and wild pitches during the at-bat.</li>
    <li>Some spread estimates were still moving by a few percent when they hit the 10-round limit. This applies to all four keys alike and is small next to the gaps above.</li>
  </ul>
</section>
</div>
</body>
</html>
"""

OUT.write_text(html)
print("wrote", OUT, len(html) // 1024, "KB")

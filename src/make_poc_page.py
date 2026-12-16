"""Build web/undervalued.html (the proof of concept) from poc_undervalued.py's output.
Usage: python src/make_poc_page.py [tag]"""
import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
import official as O  # noqa: E402
TAG = sys.argv[1] if len(sys.argv) > 1 else O.TAG   # the official scores
OUT = ROOT / "web" / "undervalued.html"

d = json.loads((RES / f"poc_undervalued_{TAG}.json").read_text())
H, P = d["hitter"], d["pitcher"]
pts = lambda x: f"{x * 1000:+.0f}"          # wOBA -> points of wOBA (.010 = 10 points)
e = html.escape


def grp(side, group, who):
    return next(g for g in d[side]["groups"] if g["group"] == group and g["who"] == who)


def ci(g):
    return f'<span class="ci">{g["lo"] * 1000:+.0f} to {g["hi"] * 1000:+.0f}</span>' if g["lo"] is not None else ""


def group_table(side):
    whos = ["all", "stayed", "moved", "moved to a better park", "moved to a worse park"]
    if side == "pitcher":
        whos += ["moved to a better defense", "moved to a worse defense"]
    rows = []
    for who in whos:
        u, o = grp(side, "undervalued", who), grp(side, "overvalued", who)
        rows.append(f"<tr><th scope=row>{who.capitalize()}</th>"
                    f"<td class=num>{u['n']}</td><td class=num>{pts(u['gap'])}</td><td class=num><b>{pts(u['change'])}</b>{ci(u)}</td>"
                    f"<td class=num>{o['n']}</td><td class=num>{pts(o['gap'])}</td><td class=num><b>{pts(o['change'])}</b>{ci(o)}</td></tr>")
    return ("<div class=tablebox><table><thead><tr><th></th><th class=num colspan=3>Undervalued (top 20% gap)</th>"
            "<th class=num colspan=3>Overvalued (bottom 20%)</th></tr><tr><th>Who</th>"
            "<th class=num>Players</th><th class=num>Gap</th><th class=num>Next year</th>"
            "<th class=num>Players</th><th class=num>Gap</th><th class=num>Next year</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def player_table(side, under=True, n=12):
    x = pd.read_csv(RES / f"poc_{side}_{TAG}.csv")
    x = x[x["moved"]]
    x = x.head(n) if under else x.tail(n).iloc[::-1]
    unit = "wOBA" if side == "hitter" else "wOBA allowed"
    rows = []
    for r in x.itertuples():
        good = 1 if side == "hitter" else -1
        delta = good * (r.woba_next - r.woba)
        cls = "win" if delta > 0.005 else "loss" if delta < -0.005 else ""
        rows.append(f"<tr><td class=name>{e(r.name)}</td><td class=num>{r.season}</td>"
                    f"<td>{e(r.team)} → {e(r.team_next)}</td><td class=num>{r.score:.0f}</td>"
                    f"<td class=num>{r.woba * 1000:.0f}</td><td class=num>{r.implied * 1000:.0f}</td>"
                    f"<td class=num>{r.woba_next * 1000:.0f}</td><td class='num {cls}'><b>{delta * 1000:+.0f}</b></td></tr>")
    return (f"<div class=tablebox><table><thead><tr><th>Player</th><th class=num>Season</th><th>Moved</th>"
            f"<th class=num>Score</th><th class=num>{unit}</th><th class=num>Score says</th>"
            f"<th class=num>Next year</th><th class=num>Change</th></tr></thead><tbody>" + "".join(rows)
            + "</tbody></table></div>")


def r2(side, k):
    return f'{d[side]["prediction"][k]["r2"]:.3f}'


def gain(side):
    g = d[side]["prediction"]["aptitude adds over xwOBA + regression (R2 gain)"]
    return f'{g["value"]:+.3f} (95% interval {g["lo"]:+.3f} to {g["hi"]:+.3f})'


def real(side):
    lo = d[side]["prediction"]["aptitude adds over xwOBA + regression (R2 gain)"]["lo"]
    return ", clearly above zero" if lo > 0.0005 else ", borderline: the interval touches zero"


fc = lambda side, k: f'{d[side]["forecast_movers_mae_points_of_woba"][k]:.1f}'
hu, ho, pu, po = grp("hitter", "undervalued", "all"), grp("hitter", "overvalued", "all"), grp("pitcher", "undervalued", "all"), grp("pitcher", "overvalued", "all")
pbd, pwd = grp("pitcher", "undervalued", "moved to a better defense"), grp("pitcher", "undervalued", "moved to a worse defense")
gbs = H["groundball_blind_spot"]
# verdict on "adds beyond xwOBA + regression": real if the 95% interval of the R2 gain is above 0
_adds = {side: d[side]["prediction"]["aptitude adds over xwOBA + regression (R2 gain)"]["lo"] > 0.0005 for side in ("hitter", "pitcher")}
beyond_verdict, beyond_cls = {(True, True): ("Slightly", "some"), (False, True): ("Pitchers only", "some"),
                              (True, False): ("Hitters only", "some"), (False, False): ("No", "no")}[(_adds["hitter"], _adds["pitcher"])]

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can the Score Find Undervalued Players?</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root {{
  --paper: #f3eee2; --sheet: #fbf8f1; --ink: #26231d; --muted: #675f52; --rule: #ddd4c2;
  --accent: #24466b; --accent-soft: rgba(36,70,107,.11); --loss: #a3432b; color-scheme: light;
  --font-display: "Archivo", "Helvetica Neue", Arial, sans-serif;
  --font-body: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}}
html {{ accent-color: var(--accent); caret-color: var(--accent); scrollbar-color: #c8bea9 var(--paper); }}
::selection {{ background: rgba(36,70,107,.18); color: var(--ink); }}
* {{ box-sizing: border-box; }}
body {{ background: var(--paper); color: var(--ink); font-family: var(--font-body); font-size: 16px; line-height: 1.55; margin: 0; }}
a {{ color: var(--accent); text-underline-offset: 3px; }}
.wrap {{ max-width: 1040px; margin: 0 auto; padding: 0 max(16px, env(safe-area-inset-left, 0px)) 64px; }}
.site-nav {{ display: flex; flex-wrap: wrap; gap: 6px 22px; padding-top: 18px; font: 500 14px var(--font-body); }}
.site-nav a {{ color: var(--muted); text-decoration: none; padding-bottom: 3px; border-bottom: 2px solid transparent; }}
.site-nav a:hover {{ color: var(--ink); }}
.site-nav a[aria-current="page"] {{ color: var(--accent); border-bottom-color: var(--accent); }}
h1 {{ font-family: var(--font-display); font-weight: 800; font-size: clamp(32px, 5vw, 46px); line-height: 1.02; letter-spacing: -0.015em; margin: 32px 0 12px; text-wrap: balance; }}
h2 {{ font-family: var(--font-display); font-weight: 800; font-size: 24px; margin: 44px 0 10px; text-wrap: balance; }}
h3 {{ font-family: var(--font-display); font-weight: 700; font-size: 17px; margin: 24px 0 8px; }}
p {{ max-width: 68ch; margin: 0 0 12px; text-wrap: pretty; }}
.lede {{ color: var(--muted); }}
.findings {{ display: grid; gap: 1px; background: var(--rule); border: 1px solid var(--rule); border-radius: 8px; overflow: hidden; margin-top: 24px; }}
.finding {{ background: var(--sheet); padding: 16px 18px; display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 4px 24px; align-items: baseline; }}
.finding b.t {{ font-size: 16px; }}
.finding p {{ grid-column: 1 / -1; margin: 0; color: var(--muted); font-size: 15px; }}
.verdict {{ font: 600 13px var(--font-body); white-space: nowrap; }}
.yes {{ color: var(--accent); }} .some {{ color: #8a6414; }} .no {{ color: var(--loss); }}
.tablebox {{ overflow-x: auto; border: 1px solid var(--rule); border-radius: 8px; background: var(--sheet); margin: 10px 0 8px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 15px; font-variant-numeric: tabular-nums; }}
th {{ font: 500 12px var(--font-body); color: var(--muted); text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
tbody th {{ font: 500 14px var(--font-body); color: var(--ink); }}
td {{ padding: 8px 12px; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
tr:last-child td, tr:last-child th {{ border-bottom: 0; }}
.num {{ text-align: right; }}
td.name {{ font-weight: 500; }}
.ci {{ display: block; font: 12px var(--font-mono); color: var(--muted); font-weight: 400; }}
.win {{ color: var(--accent); }} .loss {{ color: var(--loss); }}
.two {{ display: grid; grid-template-columns: minmax(0, 1fr); gap: 8px; }}
.two > div {{ min-width: 0; }}
.note {{ font-size: 14px; color: var(--muted); }}
ul {{ padding-left: 20px; margin: 0; display: grid; gap: 8px; max-width: 70ch; }}
</style>
</head>
<body>
<div class="wrap">
<nav class="site-nav" aria-label="Site"><a href="index.html">Scores</a><a href="testing.html">How it was tested</a><a href="undervalued.html" aria-current="page">Undervalued players</a></nav>
<h1>Can the Score Find Undervalued Players?</h1>
<p class="lede">A player's results (his wOBA) depend on his park, his defense and luck; his aptitude score does not. When the two disagree, which one is right about next year? Each player is flagged using one season only, then checked against the next. Players with 300+ PA or batters faced in both seasons, 2021–2026.</p>
<p class="note">Scores are the official ones: hitters graded by xwOBA, pitchers by xFIP. Gap = the wOBA his score implies minus the wOBA he posted, in points of wOBA (.010 = 10 points). Positive = his results understated his skill. For pitchers, “better” means less wOBA allowed.</p>

<div class="findings">
  <div class="finding"><b class="t">Undervalued players rebound, overvalued players fall back</b><span class="verdict yes">Yes</span>
    <p>The most undervalued 20% of hitters gained {pts(hu['change'])} points of wOBA the next year (they were {pts(hu['gap'])} below their score); the most overvalued lost {pts(ho['change'])}. Pitchers: {pts(pu['change'])} and {pts(po['change'])}.</p></div>
  <div class="finding"><b class="t">Better than what teams already have</b><span class="verdict {beyond_cls}">{beyond_verdict}</span>
    <p>Most of that rebound is regression to the mean plus the public xwOBA “luck” gap. On its own the score explains next-year change about as well as xwOBA (R² {r2('hitter','aptitude gap')} vs {r2('hitter','public xwOBA luck gap')} for hitters, {r2('pitcher','aptitude gap')} vs {r2('pitcher','public xwOBA luck gap')} for pitchers). On top of both, it adds: pitchers {gain('pitcher')}{real('pitcher')}, hitters {gain('hitter')}{real('hitter')}. The hitter score is built from xwOBA, so it mostly repeats what xwOBA already says; the pitcher score is built from xFIP, which xwOBA does not capture.</p></div>
  <div class="finding"><b class="t">Undervalued pitchers rebound most behind a better defense</b><span class="verdict yes">Yes, small sample</span>
    <p>Undervalued pitchers who moved to a better defense gained {pts(pbd['change'])} {ci(pbd).replace('<span class="ci">','(').replace('</span>',')')}; those who moved to a worse one, {pts(pwd['change'])} {ci(pwd).replace('<span class="ci">','(').replace('</span>',')')}. Only {pbd['n']} and {pwd['n']} pitchers.</p></div>
  <div class="finding"><b class="t">A better park makes undervalued players rebound more</b><span class="verdict no">Not detected</span>
    <p>Moving to a friendlier or tougher park made no measurable difference for hitters or pitchers. The rebound happens wherever they go: it is mostly luck evening out, not the new situation.</p></div>
  <div class="finding"><b class="t">Forecasting a traded player's next season</b><span class="verdict some">Slightly better</span>
    <p>Average miss in points of wOBA for players who changed teams. Hitters: last year's wOBA {fc('hitter','same wOBA as last year')}, regressed {fc('hitter',"last year's wOBA, regressed")}, aptitude score {fc('hitter','aptitude score')}, score + new park {fc('hitter','aptitude score + new park')}. Pitchers: {fc('pitcher','same wOBA as last year')}, {fc('pitcher',"last year's wOBA, regressed")}, {fc('pitcher','aptitude score')}, {fc('pitcher','aptitude score + new park')}.</p></div>
</div>

<h2>What happened next year</h2>
<p>Average change in wOBA the following season, in points (95% interval below). Undervalued players should rise; overvalued players should fall.</p>
<div class="two">
  <div><h3>Hitters</h3>{group_table('hitter')}</div>
  <div><h3>Pitchers</h3>{group_table('pitcher')}</div>
</div>

<h2>Undervalued players who changed teams</h2>
<p>The biggest gaps where the score said “better than his numbers,” and what he did for his new team.</p>
<div class="two">
  <div><h3>Hitters</h3>{player_table('hitter')}</div>
  <div><h3>Pitchers</h3>{player_table('pitcher')}</div>
</div>

<h2>Overvalued players who changed teams</h2>
<p>The score said “worse than his numbers.”</p>
<div class="two">
  <div><h3>Hitters</h3>{player_table('hitter', under=False, n=8)}</div>
  <div><h3>Pitchers</h3>{player_table('pitcher', under=False, n=8)}</div>
</div>

<h2>Read this before acting on it</h2>
<ul>
  <li><b>Moves are not random.</b> Teams choose whom to trade for and sign, so movers differ from stayers in ways this test can't see.</li>
  <li><b>Small groups.</b> The moved-to-a-better-defense result rests on {pbd['n']} pitchers; treat it as a lead, not a law.</li>
  <li><b>One known blind spot.</b> Hitters who hit lots of grounders (often fast runners) beat their scores by about {gbs['value'] * 1000:.0f} points of wOBA more than fly-ball hitters the next year ({gbs['lo'] * 1000:+.0f} to {gbs['hi'] * 1000:+.0f}; top vs bottom fifth by groundball rate). Speed is barely in the grading.</li>
  <li><b>Park factors</b> use all six seasons pooled per park, so one season's luck in a park doesn't leak in. Team defense uses only the season the player is flagged in.</li>
</ul>
</div>
</body>
</html>
"""
OUT.write_text(page)
print("wrote", OUT)

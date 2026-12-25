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


def minors_section():
    """Minor-league link: posterior-predictive tests from validate_minors.py (if run)."""
    import json
    f = RES / "validation_minors.json"
    if not f.exists():
        return ""
    V = pd.DataFrame(json.loads(f.read_text()))
    official = "rule"
    pri = {"rule": "Official rule: no pull at 100+, MLB average below", "mlb": "Pulled toward the MLB average, everyone",
           "level_age": "Pulled toward level and age, everyone", "flat": "No pull, everyone"}

    def get(side, group):
        r = V[(V["side"] == side) & (V["group"] == group)]
        return None if r.empty else r.iloc[0]

    def pts(x):
        return "" if x is None or pd.isna(x) else f"{x:+.0f}".replace("-", "−")

    def oe(x):
        return "" if x is None or pd.isna(x) else f"{x:.2f}"

    def r3(x):
        return "" if x is None or pd.isna(x) else f"{x:.2f}"

    def row(label, g, cls=""):
        h, p = get("hitter", g), get("pitcher", g)
        cells = []
        for r in (h, p):
            if r is None:
                cells += ["<td></td>"] * 4
                continue
            cells += [f'<td class="num">{int(r["players"]):,}</td>', f'<td class="num">{pts(r["gap_in_points"])}</td>',
                      f'<td class="num">{oe(r.get("xwoba_obs_over_exp", r.get("xfip_obs_over_exp")))}</td>', f'<td class="num">{r3(r.get("player_r_pred_actual"))}</td>']
        return f'<tr{cls}><th scope="row">{label}</th>{"".join(cells)}</tr>'

    head = ('<thead><tr><th></th><th class="num" colspan="4">Hitters</th><th class="num" colspan="4">Pitchers</th></tr>'
            '<tr><th>Score used</th>' + ('<th class="num">Players</th><th class="num">Gap (pts)</th><th class="num">Answers obs/exp</th>'
                                         '<th class="num">r</th>') * 2 + '</tr></thead>')
    lab = lambda p: pri[p]
    t1 = [row(lab(p), f"held-out bridge players, bridged score, prior={p}",
              ' class="best"' if p == official else "") for p in pri]
    t1.append(row("Naive: minor-league PAs treated as MLB", "held-out bridge players, naive score (no bridge)"))
    t1.append(row("Their own MLB score (in-sample, a ceiling)", "same players, their own MLB score (in-sample)", ' class="base"'))
    t2 = [row(lab(p), f"call-ups who earn 150+ next season, prior={p}", ' class="best"' if p == official else "")
          for p in pri]
    t2.append(row("MLB part-timers (under 150) who earn 150+ next season", "baseline: MLB part-timers (<150) who earn 150+ next season", ' class="base"'))
    t2b = [row(lab(p), f"call-ups: minors-only season -> next MLB season, prior={p}", ' class="best"' if p == official else "")
           for p in pri]
    t2b.append(row("Naive: minor-league PAs treated as MLB", "call-ups, naive score (no bridge)"))
    t2b.append(row("MLB part-timers' MLB score, next season", "baseline: MLB part-timers' MLB score -> next MLB season", ' class="base"'))

    import official as O
    secs_of = {side: O.key(side).sections for side in ("hitter", "pitcher")}   # each test's sections
    sh = []
    for side in ("hitter", "pitcher"):
        for p in pri:
            r = get(side, f"minors split-half (all players), prior={p}")
            if r is None:
                continue
            ll = sum(r[f"{s}_logloss"] for s in secs_of[side])
            sh.append((side, p, r, ll))
    best_ll = {side: min(x[3] for x in sh if x[0] == side) for side in ("hitter", "pitcher")} if sh else {}
    t3 = []
    for side, p, r, ll in sh:
        t3.append(f'<tr{" class=\"best\"" if p == official else ""}><th scope="row">{side.title()}s · {pri[p]}</th>'
                  + "".join(f'<td class="num">{oe(r[f"{s}_obs_over_exp"])}</td>' for s in secs_of[side])
                  + f'<td class="num">{1000 * (ll - best_ll[side]):+.1f}</td></tr>'.replace("+0.0", "0.0"))
    caption = {"hitter": "", "pitcher": ""}
    tb = lambda rows: f'<div class="tablebox"><table>{head}<tbody>{"".join(rows)}</tbody></table></div>'
    return f"""
<section id="minors">
  <h2>Minor leagues: does a Triple-A 450 mean an MLB 450?</h2>
  <p>Minor leaguers are put on the MLB scale through bridge players, who play in both in the same season (see <a href="index.html#minor-leagues">how</a>). Each test below takes a player's minor-league score, predicts what he should do on the MLB test he actually took (the real MLB questions, parks and situations), and compares the prediction with what happened. <b>Gap</b> = actual minus predicted xwOBA per PA, in scale points: positive means the players did better in MLB than their score said, so the score was too low. <b>Answers obs/exp</b> = answers that happened (xwOBA, or xFIP weight) over answers predicted. <b>r</b> = correlation of predicted and actual MLB xwOBA, players with 50+ MLB PA.</p>
  <p>Triple-A scores follow the MLB rule (see <a href="#no-pull">the scoring rule</a>): from 100 PA or batters faced, the player's own results with no pull; under 100, pulled toward the MLB average. Every test also shows three alternatives: everyone pulled toward the MLB average, everyone pulled toward players of the same level and age, and no pull for anyone. Every score uses the official answer keys (xwOBA outcome for hitters, xFIP for pitchers).</p>
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">1. Held-out bridge players, same season</h3>
  <p>Bridge players (20+ PA in MLB and in the minors) split into five groups. For each group the link was rebuilt without that group's MLB data, the group was scored from its minor-league plate appearances only, and those scores predicted its MLB plate appearances.</p>
  {tb(t1)}
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">2. Call-ups, next season</h3>
  <p>A minors-only season predicts the player's MLB plate appearances the next season. Teams choose whom to call up and whom to keep up, using more than one season of information, so the fair comparison is MLB players picked the same way: part-timers who earned a bigger role the next year.</p>
  {tb(t2)}
  <p class="muted">All call-ups, including those who got only a few plate appearances:</p>
  {tb(t2b)}
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">3. Every minor leaguer: one half of his games predicts the other</h3>
  <p>The tests above only see players who reached MLB. This one covers everyone: a score from odd-numbered games predicts even-numbered games at the same level, and back. Observed over expected events (1.00 is perfect) and log-loss against the best prior (0 is best).</p>
  <div class="tablebox"><table><thead><tr><th>Prior</th><th class="num">Answers obs/exp</th><th class="num">Log-loss vs best (×1000)</th></tr></thead><tbody>{"".join(t3)}</tbody></table></div>
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">What it shows</h3>
  <ul>
    <li><b>The bridge works.</b> With no pull for anyone, held-out bridge players land {pts(get("hitter", "held-out bridge players, bridged score, prior=flat")["gap_in_points"])} (hitters) and {pts(get("pitcher", "held-out bridge players, bridged score, prior=flat")["gap_in_points"])} (pitchers) points from what they did in MLB. Without the bridge (minor-league plate appearances treated as MLB ones) the gap is {pts(get("hitter", "held-out bridge players, naive score (no bridge)")["gap_in_points"])} and {pts(get("pitcher", "held-out bridge players, naive score (no bridge)")["gap_in_points"])}.</li>
    <li><b>The official rule</b> misses held-out bridge players by {pts(get("hitter", "held-out bridge players, bridged score, prior=rule")["gap_in_points"])} (hitters) and {pts(get("pitcher", "held-out bridge players, bridged score, prior=rule")["gap_in_points"])} (pitchers). Their own MLB scores, predicting the very plate appearances they came from, miss by {pts(get("hitter", "same players, their own MLB score (in-sample)")["gap_in_points"])} and {pts(get("pitcher", "same players, their own MLB score (in-sample)")["gap_in_points"])}. So a Triple-A score reads these players about as well as their MLB score does, and the shared offset does not come from the bridge. Pulling everyone toward the level-and-age average fits the typical minor leaguer best within the minors (test 3) but reads low for anyone good enough to reach MLB: teams promote players on information one season of data doesn't have.</li>
    <li><b>Call-ups beat their scores</b>: those who earn 150+ the next season by {pts(get("hitter", "call-ups who earn 150+ next season, prior=rule")["gap_in_points"])} (hitters) and {pts(get("pitcher", "call-ups who earn 150+ next season, prior=rule")["gap_in_points"])} (pitchers), against {pts(get("hitter", "baseline: MLB part-timers (<150) who earn 150+ next season")["gap_in_points"])} and {pts(get("pitcher", "baseline: MLB part-timers (<150) who earn 150+ next season")["gap_in_points"])} for MLB part-timers picked the same way. Young players improve, and teams pick them on more than one season. The extra gap over the baseline (both tests, about 15–20 points) is a sign that a single Triple-A season undersells the players who stick.</li>
    <li><b>2022 is partial.</b> Only the Pacific Coast League parks and Charlotte tracked batted balls in 2022; games elsewhere have no exit velocity or launch angle and are left out. Double-A, High-A and Single-A are not scored: Double-A and High-A have no public tracking, and the Florida State League (the one tracked Single-A league) would be linked across that gap by very few bridge players.</li>
  </ul>
</section>
"""


def no_pull_section():
    """The answer keys and the scoring rule: v7 -> ... -> v11 (no_pull.py)."""
    import json
    import official as O
    f = RES / "no_pull_tests.json"
    if not f.exists():
        return ""
    T = json.loads(f.read_text())
    T8 = json.loads((RES / "no_pull_tests_v8.json").read_text())
    T9 = json.loads((RES / "no_pull_tests_v9.json").read_text())
    f10 = RES / "no_pull_tests_v10.json"
    T10 = json.loads(f10.read_text()) if f10.exists() else None
    OFF = json.loads((RES / f"official_{O.TAG}.json").read_text())
    names = {"contact": "Strikeouts", "eye": "Walks / HBP", "barrel": "Barrels", "solid": "Solid contact",
             "flare": "Flares", "within": "Within-grade edge"}
    st = T8["section_test"]
    cell = lambda r: (f'<td class="num">{r["gain_x1e4"]:+.1f}</td><td>{"kept" if r["keep"] else "dropped"}</td>').replace("-", "−")
    t1 = "".join(f'<tr><th scope="row">{names[s]} (v8)</th>{cell(st["hitter"]["sections"][s])}{cell(st["pitcher"]["sections"][s])}</tr>'
                 for s in names)
    x9, x11 = T9["section_test"], T["section_test"]
    c9 = lambda side: cell(x9[side]["sections"]["xwoba"]).replace("dropped", "fails")
    t1 += f'<tr><th scope="row">xwOBA outcome (v9, both tests)</th>{c9("hitter")}{c9("pitcher")}</tr>'
    if T10 is not None:
        x10 = T10["section_test"]
        t1 += (f'<tr><th scope="row">v10: xwOBA (hitters), xFIP (pitchers)</th>'
               f'{cell(x10["hitter"]["sections"]["xwoba"])}{cell(x10["pitcher"]["sections"]["xfip"])}</tr>')
    s11 = {side: O.key(side).sections[0] for side in ("hitter", "pitcher")}
    t1 += (f'<tr class="best"><th scope="row">v11: wOBA, park and weather in the question, seasons equated</th>'
           f'{cell(x11["hitter"]["sections"][s11["hitter"]])}{cell(x11["pitcher"]["sections"][s11["pitcher"]])}</tr>')
    sp = T["spread"]
    V = ("v7", "v8", "v9", "v10", "v11")
    t2 = ""
    for band in sp["hitter"]:
        c = []
        for side in ("hitter", "pitcher"):
            a = sp[side][band]
            c += [f'<td class="num">{a["sd_" + v]:.0f}</td>' for v in V]
        t2 += f'<tr><th scope="row">{band.replace("-", "–").rstrip("–") + ("+" if band.endswith("-") else "")}</th>{"".join(c)}</tr>'
    ns = {(r["side"], r["group"]): r for r in T["next_season"]}
    labs = {side: [r["group"] for r in T["next_season"] if r["side"] == side] for side in ("hitter", "pitcher")}
    t3 = {}
    for side in ("hitter", "pitcher"):
        rows = ""
        for lab in labs[side]:
            r = ns[(side, lab)]
            rows += (f'<tr{" class=\"best\"" if "official" in lab else ""}><th scope="row">{lab}</th>'
                     + "".join(f'<td class="num">{abs(r[k]):.3f}</td>' for k in ("score_r_next_woba", "score_r_next_xwoba", "score_r_next_xfip"))
                     + "</tr>")
        t3[side] = rows
    w = T["weights"]
    off = {side: ns[(side, labs[side][-1])] for side in ("hitter", "pitcher")}
    sh = lambda side: ", ".join(f"{v} {w[side][k]:.3f}" for v, k in (("v7", "split_half_r_v7"), ("v8", "split_half_r_v8"),
                                                                      ("v9", "split_half_r_v9"), ("v10", "split_half_r_v10"),
                                                                      ("v11", "split_half_r")) if w[side].get(k) is not None)
    head3 = '<thead><tr><th>Version</th><th class="num">wOBA</th><th class="num">xwOBA</th><th class="num">xFIP</th></tr></thead>'
    return f"""
<section id="no-pull">
  <h2>The answer keys and the scoring rule: v7 to v11</h2>
  <p><b>v11 (official)</b> grades every plate appearance, for hitters and pitchers, by its wOBA value, from one fixed set of weights for every season and level. Each question is an archetype asked in a park, at a temperature, in a wind; all three are estimated and set to neutral. Seasons are equated through returning players, so a score means the same in any season. Double-A joins Triple-A on the same scale.</p>
  <p><b>v10</b> graded each plate appearance with one number. Hitters: its xwOBA (strikeout 0, walk or HBP its wOBA value, ball in play Statcast's xwOBA). Pitchers: its xFIP weight (strikeout −2, walk or HBP +3, fly ball 13 × league HR/FB, other balls in play 0). One Rasch model per test; the score is the expected answer per plate appearance on the standard test. A complete test (100+ PA or batters faced) is scored from the player's own answers with no pull toward the average; under 100 the pull stays and the site shows the score in grey. <b>v9</b> graded pitchers by xwOBA allowed too. <b>v8</b> was the no-pull rule on Graded Contact's six sections. <b>v7</b> was Graded Contact, every score pulled.</p>
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">Can a player's own results measure it?</h3>
  <p>With no pull, a section has to be measurable from the player's own answers. The test, the same for hitters and pitchers: his own unpulled result in one season predicts his next season's answers on that section, and so does "league average". Below: improvement in log loss over league average, ×10,000 (positive = his own result is informative). Pitchers' xwOBA allowed failed it (the contact a pitcher allows is mostly luck); xFIP, which keeps strikeouts, walks and fly-ball rate and drops what happens to the contact, passes.</p>
  <div class="tablebox"><table><thead><tr><th>Section</th><th class="num">Hitters</th><th></th><th class="num">Pitchers</th><th></th></tr></thead><tbody>{t1}</tbody></table></div>
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">Spread of scores (standard deviation, points)</h3>
  <div class="tablebox"><table><thead><tr><th></th><th class="num" colspan="5">Hitters</th><th class="num" colspan="5">Pitchers</th></tr>
  <tr><th>PA / batters faced</th>{''.join(f'<th class="num">{v}</th>' for v in V) * 2}</tr></thead><tbody>{t2}</tbody></table></div>
  <h3 style="font-family:var(--font-display);font-size:17px;margin:18px 0 6px">Predicting the next season</h3>
  <p>Complete tests in one season, the same player's next MLB season (100+ both years): correlation of the total score with next season's actual wOBA, xwOBA and xFIP (size of the correlation; for pitchers it is negative, for xFIP of hitters it is the xFIP they produced). v10 is the same as v9 for hitters.</p>
  <h4>Hitters</h4>
  <div class="tablebox"><table>{head3}<tbody>{t3["hitter"]}</tbody></table></div>
  <h4>Pitchers</h4>
  <div class="tablebox"><table>{head3}<tbody>{t3["pitcher"]}</tbody></table></div>
  <p>For pitchers, the official version (v11, graded by wOBA allowed) predicts next season's actual wOBA allowed at {abs(off["pitcher"]["score_r_next_woba"]):.3f} and xFIP at {abs(off["pitcher"]["score_r_next_xfip"]):.3f} (v7: {abs(ns[("pitcher", labs["pitcher"][0])]["score_r_next_woba"]):.3f} and {abs(ns[("pitcher", labs["pitcher"][0])]["score_r_next_xfip"]):.3f}).</p>
  <p>Odd vs even games, total score: hitters {sh("hitter")}; pitchers {sh("pitcher")} (halves scored without the pull, both halves 100+).</p>
  <p>v11's own posterior-predictive check (its abilities predicting next season's answers per PA): gap {off["hitter"]["gap_in_points"]:+.0f} points for hitters and {off["pitcher"]["gap_in_points"]:+.0f} for pitchers, r {off["hitter"]["player_r_pred_actual"]:.3f} and {off["pitcher"]["player_r_pred_actual"]:.3f}. The scale: 500 = average regular, {OFF["hitter"]["points_per_sd"]:.0f} points per regular standard deviation for hitters and {OFF["pitcher"]["points_per_sd"]:.0f} for pitchers.</p>
</section>
"""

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

{no_pull_section()}
{minors_section()}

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

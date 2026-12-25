"""One scale across seasons: returning players equate seasons (irt.py, score.py).

Simulated data: between seasons the weakest players leave and better new players arrive, so
season 2's league is better on average. Returning players are the same players. The
environment in season 2 is harder by exactly the talent gain, so raw results look the same in
both seasons. Without links the model must call the two seasons equal; with links the
returning players show that the environment got harder, and the gain in talent is found."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
import score as S                                  # noqa: E402
from irt import conditional_prior, fit_2pl, likelihood_part   # noqa: E402
from irt_bridge import score_persons               # noqa: E402


def simulate(seed=0, n1=400, n_leave=100, n_new=150, n_items=20, per=60):
    rng = np.random.default_rng(seed)
    th1 = rng.normal(0, 1, n1)
    stay = np.argsort(th1)[n_leave:]                       # the weakest players leave
    th2 = np.r_[th1[stay] + rng.normal(0, 0.3, len(stay)), rng.normal(0.8, 1, n_new)]
    rise = th2.mean() - th1.mean()
    ids = np.r_[np.arange(n1), stay, np.arange(n1, n1 + n_new)]
    years = np.r_[np.full(n1, 2021), np.full(len(th2), 2022)]
    theta = np.r_[th1, th2]
    d_item = rng.normal(0.3, 0.6, n_items)
    person = np.repeat(np.arange(len(theta)), per)
    item = rng.integers(0, n_items, len(person))
    env_season = np.where(years[person] == 2022, -rise, 0.0)
    y = rng.random(len(person)) < 1 / (1 + np.exp(-(theta[person] - d_item[item] + env_season)))
    labels = pd.Series([f"{i}_{t}" for i, t in zip(ids, years)])
    return y.astype(float), person, item, years, labels, rise


def fit(y, person, item, years, labels, equate):
    order = np.argsort(labels.to_numpy(), kind="stable")          # persons sorted like score.codes
    remap = np.empty(len(order), int)
    remap[order] = np.arange(len(order))
    plab = labels.to_numpy()[order]
    p = remap[person]
    s_code, s_lab = pd.factorize(years[person], sort=True)
    env = {"season": (s_code, len(s_lab), 1.0)}
    season, links = S.season_links(plab) if equate else (None, None)
    f = fit_2pl(y, p, item, len(plab), item.max() + 1, env=env, outer=25, verbose=False,
                season=season, links=links)
    return f, plab, p


def season_avg(f, plab):
    yr = pd.Series(plab).str.split("_").str[1].astype(int).to_numpy()
    return f.theta[yr == 2022].mean() - f.theta[yr == 2021].mean()


def test_season_links_pair_consecutive_seasons_of_one_player():
    season, links = S.season_links(["7_2021", "7_2022", "7_2024", "8_2022", "8_2023"])
    assert season.tolist() == [0, 1, 3, 1, 2]
    assert sorted(map(tuple, links.tolist())) == [(0, 1), (3, 4)]   # 2022 -> 2024 is not consecutive


def test_without_links_seasons_are_assumed_equal():
    data = simulate()
    f, plab, _ = fit(*data[:5], equate=False)
    assert abs(season_avg(f, plab)) < 0.15


def test_links_recover_the_rise_in_talent():
    data = simulate()
    true_rise = data[5]
    assert true_rise > 0.4
    f, plab, _ = fit(*data[:5], equate=True)
    assert f.season_mean[0] == 0
    rise = season_avg(f, plab) * f.sigma          # back to logits
    assert rise == pytest.approx(true_rise, abs=0.15)
    assert f.link_sd < f.sigma                    # a player changes less in a year than players differ


def test_rebuild_with_the_conditional_prior_reproduces_the_fit():
    y, person, item, years, labels, _ = simulate(seed=1)
    f, plab, p = fit(y, person, item, years, labels, equate=True)
    a = float(f.a[0])
    s_code, _ = pd.factorize(years[person], sort=True)
    eta = -f.d[item] + f.env["season"][s_code]
    pm, psd = conditional_prior(f)
    t0, _ = score_persons(y, eta, p, len(plab), pm * a, psd * a, iters=60)
    assert np.quantile(np.abs(t0 / a - f.theta), 0.99) < 0.025


def test_likelihood_part_removes_the_prior():
    y, person, item, years, labels, _ = simulate(seed=2)
    f, plab, p = fit(y, person, item, years, labels, equate=True)
    mean, prec = likelihood_part(f)
    pm, psd = conditional_prior(f)
    assert (prec > 0).all()
    # posterior = prior + likelihood, in precision-weighted form
    post = (pm / psd ** 2 + mean * prec) / (1 / psd ** 2 + prec)
    assert np.allclose(post, f.theta, atol=1e-6)


def test_season_means_by_year():
    data = simulate()
    f, plab, _ = fit(*data[:5], equate=True)
    m = S.season_means({"fit": f, "persons": plab})
    assert list(m) == [2021, 2022] and m[2021] == 0 and m[2022] > 0

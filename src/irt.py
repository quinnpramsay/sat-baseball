"""Logistic IRT (Rasch by default, optional 2PL) with environment controls.

Default is the 1-parameter (Rasch) model: questions differ in difficulty only.
On real data, free 2PL slopes were unstable (0.03-3.6 on the walk test), so 2PL
(discrim=True) is kept as an experiment, not the default.

  logit P(y=1) = a[item] * theta[person] - d[item] + sum_b beta_b[env_b] + offset

  theta[person] ~ N(0, sigma^2), sigma estimated by empirical Bayes (outer loop)
  a[item] = exp(u), u ~ N(0, 0.3^2), frequency-weighted mean(u)=0 (fixes scale); output rescaled so population sd(theta) = 1
  beta_b ~ N(0, tau_b^2)  (ridge; env effects are centred, so 0 = neutral)

Standard errors use the Laplace approximation (test information + prior),
the IRT analogue of the SAT's standard error of measurement.

Equating across seasons (optional: season, links). Persons are player-seasons. Without links
every season's average is pulled to the same 0, so a season's average player is assumed to
be as good as any other season's. With links, the same player's consecutive seasons are tied:

  theta[i] ~ N(m[season[i]], sigma^2)          m[first season] = 0, other season means free
  theta[j] - theta[i] ~ N(0, omega^2)          (i, j) = one player, seasons t and t+1

The returning players then measure how each season's average compares with the season
before (common-person equating), and the season environment effect keeps only what is
left: the environment. omega (how much a player changes in a year) is estimated (EM).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

U_SD = 0.3


@dataclass
class IRTFit:
    theta: np.ndarray
    se: np.ndarray
    a: np.ndarray
    d: np.ndarray
    env: dict = field(default_factory=dict)
    sigma: float = 1.0
    loglik: float = 0.0
    phi: float = 1.0
    family: str = "logit"
    season_mean: np.ndarray = None   # per season, population sd units (equated fits only)
    link_sd: float = None            # omega, logits (equated fits only)
    person_season: np.ndarray = None
    links: np.ndarray = None


def conditional_prior(fit):
    """Each person's prior given the rest of the fit (population sd units): (mean, sd).
    Without links: N(0, 1). With links: his season's mean and his linked seasons."""
    n = len(fit.theta)
    if fit.links is None or len(fit.links) == 0:
        return np.zeros(n), np.ones(n)
    w2 = (fit.link_sd / fit.sigma) ** 2
    i, j = fit.links[:, 0], fit.links[:, 1]
    deg = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    prec = 1 + deg / w2
    nbr = np.bincount(i, fit.theta[j], n) + np.bincount(j, fit.theta[i], n)
    return (fit.season_mean[fit.person_season] + nbr / w2) / prec, 1 / np.sqrt(prec)


def likelihood_part(fit):
    """Each person's own answers alone, the prior removed (population sd units): (mean,
    precision). Precision 0 = no evidence."""
    pm, psd = conditional_prior(fit)
    prec = np.clip(1 / fit.se ** 2 - 1 / psd ** 2, 0, None)
    ok = prec > 1e-9
    mean = np.where(ok, (fit.theta / fit.se ** 2 - pm / psd ** 2) / np.where(ok, prec, 1), 0.0)
    return mean, prec


def fit_2pl(y, person, item, n_person, n_item, env=None, offset=None,
            outer=8, maxiter=400, verbose=True, discrim=False, family="logit",
            season=None, links=None) -> IRTFit:
    """env: {name: (index_array, n_levels, tau)}
    season: season index per person; links: (k, 2) person pairs, one player's seasons t, t+1
    (both given = equate seasons through returning players, see the module docstring)

    family:
      "logit"  binary answers (dispersion fixed at 1)
      "quasi"  fractional answers in [0,1] (e.g. xwOBA / max); logistic mean,
               dispersion phi = mean Pearson residual^2, so bands stay honest
      "gauss"  continuous answers (e.g. RE24 runs); identity link, phi = residual variance
    """
    y = np.asarray(y, float)
    env = env or {}
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    names = list(env)
    equate = links is not None and len(links) > 0
    if equate:
        season = np.asarray(season, int)
        links = np.asarray(links, int)
        n_season = season.max() + 1
        li, lj = links[:, 0], links[:, 1]
        deg = np.bincount(li, minlength=n_person) + np.bincount(lj, minlength=n_person)
    sizes = [n_person, n_item, n_item] + [env[k][1] for k in names] + ([n_season - 1] if equate else [])
    cuts = np.cumsum([0] + sizes)
    lam = np.array([1 / env[k][2] ** 2 for k in names])

    # frequency-weighted anchor: sum_j w_j log a_j = 0. (An unweighted mean lets
    # rarely-asked questions absorb the constraint and the scale drifts.)
    w_item = np.bincount(item, minlength=n_item) / len(item)

    def unpack(x):
        parts = [x[cuts[i]:cuts[i + 1]] for i in range(len(sizes))]
        u = parts[1] - w_item @ parts[1]
        if equate:
            return parts[0], u, parts[2], parts[3:-1], np.r_[0.0, parts[-1]]
        return parts[0], u, parts[2], parts[3:], None

    def centred(th, m):
        return th - m[season] if equate else th

    sigma = 1.0
    omega = 1.0
    hist = [sigma]
    base = y.mean()
    gauss = family == "gauss"
    phi = float(y.var()) if gauss else 1.0
    x = np.zeros(cuts[-1])
    x[cuts[1] + n_item: cuts[3]] = -base if gauss else -np.log(base / (1 - base))  # d init

    if gauss:
        # start sigma near its answer (method of moments on player means): EM
        # from 1.0 crawls when per-answer signal is tiny (RE24: ~0.03 runs in 0.45 noise)
        n_p = np.bincount(person, minlength=n_person)
        big = n_p >= 50
        means = np.bincount(person, y, n_person)[big] / n_p[big]
        sigma = float(np.sqrt(max(means.var() - np.mean(phi / n_p[big]), 1e-4 * phi)))
        hist = [sigma]

    def mean_fn(eta):
        return eta if gauss else expit(eta)

    def f(x):
        th, u, d, betas, m = unpack(x)
        a = np.exp(u)
        eta = a[item] * th[person] - d[item] + offset
        for k, b in zip(names, betas):
            eta = eta + b[env[k][0]]
        p = mean_fn(eta)
        if gauss:
            ll = 0.5 * np.sum((y - eta) ** 2) / phi
        else:
            ll = np.sum(np.logaddexp(0, eta) - y * eta) / phi
        tc = centred(th, m)
        pen = 0.5 * (tc @ tc) / sigma ** 2 + 0.5 * (u @ u) / U_SD ** 2 + 0.5e-4 * (d @ d)
        g = (p - y) / phi
        gth = np.bincount(person, g * a[item], n_person) + tc / sigma ** 2
        if equate:
            diff = (th[li] - th[lj]) / omega ** 2
            pen += 0.5 * np.sum((th[li] - th[lj]) * diff)
            gth = gth + np.bincount(li, diff, n_person) - np.bincount(lj, diff, n_person)
        gu = np.bincount(item, g * th[person], n_item) * a + u / U_SD ** 2
        gu = gu - w_item * gu.sum()
        gd = -np.bincount(item, g, n_item) + 1e-4 * d
        gb = []
        for k, b, l in zip(names, betas, lam):
            pen += 0.5 * l * (b @ b)
            gb.append(np.bincount(env[k][0], g, len(b)) + l * b)
        if equate:
            gb.append(-np.bincount(season, tc, n_season)[1:] / sigma ** 2)
        return ll + pen, np.concatenate([gth, gu, gd] + gb)

    def state(x):
        th, u, d, betas, m = unpack(x)
        a = np.exp(u)
        eta = a[item] * th[person] - d[item] + offset
        for k, b in zip(names, betas):
            eta = eta + b[env[k][0]]
        p = mean_fn(eta)
        w = np.ones_like(p) if gauss else p * (1 - p)
        info = np.bincount(person, a[item] ** 2 * w, n_person) / phi + 1 / sigma ** 2
        if equate:
            info = info + deg / omega ** 2
        return centred(th, m), 1 / np.sqrt(info), eta, p

    seen = np.bincount(person, minlength=n_person) > 0
    # Stage 1: discriminations held at 1 (bounds), population spread sigma by
    # empirical-Bayes EM. Joint estimation of 2PL slopes and sigma together is
    # unstable when many players have few responses (sigma drifts to 0).
    fixed_u = [(None, None)] * cuts[-1]
    for i in range(cuts[1], cuts[2]):
        fixed_u[i] = (0.0, 0.0)
    for it in range(outer):
        res = minimize(f, x, jac=True, method="L-BFGS-B", bounds=fixed_u,
                       options={"maxiter": maxiter, "maxcor": 20})
        x = res.x
        th, se, eta, p = state(x)
        if family == "gauss":
            phi = float(np.mean((y - p) ** 2))
        elif family == "quasi":
            phi = float(np.mean((y - p) ** 2 / (p * (1 - p))))
        # MacKay fixed point (evidence framework): sigma^2 = sum(theta^2) / gamma, with
        # gamma = effective number of well-measured players. Same fixed point as the EM
        # update mean(theta^2 + se^2) but converges in a few steps instead of dozens
        # when most players are measured noisily (EM stalled at the cap before).
        gamma = np.sum(1 - se[seen] ** 2 / sigma ** 2)
        new_sigma = np.sqrt(np.sum(th[seen] ** 2) / max(gamma, 1.0))
        done = abs(new_sigma - sigma) < 0.001 * max(sigma, 0.05)
        if equate:  # EM for omega: mean of (change^2 + both posterior variances)
            th_raw = unpack(x)[0]
            new_omega = float(np.sqrt(np.mean((th_raw[li] - th_raw[lj]) ** 2 + se[li] ** 2 + se[lj] ** 2)))
            done = done and abs(new_omega - omega) < 0.001 * max(omega, 0.05)
            omega = new_omega
        if verbose:
            print(f"  stage1 {it}: nll={res.fun:,.0f} sigma {sigma:.3f}->{new_sigma:.3f} phi {phi:.3f} "
                  + (f"omega {omega:.3f} " if equate else "")
                  + f"({res.nit} it, {res.message if not res.success else 'ok'})", flush=True)
        hist.append(new_sigma)
        # EM converges geometrically; Aitken's delta-squared jumps to the limit
        if not done and not equate and len(hist) >= 3 and len(hist) % 2 == 1:
            s0, s1, s2 = hist[-3:]
            den = s2 - 2 * s1 + s0
            if abs(den) > 1e-9:
                jump = s2 - (s2 - s1) ** 2 / den
                if 0.5 * s2 < jump < s2 * 1.5:
                    new_sigma = jump
                    hist.append(jump)
        sigma = new_sigma
        if done:
            break
    if not done or equate:  # refit so theta matches the final sigma (and omega)
        x = minimize(f, x, jac=True, method="L-BFGS-B", bounds=fixed_u,
                     options={"maxiter": maxiter, "maxcor": 20}).x
    # Stage 2: free the discriminations with sigma fixed.
    if discrim:
        res = minimize(f, x, jac=True, method="L-BFGS-B",
                       options={"maxiter": 2 * maxiter, "maxcor": 20})
        x = res.x
        if verbose:
            print(f"  stage2: nll={res.fun:,.0f} ({res.nit} it, "
                  f"{res.message if not res.success else 'ok'})", flush=True)
    _, se, eta, _ = state(x)

    # equivalent model with population sd(theta)=1: theta/sigma, a*sigma
    th, u, d, betas, smean = unpack(x)
    th, se = th / sigma, se / sigma
    a = np.exp(u) * sigma
    # centre env effects (mean over observations = 0) and push the mean into d
    env_out = {}
    for k, b in zip(names, betas):
        m = np.mean(b[env[k][0]])
        env_out[k] = b - m
        d = d - m
    if gauss:
        ll = -0.5 * np.sum((y - eta) ** 2) / phi
    else:
        ll = -np.sum(np.logaddexp(0, eta) - y * eta)
    eq = dict(season_mean=smean / sigma, link_sd=omega, person_season=season, links=links) if equate else {}
    return IRTFit(theta=th, se=se, a=a, d=d, env=env_out, sigma=sigma, loglik=ll, phi=phi,
                  family=family, **eq)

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


def fit_2pl(y, person, item, n_person, n_item, env=None, offset=None,
            outer=8, maxiter=400, verbose=True, discrim=False) -> IRTFit:
    """env: {name: (index_array, n_levels, tau)}"""
    y = np.asarray(y, float)
    env = env or {}
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    names = list(env)
    sizes = [n_person, n_item, n_item] + [env[k][1] for k in names]
    cuts = np.cumsum([0] + sizes)
    lam = np.array([1 / env[k][2] ** 2 for k in names])

    # frequency-weighted anchor: sum_j w_j log a_j = 0. (An unweighted mean lets
    # rarely-asked questions absorb the constraint and the scale drifts.)
    w_item = np.bincount(item, minlength=n_item) / len(item)

    def unpack(x):
        parts = [x[cuts[i]:cuts[i + 1]] for i in range(len(sizes))]
        u = parts[1] - w_item @ parts[1]
        return parts[0], u, parts[2], parts[3:]

    sigma = 1.0
    hist = [sigma]
    base = y.mean()
    x = np.zeros(cuts[-1])
    x[cuts[1] + n_item: cuts[3]] = -np.log(base / (1 - base))  # d init

    def f(x):
        th, u, d, betas = unpack(x)
        a = np.exp(u)
        eta = a[item] * th[person] - d[item] + offset
        for k, b in zip(names, betas):
            eta = eta + b[env[k][0]]
        p = expit(eta)
        ll = np.sum(np.logaddexp(0, eta) - y * eta)
        pen = 0.5 * (th @ th) / sigma ** 2 + 0.5 * (u @ u) / U_SD ** 2 + 0.5e-4 * (d @ d)
        g = p - y
        gth = np.bincount(person, g * a[item], n_person) + th / sigma ** 2
        gu = np.bincount(item, g * th[person], n_item) * a + u / U_SD ** 2
        gu = gu - w_item * gu.sum()
        gd = -np.bincount(item, g, n_item) + 1e-4 * d
        gb = []
        for k, b, l in zip(names, betas, lam):
            pen += 0.5 * l * (b @ b)
            gb.append(np.bincount(env[k][0], g, len(b)) + l * b)
        return ll + pen, np.concatenate([gth, gu, gd] + gb)

    def state(x):
        th, u, d, betas = unpack(x)
        a = np.exp(u)
        eta = a[item] * th[person] - d[item] + offset
        for k, b in zip(names, betas):
            eta = eta + b[env[k][0]]
        p = expit(eta)
        info = np.bincount(person, a[item] ** 2 * p * (1 - p), n_person) + 1 / sigma ** 2
        return th, 1 / np.sqrt(info), eta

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
        th, se, eta = state(x)
        new_sigma = np.sqrt(np.mean(th[seen] ** 2 + se[seen] ** 2))
        if verbose:
            print(f"  stage1 {it}: nll={res.fun:,.0f} sigma {sigma:.3f}->{new_sigma:.3f} "
                  f"({res.nit} it, {res.message if not res.success else 'ok'})", flush=True)
        done = abs(new_sigma - sigma) < 0.003
        hist.append(new_sigma)
        # EM converges geometrically; Aitken's delta-squared jumps to the limit
        if not done and len(hist) >= 3 and len(hist) % 2 == 1:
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
    # Stage 2: free the discriminations with sigma fixed.
    if discrim:
        res = minimize(f, x, jac=True, method="L-BFGS-B",
                       options={"maxiter": 2 * maxiter, "maxcor": 20})
        x = res.x
        if verbose:
            print(f"  stage2: nll={res.fun:,.0f} ({res.nit} it, "
                  f"{res.message if not res.success else 'ok'})", flush=True)
    th, se, eta = state(x)

    # equivalent model with population sd(theta)=1: theta/sigma, a*sigma
    th, u, d, betas = unpack(x)
    th, se = th / sigma, se / sigma
    a = np.exp(u) * sigma
    # centre env effects (mean over observations = 0) and push the mean into d
    env_out = {}
    for k, b in zip(names, betas):
        m = np.mean(b[env[k][0]])
        env_out[k] = b - m
        d = d - m
    ll = -np.sum(np.logaddexp(0, eta) - y * eta)
    return IRTFit(theta=th, se=se, a=a, d=d, env=env_out, sigma=sigma, loglik=ll)

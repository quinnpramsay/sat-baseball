"""Penalized logistic model with grouped random effects, fixed (anchored) parts and
Gaussian pseudo-observations: the engine that links the minor-league tests to MLB.

  logit P(y_i = 1) = offset_i + sum_b effect_b[idx_b[i]]          (idx = -1: row not in block)
  effect_b[j]      = mean_b[group_b[j]] + v_b[j]
  v_b[j]           ~ N(0, sd_b[group_b[j]]^2)
  pseudo-obs       effect_b[j] ~ N(target_j, 1/prec_j)            (evidence from another fit)

`offset` carries everything already calibrated on MLB (question difficulty, MLB
environment, anchored players). Group means are free unless fixed; group sds are
fixed or estimated by empirical Bayes (MacKay fixed point, as in irt.py).
family: "logit" (0/1 answers) or "quasi" (fractions in [0,1], dispersion phi).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass
class Block:
    idx: np.ndarray                 # row -> level (-1 = not in this block)
    n: int
    group: np.ndarray = None        # level -> group (default all 0)
    sd: np.ndarray = None           # per-group prior sd (start value if eb)
    eb: np.ndarray = None           # per-group: estimate sd by empirical Bayes?
    mean_free: np.ndarray = None    # per-group: is the group mean a free parameter?
    target: np.ndarray = None       # per-level pseudo-observation target (nan = none)
    prec: np.ndarray = None         # per-level pseudo-observation precision (0 = none)
    sdmap: np.ndarray = None        # per-group: which sd slot it uses (default: its own)

    def __post_init__(self):
        self.idx = np.asarray(self.idx, np.int64)
        self.group = np.zeros(self.n, np.int64) if self.group is None else np.asarray(self.group, np.int64)
        g = max(self.group.max() + 1 if self.n else 1,
                len(self.mean_free) if self.mean_free is not None else 1,
                len(self.sdmap) if self.sdmap is not None else 1)
        self.sdmap = np.arange(g) if self.sdmap is None else np.asarray(self.sdmap, np.int64)
        k = self.sdmap.max() + 1
        self.sd = np.full(k, 1.0) if self.sd is None else np.asarray(self.sd, float).copy()
        self.eb = np.zeros(k, bool) if self.eb is None else np.asarray(self.eb, bool)
        self.mean_free = np.zeros(g, bool) if self.mean_free is None else np.asarray(self.mean_free, bool)
        self.prec = np.zeros(self.n) if self.prec is None else np.nan_to_num(np.asarray(self.prec, float))
        self.target = np.zeros(self.n) if self.target is None else np.nan_to_num(np.asarray(self.target, float))
        self.ng = g


@dataclass
class BridgeFit:
    effect: dict = field(default_factory=dict)   # block -> effect per level
    se: dict = field(default_factory=dict)       # block -> posterior sd per level
    mean: dict = field(default_factory=dict)     # block -> group means
    sd: dict = field(default_factory=dict)       # block -> sd per group
    phi: float = 1.0
    loglik: float = 0.0


def fit_bridge(y, offset, blocks: dict, family="logit", outer=12, maxiter=500, verbose=True) -> BridgeFit:
    y = np.asarray(y, float)
    offset = np.asarray(offset, float)
    names = list(blocks)
    B = [blocks[k] for k in names]
    # parameter layout: for each block, v (n levels) then free group means
    sizes = []
    for b in B:
        sizes += [b.n, int(b.mean_free.sum())]
    cuts = np.cumsum([0] + sizes)
    rows = [b.idx >= 0 for b in B]
    ridx = [b.idx[m] for b, m in zip(B, rows)]
    phi = 1.0

    def means_of(b, mfree):
        m = np.zeros(b.ng)
        m[b.mean_free] = mfree
        return m

    def effects(x):
        out = []
        for i, b in enumerate(B):
            v = x[cuts[2 * i]:cuts[2 * i + 1]]
            m = means_of(b, x[cuts[2 * i + 1]:cuts[2 * i + 2]])
            out.append((v, m, m[b.group] + v))
        return out

    def eta_of(eff):
        eta = offset.copy()
        for (v, m, e), msk, ix in zip(eff, rows, ridx):
            eta[msk] += e[ix]
        return eta

    def f(x):
        eff = effects(x)
        eta = eta_of(eff)
        p = expit(eta)
        nll = np.sum(np.logaddexp(0, eta) - y * eta) / phi
        g_row = (p - y) / phi
        grads = []
        for b, (v, m, e), msk, ix in zip(B, eff, rows, ridx):
            ge = np.bincount(ix, g_row[msk], b.n) if b.n else np.zeros(0)
            lam = 1 / b.sd[b.sdmap[b.group]] ** 2
            nll += 0.5 * np.sum(lam * v ** 2) + 0.5 * np.sum(b.prec * (e - b.target) ** 2)
            ge_tot = ge + b.prec * (e - b.target)          # d/d effect (likelihood + pseudo-obs)
            gv = ge_tot + lam * v
            gm = np.bincount(b.group, ge_tot, b.ng)[b.mean_free]
            grads += [gv, gm]
        return nll, np.concatenate(grads)

    def info(x):
        eff = effects(x)
        p = expit(eta_of(eff))
        w = p * (1 - p) / phi
        out = []
        for b, msk, ix in zip(B, rows, ridx):
            out.append(np.bincount(ix, w[msk], b.n) + b.prec)
        return out, p

    x = np.zeros(cuts[-1])
    any_eb = any(b.eb.any() for b in B)
    for it in range(outer):
        res = minimize(f, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "maxcor": 20})
        x = res.x
        inf, p = info(x)
        if family == "quasi":
            phi = float(np.mean((y - p) ** 2 / np.clip(p * (1 - p), 1e-9, None)))
        changed = 0.0
        for b, (v, m, e), I in zip(B, effects(x), inf):
            for k in np.flatnonzero(b.eb):
                sel = b.sdmap[b.group] == k
                if sel.sum() < 2:
                    continue
                se2 = 1 / (I[sel] + 1 / b.sd[k] ** 2)
                gamma = np.sum(1 - se2 / b.sd[k] ** 2)
                new = np.sqrt(np.sum(v[sel] ** 2) / max(gamma, 1.0))
                changed = max(changed, abs(new - b.sd[k]) / max(b.sd[k], 0.02))
                b.sd[k] = max(new, 1e-3)
        if verbose:
            sds = {k: np.round(b.sd, 3).tolist() for k, b in zip(names, B) if b.eb.any()}
            print(f"    outer {it}: nll={res.fun:,.0f} phi={phi:.3f} sd={sds} ({res.nit} it)", flush=True)
        if not any_eb and family != "quasi":
            break
        if changed < 0.002 and it > 0:
            break
    res = minimize(f, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "maxcor": 20})
    x = res.x
    inf, p = info(x)
    out = BridgeFit(phi=phi)
    for k, b, (v, m, e), I in zip(names, B, effects(x), inf):
        out.effect[k] = e
        out.se[k] = 1 / np.sqrt(I + 1 / b.sd[b.sdmap[b.group]] ** 2)
        out.mean[k] = m
        out.sd[k] = b.sd[b.sdmap]
    eta = np.log(p / (1 - p))
    out.loglik = float(-np.sum(np.logaddexp(0, eta) - y * eta))
    return out


def score_persons(y, offset, person, n, prior_mean, prior_sd, phi=1.0, iters=30):
    """One ability per person with everything else fixed (the scoring step).
    Newton on each person's posterior mode; returns (effect, posterior sd)."""
    y, offset, person = np.asarray(y, float), np.asarray(offset, float), np.asarray(person)
    prior_mean, prior_sd = np.broadcast_to(prior_mean, n).astype(float), np.broadcast_to(prior_sd, n).astype(float)
    a = prior_mean.copy()
    for _ in range(iters):
        p = expit(offset + a[person])
        g = np.bincount(person, (p - y) / phi, n) + (a - prior_mean) / prior_sd ** 2
        h = np.bincount(person, p * (1 - p) / phi, n) + 1 / prior_sd ** 2
        step = np.clip(g / h, -2, 2)
        a -= step
        if np.abs(step).max() < 1e-6:
            break
    p = expit(offset + a[person])
    h = np.bincount(person, p * (1 - p) / phi, n) + 1 / prior_sd ** 2
    return a, 1 / np.sqrt(h)

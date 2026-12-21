"""A1 decision procedure (vectorised over simulation runs).

Inputs: paired changes `diffs` with shape (R, n, M), M = n_modes * n_comp comparisons ordered mode-major
(m = mode * n_comp + comp); NaN marks an excluded record. `delta` has shape (n_comp,) in raw units.
Five p-values per comparison: decrease (delta<0), increase (delta>0), beyond -Delta, beyond +Delta, equivalence (TOST).
Families:
  "a": Holm over all 5*M claims (Revision 4 proposal).
  "b": Holm over the 4*M change claims; equivalence by TOST at alpha (unadjusted); "No meaningful change"
       needs all components equivalent (intersection-union test).
  "none": no adjustment (component-interval comparator).
Component states: 0 Invalid, 1 Decreased (beyond -Delta), 2 Increased (beyond +Delta), 3 Equivalent, 4 Unresolved.
Overall assessment per mode (first matching rule):
  0 Invalid, 1 No meaningful change, 2 Redistribution, 3 Inconclusive, 4 Reduction, 5 Increase.
"""
from __future__ import annotations
import numpy as np
from scipy import stats

STATE = {0: "Invalid", 1: "Decreased", 2: "Increased", 3: "Equivalent", 4: "Unresolved"}
VERDICT = {0: "Invalid", 1: "No meaningful change", 2: "Redistribution", 3: "Inconclusive", 4: "Reduction", 5: "Increase"}


def holm(p: np.ndarray, axis: int = -1) -> np.ndarray:
    """Holm-adjusted p-values along `axis` (vectorised)."""
    p = np.moveaxis(p, axis, -1)
    m = p.shape[-1]
    order = np.argsort(p, axis=-1)
    ps = np.take_along_axis(p, order, axis=-1)
    adj = np.minimum(1.0, np.maximum.accumulate(ps * (m - np.arange(m)), axis=-1))
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, axis=-1)
    return np.moveaxis(out, -1, axis)


def pvalues(diffs: np.ndarray, delta_m: np.ndarray, n_total: int, min_valid: float = 0.8):
    k = np.sum(~np.isnan(diffs), axis=1).astype(float)              # (R, M)
    mean = np.nanmean(diffs, axis=1)
    sd = np.nanstd(diffs, axis=1, ddof=1)
    se = sd / np.sqrt(k)
    df = k - 1
    t0, tlo, thi = mean / se, (mean + delta_m) / se, (mean - delta_m) / se
    p_dec, p_inc = stats.t.cdf(t0, df), stats.t.sf(t0, df)
    p_bdec, p_binc = stats.t.cdf(tlo, df), stats.t.sf(thi, df)
    p_eq = np.maximum(stats.t.sf(tlo, df), stats.t.cdf(thi, df))
    invalid = k < min_valid * n_total
    P = np.stack([p_dec, p_inc, p_bdec, p_binc, p_eq])                # (5, R, M)
    P = np.where(invalid[None], 1.0, P)
    tcrit = stats.t.ppf(0.95, df)
    return P, invalid, dict(k=k, mean=mean, se=se, lo90=mean - tcrit * se, hi90=mean + tcrit * se)


def states(P: np.ndarray, invalid: np.ndarray, family: str, alpha: float = 0.05):
    R, M = invalid.shape
    if family == "a":
        adj = holm(np.moveaxis(P, 0, 1).reshape(R, 5 * M)).reshape(R, 5, M)
        rej = np.moveaxis(adj, 1, 0) < alpha
    elif family == "b":
        adj = holm(np.moveaxis(P[:4], 0, 1).reshape(R, 4 * M)).reshape(R, 4, M)
        rej = np.concatenate([np.moveaxis(adj, 1, 0) < alpha, (P[4] < alpha)[None]])
    elif family == "none":
        rej = P < alpha
    else:
        raise ValueError(family)
    s = np.full((R, M), 4, dtype=int)
    s[rej[4]] = 3
    s[rej[3]] = 2
    s[rej[2]] = 1
    s[invalid] = 0
    direction = np.where(rej[0], -1, np.where(rej[1], 1, 0))
    return s, direction, rej


def verdict_from_states(s: np.ndarray) -> np.ndarray:
    """s: (..., n_comp) component states -> overall assessment code."""
    inv = (s == 0).any(-1)
    alleq = (s == 3).all(-1)
    dec, inc = (s == 1).any(-1), (s == 2).any(-1)
    unres = (s == 4).any(-1)
    v = np.full(s.shape[:-1], 5)
    v = np.where(dec & ~inc & ~unres, 4, v)
    v = np.where(unres, 3, v)
    v = np.where(dec & inc, 2, v)
    v = np.where(alleq, 1, v)
    v = np.where(inv, 0, v)
    return v


def assess(diffs, delta, n_modes, family, n_total=None, alpha=0.05):
    R, n, M = diffs.shape
    n_comp = M // n_modes
    delta_m = np.tile(np.asarray(delta, float), n_modes)
    P, invalid, summ = pvalues(diffs, delta_m, n_total or n)
    s, direction, rej = states(P, invalid, family, alpha)
    v = verdict_from_states(s.reshape(R, n_modes, n_comp))
    return dict(P=P, invalid=invalid, states=s, direction=direction, verdict=v, **summ)


def fused_summary(diffs, delta, n_modes, alpha=0.05):
    """Equal-weight summary comparator: mean over components of change / Delta (margin units), tested
    against +/-1 margin unit. Verdict codes as above, but it cannot return Redistribution."""
    R, n, M = diffs.shape
    n_comp = M // n_modes
    z = diffs.reshape(R, n, n_modes, n_comp) / np.asarray(delta, float)
    f = np.nanmean(z, axis=-1)                                         # (R, n, modes)
    k = np.sum(~np.isnan(f), axis=1); mean = np.nanmean(f, axis=1); se = np.nanstd(f, axis=1, ddof=1) / np.sqrt(k); df = k - 1
    p_bdec = stats.t.cdf((mean + 1) / se, df); p_binc = stats.t.sf((mean - 1) / se, df)
    p_eq = np.maximum(stats.t.sf((mean + 1) / se, df), stats.t.cdf((mean - 1) / se, df))
    v = np.full(mean.shape, 3)
    v = np.where(p_eq < alpha, 1, v); v = np.where(p_binc < alpha, 5, v); v = np.where(p_bdec < alpha, 4, v)
    return v


# ------------------------------------------------------------------ tests
def _test():
    import itertools
    from collections import Counter
    # 1. every pattern gets one verdict; counts match the Revision 4 check
    code = {"I": 0, "D": 1, "U": 2, "E": 3, "?": 4}
    pats = np.array([[code[c] for c in p] for p in itertools.product("IEDU?", repeat=5)])
    c = Counter(VERDICT[x] for x in verdict_from_states(pats))
    assert c == Counter({"Invalid": 2101, "Redistribution": 570, "Inconclusive": 391, "Reduction": 31,
                         "Increase": 31, "No meaningful change": 1}), c
    # 2. Holm matches statsmodels
    from statsmodels.stats.multitest import multipletests
    g = np.random.default_rng(1); p = g.uniform(0, .2, (20, 75))
    assert np.allclose(holm(p), np.array([multipletests(r, method="holm")[1] for r in p]))
    # 3. known analytic case: TOST at a known interval
    d = np.array([1.0, -1.0] * 25 + [0.0])[None, :, None]               # mean 0, sd 1, n 51
    out = assess(d, [0.30], 1, "none")
    assert out["states"][0, 0] == 3                                    # 90% CI +/-0.2347 inside +/-0.30
    out = assess(d, [0.20], 1, "none")
    assert out["states"][0, 0] == 4                                    # not inside +/-0.20
    out = assess(d - 1.0, [0.20], 1, "none")
    assert out["states"][0, 0] == 1                                    # whole CI below -0.20
    # 4. invalid rule
    dd = d.copy(); dd[0, :20, 0] = np.nan
    assert assess(dd, [0.3], 1, "a", n_total=51)["states"][0, 0] == 0  # 31/51 < 80%
    print("a1_procedure tests passed")


if __name__ == "__main__":
    _test()

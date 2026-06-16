#!/usr/bin/env python3
"""
Monte Carlo simulations for "A Closed-Form Sample Size Correction for
Always-Valid Inference with Optional Stopping" (corrected version).

Key correction: the burn-in parameter m is now a small fixed constant
(default 10 per arm), NOT nz_per_arm.  The original paper set m = nz,
which meant no monitoring before the fixed-sample size was collected,
defeating the purpose of sequential testing.

With a fixed burn-in m, the rescaled burn-in time is
    t_0 = m_per_arm / nz_per_arm(alpha, beta, delta, sigma2)
which depends on the actual experiment parameters (delta, sigma2), not
just (alpha, beta).  Therefore k* is now a function of (alpha, beta, t_0).

Reproduces Tables 2-9 of the paper.  Self-contained; depends only on
numpy and scipy.

Usage:
    python simulations.py              # all tables
    python simulations.py table2       # just Table 2
    python simulations.py table3 table5
"""
from __future__ import annotations
import math, sys, time, warnings
import numpy as np
from scipy import stats, optimize
from scipy.special import lambertw

# == Global config ==========================================================
B = 50_000
SEED = 2026
MAX_CORES = 7
M_DEFAULT = 10  # per-arm burn-in (the key correction)

ALPHAS_WSKR = [0.01, 0.025, 0.05, 0.10]
ALPHAS_MAHARAJ = [0.001, 0.005, 0.01, 0.025, 0.05, 0.10]
ALPHAS_MSPRT = [0.01, 0.025, 0.05, 0.10]
BETAS = [0.05, 0.10, 0.20]

# Robbins-Siegmund quantiles (Table 1)
LAMBDA_W = {0.10: 4.93, 0.05: 6.35, 0.025: 7.67, 0.01: 9.50}

# == Helpers =================================================================

def zq(p):
    """Upper p-quantile of N(0,1)."""
    return float(stats.norm.ppf(1.0 - p))

def nz_per_arm(alpha, beta, delta=None, sigma2=1.0, r=1.0):
    """Per-arm z-test sample size (treatment arm).

    Total n_z = (1+r)^2/r * (z_a+z_b)^2 * sigma^2 / delta^2.
    Per-arm (treatment): n_z / (1+r).
    When delta is None, sets delta=1 (canonical standardised world).
    """
    mu_d = zq(alpha) + zq(beta)
    d2 = delta ** 2 if delta is not None else 1.0
    nz_tot = (1 + r) ** 2 / r * sigma2 * mu_d ** 2 / d2
    return nz_tot / (1 + r)

def nz_total(alpha, beta, delta=None, sigma2=1.0, r=1.0):
    """Total (both arms) z-test sample size for allocation ratio r."""
    return (1 + r) * nz_per_arm(alpha, beta, delta, sigma2, r)

def t0_val(m_total, nz_tot):
    """Burn-in in rescaled time: t_0 = m_total / nz_total."""
    return m_total / nz_tot

def Phi2(h, k, rho):
    """Bivariate standard normal CDF P(X1 <= h, X2 <= k)."""
    if h < -8 or k < -8:
        return 0.0
    if h > 8 and k > 8:
        return 1.0
    if h > 8:
        return float(stats.norm.cdf(k))
    if k > 8:
        return float(stats.norm.cdf(h))
    return float(stats.multivariate_normal(
        mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([h, k]))

def _eval_points(m_total, n_max, r):
    """Return total sample sizes at which to evaluate the boundary.

    Only includes sizes where both arms have gained at least one
    observation since the last evaluation point. At r=1 this gives
    step-size 2 (one pair per step), matching the paper's description.
    """
    n_arr = np.arange(1, n_max + 1)
    nT_arr = np.maximum(1, np.round(n_arr / (1 + r)).astype(int))
    nC_arr = np.maximum(1, n_arr - nT_arr)
    # Keep only points where both arms advanced
    mask = np.zeros(n_max, dtype=bool)
    prev_nT, prev_nC = 0, 0
    for i in range(n_max):
        nt, nc = int(nT_arr[i]), int(nC_arr[i])
        if nt > prev_nT and nc > prev_nC and (i + 1) >= m_total:
            mask[i] = True
            prev_nT, prev_nC = nt, nc
    return mask, nT_arr, nC_arr


# == WSKR boundary (general t_0) ============================================
# In Y-space, rescaled time t = n/nz_total:
#   b_W(t; t_0) = sqrt(t * (Lambda + log(t/t_0)))
# Monitoring begins at t = t_0.

def b_W(t, alpha, t0):
    """WSKR boundary in Y-space with burn-in at t_0."""
    La = LAMBDA_W[alpha]
    return math.sqrt(t * (La + math.log(t / t0)))

def bp_W(t, alpha, t0):
    """Derivative b_W'(t) w.r.t. t."""
    La = LAMBDA_W[alpha]
    return (La + math.log(t / t0) + 1.0) / (2.0 * b_W(t, alpha, t0))

# == Maharaj boundary (general t_0) =========================================
# b_M_Y(t; t_0) = sqrt(t_0) * b_M_orig(t/t_0)
# where b_M_orig(s)^2 = 2*(lam*s+1)/lam * log(1 + sqrt(lam*s+1)/(2*alpha))

def lam_M(alpha):
    return float(-lambertw(-alpha ** 2 / math.e, k=-1).real - 1.0)

def _b_M_orig(s, alpha):
    """Original Maharaj boundary in 'native' time s >= 1."""
    lm = lam_M(alpha)
    u = lm * s + 1.0
    return math.sqrt(2.0 * u / lm *
                     math.log(1.0 + math.sqrt(u) / (2.0 * alpha)))

def _bp_M_orig(s, alpha):
    """Derivative of original Maharaj boundary w.r.t. s."""
    lm = lam_M(alpha)
    u = lm * s + 1.0
    xi = math.sqrt(u)
    q = math.log(1.0 + xi / (2.0 * alpha))
    bval = _b_M_orig(s, alpha)
    return (2.0 * q + xi / (2.0 * alpha + xi)) / (2.0 * bval)

def b_M(t, alpha, t0):
    """Maharaj boundary in Y-space with burn-in at t_0."""
    return math.sqrt(t0) * _b_M_orig(t / t0, alpha)

def bp_M(t, alpha, t0):
    """Derivative b_M'(t) w.r.t. t, via chain rule.
    b_M_Y'(t) = sqrt(t0) * b_M_orig'(t/t0) * (1/t0) = b_M_orig'(t/t0) / sqrt(t0)
    """
    return _bp_M_orig(t / t0, alpha) / math.sqrt(t0)

# == mSPRT boundary ==========================================================
# b_J(t) does NOT depend on t_0; it uses mu_d directly.
# b_J(t)^2 = 2*(1 + t*mu_d^2)/mu_d^2 * (log(1/alpha) + 0.5*log(1 + t*mu_d^2))

def b_J(t, alpha, mu_d):
    eta = t * mu_d ** 2
    return math.sqrt(2 * (1 + eta) / mu_d ** 2 *
                     (math.log(1 / alpha) + 0.5 * math.log(1 + eta)))

def bp_J(k, alpha, mu_d):
    eta = k * mu_d ** 2
    c = math.log(1 / alpha)
    return (c + 0.5 * math.log(1 + eta) + 0.5) / b_J(k, alpha, mu_d)

# == k_naive: solve b(k) = k*mu_d - zb*sqrt(k) =============================

def _k_naive_numerical(b_fn, mu_d, zb, t0):
    """Fallback solver for k_naive when brentq bracket fails."""
    def f(k):
        return b_fn(k) - (k * mu_d - zb * math.sqrt(k))
    ks = np.linspace(t0 + 1e-6, 500, 10000)
    fvals = np.array([f(float(k)) for k in ks])
    signs = fvals[:-1] * fvals[1:]
    idx = np.where(signs < 0)[0]
    if len(idx) == 0:
        raise ValueError(f"Cannot find k_naive: no sign change in [{t0}, 500]")
    return float(optimize.brentq(f, float(ks[idx[0]]),
                                 float(ks[idx[0] + 1]), xtol=1e-10))

def k_naive_W(alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    zb = zq(beta)
    def f(k):
        if k <= t0:
            return -1.0
        return b_W(k, alpha, t0) - (k * mu_d - zb * math.sqrt(k))
    lo = t0 + 1e-6
    hi = 50.0
    while f(hi) < 0 and hi < 500:
        hi *= 2
    if f(lo) * f(hi) > 0:
        return _k_naive_numerical(lambda k: b_W(k, alpha, t0), mu_d, zb, t0)
    return optimize.brentq(f, lo, hi, xtol=1e-10)

def k_naive_M(alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    zb = zq(beta)
    def f(k):
        if k <= t0:
            return -1.0
        return b_M(k, alpha, t0) - (k * mu_d - zb * math.sqrt(k))
    lo = t0 + 1e-6
    hi = 100.0
    while f(hi) < 0 and hi < 500:
        hi *= 2
    if f(lo) * f(hi) > 0:
        return _k_naive_numerical(lambda k: b_M(k, alpha, t0), mu_d, zb, t0)
    return optimize.brentq(f, lo, hi, xtol=1e-10)

def k_naive_J(alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    zb = zq(beta)
    def f(k):
        if k <= t0:
            return -1.0
        return b_J(k, alpha, mu_d) - (k * mu_d - zb * math.sqrt(k))
    lo = t0 + 1e-6
    hi = 50.0
    while f(hi) < 0 and hi < 500:
        hi *= 2
    if f(lo) * f(hi) > 0:
        return _k_naive_numerical(lambda k: b_J(k, alpha, mu_d), mu_d, zb, t0)
    return optimize.brentq(f, lo, hi, xtol=1e-10)

# == Generalized closed-form power ==========================================
#
# pi(k; t_0) = Phi(-c_x) + I_1(k) + I_2(k)
#
# T     = k - t_0                              (monitoring window)
# s     = b'(k)                                (boundary slope at endpoint)
# L_t0  = b(k) - s * T                         (tangent line value at t_0)
# c_x   = (L_t0 - t_0 * mu_d) / sqrt(t_0)     (standardised gap at burn-in)
# nu    = mu_d - s                              (drift minus slope)
# rho   = -sqrt(t_0 / k)

def pi_closed(k, mu_d, bk, bprime, t0):
    """Generalised closed-form AV power approximation with burn-in at t_0."""
    T = k - t0
    if T <= 1e-10:
        return float(stats.norm.cdf((t0 * mu_d - bk) / math.sqrt(t0)))

    s = bprime
    L_t0 = bk - s * T
    cx = (L_t0 - t0 * mu_d) / math.sqrt(t0)
    nu = mu_d - s
    rho = -math.sqrt(t0 / k)

    P0 = float(stats.norm.cdf(-cx))
    I1 = Phi2(cx,
              (nu * T - math.sqrt(t0) * cx) / math.sqrt(T + t0),
              rho)
    I2 = (math.exp(2 * math.sqrt(t0) * nu * (cx + math.sqrt(t0) * nu))
          * Phi2(cx + 2 * math.sqrt(t0) * nu,
                 (-nu * T - math.sqrt(t0) * cx - 2 * t0 * nu)
                 / math.sqrt(T + t0),
                 rho))
    return P0 + I1 + I2

def pi_at_t0(boundary, alpha, beta, k, t0):
    """Closed-form power for a given boundary, (alpha, beta), k, and t_0."""
    mu_d = zq(alpha) + zq(beta)
    if boundary == "wskr":
        return pi_closed(k, mu_d, b_W(k, alpha, t0), bp_W(k, alpha, t0), t0)
    elif boundary == "maharaj":
        return pi_closed(k, mu_d, b_M(k, alpha, t0), bp_M(k, alpha, t0), t0)
    elif boundary == "msprt":
        return pi_closed(k, mu_d, b_J(k, alpha, mu_d), bp_J(k, alpha, mu_d), t0)
    raise ValueError(boundary)

# == Solve for k* ============================================================

def kstar_at_t0(boundary, alpha, beta, t0):
    """Compute k* for a specific t_0 value."""
    def f(k):
        return pi_at_t0(boundary, alpha, beta, k, t0) - (1 - beta)
    lo = t0 + 1e-4
    hi = 50.0
    while f(hi) < 0 and hi < 500:
        hi *= 2
    return optimize.brentq(f, lo, hi, xtol=1e-6)

def kstar_for_experiment(boundary, alpha, beta, delta, sigma2=1.0,
                         m_per_arm=M_DEFAULT, r=1.0):
    """Compute k* for a specific experiment (alpha, beta, delta, sigma2, m, r)."""
    m_total = int(math.ceil(m_per_arm * (1 + r)))
    nz_tot = nz_total(alpha, beta, delta, sigma2, r)
    if nz_tot < m_total:
        warnings.warn(f"nz_total={nz_tot:.0f} < m_total={m_total}")
        return float('nan')
    t0 = t0_val(m_total, nz_tot)
    return kstar_at_t0(boundary, alpha, beta, t0)

def k_naive_for_experiment(boundary, alpha, beta, delta, sigma2=1.0,
                           m_per_arm=M_DEFAULT, r=1.0):
    """Compute k_naive for a specific experiment."""
    m_total = int(math.ceil(m_per_arm * (1 + r)))
    nz_tot = nz_total(alpha, beta, delta, sigma2, r)
    if nz_tot < m_total:
        return float('nan')
    t0 = t0_val(m_total, nz_tot)
    if boundary == "wskr":
        return k_naive_W(alpha, beta, t0)
    elif boundary == "maharaj":
        return k_naive_M(alpha, beta, t0)
    elif boundary == "msprt":
        return k_naive_J(alpha, beta, t0)
    raise ValueError(boundary)

# == MC simulation: WSKR ====================================================

def sim_power_wskr(k, alpha, beta, delta, B, rng,
                   m_per_arm=M_DEFAULT, r=1.0,
                   distribution="gaussian", p_C=0.20):
    """Empirical AV power for the WSKR boundary with burn-in m.

    Supports general allocation ratio r = n_C/n_T >= 1.
    Uses the general-r standardisation Z_n = delta_hat * sqrt(r*n) / (sigma*(1+r))
    which gives Var(Z_n) = 1 for any r.  The boundary in Z_n units is unchanged.
    """
    La = LAMBDA_W[alpha]
    if distribution == "gaussian":
        sigma2_arm = 1.0
    elif distribution == "bernoulli":
        sigma2_arm = p_C * (1.0 - p_C)
    elif distribution == "lognormal":
        sigma2_arm = (math.e - 1.0) * math.e
    else:
        raise ValueError(distribution)

    sigma = math.sqrt(sigma2_arm)
    m_total = int(math.ceil(m_per_arm * (1 + r)))
    nz_tot = nz_total(alpha, beta, delta, sigma2_arm, r)
    if nz_tot < m_total:
        warnings.warn(f"nz_total={nz_tot:.0f} < m_total={m_total}; "
                       "experiment too small for this burn-in")
        return float('nan')

    n_max = max(m_total + 1, math.ceil(k * nz_tot))
    raw_delta = delta * sigma
    t0 = m_total / nz_tot

    # Evaluation points: only check at n where both arms advanced
    eval_mask, nT_arr, nC_arr = _eval_points(m_total, n_max, r)
    eval_idx = np.where(eval_mask)[0]  # 0-indexed into [0, n_max)
    if len(eval_idx) == 0:
        return 0.0

    n_eval = eval_idx + 1  # total sample sizes to evaluate
    t_eval = n_eval / nz_tot
    log_ratio = np.log(t_eval / t0)
    inside = np.maximum(La + log_ratio, 0.0)
    thresh_Z = np.sqrt(inside)  # boundary in Z_n units

    nT_eval = nT_arr[eval_idx]
    nC_eval = nC_arr[eval_idx]
    max_nT = int(nT_eval.max())
    max_nC = int(nC_eval.max())
    scale_eval = np.sqrt(r * n_eval) / (sigma * (1 + r))

    BATCH = min(500, B)
    rejected = 0
    for s in range(0, B, BATCH):
        bs = min(BATCH, B - s)
        if distribution == "gaussian":
            X_T = rng.normal(raw_delta, sigma, (bs, max_nT))
            X_C = rng.normal(0.0, sigma, (bs, max_nC))
        elif distribution == "bernoulli":
            p_T = p_C + raw_delta
            X_T = rng.binomial(1, min(p_T, 1.0), (bs, max_nT)).astype(float)
            X_C = rng.binomial(1, p_C, (bs, max_nC)).astype(float)
        elif distribution == "lognormal":
            X_T = np.exp(rng.normal(0, 1, (bs, max_nT))) + raw_delta
            X_C = np.exp(rng.normal(0, 1, (bs, max_nC)))

        cumT = np.cumsum(X_T, axis=1)
        cumC = np.cumsum(X_C, axis=1)

        nT_sel = nT_eval - 1  # 0-indexed
        nC_sel = nC_eval - 1
        mean_T = cumT[:, nT_sel] / nT_eval[np.newaxis, :]
        mean_C = cumC[:, nC_sel] / nC_eval[np.newaxis, :]
        dhat = mean_T - mean_C
        Z_all = dhat * scale_eval[np.newaxis, :]
        rejected += int(np.any(Z_all > thresh_Z[np.newaxis, :],
                               axis=1).sum())
    return rejected / B

# == MC simulation: Maharaj ==================================================

def sim_power_maharaj(k, alpha, beta, delta, B, rng,
                      m_per_arm=M_DEFAULT, r=1.0,
                      distribution="gaussian", p_C=0.20):
    """Empirical AV power for the Maharaj boundary with burn-in m.

    Supports general allocation ratio r = n_C/n_T >= 1.
    """
    lm = lam_M(alpha)
    if distribution == "gaussian":
        sigma2_arm = 1.0
    elif distribution == "bernoulli":
        sigma2_arm = p_C * (1.0 - p_C)
    elif distribution == "lognormal":
        sigma2_arm = (math.e - 1.0) * math.e
    else:
        raise ValueError(distribution)

    sigma = math.sqrt(sigma2_arm)
    m_total = int(math.ceil(m_per_arm * (1 + r)))
    nz_tot = nz_total(alpha, beta, delta, sigma2_arm, r)
    if nz_tot < m_total:
        warnings.warn(f"nz_total={nz_tot:.0f} < m_total={m_total}; "
                       "experiment too small for this burn-in")
        return float('nan')

    n_max = max(m_total + 1, math.ceil(k * nz_tot))
    raw_delta = delta * sigma
    t0 = m_total / nz_tot

    # Evaluation points: only check at n where both arms advanced
    eval_mask, nT_arr, nC_arr = _eval_points(m_total, n_max, r)
    eval_idx = np.where(eval_mask)[0]
    if len(eval_idx) == 0:
        return 0.0

    n_eval = eval_idx + 1
    s_eval = n_eval / m_total  # native Maharaj time
    u = lm * s_eval + 1.0
    g_sq = 2.0 * u / lm * np.log(1.0 + np.sqrt(u) / (2.0 * alpha))
    thresh_Z = np.sqrt(g_sq / s_eval)  # f_M(n) in Z_n units

    nT_eval = nT_arr[eval_idx]
    nC_eval = nC_arr[eval_idx]
    max_nT = int(nT_eval.max())
    max_nC = int(nC_eval.max())
    scale_eval = np.sqrt(r * n_eval) / (sigma * (1 + r))

    BATCH = min(500, B)
    rejected = 0
    for s in range(0, B, BATCH):
        bs = min(BATCH, B - s)
        if distribution == "gaussian":
            X_T = rng.normal(raw_delta, sigma, (bs, max_nT))
            X_C = rng.normal(0.0, sigma, (bs, max_nC))
        elif distribution == "bernoulli":
            p_T = p_C + raw_delta
            X_T = rng.binomial(1, min(p_T, 1.0), (bs, max_nT)).astype(float)
            X_C = rng.binomial(1, p_C, (bs, max_nC)).astype(float)
        elif distribution == "lognormal":
            X_T = np.exp(rng.normal(0, 1, (bs, max_nT))) + raw_delta
            X_C = np.exp(rng.normal(0, 1, (bs, max_nC)))

        cumT = np.cumsum(X_T, axis=1)
        cumC = np.cumsum(X_C, axis=1)

        nT_sel = nT_eval - 1
        nC_sel = nC_eval - 1
        mean_T = cumT[:, nT_sel] / nT_eval[np.newaxis, :]
        mean_C = cumC[:, nC_sel] / nC_eval[np.newaxis, :]
        dhat = mean_T - mean_C
        Z_all = dhat * scale_eval[np.newaxis, :]
        rejected += int(np.any(Z_all > thresh_Z[np.newaxis, :],
                               axis=1).sum())
    return rejected / B

# == MC simulation: mSPRT ====================================================

def sim_power_msprt(k, alpha, beta, delta, B, rng,
                    m_per_arm=M_DEFAULT, r=1.0,
                    distribution="gaussian", p_C=0.20):
    """Empirical AV power for the mSPRT boundary with burn-in m.

    Supports general allocation ratio r = n_C/n_T >= 1.
    """
    mu_d = zq(alpha) + zq(beta)
    if distribution == "gaussian":
        sigma2_arm = 1.0
    elif distribution == "bernoulli":
        sigma2_arm = p_C * (1.0 - p_C)
    elif distribution == "lognormal":
        sigma2_arm = (math.e - 1.0) * math.e
    else:
        raise ValueError(distribution)

    sigma = math.sqrt(sigma2_arm)
    m_total = int(math.ceil(m_per_arm * (1 + r)))
    nz_tot = nz_total(alpha, beta, delta, sigma2_arm, r)
    if nz_tot < m_total:
        warnings.warn(f"nz_total={nz_tot:.0f} < m_total={m_total}; "
                       "experiment too small for this burn-in")
        return float('nan')

    n_max = max(m_total + 1, math.ceil(k * nz_tot))
    raw_delta = delta * sigma

    # Evaluation points: only check at n where both arms advanced
    eval_mask, nT_arr, nC_arr = _eval_points(m_total, n_max, r)
    eval_idx = np.where(eval_mask)[0]
    if len(eval_idx) == 0:
        return 0.0

    n_eval = eval_idx + 1
    t_eval = n_eval / nz_tot
    eta = t_eval * mu_d ** 2
    c = math.log(1.0 / alpha)
    # b_J(t)^2 in Y-space; convert to Z_n units via f_J(n) = b_J(t)/sqrt(t)
    bJ_sq = 2 * (1 + eta) / mu_d ** 2 * (c + 0.5 * np.log(1 + eta))
    thresh_Z = np.sqrt(bJ_sq / t_eval)  # f_J(n) in Z_n units

    nT_eval = nT_arr[eval_idx]
    nC_eval = nC_arr[eval_idx]
    max_nT = int(nT_eval.max())
    max_nC = int(nC_eval.max())
    scale_eval = np.sqrt(r * n_eval) / (sigma * (1 + r))

    BATCH = min(500, B)
    rejected = 0
    for s in range(0, B, BATCH):
        bs = min(BATCH, B - s)
        if distribution == "gaussian":
            X_T = rng.normal(raw_delta, sigma, (bs, max_nT))
            X_C = rng.normal(0.0, sigma, (bs, max_nC))
        elif distribution == "bernoulli":
            p_T = p_C + raw_delta
            X_T = rng.binomial(1, min(p_T, 1.0), (bs, max_nT)).astype(float)
            X_C = rng.binomial(1, p_C, (bs, max_nC)).astype(float)
        elif distribution == "lognormal":
            X_T = np.exp(rng.normal(0, 1, (bs, max_nT))) + raw_delta
            X_C = np.exp(rng.normal(0, 1, (bs, max_nC)))

        cumT = np.cumsum(X_T, axis=1)
        cumC = np.cumsum(X_C, axis=1)

        nT_sel = nT_eval - 1
        nC_sel = nC_eval - 1
        mean_T = cumT[:, nT_sel] / nT_eval[np.newaxis, :]
        mean_C = cumC[:, nC_sel] / nC_eval[np.newaxis, :]
        dhat = mean_T - mean_C
        Z_all = dhat * scale_eval[np.newaxis, :]
        rejected += int(np.any(Z_all > thresh_Z[np.newaxis, :],
                               axis=1).sum())
    return rejected / B

# ============================================================================
# TABLE FUNCTIONS
# ============================================================================

def _get_t0(alpha, beta, delta, sigma2, m_per_arm, r=1.0):
    """Compute t_0 for a specific experiment."""
    m_total = int(math.ceil(m_per_arm * (1 + r)))
    nz_tot = nz_total(alpha, beta, delta, sigma2, r)
    return t0_val(m_total, nz_tot)

def table2():
    """Table 2 (tab:kstar): k* grid across (alpha, beta) for several deltas.

    Shows k* at the default burn-in m=M_DEFAULT for Gaussian sigma=1,
    delta=0.2 (a representative case where nz is reasonably large).
    """
    delta_ref = 0.2  # reference delta for the table
    print("\n" + "=" * 80)
    print(f"TABLE 2: Closed-form k* and saving (%) "
          f"[m={M_DEFAULT}/arm, delta={delta_ref}, Gaussian]")
    print("=" * 80)
    hdr = (f"{'alpha':>6} {'beta':>5} {'t0':>6} | "
           f"{'k*_W':>6} {'sv_W':>6} | "
           f"{'k*_M':>6} {'sv_M':>6} | "
           f"{'k*_J':>6} {'sv_J':>6}")
    print(hdr)
    print("-" * len(hdr))
    for a in ALPHAS_WSKR:
        for b in BETAS:
            nz_tot = nz_total(a, b, delta_ref)
            m_total = 2 * M_DEFAULT  # r=1: total burn-in = 2*m_per_arm
            if nz_tot < m_total:
                print(f"{a:>6.3f} {b:>5.2f}   --- (nz_total={nz_tot:.0f} < m)")
                continue
            t0 = t0_val(m_total, nz_tot)

            knW = k_naive_W(a, b, t0); ksW = kstar_at_t0("wskr", a, b, t0)
            knM = k_naive_M(a, b, t0); ksM = kstar_at_t0("maharaj", a, b, t0)
            knJ = k_naive_J(a, b, t0); ksJ = kstar_at_t0("msprt", a, b, t0)

            svW = 100 * (knW - ksW) / knW
            svM = 100 * (knM - ksM) / knM
            svJ = 100 * (knJ - ksJ) / knJ
            print(f"{a:>6.3f} {b:>5.2f} {t0:>6.3f} | "
                  f"{ksW:>6.3f} {svW:>5.1f}% | "
                  f"{ksM:>6.3f} {svM:>5.1f}% | "
                  f"{ksJ:>6.3f} {svJ:>5.1f}%")


def table3():
    """Table 3 (tab:simpower): Empirical power at alpha=0.05, 1-beta=0.80."""
    print("\n" + "=" * 85)
    print(f"TABLE 3: Empirical AV power (alpha=0.05, 1-beta=0.80, B={B}, m={M_DEFAULT})")
    print("=" * 85)
    alpha, beta = 0.05, 0.20

    # (label, delta, distribution, p_C, r)
    rows = [
        ("Gaussian, r=1",     0.1, "gaussian",  0.20, 1.0),
        ("Gaussian, r=1",     0.2, "gaussian",  0.20, 1.0),
        ("Gaussian, r=1",     0.3, "gaussian",  0.20, 1.0),
        ("Gaussian, r=1",     0.5, "gaussian",  0.20, 1.0),
        ("Gaussian, r=1.5",   0.2, "gaussian",  0.20, 1.5),
        ("Gaussian, r=2",     0.2, "gaussian",  0.20, 2.0),
    ]
    hdr = (f"{'Outcome':<22} {'D':>4} | "
           f"{'pi_kn_W':>7} {'pi_k*_W':>7} | "
           f"{'pi_kn_M':>7} {'pi_k*_M':>7} | "
           f"{'pi_kn_J':>7} {'pi_k*_J':>7}")
    print(hdr)
    print("-" * len(hdr))
    seed_ctr = SEED
    for label, delta, dist, pC, r_val in rows:
        if dist == "gaussian":
            sigma2 = 1.0
        elif dist == "bernoulli":
            sigma2 = pC * (1.0 - pC)
        elif dist == "lognormal":
            sigma2 = (math.e - 1.0) * math.e

        m_total = int(math.ceil(M_DEFAULT * (1 + r_val)))
        nz_tot = nz_total(alpha, beta, delta, sigma2, r_val)
        if nz_tot < m_total:
            print(f"{label:<22} {delta:>4.1f} | "
                  f"{'skip':>7} {'':>7} | {'':>7} {'':>7} | {'':>7} {'':>7}")
            seed_ctr += 6
            continue
        t0 = t0_val(m_total, nz_tot)

        knW = k_naive_W(alpha, beta, t0)
        ksW = kstar_at_t0("wskr", alpha, beta, t0)
        knM = k_naive_M(alpha, beta, t0)
        ksM = kstar_at_t0("maharaj", alpha, beta, t0)
        knJ = k_naive_J(alpha, beta, t0)
        ksJ = kstar_at_t0("msprt", alpha, beta, t0)

        vals = []
        for kv, sim_fn in [(knW, sim_power_wskr), (ksW, sim_power_wskr),
                           (knM, sim_power_maharaj), (ksM, sim_power_maharaj),
                           (knJ, sim_power_msprt), (ksJ, sim_power_msprt)]:
            rng = np.random.default_rng(seed_ctr); seed_ctr += 1
            vals.append(sim_fn(kv, alpha, beta, delta, B, rng,
                               m_per_arm=M_DEFAULT, r=r_val,
                               distribution=dist, p_C=pC))
        print(f"{label:<22} {delta:>4.1f} | "
              f"{vals[0]:>7.3f} {vals[1]:>7.3f} | "
              f"{vals[2]:>7.3f} {vals[3]:>7.3f} | "
              f"{vals[4]:>7.3f} {vals[5]:>7.3f}")


def _extended_grid(boundary, alphas, sim_fn, bdy_label, table_label):
    """Shared logic for Tables 5-7."""
    print(f"\n{'=' * 95}")
    print(f"{table_label}: Extended grid, {bdy_label} "
          f"(Gaussian D=0.2, B={B}, m={M_DEFAULT})")
    print("=" * 95)
    delta = 0.2
    hdr = (f"{'alpha':>7} {'1-b':>5} {'t0':>6} {'k_naive':>8} {'k*':>7} "
           f"{'save':>6} {'pi_kn':>7} {'pi_k*':>7} {'gap':>7}")
    print(hdr)
    print("-" * len(hdr))
    bdy_offset = {"wskr": 0, "maharaj": 3000, "msprt": 6000}
    seed_ctr = SEED + 2000 + bdy_offset.get(bdy_label, 9000)
    for a in alphas:
        for b in BETAS:
            m_total = 2 * M_DEFAULT  # r=1
            nz_tot = nz_total(a, b, delta)
            if nz_tot < m_total:
                print(f"{a:>7.3f} {1-b:>5.2f}   --- (nz_total={nz_tot:.0f} < m)")
                seed_ctr += 2
                continue
            t0 = t0_val(m_total, nz_tot)
            kn = k_naive_for_experiment(bdy_label, a, b, delta)
            ks = kstar_for_experiment(bdy_label, a, b, delta)
            sv = 100 * (kn - ks) / kn
            rng1 = np.random.default_rng(seed_ctr); seed_ctr += 1
            pi_kn = sim_fn(kn, a, b, delta, B, rng1)
            rng2 = np.random.default_rng(seed_ctr); seed_ctr += 1
            pi_ks = sim_fn(ks, a, b, delta, B, rng2)
            gap = pi_ks - (1.0 - b)
            print(f"{a:>7.3f} {1 - b:>5.2f} {t0:>6.3f} {kn:>8.3f} "
                  f"{ks:>7.3f} {sv:>5.1f}% {pi_kn:>7.3f} {pi_ks:>7.3f} "
                  f"{gap:>+7.3f}")


def table5():
    _extended_grid("wskr", ALPHAS_WSKR,
                   sim_power_wskr, "wskr", "TABLE 5")

def table6():
    _extended_grid("maharaj", ALPHAS_MAHARAJ,
                   sim_power_maharaj, "maharaj", "TABLE 6")

def table7():
    _extended_grid("msprt", ALPHAS_MSPRT,
                   sim_power_msprt, "msprt", "TABLE 7")


def table8():
    """Table 8 (tab:lowbase): Low-base-rate Bernoulli validation (WSKR)."""
    print("\n" + "=" * 78)
    print(f"TABLE 8: Low-base-rate Bernoulli "
          f"(WSKR, alpha=0.05, 1-beta=0.80, D=0.1, m={M_DEFAULT})")
    print("=" * 78)
    alpha, beta, delta = 0.05, 0.20, 0.1
    hdr = (f"{'p_C':>7} {'nz_tot':>7} {'t0':>6} {'k_naive':>8} {'k*':>7} "
           f"{'pi_kn':>7} {'pi_k*':>7} {'gap':>7}")
    print(hdr)
    print("-" * len(hdr))
    seed_ctr = SEED + 5000
    m_total = 2 * M_DEFAULT  # r=1
    for pC in [0.20, 0.05, 0.01, 0.001]:
        sigma2 = pC * (1.0 - pC)
        nz_tot = nz_total(alpha, beta, delta, sigma2)
        if nz_tot < m_total:
            print(f"{pC:>7.3f} {nz_tot:>7.0f}  --- (nz_total < m)")
            seed_ctr += 2
            continue
        t0 = t0_val(m_total, nz_tot)
        knW = k_naive_for_experiment("wskr", alpha, beta, delta, sigma2)
        ksW = kstar_for_experiment("wskr", alpha, beta, delta, sigma2)
        rng1 = np.random.default_rng(seed_ctr); seed_ctr += 1
        pi_kn = sim_power_wskr(knW, alpha, beta, delta, B, rng1,
                                distribution="bernoulli", p_C=pC)
        rng2 = np.random.default_rng(seed_ctr); seed_ctr += 1
        pi_ks = sim_power_wskr(ksW, alpha, beta, delta, B, rng2,
                                distribution="bernoulli", p_C=pC)
        gap = pi_ks - 0.80
        print(f"{pC:>7.3f} {nz_tot:>7.0f} {t0:>6.3f} {knW:>8.3f} "
              f"{ksW:>7.3f} {pi_kn:>7.3f} {pi_ks:>7.3f} {gap:>+7.3f}")


def table9():
    """Table 9: Sensitivity of k* to burn-in m.

    Because k* depends on t_0 = m_total / nz_total, and nz_total
    depends on delta, we fix alpha=0.05, beta=0.20 and show results for
    several deltas.  For each (delta, m_total) pair we compute the implied t_0.
    """
    print("\n" + "=" * 100)
    print("TABLE 9: Sensitivity of k* to burn-in m_total (alpha=0.05, beta=0.20, Gaussian)")
    print("=" * 100)
    alpha, beta = 0.05, 0.20

    deltas = [0.5, 0.2, 0.1, 0.05]
    m_total_list = [20, 100, 200, 1000]  # total burn-in

    for bdy_name in ["wskr", "maharaj", "msprt"]:
        print(f"\n  {bdy_name.upper()}:")
        hdr = (f"  {'delta':>6} {'nz_tot':>7} | " +
               " | ".join(f"{'m=' + str(m):>10}" for m in m_total_list) +
               f" | {'m=nz':>10}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for delta in deltas:
            nz_tot = nz_total(alpha, beta, delta)
            vals = []
            for m_tot in m_total_list:
                if nz_tot < m_tot:
                    vals.append(f"{'---':>10}")
                else:
                    try:
                        t0 = t0_val(m_tot, nz_tot)
                        v = kstar_at_t0(bdy_name, alpha, beta, t0)
                        vals.append(f"{v:>10.3f}")
                    except Exception:
                        vals.append(f"{'N/A':>10}")
            # m = nz case (original paper's assumption, t0 = 1)
            try:
                v_nz = kstar_at_t0(bdy_name, alpha, beta, 1.0)
                vals.append(f"{v_nz:>10.3f}")
            except Exception:
                vals.append(f"{'N/A':>10}")
            print(f"  {delta:>6.2f} {nz_tot:>7.0f} | " +
                  " | ".join(vals))


# ============================================================================
# CLI
# ============================================================================

TABLE_MAP = {
    "table2": table2, "table3": table3,
    "table5": table5, "table6": table6, "table7": table7,
    "table8": table8, "table9": table9,
}

if __name__ == "__main__":
    wall_t0 = time.time()
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(TABLE_MAP.keys())
    for name in targets:
        fn = TABLE_MAP.get(name.lower())
        if fn is None:
            print(f"Unknown table: {name}. Options: {list(TABLE_MAP.keys())}")
            sys.exit(1)
        fn()
    elapsed = time.time() - wall_t0
    print(f"\nDone in {elapsed:.1f}s")

#!/usr/bin/env python3
"""
Compute k* tables with explicit delta, so t_0 = 2*m_per_arm / n_z_total
reflects a realistic experiment, not the canonical delta=1 world.
"""
import math
import numpy as np
from scipy import stats, optimize
from scipy.special import lambertw

LAMBDA_W = {0.10: 4.93, 0.05: 6.35, 0.025: 7.67, 0.01: 9.50}

def zq(p):
    return float(stats.norm.ppf(1.0 - p))

def nz_total(alpha, beta, delta, sigma2=1.0):
    mu_d = zq(alpha) + zq(beta)
    return 4.0 * sigma2 * mu_d**2 / delta**2

def lam_M(alpha):
    return float(-lambertw(-alpha**2 / math.e, k=-1).real - 1.0)

def Phi2(h, k, rho):
    if h < -8 or k < -8: return 0.0
    if h > 8 and k > 8: return 1.0
    if h > 8: return float(stats.norm.cdf(k))
    if k > 8: return float(stats.norm.cdf(h))
    return float(stats.multivariate_normal(
        mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([h, k]))

# ── Boundaries in Y-space ──

def b_W(t, alpha, t0):
    La = LAMBDA_W[alpha]
    return math.sqrt(t * (La + math.log(t / t0)))

def bp_W(t, alpha, t0):
    La = LAMBDA_W[alpha]
    return (La + math.log(t / t0) + 1.0) / (2.0 * b_W(t, alpha, t0))

def _b_M_orig(s, alpha):
    lm = lam_M(alpha)
    u = lm * s + 1.0
    return math.sqrt(2.0 * u / lm * math.log(1.0 + math.sqrt(u) / (2.0 * alpha)))

def _bp_M_orig(s, alpha):
    lm = lam_M(alpha)
    u = lm * s + 1.0
    xi = math.sqrt(u)
    q = math.log(1.0 + xi / (2.0 * alpha))
    return (2.0 * q + xi / (2.0 * alpha + xi)) / (2.0 * _b_M_orig(s, alpha))

def b_M(t, alpha, t0):
    return math.sqrt(t0) * _b_M_orig(t / t0, alpha)

def bp_M(t, alpha, t0):
    return _bp_M_orig(t / t0, alpha) / math.sqrt(t0)

def b_J(t, alpha, mu_d):
    eta = t * mu_d**2
    return math.sqrt(2 * (1 + eta) / mu_d**2 * (math.log(1/alpha) + 0.5 * math.log(1 + eta)))

def bp_J(k, alpha, mu_d):
    eta = k * mu_d**2
    c = math.log(1/alpha)
    return (c + 0.5 * math.log(1 + eta) + 0.5) / b_J(k, alpha, mu_d)

# ── Closed form with general t_0 ──

def pi_closed(k, mu_d, bk, bprime, t0):
    T = k - t0
    if T <= 1e-10:
        return float(stats.norm.cdf((t0 * mu_d - bk) / math.sqrt(t0)))
    s = bprime
    L_t0 = bk - s * T
    cx = (L_t0 - t0 * mu_d) / math.sqrt(t0)
    nu = mu_d - s
    rho = -math.sqrt(t0 / k)
    P0 = float(stats.norm.cdf(-cx))
    I1 = Phi2(cx, (nu * T - math.sqrt(t0) * cx) / math.sqrt(T + t0), rho)
    I2 = (math.exp(2 * math.sqrt(t0) * nu * (cx + math.sqrt(t0) * nu))
          * Phi2(cx + 2 * math.sqrt(t0) * nu,
                 (-nu * T - math.sqrt(t0) * cx - 2 * t0 * nu) / math.sqrt(T + t0),
                 rho))
    return P0 + I1 + I2

# ── k* solvers ──

def kstar_W(alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    def f(k): return pi_closed(k, mu_d, b_W(k, alpha, t0), bp_W(k, alpha, t0), t0) - (1 - beta)
    return optimize.brentq(f, t0 + 1e-6, 100.0, xtol=1e-6)

def kstar_M(alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    def f(k): return pi_closed(k, mu_d, b_M(k, alpha, t0), bp_M(k, alpha, t0), t0) - (1 - beta)
    return optimize.brentq(f, t0 + 1e-6, 100.0, xtol=1e-6)

def kstar_J(alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    def f(k): return pi_closed(k, mu_d, b_J(k, alpha, mu_d), bp_J(k, alpha, mu_d), t0) - (1 - beta)
    return optimize.brentq(f, t0 + 1e-6, 100.0, xtol=1e-6)

def k_naive(b_fn, alpha, beta, t0):
    mu_d = zq(alpha) + zq(beta)
    zb = zq(beta)
    def f(k):
        if k <= t0: return -1.0
        return b_fn(k) - (k * mu_d - zb * math.sqrt(k))
    lo = t0 + 1e-6
    hi = 100.0
    while f(hi) < 0 and hi < 1000: hi *= 2
    return optimize.brentq(f, lo, hi, xtol=1e-10)

# ── Table 2: k* on (alpha, beta) grid at fixed m and delta ──

def table2(m_per_arm=20, delta=0.1):
    print(f"\nTABLE 2: k* and saving (m={m_per_arm} per arm, delta={delta})")
    print("=" * 78)
    hdr = (f"{'alpha':>6} {'beta':>5} {'t0':>6} | "
           f"{'k*_W':>6} {'kn_W':>6} {'sv_W':>6} | "
           f"{'k*_M':>6} {'kn_M':>6} {'sv_M':>6} | "
           f"{'k*_J':>6} {'kn_J':>6} {'sv_J':>6}")
    print(hdr)
    print("-" * len(hdr))
    for a in [0.01, 0.025, 0.05, 0.10]:
        for b in [0.05, 0.10, 0.20]:
            nzt = nz_total(a, b, delta)
            t0 = 2 * m_per_arm / nzt
            if t0 >= 1.0:
                print(f"{a:>6.3f} {b:>5.2f} {t0:>6.3f} |  m > nz, skipped")
                continue
            mu_d = zq(a) + zq(b)
            b_W_fn = lambda k: b_W(k, a, t0)
            b_M_fn = lambda k: b_M(k, a, t0)
            b_J_fn = lambda k: b_J(k, a, mu_d)
            try:
                ksW = kstar_W(a, b, t0); knW = k_naive(b_W_fn, a, b, t0)
                ksM = kstar_M(a, b, t0); knM = k_naive(b_M_fn, a, b, t0)
                ksJ = kstar_J(a, b, t0); knJ = k_naive(b_J_fn, a, b, t0)
                svW = 100 * (knW - ksW) / knW
                svM = 100 * (knM - ksM) / knM
                svJ = 100 * (knJ - ksJ) / knJ
                print(f"{a:>6.3f} {b:>5.2f} {t0:>6.4f} | "
                      f"{ksW:>6.3f} {knW:>6.3f} {svW:>5.1f}% | "
                      f"{ksM:>6.3f} {knM:>6.3f} {svM:>5.1f}% | "
                      f"{ksJ:>6.3f} {knJ:>6.3f} {svJ:>5.1f}%")
            except Exception as e:
                print(f"{a:>6.3f} {b:>5.2f} {t0:>6.4f} | error: {e}")

# ── Table 9: Sensitivity to m ──

def table9():
    alpha, beta = 0.05, 0.20
    mu_d = zq(alpha) + zq(beta)
    print(f"\nTABLE 9: Sensitivity to m (alpha={alpha}, beta={beta})")
    print("=" * 90)
    m_values = [10, 20, 50, 100, 500, 1000]
    for delta in [0.05, 0.10, 0.20]:
        nzt = nz_total(alpha, beta, delta)
        nz_arm = nzt / 2
        print(f"\ndelta={delta}, nz_per_arm={nz_arm:.0f}, nz_total={nzt:.0f}")
        hdr = f"  {'m_arm':>6} {'t0':>8} | {'k*_W':>7} {'kn_W':>7} {'sv_W':>6} | {'k*_M':>7} {'kn_M':>7} {'sv_M':>6} | {'k*_J':>7} {'kn_J':>7} {'sv_J':>6}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for m in m_values:
            t0 = 2 * m / nzt
            if t0 >= 0.99:
                # Also include m = nz_arm for comparison
                break
            b_W_fn = lambda k, _t0=t0: b_W(k, alpha, _t0)
            b_M_fn = lambda k, _t0=t0: b_M(k, alpha, _t0)
            b_J_fn = lambda k: b_J(k, alpha, mu_d)
            try:
                ksW = kstar_W(alpha, beta, t0); knW = k_naive(b_W_fn, alpha, beta, t0)
                ksM = kstar_M(alpha, beta, t0); knM = k_naive(b_M_fn, alpha, beta, t0)
                ksJ = kstar_J(alpha, beta, t0); knJ = k_naive(b_J_fn, alpha, beta, t0)
                svW = 100 * (knW - ksW) / knW
                svM = 100 * (knM - ksM) / knM
                svJ = 100 * (knJ - ksJ) / knJ
                print(f"  {m:>6} {t0:>8.5f} | {ksW:>7.3f} {knW:>7.3f} {svW:>5.1f}% | "
                      f"{ksM:>7.3f} {knM:>7.3f} {svM:>5.1f}% | "
                      f"{ksJ:>7.3f} {knJ:>7.3f} {svJ:>5.1f}%")
            except Exception as e:
                print(f"  {m:>6} {t0:>8.5f} | error: {e}")
        # Also show m = nz_arm (the old paper's convention)
        t0_old = 1.0
        b_W_fn = lambda k: b_W(k, alpha, t0_old)
        b_M_fn = lambda k: b_M(k, alpha, t0_old)
        ksW = kstar_W(alpha, beta, t0_old); knW = k_naive(b_W_fn, alpha, beta, t0_old)
        ksM = kstar_M(alpha, beta, t0_old); knM = k_naive(b_M_fn, alpha, beta, t0_old)
        ksJ = kstar_J(alpha, beta, t0_old); knJ = k_naive(lambda k: b_J(k, alpha, mu_d), alpha, beta, t0_old)
        svW = 100*(knW-ksW)/knW; svM = 100*(knM-ksM)/knM; svJ = 100*(knJ-ksJ)/knJ
        print(f"  {'nz/2':>6} {'1.0':>8} | {ksW:>7.3f} {knW:>7.3f} {svW:>5.1f}% | "
              f"{ksM:>7.3f} {knM:>7.3f} {svM:>5.1f}% | "
              f"{ksJ:>7.3f} {knJ:>7.3f} {svJ:>5.1f}%")


if __name__ == "__main__":
    table2(m_per_arm=20, delta=0.1)
    table2(m_per_arm=20, delta=0.05)
    table9()

# Monte Carlo illustration of the results of the paper (synthetic data only; fixed seeds). A simulation supports
# the theorems, it does not prove them: the exact checks are in benchmark_check.py, static_checks.py and
# dynamic_checks.py.
#
# PART 1 (static scalar model): slopes under three rules, the conjugate rule, the two-gain estimate, the counterfactual
#         for a fourth rule against a direct simulation of that rule, and the error of treating the slope as invariant.
# PART 2 (belief data with measurement error): the regression of a noisy forecast on the instrument estimates the gain
#         without bias at every noise level; the regression of the outcome on instrument AND forecast gives the
#         forecast a coefficient near zero.
# PART 3 (dynamic scalar model): one regime; the two channels are recovered from the lag pattern; the predicted lag
#         coefficients under a new rule are compared with a direct simulation of the new rule.
# usage: python -X utf8 simulation.py [seed]
import sys
import numpy as np


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def part1(g, N=2_000_000):
    vs, ve, beta, gamma = 1.0, 0.64, -1.0, 1.5
    k = lambda phi: phi * vs / (phi * phi * vs + ve)
    def draw(phi):
        s = g.normal(0, np.sqrt(vs), N); u = phi * s + g.normal(0, np.sqrt(ve), N)
        a = beta * u + gamma * k(phi) * u + g.normal(0, 0.5, N)        # the public's belief is k(phi) u
        return s, u, a
    out = {}
    for name, phi in (('rule 1', 0.5), ('rule 2', 2.0), ('conjugate of rule 1', ve / vs / 0.5), ('new rule', 1.0)):
        s, u, a = draw(phi)
        out[name] = (phi, np.dot(a, u) / np.dot(u, u), np.dot(s, u) / np.dot(u, u))
        print("  %-20s phi = %.2f: slope of a on u = %+.4f (theory %+.4f); gain from (s, u) = %.4f (theory %.4f)"
              % (name, phi, out[name][1], beta + gamma * k(phi), out[name][2], k(phi)))
    (p1, m1, k1), (p2, m2, k2) = out['rule 1'], out['rule 2']
    g_hat = (m2 - m1) / (k2 - k1); b_hat = m1 - g_hat * k1
    print("  two-gain estimate from rules 1 and 2: gamma = %.4f (true %.1f), beta = %.4f (true %.1f)" % (g_hat, gamma, b_hat, beta))
    pred = b_hat + g_hat * k(1.0)
    print("  counterfactual slope for the new rule: predicted %+.4f, simulated %+.4f, slope of rule 1 carried over %+.4f"
          % (pred, out['new rule'][1], m1))
    print("  error of carrying the slope of rule 1 over: %+.4f; theory gamma (k1 - k*) = %+.4f" % (m1 - out['new rule'][1], gamma * (k(0.5) - k(1.0))))
    print("  conjugate rule: slope %+.4f against %+.4f under rule 1 (equal in theory)" % (out['conjugate of rule 1'][1], m1))


def part2(g, N=20_000, reps=300):
    vs, ve, beta, gamma, phi = 1.0, 0.64, -1.0, 1.5, 0.5
    kk = phi * vs / (phi * phi * vs + ve)
    print("  true gain %.4f; %d replications of %d observations" % (kk, reps, N))
    for sd in (0.0, 0.5, 2.0):
        est, horse = [], []
        for _ in range(reps):
            s = g.normal(0, 1, N); u = phi * s + g.normal(0, np.sqrt(ve), N)
            f = kk * u + g.normal(0, sd, N) if sd > 0 else kk * u
            a = beta * u + gamma * kk * u + g.normal(0, 0.5, N)
            est.append(np.dot(f, u) / np.dot(u, u))
            if sd > 0:
                horse.append(ols(np.column_stack([u, f]), a)[1])
        print("  forecast noise sd %.1f: gain estimate mean %.4f, sd %.4f%s"
              % (sd, np.mean(est), np.std(est), "" if sd == 0 else "; coefficient on the forecast in the joint regression: mean %+.4f, sd %.4f (true gamma %.1f)" % (np.mean(horse), np.std(horse), gamma)))


def riccati(F, S, tau):
    q = S * (1 - F * F)
    b = tau * (1 - F * F) - q
    P = (-b + np.sqrt(b * b + 4 * q * tau)) / 2
    kappa = P / (P + tau)
    return kappa, F * (1 - kappa)


def simulate_dynamic(g, T, F, S, tau, c, B, gt, sd_xi=0.5):
    """theta_t = c * (baseline systematic component); public filter in units of c*theta; coefficient gt/c on it"""
    q = S * (1 - F * F)
    w = g.normal(0, np.sqrt(q), T)
    th = np.empty(T); th[0] = g.normal(0, np.sqrt(S))
    for t in range(1, T):
        th[t] = F * th[t - 1] + w[t]
    u = c * th + g.normal(0, np.sqrt(tau), T)
    kappa, lam = riccati(F, c * c * S, tau)
    hat = np.empty(T); hat[0] = kappa * u[0]
    for t in range(1, T):
        hat[t] = lam * hat[t - 1] + kappa * u[t]
    y = (gt / c) * hat + g.normal(0, sd_xi, T)
    for j, bj in enumerate(B):
        y[j:] += bj * u[:T - j]
    return u, y


def lag_coefficients(u, y, L):
    T = len(u)
    X = np.column_stack([u[L - j:T - j] for j in range(L + 1)])
    return ols(X, y[L:])


def part3(g, T=1_000_000):
    F, S, tau, B, gt, m, L = 0.9, 1.0, 0.5, [-1.0, -0.3], 1.2, 1, 10
    u, y = simulate_dynamic(g, T, F, S, tau, 1.0, B, gt)
    c0, c1, c2 = np.mean(u * u), np.mean(u[1:] * u[:-1]), np.mean(u[2:] * u[:-2])
    F_h = c2 / c1; S_h = c1 / F_h; tau_h = c0 - S_h
    k_h, l_h = riccati(F_h, S_h, tau_h)
    D = lag_coefficients(u, y, L)
    js = np.arange(m + 1, L + 1)
    reg = k_h * l_h ** js
    gt_h = np.dot(reg, D[js]) / np.dot(reg, reg)                    # least squares over the lags beyond the direct memory
    B_h = [D[j] - gt_h * k_h * l_h ** j for j in range(m + 1)]
    kap, lam = riccati(F, S, tau)
    print("  from the instrument alone: F = %.4f (true %.2f), S = %.4f (%.2f), tau = %.4f (%.2f); kappa = %.4f (%.4f), lam = %.4f (%.4f)"
          % (F_h, F, S_h, S, tau_h, tau, k_h, kap, l_h, lam))
    print("  information channel Gam/phi = %.4f (true %.2f); direct channel B_0 = %+.4f (%+.1f), B_1 = %+.4f (%+.1f)"
          % (gt_h, gt, B_h[0], B[0], B_h[1], B[1]))
    for c in (2.0, 0.5):
        ks, ls = riccati(F_h, c * c * S_h, tau_h)
        pred = [(B_h[j] if j <= m else 0.0) + gt_h / c * ks * ls ** j for j in range(5)]
        u2, y2 = simulate_dynamic(g, T, F, S, tau, c, B, gt)
        D2 = lag_coefficients(u2, y2, L)
        print("  new rule phi* = %.1f phi, lag coefficients 0..4: predicted %s" % (c, " ".join("%+.3f" % v for v in pred)))
        print("  %s simulated %s" % (" " * 44, " ".join("%+.3f" % v for v in D2[:5])))
        print("  %s old rule  %s   (largest error if carried over: %.3f; of the prediction: %.3f)"
              % (" " * 44, " ".join("%+.3f" % v for v in D[:5]), np.max(np.abs(D[:5] - D2[:5])), np.max(np.abs(np.array(pred) - D2[:5]))))


def main(seed=20261130):
    g = np.random.default_rng(seed)
    print("seed %d" % seed)
    print("PART 1 static model (2,000,000 draws per rule)"); part1(g)
    print("PART 2 belief data with measurement error"); part2(g)
    print("PART 3 dynamic model, one regime (1,000,000 periods)"); part3(g)


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:2]))

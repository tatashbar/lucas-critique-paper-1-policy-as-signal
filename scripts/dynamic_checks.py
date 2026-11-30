# Checks of the dynamic results of the paper (Lemmas 2 and 3, Theorems 4 and 5, Proposition 6).
#
# Model. s_{t+1} = F s_t + w_{t+1}, u_t = Phi s_t + eps_t (public), public belief shat_t = E[s_t | u_t, u_{t-1}, ...]
# (steady-state Kalman filter: shat_t = N shat_{t-1} + K u_t, N = (I - K Phi) F), outcome
#     y_t = sum_{j=0..m} B_j u_{t-j} + Gam shat_t + xi_t,
# so the projection of y_t on the history of u has coefficients D_j = B_j + Gam N^j K (j <= m), Gam N^j K (j > m).
#
# PART A (scalar model, exact rational / exact algebraic arithmetic). In units of the systematic component
# theta_t = phi s_t: S = Var(theta), tau = Var(eps), kappa = gain on u, lam = F (1 - kappa), gt = Gam / phi.
#   A1  Riccati equation and the orthogonality conditions E[(theta_t - thetahat_t) u_{t-i}] = 0, i = 0..12, for
#       thetahat_t = sum_j kappa lam^j u_{t-j}   (exact, infinite sums in closed form)
#   A2  identification from ONE regime: (F, S, tau) from the autocovariances c0, c1, c2 of u; kappa, lam from the
#       Riccati equation; gt = D_{m+1} / (kappa lam^{m+1}); B_j = D_j - gt kappa lam^j; one overidentifying equation
#   A3  counterfactual rule phi* = c phi: the lag coefficients D*_j computed from identified quantities only equal
#       the true ones (c is an exact square root; sympy)
#   A4  the three failures: F = 0; tau = 0; unrestricted lag length. In each an explicit second structure has the
#       same D_j for all j and another counterfactual
#   A5  anticipation effect a1 E_t u_{t+1}: one regime does not separate (a1, Gam); two regimes do
# PART B (vector model, floating point, tolerance 1e-8)
#   B1  steady-state filter against direct Gaussian conditioning on 60 lags; I - K Phi = (I + P Phi' R^{-1} Phi)^{-1}
#   B2  recovery of Gam and B_j from the D_j when F is nonsingular
#   B3  a singular F (one fundamental without persistence): N^{m+1} C is a proper subspace of C, and an explicit
#       second structure has the same D_j (j <= 40) and another counterfactual
# usage: python -X utf8 dynamic_checks.py [seed] [instances]
import sys, random
from fractions import Fraction as Fr
import numpy as np
import sympy as sp


def rq(rng, lo=1, hi=9):
    return Fr(rng.randint(lo, hi), rng.randint(lo, hi))


def scalar_instance(rng, F=None, kappa=None):
    F = Fr(rng.choice([-1, 1]) * rng.randint(1, 9), 10) if F is None else F
    kappa = Fr(rng.randint(1, 9), 10) if kappa is None else kappa
    tau = rq(rng)
    P = kappa * tau / (1 - kappa)                    # prior variance of theta_t given the past of u
    q = P * (1 - F * F * (1 - kappa))                # innovation variance of theta that makes P stationary
    S = q / (1 - F * F)
    return F, kappa, tau, P, q, S


def part_A(rng, n_inst, cnt):
    for _ in range(n_inst):
        F, kappa, tau, P, q, S = scalar_instance(rng)
        lam = F * (1 - kappa)
        assert P == F * F * (P * tau / (P + tau)) + q and kappa == P / (P + tau)          # A1 Riccati
        assert P * P + P * (tau * (1 - F * F) - q) - q * tau == 0 and P > 0               # the quadratic for P
        for i in range(13):                                                                # A1 orthogonality
            conv = sum(lam ** j * F ** (i - j) for j in range(i + 1)) + lam ** i * (lam * F) / (1 - lam * F)
            assert S * F ** i == kappa * (tau * lam ** i + S * conv)
        cnt['A1'] += 1
        # A2
        m = rng.randint(0, 2)
        phi = rq(rng) * rng.choice([-1, 1]); Gam = rq(rng) * rng.choice([-1, 1]); gt = Gam / phi
        B = [rq(rng) * rng.choice([-1, 1]) for _ in range(m + 1)]
        D = [(B[j] if j <= m else 0) + gt * kappa * lam ** j for j in range(m + 4)]
        c0, c1, c2 = S + tau, S * F, S * F * F
        F_h = c2 / c1; S_h = c1 / F_h; tau_h = c0 - S_h; q_h = S_h * (1 - F_h * F_h)
        assert (F_h, S_h, tau_h, q_h) == (F, S, tau, q)
        disc = (tau_h * (1 - F_h ** 2) - q_h) ** 2 + 4 * q_h * tau_h
        P_h = (-(tau_h * (1 - F_h ** 2) - q_h) + sp.sqrt(sp.Rational(disc.numerator, disc.denominator))) / 2
        assert sp.nsimplify(P_h) == sp.Rational(P.numerator, P.denominator)
        k_h = P / (P + tau_h); l_h = F_h * (1 - k_h)
        gt_h = D[m + 1] / (k_h * l_h ** (m + 1))
        B_h = [D[j] - gt_h * k_h * l_h ** j for j in range(m + 1)]
        assert gt_h == gt and B_h == B and D[m + 2] == gt_h * k_h * l_h ** (m + 2); cnt['A2'] += 1
        # A3 counterfactual with a rational target gain kappa* (so that everything but c is rational)
        ks = Fr(rng.randint(1, 9), 10)
        if ks == kappa:
            ks = Fr(1, 20)
        Ps = ks * tau / (1 - ks); qs = Ps * (1 - F * F * (1 - ks)); Ss = qs / (1 - F * F); ls = F * (1 - ks)
        c = sp.sqrt(sp.Rational((Ss / S).numerator, (Ss / S).denominator)) * rng.choice([-1, 1])
        R_ = lambda x: sp.Rational(x.numerator, x.denominator)
        true = [(R_(B[j]) if j <= m else 0) + R_(Gam) / (c * R_(phi)) * R_(ks) * R_(ls) ** j for j in range(m + 4)]
        # from identified quantities: S* = c^2 S_h, then the Riccati root, then the coefficients
        Ss_h = c ** 2 * R_(S_h); qs_h = Ss_h * (1 - R_(F_h) ** 2)
        Ps_h = (-(R_(tau_h) * (1 - R_(F_h) ** 2) - qs_h) + sp.sqrt((R_(tau_h) * (1 - R_(F_h) ** 2) - qs_h) ** 2 + 4 * qs_h * R_(tau_h))) / 2
        ks_h = Ps_h / (Ps_h + R_(tau_h)); ls_h = R_(F_h) * (1 - ks_h)
        est = [(R_(B_h[j]) if j <= m else 0) + R_(gt_h) / c * ks_h * ls_h ** j for j in range(m + 4)]
        assert all(sp.simplify(a - b) == 0 for a, b in zip(true, est)); cnt['A3'] += 1
        # A4 failures
        t = rq(rng)
        # (i) no persistence, F = 0: lam = 0, D_0 = B_0 + gt kappa, D_j = B_j
        F0, k0, tau0, P0, q0, S0 = scalar_instance(rng, F=Fr(0))
        D_a = [B[0] + gt * k0] + B[1:]; D_b = [B[0] - t * k0 + (gt + t) * k0] + B[1:]
        assert D_a == D_b
        ks0 = Fr(rng.randint(1, 9), 10); c0_ = sp.sqrt(sp.Rational(((ks0 * tau0 / (1 - ks0)) / S0).numerator, ((ks0 * tau0 / (1 - ks0)) / S0).denominator))
        diff = sp.simplify(R_(t) * R_(ks0) / c0_ - R_(t) * R_(k0))        # change of D*_0 between the two structures
        assert (diff != 0) == (sp.simplify(R_(ks0) - c0_ * R_(k0)) != 0)
        # (ii) fully revealing, tau = 0: u_t = theta_t, so thetahat_t = u_t (kappa = 1, lam = F (1 - kappa) = 0) whatever
        #      F is; the orthogonality conditions hold trivially, and D_0 = B_0 + gt, D_j = B_j for j >= 1
        k1 = Fr(1); assert F * (1 - k1) == 0
        assert [B[0] + gt * k1] + B[1:] == [(B[0] - t * k1) + (gt + t) * k1] + B[1:]
        # (iii) unrestricted lags: B'_j = B_j - t kappa lam^j for all j, gt' = gt + t
        for j in range(12):
            Bj = B[j] if j <= m else Fr(0)
            assert Bj + gt * kappa * lam ** j == (Bj - t * kappa * lam ** j) + (gt + t) * kappa * lam ** j
        d0 = sp.simplify(R_(t) * (R_(ks) / c - R_(kappa)))               # D*_0 differs unless kappa* = c kappa
        assert (d0 != 0) == (sp.simplify(R_(ks) - c * R_(kappa)) != 0)
        cnt['A4'] += 1
        # A5 anticipation: coefficient on thetahat is e(c) = a1 F + (Gam/phi)/c
        a1 = rq(rng) * rng.choice([-1, 1])
        e = lambda cc, a=a1, G=Gam: a * F + (G / phi) / cc
        a1b, Gamb = a1 + t, Gam - t * F * phi
        assert e(Fr(1)) == e(Fr(1), a1b, Gamb)
        c2_ = rq(rng) + 1; c3_ = rq(rng) + 3
        assert e(c3_) != e(c3_, a1b, Gamb)                              # F != 0 here, c3 != 1
        G_over_phi = (e(Fr(1)) - e(c2_)) / (1 - 1 / c2_); a1F = e(Fr(1)) - G_over_phi
        assert G_over_phi == Gam / phi and a1F == a1 * F and a1F + G_over_phi / c3_ == e(c3_); cnt['A5'] += 1


def dare(F, Q, Phi, R, it=20000):
    P = Q.copy()
    for _ in range(it):
        Kg = P @ Phi.T @ np.linalg.inv(Phi @ P @ Phi.T + R)
        Pn = F @ (P - Kg @ Phi @ P) @ F.T + Q
        if np.max(np.abs(Pn - P)) < 1e-15:
            P = Pn; break
        P = Pn
    Kg = P @ Phi.T @ np.linalg.inv(Phi @ P @ Phi.T + R)
    return P, Kg, (np.eye(F.shape[0]) - Kg @ Phi) @ F


def stat_var(F, Q):
    n = F.shape[0]
    return np.linalg.solve(np.eye(n * n) - np.kron(F, F), Q.reshape(-1)).reshape(n, n)


def rand_pd(g, k):
    A = g.normal(size=(k, k)); return A @ A.T + 0.5 * np.eye(k)


def part_B(seed, n_inst, cnt):
    g = np.random.default_rng(seed)
    for it in range(n_inst):
        n, p, q = [(2, 1, 1), (2, 2, 1), (3, 1, 2), (3, 2, 1)][it % 4]
        F = g.normal(size=(n, n)); F = 0.85 * F / max(abs(np.linalg.eigvals(F)))
        Q, R, Phi = rand_pd(g, n), rand_pd(g, p), g.normal(size=(p, n))
        P, K, N = dare(F, Q, Phi, R)
        # B1
        Sig = stat_var(F, Q); T = 60
        Cs = np.hstack([np.linalg.matrix_power(F, j) @ Sig @ Phi.T for j in range(T + 1)])
        Vu = np.zeros((p * (T + 1), p * (T + 1)))
        for i in range(T + 1):
            for j in range(T + 1):
                blk = Phi @ np.linalg.matrix_power(F, abs(i - j)) @ Sig @ Phi.T
                Vu[i * p:(i + 1) * p, j * p:(j + 1) * p] = blk if j >= i else blk.T
            Vu[i * p:(i + 1) * p, i * p:(i + 1) * p] += R
        Wt = Cs @ np.linalg.inv(Vu)
        err = max(np.max(np.abs(Wt[:, j * p:(j + 1) * p] - np.linalg.matrix_power(N, j) @ K)) for j in range(8))
        assert err < 1e-8, err
        assert np.max(np.abs((np.eye(n) - K @ Phi) - np.linalg.inv(np.eye(n) + P @ Phi.T @ np.linalg.inv(R) @ Phi))) < 1e-9
        assert abs(np.linalg.det(N)) > 1e-12
        cnt['B1'] += 1
        # B2
        m = it % 3
        B = [g.normal(size=(q, p)) for _ in range(m + 1)]; Gam = g.normal(size=(q, n))
        L = n + 3
        D = [(B[j] if j <= m else 0) + Gam @ np.linalg.matrix_power(N, j) @ K for j in range(m + 1 + L)]
        X = np.hstack([np.linalg.matrix_power(N, j) @ K for j in range(m + 1, m + 1 + L)])
        Y = np.hstack(D[m + 1:])
        assert np.linalg.matrix_rank(X, tol=1e-10) == n
        Gam_h = Y @ np.linalg.pinv(X)
        B_h = [D[j] - Gam_h @ np.linalg.matrix_power(N, j) @ K for j in range(m + 1)]
        assert np.max(np.abs(Gam_h - Gam)) < 1e-6 and max(np.max(np.abs(a - b)) for a, b in zip(B_h, B)) < 1e-6
        cnt['B2'] += 1
        # B3 one fundamental without persistence
        n, p, q = 2, 1, 1
        F = np.array([[0.8, 0.0], [0.0, 0.0]]); Q = rand_pd(g, 2); R = rand_pd(g, 1); Phi = g.normal(size=(1, 2))
        P, K, N = dare(F, Q, Phi, R)
        Ctr = np.hstack([np.linalg.matrix_power(N, j) @ K for j in range(n)])
        assert np.linalg.matrix_rank(Ctr, tol=1e-10) == 2 and np.linalg.matrix_rank(N @ Ctr, tol=1e-10) == 1
        delta = np.linalg.svd(N)[0][:, -1:]                # left singular vector of the zero singular value: delta' N = 0
        assert np.max(np.abs(delta.T @ N)) < 1e-12
        e = np.array([[1.3]]); Delta = e @ delta.T
        B0, Gam = g.normal(size=(1, 1)), g.normal(size=(1, 2))
        B0b, Gamb = B0 - Delta @ K, Gam + Delta
        for j in range(41):
            NjK = np.linalg.matrix_power(N, j) @ K
            d1 = (B0 if j == 0 else 0) + Gam @ NjK; d2 = (B0b if j == 0 else 0) + Gamb @ NjK
            assert np.max(np.abs(d1 - d2)) < 1e-12
        Phis = Phi * 2.5
        _, Ks, Ns = dare(F, Q, Phis, R)
        assert abs(((B0 + Gam @ Ks) - (B0b + Gamb @ Ks)).item()) > 1e-6     # the counterfactual D*_0 differs
        cnt['B3'] += 1


def main(seed=20261130, n_inst=200):
    rng = random.Random(seed)
    cnt = dict.fromkeys(['A1', 'A2', 'A3', 'A4', 'A5', 'B1', 'B2', 'B3'], 0)
    part_A(rng, n_inst, cnt)
    part_B(seed, max(8, n_inst // 10), cnt)
    print("seed %d" % seed)
    print("A1 Riccati and orthogonality of the steady-state filter (exact):      %d" % cnt['A1'])
    print("A2 one regime identifies F, S, tau, kappa, lam, Gam/phi, B_j (exact):  %d" % cnt['A2'])
    print("A3 counterfactual lag coefficients from identified quantities (exact): %d" % cnt['A3'])
    print("A4 failures (no persistence, full revelation, unrestricted lags):      %d" % cnt['A4'])
    print("A5 anticipation effect: one regime fails, two regimes identify:        %d" % cnt['A5'])
    print("B1 vector filter against direct conditioning (tolerance 1e-8):         %d" % cnt['B1'])
    print("B2 vector recovery of Gam and B_j, F nonsingular (tolerance 1e-6):     %d" % cnt['B2'])
    print("B3 singular F: same D_j, different counterfactual:                     %d" % cnt['B3'])
    print("ALL DYNAMIC CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:3]))

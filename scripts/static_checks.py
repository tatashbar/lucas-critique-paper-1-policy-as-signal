# Exact checks (rational arithmetic, sympy) of the static results of the paper on random instances.
#
# Model. s in R^n ~ N(0, Ss); regime (Phi, R): u = Phi s + eps in R^p, eps ~ N(0, R); public belief
# shat = E[s | public]; outcome y = B u + G shat + xi in R^q. Gain K = Ss Phi' V^{-1}, V = Phi Ss Phi' + R.
# Every check builds the joint covariance of the primitives, forms the observables as linear maps of them, and
# compares population regression coefficients / covariance matrices as exact rational matrices.
#
#   T1a  reduced form: Cov(y,u) V^{-1} = B + G K
#   T1e  one regime, noisy belief measure f = shat + nu: the regression of y on (u, f) gives (M, 0) for every G,
#        while the regression of f on u gives the gain K
#   T1b  transport formula: if K* - K1 = sum_j (Kj - K1) Wj then M* = M1 + sum_j (Mj - M1) Wj
#   T1c  sharpness: if range(K* - K1) is not inside R = sum_j range(Kj - K1), an explicit second structure
#        (B - D K1, G + D) gives the same joint covariance of (s, eps, u, shat, y) in every observed regime and a
#        different M*
#   T1d  extra public signal z: shat = K u + L ztilde, regression of y on (u, ztilde) gives (M, G L);
#        Cov(s, ztilde) = Var(s|u) Psi'
#   T2   experiments: labeled (regression on (u - x, x) gives (M, B)); announced unlabeled (gain K' with
#        K' - K = -K Sx (V + Sx)^{-1}, and the same restriction on D as the labeled one); secret (gives (M, M))
#   T3   error of the policy-shock construction: M1 Phi* - M* Phi* = -G (K* - K1) Phi*; with labeled shocks the
#        error is G (K1 Phi1 - K* Phi*)
#   P4   the counterfactual gain for Phi* = A Phi1 equals K1 V1 A' (A Phi1 K1 V1 A' + R*)^{-1}; R1 = V1 - Phi1 K1 V1
#   T4   scalar, unknown gains: two regimes with known ratio c; the sign-flip case (bounds); the conjugate case
# usage: python -X utf8 static_checks.py [seed] [instances per check]
import sys, random
import sympy as sp

Rat = sp.Rational


def rmat(rng, r, c, lo=-4, hi=4):
    return sp.Matrix(r, c, lambda i, j: Rat(rng.randint(lo, hi), rng.randint(1, 3)))


def rpd(rng, n):
    A = rmat(rng, n, n)
    return A * A.T + sp.eye(n) * Rat(rng.randint(1, 3), rng.randint(1, 2))


def gain(Ss, Phi, R):
    V = Phi * Ss * Phi.T + R
    return Ss * Phi.T * V.inv(), V


def colspace_contains(A, b):
    """is every column of b in the column space of A (exact)?"""
    return A.rank() == A.row_join(b).rank()


def left_null(A):
    """rows d with d A = 0 (basis of the left null space), as a matrix with these rows"""
    ns = A.T.nullspace()
    return sp.Matrix.hstack(*ns).T if ns else sp.zeros(0, A.rows)


def check_T1(rng, n, p, q, J, cnt):
    Ss = rpd(rng, n)
    B, G = rmat(rng, q, p), rmat(rng, q, n)
    regs = [(rmat(rng, p, n), rpd(rng, p)) for _ in range(J)]
    Ks, Vs = zip(*[gain(Ss, Ph, R) for Ph, R in regs])
    Ms = [B + G * K for K in Ks]
    # T1a: build y from primitives in regime 1 and regress
    Phi, R = regs[0]; K, V = Ks[0], Vs[0]
    Sxi = rpd(rng, q)
    # primitives (s, eps, xi): u = Phi s + eps; shat = K u; y = B u + G shat + xi
    U = Phi.row_join(sp.eye(p)).row_join(sp.zeros(p, q))
    Y = (B + G * K) * U + sp.zeros(q, n + p).row_join(sp.eye(q))
    Om = sp.diag(Ss, R, Sxi)
    assert (Y * Om * U.T) * (U * Om * U.T).inv() == Ms[0]; cnt['T1a'] += 1
    # T1e: noisy belief measure f = shat + nu in ONE regime; regression of y on (u, f) gives (M, 0) whatever G is
    Snu = rpd(rng, n)
    d_ = n + p + q + n                                              # primitives (s, eps, xi, nu)
    U4 = U.row_join(sp.zeros(p, n)); Y4 = Y.row_join(sp.zeros(q, n))
    F4 = (K * U).row_join(sp.eye(n))
    Om4 = sp.diag(Ss, R, Sxi, Snu); X4 = sp.Matrix.vstack(U4, F4)
    co = (Y4 * Om4 * X4.T) * (X4 * Om4 * X4.T).inv()
    assert co[:, :p] == Ms[0] and co[:, p:] == sp.zeros(q, n)
    assert (F4 * Om4 * U4.T) * V.inv() == K                         # but the regression of f on u gives the gain
    cnt['T1e'] += 1
    # counterfactual regime
    PhiS, RS = rmat(rng, p, n), rpd(rng, p)
    KS, VS = gain(Ss, PhiS, RS)
    MS = B + G * KS
    Dk = sp.Matrix.hstack(*[Kj - Ks[0] for Kj in Ks[1:]]) if J > 1 else sp.zeros(n, 0)
    if Dk.cols and colspace_contains(Dk, KS - Ks[0]):
        # T1b: solve (K* - K1) = sum (Kj - K1) Wj column by column
        W = sp.zeros(Dk.cols, p)
        for col in range(p):
            sol, params = Dk.gauss_jordan_solve((KS - Ks[0])[:, col])
            W[:, col] = sol.subs({t: 0 for t in params})
        Dm = sp.Matrix.hstack(*[Mj - Ms[0] for Mj in Ms[1:]])
        assert Ms[0] + Dm * W == MS; cnt['T1b'] += 1
    else:
        # T1c: a second structure with the same data and another M*
        LN = left_null(Dk) if Dk.cols else sp.eye(n)                # rows d with d (Kj - K1) = 0 for all j
        assert LN.rows > 0
        d = None
        for i in range(LN.rows):
            if (LN[i, :] * (KS - Ks[0])) != sp.zeros(1, p):
                d = LN[i, :]; break
        assert d is not None, "range condition fails but no direction found"
        e = rmat(rng, q, 1, 1, 3)
        Delta = e * d
        B2, G2 = B - Delta * Ks[0], G + Delta
        for (Ph, Rj), Kj in zip(regs, Ks):
            assert B2 + G2 * Kj == B + G * Kj            # same reduced form, hence same law of (u, y) given V, Sxi
            # stronger: identical joint covariance of (s, eps, u, shat, y) built from the primitives
            Uj = Ph.row_join(sp.eye(p)).row_join(sp.zeros(p, q))
            S_ = sp.eye(n).row_join(sp.zeros(n, p + q)); E_ = sp.zeros(p, n).row_join(sp.eye(p)).row_join(sp.zeros(p, q))
            XI = sp.zeros(q, n + p).row_join(sp.eye(q))
            st1 = sp.Matrix.vstack(S_, E_, Uj, Kj * Uj, B * Uj + G * Kj * Uj + XI)
            st2 = sp.Matrix.vstack(S_, E_, Uj, Kj * Uj, B2 * Uj + G2 * Kj * Uj + XI)
            Omj = sp.diag(Ss, Rj, Sxi)
            assert st1 * Omj * st1.T == st2 * Omj * st2.T
        assert B2 + G2 * KS != MS and (B2 + G2 * KS) - MS == Delta * (KS - Ks[0]); cnt['T1c'] += 1


def check_T1d(rng, n, p, q, r, cnt):
    Ss = rpd(rng, n); B, G = rmat(rng, q, p), rmat(rng, q, n)
    Phi, R = rmat(rng, p, n), rpd(rng, p); Psi, Se = rmat(rng, r, n), rpd(rng, r); Sxi = rpd(rng, q)
    K, V = gain(Ss, Phi, R)
    # primitives (s, eps, eta, xi)
    d = n + p + r + q
    S_ = sp.eye(n).row_join(sp.zeros(n, d - n))
    U = Phi.row_join(sp.eye(p)).row_join(sp.zeros(p, r + q))
    Z = Psi.row_join(sp.zeros(r, p)).row_join(sp.eye(r)).row_join(sp.zeros(r, q))
    XI = sp.zeros(q, n + p + r).row_join(sp.eye(q))
    Om = sp.diag(Ss, R, Se, Sxi)
    UZ = sp.Matrix.vstack(U, Z)
    C = (S_ * Om * UZ.T) * (UZ * Om * UZ.T).inv()                  # E[s | u, z] = C (u; z)
    SH = C * UZ
    Zt = Z - (Z * Om * U.T) * V.inv() * U                           # ztilde = z - E[z | u]
    L = (S_ * Om * Zt.T) * (Zt * Om * Zt.T).inv()
    assert SH == K * U + L * Zt                                     # decomposition of the belief
    Y = B * U + G * SH + XI
    Xr = sp.Matrix.vstack(U, Zt)
    coef = (Y * Om * Xr.T) * (Xr * Om * Xr.T).inv()
    assert coef[:, :p] == B + G * K and coef[:, p:] == G * L
    cond_var = Ss - K * V * K.T                                      # Var(s | u)
    assert S_ * Om * Zt.T == cond_var * Psi.T; cnt['T1d'] += 1       # Cov(s, ztilde) = Var(s|u) Psi'


def check_T2(rng, n, p, q, cnt):
    Ss = rpd(rng, n); B, G = rmat(rng, q, p), rmat(rng, q, n)
    Phi, R = rmat(rng, p, n), rpd(rng, p); Sxi = rpd(rng, q)
    # an experiment covariance of rank 1 or full rank
    if rng.random() < 0.5:
        v = rmat(rng, p, 1, 1, 3); Sx = v * v.T
    else:
        Sx = rpd(rng, p)
    K, V = gain(Ss, Phi, R)
    d = n + p + p + q                                               # primitives (s, eps, x, xi)
    Ut = Phi.row_join(sp.eye(p)).row_join(sp.zeros(p, p + q))       # rule-based part u - x
    X = sp.zeros(p, n + p).row_join(sp.eye(p)).row_join(sp.zeros(p, q))
    XI = sp.zeros(q, n + 2 * p).row_join(sp.eye(q))
    Om = sp.diag(Ss, R, Sx, Sxi)
    U = Ut + X
    # labeled: the public subtracts x; shat = K (u - x)
    Y = B * U + G * K * Ut + XI
    assert (Y * Om * Ut.T) * V.inv() == B + G * K                   # coefficient on u - x
    assert Y * Om * X.T == B * Sx                                   # Cov(y, x) = B Sx: B identified on range(Sx)
    # announced, unlabeled: the public knows the design, sees only u
    K2, V2 = gain(Ss, Phi, R + Sx)
    assert V2 == V + Sx and K2 - K == -K * Sx * V2.inv()
    Y2 = B * U + G * K2 * U + XI
    assert (Y2 * Om * U.T) * V2.inv() == B + G * K2
    assert Y2 * Om * X.T == (B + G * K2) * Sx                       # even if the econometrician sees x: nothing more
    # the two designs put the same restriction on D: D K Sx = 0  <=>  D (K2 - K) = 0
    A1, A2 = K * Sx, K2 - K
    assert A1.rank() == A2.rank() == A1.row_join(A2).rank()
    # secret: the public believes the regime is (Phi, R) and uses K on u
    Y3 = B * U + G * K * U + XI
    assert (Y3 * Om * Ut.T) * V.inv() == B + G * K and Y3 * Om * X.T == (B + G * K) * Sx
    cnt['T2'] += 1


def check_T3(rng, n, p, q, cnt):
    Ss = rpd(rng, n); B, G = rmat(rng, q, p), rmat(rng, q, n)
    Phi1, R1 = rmat(rng, p, n), rpd(rng, p); PhiS, RS = rmat(rng, p, n), rpd(rng, p)
    K1, _ = gain(Ss, Phi1, R1); KS, _ = gain(Ss, PhiS, RS)
    M1, MS = B + G * K1, B + G * KS
    base = M1 * Phi1                                                # baseline response of y to s
    nu = PhiS - Phi1                                                # policy shocks that enforce the new rule
    mw = base + M1 * nu                                             # the policy-shock construction
    truth = MS * PhiS
    assert mw == M1 * PhiS and mw - truth == -G * (KS - K1) * PhiS
    mw_lab = base + B * nu                                          # the same construction with LABELED shocks (response B)
    assert mw_lab - truth == G * (K1 * Phi1 - KS * PhiS); cnt['T3'] += 1
    # Proposition 4(ii): the counterfactual gain for Phi* = A Phi1 from (K1, V1, Phi1) and R*, without knowing Ss
    A = rmat(rng, p, p); PhiA = A * Phi1
    K1_, V1_ = gain(Ss, Phi1, R1)
    KA_true, _ = gain(Ss, PhiA, RS)
    den = A * Phi1 * K1_ * V1_ * A.T + RS
    assert K1_ * V1_ * A.T * den.inv() == KA_true and V1_ - Phi1 * K1_ * V1_ == R1; cnt['P4'] += 1


def check_T4(rng, cnt):
    def r(lo=1, hi=9):
        return Rat(rng.randint(lo, hi), rng.randint(lo, hi))
    S, tau = r(), r(); beta = r() * rng.choice([-1, 1]); gt = r() * rng.choice([-1, 1])
    g = lambda c, S_=None, t_=None: c * (S if S_ is None else S_) / (c * c * (S if S_ is None else S_) + (tau if t_ is None else t_))
    m = lambda c: beta + gt * g(c)
    V = lambda c: c * c * S + tau
    c = r() * rng.choice([-1, 1]); cs = r() * rng.choice([-1, 1])
    if c * c != 1 and c != tau / S:
        S_hat = (V(c) - V(1)) / (c * c - 1); tau_hat = V(1) - S_hat
        g1, g2 = S_hat / V(1), c * S_hat / V(c)
        gt_hat = (m(c) - m(1)) / (g2 - g1); beta_hat = m(1) - gt_hat * g1
        assert (S_hat, tau_hat, gt_hat, beta_hat) == (S, tau, gt, beta)
        assert beta_hat + gt_hat * cs * S_hat / (cs * cs * S_hat + tau_hat) == m(cs); cnt['T4_two'] += 1
    # sign flip c = -1: beta and d = gt*rho identified; any rho' in (0,1) fits; m* moves monotonically
    V1 = V(1); assert V(-1) == V1
    beta_id = (m(1) + m(-1)) / 2; d = (m(1) - m(-1)) / 2
    assert beta_id == beta and d == gt * S / V1
    if cs * cs != 1 and cs != 0:
        vals = []
        for _ in range(4):
            rho2 = Rat(rng.randint(1, 98), 99)
            S2, tau2, gt2 = rho2 * V1, (1 - rho2) * V1, d / rho2
            # same data in both regimes
            assert S2 + tau2 == V1 and beta + gt2 * S2 / V1 == m(1) and beta - gt2 * S2 / V1 == m(-1)
            mstar = beta + gt2 * cs * S2 / (cs * cs * S2 + tau2)
            assert mstar == beta + d * cs / (cs * cs * rho2 + 1 - rho2)
            lo, hi = sorted([beta + d * cs, beta + d / cs])
            assert lo < mstar < hi
            vals.append(mstar)
        assert len(set(vals)) > 1 or d == 0; cnt['T4_flip'] += 1
    # conjugate regime c = tau/S: the same slope, (beta, gt) not identified
    cc = tau / S
    if cc != 1:
        assert m(cc) == m(1)
        t = r(); beta2, gt2 = beta - t * g(1), gt + t
        assert beta2 + gt2 * g(1) == m(1) and beta2 + gt2 * g(cc) == m(cc)
        if g(cs) != g(1):
            assert beta2 + gt2 * g(cs) != m(cs)
        cnt['T4_conj'] += 1


def main(seed=20261130, n_inst=60):
    rng = random.Random(seed)
    cnt = dict.fromkeys(['T1a', 'T1e', 'T1b', 'T1c', 'T1d', 'T2', 'T3', 'P4', 'T4_two', 'T4_flip', 'T4_conj'], 0)
    shapes = [(1, 1, 1, 2), (1, 1, 2, 1), (2, 1, 1, 3), (2, 1, 2, 2), (2, 2, 1, 2), (3, 2, 2, 3), (3, 2, 1, 2), (2, 1, 1, 1)]
    for i in range(n_inst):
        n, p, q, J = shapes[i % len(shapes)]
        check_T1(rng, n, p, q, J, cnt)
        check_T1d(rng, *rng.choice([(1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 2, 1), (3, 1, 1, 2)]), cnt)
        check_T2(rng, *rng.choice([(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 2, 2)]), cnt)
        check_T3(rng, *rng.choice([(1, 1, 1), (2, 1, 2), (2, 2, 1), (3, 2, 2)]), cnt)
    for i in range(n_inst * 20):
        check_T4(rng, cnt)
    print("seed %d, %d instances per matrix check, %d per scalar check; exact rational arithmetic" % (seed, n_inst, n_inst * 20))
    print("T1a reduced form M = B + G K:                         %d" % cnt['T1a'])
    print("T1e noisy belief measure in one regime: (M, 0); gain:   %d" % cnt['T1e'])
    print("T1b transport formula (range condition holds):          %d" % cnt['T1b'])
    print("T1c second structure, same data, other M* (it fails):   %d" % cnt['T1c'])
    print("T1d extra public signal: coefficients (M, G L):         %d" % cnt['T1d'])
    print("T2  labeled / announced / secret experiments:           %d" % cnt['T2'])
    print("T3  error of the policy-shock construction (both kinds): %d" % cnt['T3'])
    print("P4  counterfactual gain from (K1, V1, Phi1) for Phi* = A Phi1: %d" % cnt['P4'])
    print("T4  two regimes with known ratio: %d; sign flip (bounds): %d; conjugate regime: %d"
          % (cnt['T4_two'], cnt['T4_flip'], cnt['T4_conj']))
    assert cnt['T1b'] > 0 and cnt['T1c'] > 0
    print("ALL STATIC CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:3]))

# Benchmark (Proposition 1 and Lemma 1 of the paper), checked in exact rational arithmetic on random instances.
#
# Model: s ~ N(0, vs), eps ~ N(0, ve), xi ~ N(0, vx) independent; u = phi*s + eps; a = beta*u + gamma*E[s|u] + xi.
# Claims checked (all are equalities of rational numbers, no floating point):
#   (1) E[s|u] = k*u with k = phi*vs/(phi^2*vs + ve)              (from Cov(s,u)/Var(u))
#   (2) the population slope of a on u is m = beta + gamma*k        (from Cov(a,u)/Var(u))
#   (3) two regimes with known distinct gains: gamma = (m2-m1)/(k2-k1), beta = m1 - gamma*k1
#   (4) k(phi) = k(phi') for phi' != phi  if and only if  phi*phi' = ve/vs   (the "conjugate" rule)
#   (5) |k(phi)| <= sqrt(vs/ve)/2, checked as k^2 <= vs/(4*ve), with equality iff phi^2 = ve/vs
# usage: python -X utf8 benchmark_check.py [seed] [number of instances]
import sys, random
from fractions import Fraction as Fr


def rnd(rng, lo=1, hi=9, signed=False):
    v = Fr(rng.randint(lo, hi), rng.randint(lo, hi))
    return -v if signed and rng.random() < 0.5 else v


def gain(phi, vs, ve):
    return phi * vs / (phi * phi * vs + ve)


def moments(phi, vs, ve, vx, beta, gamma):
    """exact second moments of (s, u, a) from the definitions; the belief E[s|u] is formed as (Cov(s,u)/Var(u))*u"""
    var_u = phi * phi * vs + ve
    cov_su = phi * vs
    kk = cov_su / var_u                       # projection coefficient, computed from covariances
    # a = beta*u + gamma*kk*u + xi
    cov_au = (beta + gamma * kk) * var_u
    var_a = (beta + gamma * kk) ** 2 * var_u + vx
    return var_u, cov_su, cov_au, var_a, kk


def main(seed=20261130, n_inst=2000):
    rng = random.Random(seed)
    c = {'gain': 0, 'slope': 0, 'two_gain': 0, 'conjugate': 0, 'conj_only': 0, 'bound': 0, 'skipped_equal_gain': 0}
    for _ in range(n_inst):
        vs, ve, vx = rnd(rng), rnd(rng), rnd(rng)
        beta, gamma = rnd(rng, signed=True), rnd(rng, signed=True)
        phi1, phi2 = rnd(rng, signed=True), rnd(rng, signed=True)
        var_u, cov_su, cov_au, var_a, kk = moments(phi1, vs, ve, vx, beta, gamma)
        k1 = gain(phi1, vs, ve)
        assert kk == k1; c['gain'] += 1                                   # (1)
        m1 = cov_au / var_u
        assert m1 == beta + gamma * k1; c['slope'] += 1                   # (2)
        k2 = gain(phi2, vs, ve)
        m2 = moments(phi2, vs, ve, vx, beta, gamma)[2] / moments(phi2, vs, ve, vx, beta, gamma)[0]
        if k1 != k2:
            g_hat = (m2 - m1) / (k2 - k1)
            b_hat = m1 - g_hat * k1
            assert (g_hat, b_hat) == (gamma, beta); c['two_gain'] += 1   # (3)
        else:
            c['skipped_equal_gain'] += 1
        conj = (ve / vs) / phi1
        assert gain(conj, vs, ve) == k1; c['conjugate'] += 1              # (4), "if"
        # (4), "only if": k(phi) - k(phi') = (phi - phi')*(ve/vs - phi*phi') * vs^2 / (den*den'), an identity
        lhs = gain(phi1, vs, ve) - gain(phi2, vs, ve)
        rhs = (phi1 - phi2) * (ve / vs - phi1 * phi2) * vs * vs / ((phi1 ** 2 * vs + ve) * (phi2 ** 2 * vs + ve))
        assert lhs == rhs; c['conj_only'] += 1
        assert k1 * k1 <= vs / (4 * ve) and ((k1 * k1 == vs / (4 * ve)) == (phi1 * phi1 == ve / vs)); c['bound'] += 1  # (5)
    # the equality case of (5) and a regime pair with equal gains, built on purpose
    vs, ve = Fr(4), Fr(9)
    assert gain(Fr(3, 2), vs, ve) ** 2 == vs / (4 * ve)
    assert gain(Fr(1, 2), vs, ve) == gain(Fr(9, 2), vs, ve)            # phi*phi' = 9/4 = ve/vs
    print("seed %d, %d random rational instances" % (seed, n_inst))
    print("(1) gain formula from covariances:            %d of %d" % (c['gain'], n_inst))
    print("(2) slope m = beta + gamma*k:                 %d of %d" % (c['slope'], n_inst))
    print("(3) two-gain formulas recover (beta, gamma):  %d of %d (instances with k1 = k2 skipped: %d)"
          % (c['two_gain'], n_inst - c['skipped_equal_gain'], c['skipped_equal_gain']))
    print("(4) conjugate rule ve/(vs*phi) has the same gain: %d of %d; factorisation of k(phi)-k(phi'): %d of %d"
          % (c['conjugate'], n_inst, c['conj_only'], n_inst))
    print("(5) bound k^2 <= vs/(4 ve), equality iff phi^2 = ve/vs: %d of %d; equality case and an equal-gain pair: ok"
          % (c['bound'], n_inst))
    print("ALL BENCHMARK CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:3]))

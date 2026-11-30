# Exact checks of the economy of Section 3.3 of the paper and of its two remarks.
#
# Economy (logs): nominal demand u (the instrument), price level P, output y = u - P, natural output s (seen by the
# policymaker only). A share lam of firms has prices fixed at 0; the others set p = E[P + alpha (y - s) | info].
#   M1  common information (all flexible firms see u only): P = kap (u - shat), y = (1 - kap) u + kap shat with
#       kap = (1 - lam) alpha / (lam + (1 - lam) alpha), shat = k u: verified as the fixed point of the pricing rule
#       for every gain k, so B = (kap, 1 - kap), G = (-kap, kap) do not depend on the rule
#   M2  dispersed information (each flexible firm also sees x_i = s + e_i): the price is linear, the firm's weight w
#       on its own signal depends on the precision of the public signal (hence on the rule), but the regression of
#       (P, y) on u still has slope B + G k with the SAME B and G: verified by solving the fixed point exactly
#   M3  anticipation: if the outcome also loads on the expected next-period instrument (Proposition 6), the
#       coefficient on the belief is G + a phi and the two-gain formula applied to two rules returns wrong numbers
# usage: python -X utf8 micro_checks.py [seed] [instances]
import sys, random
from fractions import Fraction as Fr


def r(rng, lo=1, hi=9):
    return Fr(rng.randint(lo, hi), rng.randint(lo, hi))


def main(seed=20261130, n=2000):
    rng = random.Random(seed)
    for _ in range(n):
        lam = Fr(rng.randint(1, 9), 10); alpha = r(rng)
        vs, ve, phi = r(rng), r(rng), r(rng) * rng.choice([-1, 1])
        k = phi * vs / (phi * phi * vs + ve)
        kap = (1 - lam) * alpha / (lam + (1 - lam) * alpha)
        # M1: P = cP * u with cP = kap (1 - k); pricing rule of a flexible firm, everything measurable w.r.t. u
        cP = kap * (1 - k); cy = 1 - cP
        p_flex = cP + alpha * (cy - k)                      # coefficient of u in E[P + alpha (y - s) | u]
        assert (1 - lam) * p_flex == cP and cy == (1 - kap) + kap * k
        # M2: flexible firm i sees u and x_i = s + e_i, Var(e) = vx. Guess P = c_u u + c_s s (average over firms).
        vx = r(rng)
        post_var = vs - k * k * (phi * phi * vs + ve)       # Var(s | u)
        delta = post_var / (post_var + vx)                  # weight on x_i - k u in E_i[s]
        # firm i: p_i = E_i[P + alpha (u - P - s)] = (1 - alpha) (c_u u + c_s E_i s) + alpha u - alpha E_i s,
        # E_i s = k u + delta (x_i - k u); average of E_i s over firms = k u + delta (s - k u).
        # Aggregating over the flexible firms (share 1 - lam): P = (1 - lam) [ (1-alpha) c_u u + alpha u + ((1-alpha) c_s - alpha) Ebar ]
        # with Ebar = (1 - delta) k u + delta s. Solve the two linear equations for (c_u, c_s).
        # c_s = (1 - lam) ((1 - alpha) c_s - alpha) delta
        c_s = -(1 - lam) * alpha * delta / (1 - (1 - lam) * (1 - alpha) * delta)
        # c_u = (1 - lam) [ (1 - alpha) c_u + alpha + ((1 - alpha) c_s - alpha) (1 - delta) k ]
        c_u = (1 - lam) * (alpha + ((1 - alpha) * c_s - alpha) * (1 - delta) * k) / (1 - (1 - lam) * (1 - alpha))
        # check the fixed point directly
        Ebar_u, Ebar_s = (1 - delta) * k, delta
        assert c_u == (1 - lam) * ((1 - alpha) * c_u + alpha + ((1 - alpha) * c_s - alpha) * Ebar_u)
        assert c_s == (1 - lam) * ((1 - alpha) * c_s - alpha) * Ebar_s
        slope_P = c_u + c_s * k                             # regression of P on u, since E[s | u] = k u
        assert slope_P == kap * (1 - k)                     # = B_P + G_P k with B_P = kap, G_P = -kap, as in M1
        assert 1 - slope_P == (1 - kap) + kap * k
        # the weight on the private signal does depend on the rule (through Var(s | u)), so the response to s does
        phi2 = phi + 1
        k2 = phi2 * vs / (phi2 * phi2 * vs + ve); pv2 = vs - k2 * k2 * (phi2 * phi2 * vs + ve)
        d2 = pv2 / (pv2 + vx)
        cs2 = -(1 - lam) * alpha * d2 / (1 - (1 - lam) * (1 - alpha) * d2)
        if pv2 != post_var:
            assert cs2 != c_s
        # M3: coefficient on the belief G + a phi; two rules; the two-gain formula misreads (beta, gamma)
        beta, gam, a = r(rng) * rng.choice([-1, 1]), r(rng), r(rng)
        ks = lambda f: f * vs / (f * f * vs + ve)
        m = lambda f: beta + (gam + a * f) * ks(f)
        f1, f2, f3 = phi, phi + 1, phi + 2
        if ks(f1) != ks(f2) and f1 != 0 and f2 != 0 and f3 != 0:
            g_hat = (m(f2) - m(f1)) / (ks(f2) - ks(f1)); b_hat = m(f1) - g_hat * ks(f1)
            pred = b_hat + g_hat * ks(f3)
            err = pred - m(f3)
            # exact error: a * [ (f1 - f3) k1 (k2 - k3) + (f2 - f3) k2 (k3 - k1) ] / (k2 - k1)
            k1_, k2_, k3_ = ks(f1), ks(f2), ks(f3)
            assert err == a * ((f1 - f3) * k1_ * (k2_ - k3_) + (f2 - f3) * k2_ * (k3_ - k1_)) / (k2_ - k1_)
    print("seed %d, %d random rational instances" % (seed, n))
    print("M1 common information: fixed point of the pricing rule; B = (kap, 1-kap), G = (-kap, kap) for every gain")
    print("M2 dispersed information: fixed point solved exactly; slope of (P, y) on u is still B + G k; the response to s changes with the rule")
    print("M3 anticipation: exact error of the two-gain transport formula")
    print("ALL MICRO CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(x) for x in sys.argv[1:3]))

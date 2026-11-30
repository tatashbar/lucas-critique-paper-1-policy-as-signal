# The numbers of the worked examples of the paper (Section 10), computed exactly where they are rational.
# usage: python -X utf8 worked_examples.py
from fractions import Fraction as Fr
import math


def k(phi, vs, ve):
    return phi * vs / (phi * phi * vs + ve)


def main():
    vs, ve, beta, gamma = Fr(1), Fr(16, 25), Fr(-1), Fr(3, 2)
    m = lambda phi, b=beta, g=gamma: b + g * k(phi, vs, ve)
    print("EXAMPLES 1 and 2 (static, known gains; equivalent pair): vs = 1, ve = 16/25, beta = -1, gamma = 3/2")
    for name, phi in (("rule 1", Fr(1, 2)), ("rule 2", Fr(2)), ("new rule", Fr(1)), ("conjugate of rule 1", ve / vs / Fr(1, 2))):
        print("  %-20s phi = %-6s gain k = %-6s = %.4f   slope m = %-8s = %.4f" % (name, phi, k(phi, vs, ve), k(phi, vs, ve), m(phi), m(phi)))
    k1, k2, ks = k(Fr(1, 2), vs, ve), k(Fr(2), vs, ve), k(Fr(1), vs, ve)
    m1, m2 = m(Fr(1, 2)), m(Fr(2))
    w = (ks - k1) / (k2 - k1)
    print("  transport weight (k* - k1)/(k2 - k1) = %s; m1 + (m2 - m1) w = %s = true m* %s" % (w, m1 + (m2 - m1) * w, m(Fr(1))))
    assert m1 + (m2 - m1) * w == m(Fr(1))
    b2, g2 = m1, Fr(0)                       # a structure without any information effect that fits rule 1
    print("  observationally equivalent under rule 1: (beta, gamma) = (-1, 3/2) and (%s, 0); under the new rule they give %s = %.4f and %s = %.4f"
          % (b2, m(Fr(1)), m(Fr(1)), m(Fr(1), b2, g2), m(Fr(1), b2, g2)))
    err = -gamma * (ks - k1) * Fr(1)
    print("  policy-shock construction for the response to s under the new rule: %s instead of %s; error %s = %.4f"
          % (m1 * 1, m(Fr(1)) * 1, err, err))
    assert m1 - m(Fr(1)) == err

    print("EXAMPLE 3 (two regimes, known ratio c = 2, gains unknown): only V and m are used")
    S, tau, gt = Fr(1), Fr(16, 25), Fr(3, 2)
    V = lambda c: c * c * S + tau
    g = lambda c, S_=S, t_=tau: c * S_ / (c * c * S_ + t_)
    mm = lambda c: beta + gt * g(c)
    c = Fr(2)
    S_h = (V(c) - V(1)) / (c * c - 1); tau_h = V(1) - S_h
    gt_h = (mm(c) - mm(1)) / (c * S_h / V(c) - S_h / V(1)); b_h = mm(1) - gt_h * S_h / V(1)
    print("  V1 = %s, V2 = %s, m1 = %s, m2 = %s  ->  S = %s, tau = %s, gamma/phi = %s, beta = %s" % (V(1), V(c), mm(1), mm(c), S_h, tau_h, gt_h, b_h))
    print("  conjugate ratio tau/S = %s: a second regime with this c would have the same slope as the first (%s = %s)" % (tau / S, mm(tau / S), mm(1)))

    print("EXAMPLE 4 (sign flip c = -1: bounds)")
    d = (mm(1) - mm(-1)) / 2; b_id = (mm(1) + mm(-1)) / 2
    print("  m(1) = %s, m(-1) = %s  ->  beta = %s, d = %s" % (mm(1), mm(-1), b_id, d))
    for cs in (Fr(2), Fr(1, 2), Fr(-3)):
        lo, hi = sorted([b_id + d * cs, b_id + d / cs])
        print("  new rule c* = %-4s: identified set is the open interval (%s, %s) = (%.4f, %.4f); the truth is %s = %.4f"
              % (cs, lo, hi, lo, hi, mm(cs), mm(cs)))
        assert lo < mm(cs) < hi

    print("EXAMPLE 5 (two fundamentals, one instrument): Ss = I, R = 1; the gain of the rule (a, b) is (a, b)/(a^2 + b^2 + 1)")
    def K(phi):
        den = phi[0] ** 2 + phi[1] ** 2 + 1
        return (Fr(phi[0]) / den, Fr(phi[1]) / den)
    sub = lambda x, y: (x[0] - y[0], x[1] - y[1])
    det = lambda x, y: x[0] * y[1] - x[1] * y[0]
    fmt = lambda v: "(%s, %s)" % v
    K1, K2, K3 = K((1, 0)), K((0, 1)), K((1, -1))
    d2, d3 = sub(K2, K1), sub(K3, K1)
    print("  observed rules (1, 0), (0, 1), (1, -1): K1 = %s, K2 = %s, K3 = %s" % (fmt(K1), fmt(K2), fmt(K3)))
    for star in ((2, 1), (Fr(8, 5), Fr(9, 5)), (1, 1), (3, 0)):
        dS = sub(K(star), K1)
        in2 = det(d2, dS) == 0
        on_circle = (star[0] - 1) ** 2 + (star[1] - 1) ** 2 == 1
        assert in2 == on_circle
        w3 = det(d2, dS) / det(d2, d3); w2 = (dS[0] - w3 * d3[0]) / d2[0]
        assert (w2 * d2[0] + w3 * d3[0], w2 * d2[1] + w3 * d3[1]) == dS
        print("  new rule %-12s K* = %-12s from regimes 1, 2 alone: %-14s with regime 3: M* = M1 + (%s)(M2 - M1) + (%s)(M3 - M1)"
              % (fmt(star), fmt(K(star)), "identified;" if in2 else "NOT identified;", w2, w3))
    print("  (regimes 1 and 2 alone identify the new rule (a, b) exactly when (a - 1)^2 + (b - 1)^2 = 1)")

    print("EXAMPLE 6 (dynamic, one regime): F = 0.9, S = 1, tau = 0.5, B = (-1, -0.3), Gam/phi = 1.2")
    F, S, tau, B, gt = 0.9, 1.0, 0.5, [-1.0, -0.3], 1.2
    def ric(Sv):
        q = Sv * (1 - F * F); b = tau * (1 - F * F) - q
        P = (-b + math.sqrt(b * b + 4 * q * tau)) / 2
        kap = P / (P + tau); return kap, F * (1 - kap)
    kap, lam = ric(S)
    D = [(B[j] if j < 2 else 0.0) + gt * kap * lam ** j for j in range(6)]
    print("  kappa = %.4f, lam = %.4f; lag coefficients D_0..D_5: %s" % (kap, lam, " ".join("%+.4f" % v for v in D)))
    print("  from D_2, D_3: lam = D_3/D_2 = %.4f, Gam/phi = D_2/(kappa lam^2) = %.4f, B_0 = %.4f, B_1 = %.4f"
          % (D[3] / D[2], D[2] / (kap * lam ** 2), D[0] - D[2] / lam ** 2, D[1] - D[2] / lam))
    for c in (2.0, 0.5):
        ks_, ls_ = ric(c * c * S)
        Ds = [(B[j] if j < 2 else 0.0) + gt / c * ks_ * ls_ ** j for j in range(5)]
        print("  rule phi* = %.1f phi: kappa* = %.4f, lam* = %.4f; D*_0..D*_4: %s" % (c, ks_, ls_, " ".join("%+.4f" % v for v in Ds)))


if __name__ == '__main__':
    main()

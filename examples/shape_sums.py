# shape_sums.py — the one-loop lattice sums of docs/shape_coefficient.tex: the renormalized
# shear viscosity of the two-dimensional conformal fluid at rest (c_s^2 = 1/2, zeta = 0) in a
# periodic square box, from the box flux (the Helfand moment, channels xy and (xx-yy)/2) and
# from the transverse mode at k_1 = 2 pi/L.
#
# Units: q = (2 pi/L) n; the rates in units of nu (2 pi/L)^2 (Gamma_T = n^2, Gamma_s = n^2/2);
# the sound frequency c_s q = |n|/eps with eps = nu (2 pi/L)/c_s.  The result is S with
#     delta eta = T_rel/(4 pi^2 nu) * S,
# split by the pair (TT, TL + LT, LL).  tau (in units 1/(nu (2 pi/L)^2)) gives the Helfand
# estimator at a finite window, int_0^tau (1 - t/tau) C(t) dt, in place of tau -> infinity.
#
# Run:  python3 examples/shape_sums.py   (prints the table of the note)
import numpy as np

C_S = np.sqrt(0.5)


def projectors(n):
    q = np.linalg.norm(n)
    h = n / q
    L = np.outer(h, h)
    return {"T": np.eye(2) - L, "L": L}


def vertex(chan):
    if chan == "xy":                        # <T^xy T^xy>: G_xx G_yy + G_xy G_yx
        return lambda A, B: A[0, 0] * B[1, 1] + A[0, 1] * B[1, 0]
    # (T^xx - T^yy)/2 with itself: 2 tr(D G D G), D = diag(1/2, -1/2)
    return lambda A, B: 0.5 * (A[0, 0] * B[0, 0] + A[1, 1] * B[1, 1] - A[0, 1] * B[1, 0] - A[1, 0] * B[0, 1])


def S_sum(k, N, eps, chan="xy", tau=None):
    """k: integer external wave vector ((0,0): the box flux); N: the cutoff |n| < N."""
    k = np.array(k, float)
    Gk = k @ k                               # Gamma_T(k), the pole of the external mode
    V = vertex(chan)
    out = {"TT": 0.0, "TL": 0.0, "LL": 0.0}

    def lor(g, dw):
        if tau is None:
            return g / (g * g + dw * dw)
        z = g - 1j * dw
        return np.real(1 / z - (1 - np.exp(-z * tau)) / (z * z * tau))

    M = int(np.ceil(N)) + 1
    for nx in range(-M, M + 1):
        for ny in range(-M, M + 1):
            q = np.array([nx, ny], float)
            p = k - q
            q2, p2 = q @ q, p @ p
            if q2 == 0 or p2 == 0 or q2 > N * N or p2 > N * N:
                continue
            Pq, Pp = projectors(q), projectors(p)
            wq, wp = np.sqrt(q2) / eps, np.sqrt(p2) / eps
            out["TT"] += V(Pq["T"], Pp["T"]) * lor(q2 + p2 - Gk, 0.0)
            out["TL"] += (V(Pq["T"], Pp["L"]) * lor(q2 + p2 / 2 - Gk, wp) +
                          V(Pq["L"], Pp["T"]) * lor(q2 / 2 + p2 - Gk, wq))
            g = q2 / 2 + p2 / 2 - Gk
            out["LL"] += V(Pq["L"], Pp["L"]) * 0.5 * (lor(g, wq - wp) + lor(g, wq + wp))
    return out


if __name__ == "__main__":
    # The sets of the stochastic cross (docs/kernel_dynamics.tex, sec:s3cross; sigma = 9,
    # L/h = 12, C4 with omega) at s_a >= 60: (l/h, lambda, h/a, nu_R/nu_0 measured at k_1,
    # measured delta eta/eta_0 at k_1, Helfand).  eps = nu_R k_1/c_s; the Helfand window
    # tau = 2 in units 1/(nu_R k_1^2).  Cutoffs N = Lambda L/(2 pi) for Lambda h = 1.5, pi
    # and pi h/a (the kernel, 1/h, the particles).
    kh = 2 * np.pi / 12
    k1 = 2 * np.pi / 0.6
    sets = {"centre": (0.06, 4 / 9, 3, 1.15, "0.15(6)", "0.13(4)"),
            "lam 1/9": (0.06, 1 / 9, 3, 1.02, "0.02(7)", "0.01(6)"),
            "l/h 0.03": (0.03, 4 / 9, 3, 1.19, "0.19(6)", "0.17(4)"),
            "h/a 2": (0.06, 4 / 9, 2, 1.15, "0.15(6)", "0.06(4)")}
    tot = lambda d: sum(d.values())
    for name, (lh, lam, ha, rr, mk, mh) in sets.items():
        eps = lh * kh * rr / C_S
        tau = 2.0 * (lh * 0.05 * rr) * k1 ** 2
        fac = lam / rr / (4 * np.pi ** 2)    # delta eta / eta_0 per unit S
        print(f"{name}: l/h = {lh}, lambda = {lam:.3f}, h/a = {ha}, eps = {eps:.3f}, tau = {tau:.2f};"
              f"  measured k_1 {mk}, Helfand {mh}")
        for Lh in (1.5, np.pi, np.pi * ha):
            N = Lh * 12 / (2 * np.pi)
            H, Hw = tot(S_sum((0, 0), N, eps)), tot(S_sum((0, 0), N, eps, tau=tau))
            D = tot(S_sum((0, 0), N, eps, "dev"))
            K = tot(S_sum((1, 0), N, eps))
            print(f"  Lambda h = {Lh:.2f} (N = {N:.1f}): delta eta/eta_0 at k_1 {fac*K:.3f}, box {fac*H:.3f}"
                  f" (window {fac*Hw:.3f}); box - k_1 {fac*(H-K):+.4f} (window {fac*(Hw-K):+.4f});"
                  f" dev - xy {fac*(D-H):+.4f}")

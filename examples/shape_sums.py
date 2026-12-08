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
    # the runs of hastings_kernel, C4 with omega, h/a = 2, L/h = 12: lambda = 16.3,
    # nu_R/nu_0 = 4.5 (s_a = 16) and 3.0 (54); eps = nu_R k_1/c_s; tau = 2.2 nu_R k_1^2
    cases = {16: (0.096, 1.56, 4.5, (4.0, 4.56)), 54: (0.035, 0.57, 3.0, (3.0, 2.93))}
    lam = 16.3
    for sa, (eps, tau, rr, meas) in cases.items():
        fac = lam / rr / (4 * np.pi ** 2)    # delta eta / eta_0 per unit S
        print(f"s_a = {sa}: eps = {eps}, tau = {tau}, delta eta/eta_0 per unit S = {fac:.4f}")
        for N in (2.9, 3.8, 6.0):
            tot = lambda d: sum(d.values())
            H, Hw = tot(S_sum((0, 0), N, eps)), tot(S_sum((0, 0), N, eps, tau=tau))
            D, Dw = tot(S_sum((0, 0), N, eps, "dev")), tot(S_sum((0, 0), N, eps, "dev", tau=tau))
            K = tot(S_sum((1, 0), N, eps))
            print(f"  N = {N}: S_H = {H:.3f} (window {Hw:.3f}), S_dev = {D:.3f} (window {Dw:.3f}), S_k1 = {K:.3f};"
                  f"  (eta_H - eta_k1)/eta_0 = {fac*(H-K):+.3f} (window {fac*(Hw-K):+.3f});"
                  f"  (eta_dev - eta_xy)/eta_0 = {fac*(D-H):+.3f} (window {fac*(Dw-Hw):+.3f})")
        print(f"  measured eta_H/eta_0 = {meas[0]}, eta_R(k_1)/eta_0 = {meas[1]}")

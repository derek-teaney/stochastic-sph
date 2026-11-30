#!/usr/bin/env python3
# moving_modes_ref.py -- the exact linearized modes of density-frame hydrodynamics around a
# fluid moving at a velocity v, any direction, and any k (reference for examples/sound.jl; see moving_modes.md).
#
# Variables: delta beta_mu = (beta_0, beta_x, beta_y), lower indices, metric (-,+,+),
# beta^mu = u^mu / T.  For a wave exp(i k.x - i omega t) the equations are
#
#     omega chi0 dbeta = (k_j chi^j - i D) dbeta ,
#
#   chi^{mu nu rho} = d T^{mu nu} / d beta_rho                      (theory.tex, eq. Xmunurho)
#                   = w T [ g^{mn} u^r + g^{mr} u^n + g^{nr} u^m + (3 + 1/cs2) u^m u^n u^r ]
#   chi0 = chi^{0 nu rho}   the susceptibility matrix of the moving fluid (the weight)
#   chi^j = chi^{j nu rho}  the flux Jacobians; all symmetric
#   D^{in} = T kappa^{ijmn}(v) k_j k_m,  D^{0 nu} = 0  (the energy equation is exact)
#   kappa = kappa_eta + kappa_zeta      (theory.tex, eqs. shear_kappa_ijmn, bulk_kappa_ijmn)
#
# The matrices are complex symmetric: the left eigenvector of a mode is the transpose of the
# right one (no conjugation), and dbeta_m^T chi0 dbeta_n = 0 for m != n.
#
# Run:  python3 docs/moving_modes_ref.py      (prints the checks; needs numpy)
import numpy as np



def matrices(v, kx, ky, cs2, eta, zeta, d, T=1.0, s=1.0):
    """chi0, A = k_j chi^j, D for a fluid at rest-frame T, s moving at v (a number: along x; or (vx, vy)).
    eta, zeta are the viscosities themselves (eta = (eta/s) s); d is the physical dimension."""
    w = T * s
    vv = np.array([v, 0.0]) if np.isscalar(v) else np.asarray(v, float)   # v along x, or (vx, vy)
    v2 = vv @ vv
    g = 1 / np.sqrt(1 - v2)
    u = np.array([g, g * vv[0], g * vv[1]])     # u^mu
    G = np.diag([-1.0, 1.0, 1.0])
    X = np.zeros((3, 3, 3))
    for a in range(3):
        for b in range(3):
            for c in range(3):
                X[a, b, c] = w * T * (G[a, b] * u[c] + G[a, c] * u[b] + G[b, c] * u[a]
                                      + (3 + 1 / cs2) * u[a] * u[b] * u[c])
    L = np.eye(2) - np.outer(vv, vv)            # Lambda-hat^{ij} = delta^{ij} - v^i v^j
    PL = 1 - cs2 * v2                        # <<P Lambda>>
    LPL = -cs2 * np.outer(vv, vv) / g**2 + L / d
    PLPL = (d - 1) / d * (cs2 * v2)**2 + (1 - cs2 * v2)**2 / d
    kap = np.zeros((2, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            for m in range(2):
                for n in range(2):
                    kap[i, j, m, n] = (
                        2 * eta * (0.5 * (L[i, m] * L[j, n] + L[j, m] * L[i, n])
                                   - L[i, j] * LPL[m, n] / PL - L[m, n] * LPL[i, j] / PL
                                   + PLPL / PL**2 * L[i, j] * L[m, n])
                        + zeta * L[i, j] * L[m, n] / PL**2)
    k = np.array([kx, ky])
    D = np.zeros((3, 3))
    D[1:, 1:] = T * np.einsum('ijmn,j,m->in', kap, k, k)
    return X[0], kx * X[1] + ky * X[2], D


def modes(v, kx, ky, cs2, eta, zeta, d, T=1.0, s=1.0):
    """omega[n] (complex, Im <= 0), R[:, n] = dbeta of mode n, chi0, D.
    The conserved densities of mode n: dU = (dE, dM_x, dM_y) = chi0 @ R[:, n].
    The amplitude of mode n in a measured dU_k(t): c_n = R[:, n] @ dU_k / (R[:, n] @ chi0 @ R[:, n])."""
    chi0, A, D = matrices(v, kx, ky, cs2, eta, zeta, d, T, s)
    om, R = np.linalg.eig(np.linalg.solve(chi0, A - 1j * D))
    return om, R, chi0, D


def first_order(v, kx, ky, cs2, eta, zeta, d, w=1.0):
    """gravity.tex eq. mv:damp: the ideal frequencies with the boosted rest-frame damping."""
    g = 1 / np.sqrt(1 - v * v)
    Gs = (2 * (1 - 1 / d) * eta + zeta) / w
    nu = eta / w
    a, b = 1 - cs2 * v * v, -2 * v * kx * (1 - cs2)
    c = kx * kx * (v * v - cs2) - cs2 * ky * ky / g**2
    out = []
    for sg in (1, -1):
        om = (-b + sg * np.sqrt(b * b - 4 * a * c)) / (2 * a)
        Om, kxp = g * (om - v * kx), g * (kx - v * om)
        out.append(om - 1j * Gs * (kxp**2 + ky**2) / 2 / (g * (1 + v * cs2 * kxp / Om)))
    om = v * kx
    kxp = g * (kx - v * om)
    out.append(om - 1j * nu * (kxp**2 + ky**2) / g)
    return np.array(out)


if __name__ == "__main__":
    np.set_printoptions(precision=6, linewidth=140)
    print("1. exact against first order (they agree as k -> 0; v, kx, ky, cs2, d, eta, zeta)")
    for (v, kx, ky, cs2, d, eta, zeta) in [(0, 0.3, 0, 0.5, 2, 0.02, 0.01), (0.6, 0.3, 0, 0.5, 2, 0.02, 0.0),
                                           (0.6, 0, 0.3, 0.5, 2, 0.02, 0.01), (0.8, 0.2, 0.25, 0.3, 3, 0.02, 0.03)]:
        om, R, chi0, D = modes(v, kx, ky, cs2, eta, zeta, d)
        N = R.T @ chi0 @ R
        print((v, kx, ky, cs2, d, eta, zeta))
        print("   exact      ", np.sort_complex(om))
        print("   first order", np.sort_complex(first_order(v, kx, ky, cs2, eta, zeta, d)))
        print("   orthogonality %.1e   smallest eigenvalue of D %.1e" %
              (np.abs(N - np.diag(np.diag(N))).max() / np.abs(np.diag(N)).min(), np.linalg.eigvalsh(D).min()))
    print("2. v = 0: omega_R against sqrt(cs2 k^2 - Gamma^2)")
    om, *_ = modes(0, 0.3, 0, 0.5, 0.02, 0.01, 2)
    Gam = (0.02 + 0.01) * 0.09 / 2
    print("  ", om.real.max(), np.sqrt(0.5 * 0.09 - Gam**2))
    print("3. the runs at v = 0.8, cs2 = 1/2, d = 2, eta/s = 0.02, T = s = 1: the ideal shear start in the exact modes")
    for (kx, ky) in [(0, 2 * np.pi), (2 * np.pi, 0)]:
        om0, R0, chi0, _ = modes(0.8, kx, ky, 0.5, 0.0, 0.0, 2)
        om, R, chi0, D = modes(0.8, kx, ky, 0.5, 0.02, 0.0, 2)
        b0 = R0[:, np.argmin(abs(om0 - 0.8 * kx))]            # the ideal shear eigenvector
        print("   k =", (round(kx, 3), round(ky, 3)))
        for n in range(3):
            cn = R[:, n] @ chi0 @ b0 / (R[:, n] @ chi0 @ R[:, n])
            share = np.abs(cn * chi0 @ R[:, n]) / np.abs(chi0 @ b0).max()
            print("     mode omega =", np.round(om[n], 4), "  share of (dE, dM_x, dM_y):", np.round(share, 4))
    print("4. a general v: the frequencies depend on v and k through |v|, |k| and the angle between them only")
    th = 0.7
    c, sn = np.cos(th), np.sin(th)
    om_a, *_ = modes(0.8, 0.2, 0.25, 0.3, 0.02, 0.03, 3)
    om_b, R, chi0, D = modes((0.8 * c, 0.8 * sn), 0.2 * c - 0.25 * sn, 0.2 * sn + 0.25 * c, 0.3, 0.02, 0.03, 3)
    print("   v along x  ", np.sort_complex(om_a))
    print("   rotated 0.7", np.sort_complex(om_b), "  smallest eigenvalue of D %.1e" % np.linalg.eigvalsh(D).min())

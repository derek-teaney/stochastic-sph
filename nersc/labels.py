#!/usr/bin/env python3
"""labels.py -- the inputs of a run from its labels (docs/defaults_plan.tex, eq. inputs).

    python3 nersc/labels.py ell_h lambda h_a [sigma]

ell_h = l/h with l = nu = (eta/s)/T_rel (the viscous length), lambda = (l_S/l)^d = 1/(sigma (eta/s)^d)
(the strength of the noise), h_a = h/a, sigma the coefficient of the entropy (default 9).  For the
conformal fluid of two dimensions

    eta/s = (sigma lambda)^(-1/2),   T_rel,0 h = (eta/s)/(l/h),   s_rel,0 h^2 = sigma (T_rel,0 h)^2,

and at rest on the hexagonal lattice s_a = s_rel,0 h^2 / (n h^2), n h^2 = (2/sqrt 3)(h/a)^2 (the snapped
box changes s_a slightly; the run prints its own).  Prints the settings for a campaign line
(SR_ETABYS, SR_EOS_SIGMA, SR_TRELH; h/a is the driver's argument) and the derived numbers.  The same as
labels_to_inputs in src/runinfo.jl.
"""
import sys
from math import sqrt


def labels_to_inputs(ell_h, lam, h_a, sigma=9.0, d=2):
    etabys = (sigma * lam) ** (-1.0 / d)
    trelh = etabys / ell_h
    srel0hd = sigma * trelh ** d
    s_a = srel0hd / (2 / sqrt(3) * h_a ** 2) if d == 2 else float("nan")
    return etabys, trelh, srel0hd, s_a


def main(argv):
    if len(argv) not in (3, 4):
        sys.exit(__doc__)
    ell_h, lam, h_a = (float(x) for x in argv[:3])
    sigma = float(argv[3]) if len(argv) == 4 else 9.0
    etabys, trelh, srel0hd, s_a = labels_to_inputs(ell_h, lam, h_a, sigma)
    print("SR_ETABYS={!r} SR_EOS_SIGMA={!r} SR_TRELH={!r}".format(etabys, sigma, trelh))
    print("# l/h = {:g}, lambda = {:g}, h/a = {:g}, sigma = {:g}: eta/s = {:.4g}, T_rel,0 h = {:.4g}, "
          "s_rel,0 h^2 = {:.4g}, s_a = {:.3g}, loop lambda/16pi = {:.3g}"
          .format(ell_h, lam, h_a, sigma, etabys, trelh, srel0hd, s_a, lam / (16 * 3.141592653589793)))


if __name__ == "__main__":
    main(sys.argv[1:])

# The exact linearized modes of the moving fluid: instructions for the NERSC session

From the owner and the desktop session, 2026-11-30.  Reference: `docs/moving_modes_ref.py`
(numpy only; `python3 docs/moving_modes_ref.py` prints the checks).  The desktop session
added the appendix "The linearized equations of the moving fluid" (app:moving) to
`docs/gravity.tex` and one sentence pointing to it; the Julia and the rest of the note are yours.

Since 2026-11-30 (later) the moving fluid is its own note, `docs/moving.tex`: the section "The moving fluid" of
`gravity.tex`, its appendix app:moving and `eigenmodes.tex` were moved there.  The references to `gravity.tex` below are
as written at the time.

## Why

The prediction of the section "The moving fluid" (eq. `mv:damp`) is of first order in the
viscosity, and the start of `sound.jl` at v != 0 is an eigenmode to that order only.  The
exact linearized equations of the density frame remove both limits.  Two things already seen
in the runs come out of them (check 3 of the script, v = 0.8, k = 2 pi (0,1), eta/s = 0.02,
c_s^2 = 1/2):

- The sound wave across the flow is "3% slow at every kh".  The exact frequency is 3.144
  against the ideal 3.24, a ratio 0.970.  It is the second order in the viscosity.
- The modulation of the shear wave across the flow.  The ideal start has 6-8% of its dE and
  dM_x in each of the two sound waves.  The exact eigenvector has none.
- The shear wave along the flow decouples exactly (delta beta_y only), so the ideal start is
  already exact there.  This does nothing for the second component seen with C2.

## The equations

Variables delta beta_mu = (beta_0, beta_x, beta_y), lower indices, metric (-,+,+),
beta^mu = u^mu/T.  The ideal equations are chi^{mu nu rho} d_mu beta_rho = 0 with

    chi^{mu nu rho} = d T^{mu nu} / d beta_rho
                    = w T [ g^{mu nu} u^rho + g^{mu rho} u^nu + g^{nu rho} u^mu
                            + (3 + 1/c_s^2) u^mu u^nu u^rho ],

totally symmetric (vischydro/theory.tex, eq. Xmunurho).  In the density frame the energy
equation is exact and the viscous stress is Pi^{ij} = -T kappa^{ijmn}(v) d_(m beta_n), with
kappa = kappa_eta + kappa_zeta of theory.tex (eqs. shear_kappa_ijmn, bulk_kappa_ijmn,
Lambda-hat^{ij} = delta^{ij} - v^i v^j).  For a wave exp(i k.x - i omega t)

    omega chi0 dbeta = (k_j chi^j - i D) dbeta,
    chi0 = chi^{0 nu rho},   D^{in} = T kappa^{ijmn} k_j k_m,   D^{0 nu} = 0.

chi0 is the susceptibility matrix of the moving fluid and is the weight of the generalized
eigenvalue problem.  The matrices are complex symmetric, so the left eigenvector of a mode is
the transpose of the right one, without conjugation, and dbeta_m^T chi0 dbeta_n = 0 for
m != n.  D is non-negative, so Im omega <= 0 for every mode.  There are exactly three modes.

Checked in the script: at v = 0 it gives sqrt(c_s^2 k^2 - Gamma^2) and the shear rate; at
small k it reproduces eq. `mv:damp` for all three modes, along, across and oblique, with
zeta != 0 and d = 3.  It has not been compared with any run.

## Design (owner, 2026-11-30, later)

The eigen finder is a helper of the library, not part of `sound.jl`: a small file
`src/linear_modes.jl`, loaded by `src/load.jl`, with no particles in it, so that `sound.jl`,
`boost_analysis.jl` (whose `Kmat` and `predict` it replaces), the fits and the tests all call
the same thing.  A sketch, to be adjusted:

    struct LinearModes            # one k, one background state
        omega::SVector{3,ComplexF64}    # exact, Im <= 0
        omega1::SVector{3,ComplexF64}   # ideal frequency - i * first-order damping
        beta::SMatrix{3,3,ComplexF64}   # exact right eigenvectors dbeta_mu, columns
        beta0::SMatrix{3,3,Float64}     # ideal eigenvectors
        chi0::SMatrix{3,3,Float64}      # the susceptibility, the weight
        kind::SVector{3,Symbol}         # :shear, :sound_plus, :sound_minus (by the ideal limit)
    end
    linear_modes(eos, T0, v::SVector{2}, k::SVector{2}; d) -> LinearModes
    mode_densities(m, n; exact=true)     # dU = chi0 * dbeta_n
    mode_amplitude(m, n, dU; exact=true) # dbeta_n^T dU / (dbeta_n^T chi0 dbeta_n)

The first-order damping is dbeta0_n^T D dbeta0_n / (dbeta0_n^T chi0 dbeta0_n); it must equal
eq. `mv:damp`, which makes a unit test.  Owner: a general v and a general k.  The formulas are
covariant in v^i, so nothing changes but the input (the script takes (vx, vy), check 4); the
frequencies depend on |v|, |k| and the angle between them only, which makes a second unit test.

Two levels, both in the record and the figures of `sound.jl`:

- *Minimal*: the ideal eigenvector for the start and for the projection, compared with
  omega1.  The other modes enter c_n(t) at second order only (checked: 2% for the shear and
  sound waves transverse to the flow at v = 0.8, eta/s = 0.02; 0.1% along the flow, both
  branches), and the second-order term of omega is real, so the damping is good to second
  order and the frequency is off at second order (3% for the transverse sound wave there).
- *Exact*: the exact eigenvector for the start and the projection, compared with the exact
  omega and with omega1.

Drop the present sound start at v != 0 (the rest-frame mode at complex omega', k' with the
ideal relations for S and M).  It carries the rest-frame part of the first-order correction
without the change of frame (Pi^{0x} = gamma^2 v Pi'^{xx}), which is worse than the ideal
start: against the flow at v = 0.8 it puts 58% of the start in the wave with the flow.  That
is why that wave could not be measured.  The fault is in the section the desktop session wrote.

## What to do

1. `examples/sound.jl`: port `matrices` and `modes` (a 3x3 `eigen(chi0 \ (A - im*D))`, or
   the generalized `eigen(A - im*D, chi0)`).  Use the viscosities themselves, eta = (eta/s) s,
   at the rest-frame state, and the same T and s as the run.  Pick the mode by its ideal
   limit (the nearest exact omega to omega_0 of the requested wave and branch).
2. The prediction: omega_R and Gamma from the exact omega.  Keep eq. `mv:damp` in the record
   next to it.  At v = 0 the exact mode is the present one; check that the record of a run
   at rest does not change beyond rounding, or keep the present path at v = 0 if the tests
   need bit-identical records.
3. The start: dU = (dE, dM_x, dM_y) = eps * Re[chi0 * dbeta_n * exp(i k.x)], normalized as
   the present amplitude, turned into the lab S and M for `setup_ic`.  Either invert the
   equation of state for (T, v) from E + dE, M + dM at each point, or use dbeta directly:
   beta_mu + dbeta_mu gives T and u, then S = s u^0 and M = w u^0 u^i.  The second is exact
   in beta and simpler.
4. The measurement: c_n(t) = dbeta_n^T dU_k(t) / (dbeta_n^T chi0 dbeta_n), with the measured
   modes of E, M_x, M_y that `_mode.csv` already has.  This takes the other two modes out of
   the fit.  Keep the present projection in the record for comparison.
5. Re-run the moving scan and the figures of the shear wave across the flow and of the sound
   wave across the flow, and say in the note what changed.  Expect the modulation and the 3%
   to go; do not expect the C2 component along the flow to change.
6. `docs/gravity.tex`: the appendix app:moving has the equations, the properties and the
   checks.  Correct it where the implementation shows it wrong, add the results, and point the
   section "The moving fluid" and the list of near-rest choices to it (the start is no
   longer of first order).  The owner's style rules apply.
7. A question to settle on the way, and to report: whether the comoving form of the viscous
   step (bond_dissipation.tex, "A moving fluid") is this kappa^{ijmn}(v) at long wavelength.
   The desktop session did not check it.  The owner's position: it had better be.
8. When done, `docs/moving_modes_ref.py` and this file can stay as the reference or go into
   the tests (a unit test of the Julia against the numbers the script prints).

## The eigenmodes section (desktop session, later)

`docs/eigenmodes.tex` is a subsection without a preamble: right and left eigenvectors
(r_n = chi dbeta_n, l_n = dbeta_n^T), the perturbation theory with chi as the weight, and
why c_n(t) = b_n^T dU(t) / b_n^T dU(0) with the ideal b_n for the start and the projection is
right to first order.  `\input{eigenmodes}` it at the end of the appendix app:moving (it uses
the labels lin:eig and mv:damp), or paste it there.  The desktop session did not touch
`gravity.tex` for it.

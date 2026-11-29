# examples/legacy

Analysis scripts of the Legendre scheme (`SPH_RENORM=legendre`) and of the entropy shift (`SPH_RENORM=1`), both removed from the code
on 2026-11-26 (`docs/sscheme_plan.tex`, sec:prune).  They read the CSV files and run outputs of their campaigns and draw the figures of
`docs/legendre_plan.tex` and `docs/step5_plan.tex`; they do not load `src/`.  To rerun the Julia side of those campaigns, check out
commit 9846a6c (branch `sscheme-measure`), the last one with both schemes.

- `eos_legendre.py`: campaign `eos_legendre`, the figures `legendre_EP.png`, `legendre_moving.png`, `legendre_chi.png`.
- `eos_compare.py`: the side-by-side of `eos_legendre` and `eos_split` (`step5_plan.tex`).
- `renorm_quadrature_legendre.py`: the single particle of the Legendre Hamiltonian (also imported by `examples/renorm_quadrature_split.py`).

## The old deterministic examples (retired 2026-11-28)

`testsound.jl`, `testsound_viscous.jl` and `testgaussian.jl`: replaced by `examples/sound.jl` (the plane wave, sound or
shear, ideal or damped, with figures; also the physics tests' wave) and `examples/gaussian.jl` (the Gaussian blob, with
figures and a reference slice for `test/physics/gaussian.jl`).  They no longer run as they are: they predate the
deterministic mode, so the default renormalization (split) applies, and their particles carry far too little entropy
for it (`SPH_RENORM=0` runs them at the tree level).  They also include `plotsetup.jl` from `examples/`, not from here.

`testdiffuse.jl` (a shear wave under the viscous step alone: the initial force against the analytic decay rate, then the decay) and `testshearwave.jl` (the initial conditions of a Gaussian blob, a
stripe and a shear wave, plotted) were retired at the same time, without a replacement: the shear wave of `sound.jl`
(`SR_WAVE=shear`) covers the transverse damping.  They have the same problems as the three above.

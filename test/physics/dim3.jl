# dim3.jl — the physical dimension d = 3 on the 2D simulation: a z-independent conformal
# fluid, c_s² = 1/3, η/s = 0.02, one sound wave at kh = 0.7, h/a = 3 (examples/sound.jl,
# lib/waves.jl), at T_rel = 1.
#
# In a deterministic run d enters in two places only: the equation of state (c_s² = 1/d,
# s ∝ T^d) and the viscous step, through ζ_eff = ζ + η(1 − 2/d) (src/viscous.jl: the
# projector and the subtracted dilation are those of the simulated dimension, 2).  The sound
# wave sees both: Γ_s = (4/3 η/s + ζ/s)/T_rel and c_s² = 1/3.  The shear wave is that of
# d = 2 and is not run.  (The scan over kh of 2026-11-28 — the errors fall as (kh)² — is in
# the note; the gate keeps one wave, 2026-11-30.)
#
# Tolerances: at kh = 0.7, ω/ω_hyd − 1 = −1.6e-2 and Γ/Γ_hyd − 1 = +2.3e-2 (2026-11-28).  A
# missing η/3 in ζ_eff would make Γ 25% low; c_s² = 1/2 would make ω 22% off.

include(joinpath(@__DIR__, "lib", "waves.jl"))

rs = wave_report("dim3_sound", sound_runs(:sound, (0.7,); d=3, etas=0.02))
eω = abs(rs[1].omega / rs[1].omega_hydro - 1)
eΓ = abs(rs[1].Gamma / rs[1].Gamma_hydro - 1)
check(eω < 3e-2, "sound: frequency at kh = 0.7 within 3% ($(round(eω, sigdigits=2)))")
check(eΓ < 4e-2, "sound: damping at kh = 0.7 within 4% ($(round(eΓ, sigdigits=2)))")
finish("dim3.jl")

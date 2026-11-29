# bulk.jl — the sound wave damped by bulk viscosity: ζ/s = 0.02 alone, and with η/s = 0.02,
# at kh = 1.4, 0.7, 0.35, h/a = 3, d = 2, c_s² = 1/2.
# Each wave is a run of examples/sound.jl (lib/waves.jl), at T_rel = 1.
#
# Hydrodynamics: Γ = Γ_s k²/2, Γ_s = (2(1 − 1/d) η/s + ζ/s)/T_rel.
#
# Tolerances from the results of 2026-11-28 with a margin.  At kh = 0.35: bulk alone
# ω/ω_hyd − 1 = −3.0e-3, Γ/Γ_hyd − 1 = −2.9e-2 (the damping error falls by 3.4 and 4.1
# between successive kh); bulk and shear −3.5e-3 and −5.8e-3.
#
# ζ alone failed before 2026-11-28: the viscous step's residual fit has weights ∝ η, and at
# η = 0 it inverted a zero matrix (src/viscous.jl).

include(joinpath(@__DIR__, "lib", "waves.jl"))

khs = (1.4, 0.7, 0.35)
rs = wave_report("bulk", sound_runs(:sound, khs; zetas=0.02))
eω = [abs(r.omega / r.omega_hydro - 1) for r in rs]
eΓ = [abs(r.Gamma / r.Gamma_hydro - 1) for r in rs]
check(eω[end] < 5e-3, "bulk: frequency at kh = 0.35 within 0.5% ($(round(eω[end], sigdigits=2)))")
check(eΓ[end] < 5e-2, "bulk: damping at kh = 0.35 within 5% ($(round(eΓ[end], sigdigits=2)))")
check(eΓ[1] / eΓ[2] > 2 && eΓ[2] / eΓ[3] > 2,
      "bulk: damping error falls by > 2 per halving of kh (ratios $(round.(eΓ[1:2] ./ eΓ[2:3], digits=1)))")

rs = wave_report("bulk_shear", sound_runs(:sound, khs; etas=0.02, zetas=0.02))
eω = [abs(r.omega / r.omega_hydro - 1) for r in rs]
eΓ = [abs(r.Gamma / r.Gamma_hydro - 1) for r in rs]
check(eω[end] < 5e-3,
      "bulk and shear: frequency at kh = 0.35 within 0.5% ($(round(eω[end], sigdigits=2)))")
check(eΓ[end] < 2e-2,
      "bulk and shear: damping at kh = 0.35 within 2% ($(round(eΓ[end], sigdigits=2)))")
finish("bulk.jl")

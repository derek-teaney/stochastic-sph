# cs2.jl — the damped sound wave of a non-conformal fluid, c_s² = 1/4 (d = 2, conformal
# 1/2), η/s = 0.02, at kh = 1.4, 0.7, 0.35, h/a = 3.
# Each wave is a run of examples/sound.jl (lib/waves.jl), at T_rel = 1.
#
# Hydrodynamics: ω = √(c_s²k² − Γ²), Γ = Γ_s k²/2.
#
# Tolerances from the results of 2026-11-28 with a margin.  At kh = 0.35:
# ω/ω_hyd − 1 = −1.6e-3, Γ/Γ_hyd − 1 = +1.8e-2 (the damping error falls by 3.1 and 3.8
# between successive kh).

include(joinpath(@__DIR__, "lib", "waves.jl"))

# Wendland C2: the tolerances were set with it (C4, the default since 2026-12-07, is 0.31% off
# in the frequency at kh = 0.35; its dispersion is measured in docs/defaults_plan.tex, stage 2)
rs = wave_report("cs2", sound_runs(:sound, (1.4, 0.7, 0.35); cs2=0.25, etas=0.02,
                                   env=["SPH_KERNEL" => "wc2"]))
eω = [abs(r.omega / r.omega_hydro - 1) for r in rs]
eΓ = [abs(r.Gamma / r.Gamma_hydro - 1) for r in rs]
check(eω[end] < 3e-3, "frequency at kh = 0.35 within 0.3% ($(round(eω[end], sigdigits=2)))")
check(eΓ[end] < 3e-2, "damping at kh = 0.35 within 3% ($(round(eΓ[end], sigdigits=2)))")
check(eΓ[1] / eΓ[2] > 2 && eΓ[2] / eΓ[3] > 2,
      "damping error falls by > 2 per halving of kh (ratios $(round.(eΓ[1:2] ./ eΓ[2:3], digits=1)))")
finish("cs2.jl")

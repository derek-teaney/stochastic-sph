# dim3.jl — the physical dimension d = 3 on the 2D simulation: a z-independent conformal
# fluid, c_s² = 1/3, η/s = 0.02, at kh = 1.4, 0.7, 0.35, h/a = 3.
# Each wave is a run of examples/sound.jl (lib/waves.jl), at T_rel = 1.
#
# Hydrodynamics in d = 3: the sound wave damps with Γ_s = (4/3 η/s + ζ/s)/T_rel, which the
# 2D viscous step gets through ζ_eff = ζ + η/3 (src/viscous.jl); the shear wave with
# (η/s) k²/T_rel, as in d = 2.
#
# Tolerances from the results of 2026-11-28 with a margin.  At kh = 0.35: sound
# ω/ω_hyd − 1 = −2.3e-3, Γ/Γ_hyd − 1 = +6.1e-3 (the damping error falls by 2.7 and 3.8
# between successive kh); shear Γ/Γ_hyd − 1 = +2.9e-2 (falls by 2.6 and 2.7).

include(joinpath(@__DIR__, "lib", "waves.jl"))

khs = (1.4, 0.7, 0.35)
rs = wave_report("dim3_sound", sound_runs(:sound, khs; d=3, etas=0.02))
eω = [abs(r.omega / r.omega_hydro - 1) for r in rs]
eΓ = [abs(r.Gamma / r.Gamma_hydro - 1) for r in rs]
check(eω[end] < 5e-3, "sound: frequency at kh = 0.35 within 0.5% ($(round(eω[end], sigdigits=2)))")
check(eΓ[end] < 2e-2, "sound: damping at kh = 0.35 within 2% ($(round(eΓ[end], sigdigits=2)))")
check(eΓ[1] / eΓ[2] > 2 && eΓ[2] / eΓ[3] > 2,
      "sound: damping error falls by > 2 per halving of kh (ratios $(round.(eΓ[1:2] ./ eΓ[2:3], digits=1)))")

rs = wave_report("dim3_shear", sound_runs(:shear, khs; d=3, etas=0.02))
eΓ = [abs(r.Gamma / r.Gamma_hydro - 1) for r in rs]
check(eΓ[end] < 5e-2, "shear: damping at kh = 0.35 within 5% ($(round(eΓ[end], sigdigits=2)))")
check(eΓ[1] / eΓ[2] > 2 && eΓ[2] / eΓ[3] > 2,
      "shear: damping error falls by > 2 per halving of kh (ratios $(round.(eΓ[1:2] ./ eΓ[2:3], digits=1)))")
finish("dim3.jl")

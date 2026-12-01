# moving.jl — plane waves in a fluid that moves at v along x, in flat space (docs/gravity.tex,
# "The moving fluid"): d = 2, η/s = 0.02, kh = 0.5, h/a = 3, Wendland C4 on the lattice
# (SPH_KERNEL=wc4, SPH_POSITIONAL=0), the exact start and projection (sound.jl --level exact).
# Each wave is a run of examples/sound.jl --v (lib/waves.jl).
#
# The five waves at v = 0.8 (Tab. tab:movingc4): shear along and transverse to the flow, sound
# with, against and transverse to the flow; and shear and sound at v = 0.  Checked:
#   the frequency against the exact mode (src/linear_modes.jl; app:moving);
#   the damping against the exact mode, in bands around the C4 campaign at kh = 0.5; the
#     shear transverse to the flow and sound with the flow are still converging there, so
#     their bands are wide (the convergence is test/physics/slow/moving_convergence.jl);
#   the start: the other two exact modes in the measured densities at t = 0;
#   at v = 0 the damping against hydrodynamics;
#   the total momentum and H.
# Also the prediction itself against the closed forms of Tab. tab:moving (arithmetic).
#
# Tolerances from the C4 campaign of 2026-11-30 ($SCRATCH/sph/gravity/moving/c4, Tab.
# tab:movingc4) and the runs of this test, with a margin.

include(joinpath(@__DIR__, "lib", "waves.jl"))
using StaticArrays, LinearAlgebra

# ── The prediction against Tab. tab:moving ───────────────────────────────────
src = read(joinpath(@__DIR__, "..", "..", "examples", "sound.jl"), String)
i0 = findfirst("function wave_hydro_moving", src)[1]
i1 = findfirst("# The ideal eigenmode of the moving fluid", src)[1]
include_string(Main, src[i0:i1-1])

let d = 2, cs2 = 1 / d, cs = sqrt(cs2), etas = 0.05, zetas = 0.02, k = 2π, worst = 0.0
    Γs, ν = 2 * (d - 1) / d * etas + zetas, etas
    for v in (0.3, 0.6, 0.8)
        γ = 1 / sqrt(1 - v^2)
        cases = [(:shear, SVector(k, 0.0), 1, v * k, ν * k^2 / γ^3),
                 (:shear, SVector(0.0, k), 1, 0.0, ν * k^2 / γ),
                 (:sound, SVector(k, 0.0), 1, k * (v + cs) / (1 + v * cs),
                  Γs * k^2 / (2γ^3 * (1 + v * cs)^3)),
                 (:sound, SVector(k, 0.0), -1, k * (v - cs) / (1 - v * cs),
                  Γs * k^2 / (2γ^3 * (1 - v * cs)^3)),
                 (:sound, SVector(0.0, k), 1, k * cs * sqrt((1 - v^2) / (1 - cs2 * v^2)),
                  Γs * k^2 / (2γ * (1 - cs2 * v^2)^2))]
        for (kind, kv, br, ω, Γ) in cases
            h = wave_hydro_moving(kind, kv, v, br, cs2, etas, zetas, d, 1.0)
            worst = max(worst, abs(h.omega - ω) / k, abs(h.Gamma / Γ - 1))
        end
    end
    check(worst < 1e-12, "the prediction is Tab. tab:moving ($(round(worst, sigdigits=2)))")
end

# ── The runs ─────────────────────────────────────────────────────────────────
const START_TOL = 1e-3     # the runs: 7.6e-5 (sound with the flow) and below
const C4 = ["SPH_KERNEL" => "wc4", "SPH_POSITIONAL" => "0"]

# (name, kind, nx, ny, v, branch, the band of ω/ω_exact, of Γ/Γ_exact[, periods]); at v = 0
# against hydrodynamics.  The bands are |ratio − 1| < tol; NaN: not checked.  The runs are 1
# e-fold of the shear and 2 periods of sound, but 6 periods of sound with the flow, whose
# damping is small (Γ/ω = 0.004: over 2 periods Γ/Γ_exact = 1.55, over 6 periods 1.11).
# Measured (2026-11-30): ω/ω_exact 1.0000, 0.9988, 1.031, 0.986; Γ/Γ_exact 0.995, 1.004,
# 1.11, 0.960, 1.006 (shear along, transverse, sound with, against, transverse); at rest
# Γ/Γ_hyd 1.029 (shear and sound), ω/ω_hyd 0.992.
cases = [("shear along", :shear, 1, 0, 0.8, 1, 1e-2, 4e-2),
         ("shear transverse", :shear, 0, 1, 0.8, 1, NaN, 15e-2),
         ("sound with", :sound, 1, 0, 0.8, 1, 1e-2, 15e-2, 6.0),
         ("sound against", :sound, 1, 0, 0.8, -1, 4e-2, 6e-2),
         ("sound transverse", :sound, 0, 1, 0.8, 1, 2.5e-2, 2e-2),
         ("shear at rest", :shear, 1, 0, 0.0, 1, NaN, 4e-2),
         ("sound at rest", :sound, 1, 0, 0.0, 1, 1e-2, 4e-2)]
rs = Vector{Any}(undef, length(cases))
@sync for (i, c) in enumerate(cases)
    _, kind, nx, ny, v, br = c
    periods = length(c) > 8 ? c[9] : (kind === :sound ? 2.0 : 1.0)
    @async rs[i] = sound_run(kind, 0.5; nx, ny, v, branch=br, periods, etas=0.02, env=C4)
end

println("moving")
@printf("  %16s %4s %9s %9s %11s %9s %9s\n", "wave", "v", "ω/ω_ex", "Γ/Γ_ex", "the start",
        "ΔH/H", "|ΔP|/|P|")
failω, failΓ = String[], String[]
for (r, c) in zip(rs, cases)
    name, tolω, tolΓ = c[1], c[7], c[8]
    ω0, Γ0 = r.v == 0 ? (r.omega_hydro, r.Gamma_hydro) : (r.omega_exact, r.Gamma_exact)
    ωr = isnan(tolω) ? NaN : r.omega / ω0
    Γr = r.Gamma / Γ0
    @printf("  %16s %4.1f %9.5f %9.5f %11.2e %9.1e %9.1e\n", name, r.v, ωr, Γr,
            r.start_other, r.dH, r.dP)
    isnan(tolω) || abs(ωr - 1) < tolω || push!(failω, name)
    abs(Γr - 1) < tolΓ || push!(failΓ, name)
end
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    runs = [Dict(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(r)) for r in rs]
    open(io -> TOML.print(io, Dict("run" => runs)), joinpath(out, "moving.toml"), "w")
end

mv = [r for r in rs if r.v != 0]
check(isempty(failω), "the frequency against the exact mode (hydro at rest), 1% (2.5% " *
                      "transverse, 4% against the flow)" * (isempty(failω) ? "" : ": $(join(failω, ", "))"))
check(isempty(failΓ), "the damping against the exact mode (hydro at rest), in its band" *
                      (isempty(failΓ) ? "" : ": $(join(failΓ, ", "))"))
eS = maximum(r.start_other for r in mv)
check(eS < START_TOL, "the start: the other two modes below $(START_TOL) of the mode " *
                      "($(round(eS, sigdigits=2)))")
eP = maximum(r.dP for r in mv)
check(eP < 1e-12, "the total momentum conserved ($(round(eP, sigdigits=2)))")
eH = maximum(abs(r.dH) for r in rs)
check(eH < 1e-8, "H conserved up to the viscous step ($(round(eH, sigdigits=2)))")
finish("moving.jl")

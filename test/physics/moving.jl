# moving.jl — plane waves in a fluid that moves at v along x, in flat space (docs/gravity.tex,
# "The moving fluid"): d = 2, η/s = 0.02, kh = 0.5, h/a = 3.  Each wave is a run of
# examples/sound.jl --v (lib/waves.jl).
#
# The waves of Tab. tab:moving and an oblique one, at v = 0.6, against the same waves at
# v = 0, and the sound wave along the flow at v = 0.8, faster than sound (c_s = 0.71):
#   the frequency of the exact linearized mode (src/linear_modes.jl; app:moving), whose
#     start and projection sound.jl now uses at v ≠ 0;
#   the damping Γ of Eq. mv:damp, as (Γ/Γ_hyd)/(the same at v = 0), so that the error of SPH
#     at rest drops out;
#   the total momentum and H.
# Also the prediction itself against the closed forms of Tab. tab:moving (arithmetic).
#
# Checked: ω0 of every wave; the damping of the sound waves transverse to the flow and oblique.
# Printed, not checked (open, gravity.tex, The moving fluid, results): the damping of the
# shear waves and of sound along the flow, which at v = 0.6 is 1.5-6% (shear) and 30%
# (sound along the flow) off Eq. mv:damp, the shear without converging in kh.
#
# Tolerances from the scan of 2026-11-30 (kh = 0.5, 0.35, 0.25; $SCRATCH/sph/gravity/moving)
# with a margin: at kh = 0.5, v = 0.6, ω/ω0 0.978-1.000, the checked damping ratios 0.999
# (transverse) and 1.012 (oblique).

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
# (kind, nx, ny, v, branch, the damping checked)
cases = [(:sound, 1, 0, 0.0, 1, false), (:sound, 0, 1, 0.0, 1, false),
         (:sound, 1, 1, 0.0, 1, false), (:shear, 1, 0, 0.0, 1, false),
         (:shear, 0, 1, 0.0, 1, false),
         (:sound, 1, 0, 0.6, 1, false), (:sound, 0, 1, 0.6, 1, true),
         (:sound, 1, 1, 0.6, 1, true), (:shear, 1, 0, 0.6, 1, false),
         (:shear, 0, 1, 0.6, 1, false), (:sound, 1, 0, 0.8, 1, false)]
rs = Vector{Any}(undef, length(cases))
@sync for (i, (kind, nx, ny, v, br, _)) in enumerate(cases)
    @async rs[i] = sound_run(kind, 0.5; nx, ny, v, branch=br, etas=0.02)
end

rest(r) = only(q for q in rs if q.v == 0 && q.kind === r.kind && (q.nx, q.ny) == (r.nx, r.ny))
println("moving")
@printf("  %6s %5s %4s %3s %9s %9s %14s %9s %9s\n", "wave", "k", "v", "br", "ω/ω0",
        "Γ/Γ_hyd", "(Γ/Γ_hyd)/v=0", "ΔH/H", "|ΔP|/|P|")
rows = []
for (r, c) in zip(rs, cases)
    # the shear wave transverse to the flow does not turn (ω = 0 up to rounding)
    turns = abs(r.omega_hydro) > 1e-8 * 2π * hypot(r.nx, r.ny)
    ωr = turns ? r.omega / r.omega_hydro : NaN
    Γr = r.Gamma / r.Gamma_hydro
    rel = Γr / (rest(r).Gamma / rest(r).Gamma_hydro)
    push!(rows, (; r, ωr, rel, checked=c[6]))
    @printf("  %6s %5s %4.1f %+3d %9.5f %9.5f %14.5f %9.1e %9.1e\n", r.kind, "($(r.nx),$(r.ny))",
            r.v, r.branch, ωr, Γr, rel, r.dH, r.dP)
end
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    runs = [Dict(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(r)) for r in rs]
    open(io -> TOML.print(io, Dict("run" => runs)), joinpath(out, "moving.toml"), "w")
end

mv = [x for x in rows if x.r.v != 0]
eω = maximum(abs(x.ωr - 1) for x in mv if isfinite(x.ωr))
check(eω < 3e-2, "the frequency of every wave to 3% ($(round(eω, sigdigits=2)))")
eΓ = maximum(abs(x.rel - 1) for x in mv if x.checked)
check(eΓ < 3e-2, "the damping transverse to the flow and oblique, over v = 0, to 3% " *
                 "($(round(eΓ, sigdigits=2)))")
eP = maximum(x.r.dP for x in mv)
check(eP < 1e-12, "the total momentum conserved ($(round(eP, sigdigits=2)))")
eH = maximum(abs(r.dH) for r in rs)
check(eH < 1e-8, "H conserved up to the viscous step ($(round(eH, sigdigits=2)))")
finish("moving.jl")

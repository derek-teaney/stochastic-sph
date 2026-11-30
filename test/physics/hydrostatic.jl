# hydrostatic.jl — a static potential N = 1 + Φ0 cos kx (docs/gravity.tex, stages A1 and
# A2), at kh = 1, 0.5, 0.25, h/a = 3, Φ0 = 0.01.  Each case is a run of
# examples/hydrostatic.jl.
#
# release, ideal (A1): the fluid starts uniform at rest.  Hydrodynamics:
#   M_x = (w Φ0 k/ω) sin ωt sin kx with ω = c_s k.  The initial acceleration is w Φ0 k (the
#   geodesic acceleration, both terms of the force); the SPH value is low by the smoothing
#   of ∂N, which falls as (kh)².
# release, viscous (A2): η̂ = 0.032 (Γ/ω_R = 0.1 at kh = 0.5), four periods.  The damping
#   is Γ_s k²/2 up to the error of SPH viscous sound, which falls as (kh)² (it equals that
#   of examples/sound.jl in flat space to 2e-3).
# tolman, viscous (A2): the state of Tolman, T_rel = T0/N, stays at rest with the viscosity
#   on; the residual motion, relative to the peak of the release, falls as (kh)².
#
# Tolerances from the runs of 2026-11-30, with a margin (kh = 1, 0.5, 0.25: acceleration
# 0.9488, 0.9864, 0.9965 (A1 runs); Γ/Γ_hyd 1.1215, 1.0370, 1.0099; Tolman residual 7.5e-2,
# 2.0e-2, 5.1e-3).
using TOML, Printf

const DRIVER = joinpath(@__DIR__, "..", "..", "examples", "hydrostatic.jl")
const JULIA = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 2`

function run_case(start, kh, etahat; dir=mktempdir())
    tag = "$(start)_kh$(kh)_eta$(etahat)"
    periods = etahat > 0 ? 4 : 2
    args = ["--start", start, "--kh", string(kh), "--etahat", string(etahat), "--periods",
            string(periods), "--tag", tag, "--noplot"]
    log = joinpath(dir, tag * ".log")
    env = ["SR_OUTDIR" => dir]
    ok = success(pipeline(addenv(`$JULIA $DRIVER $args`, env...); stdout=log, stderr=log))
    if !ok
        println(read(log, String))
        error("examples/hydrostatic.jl failed ($start, kh = $kh); its output is above")
    end
    rec = TOML.parsefile(joinpath(dir, "hydrostatic_" * tag * ".toml"))
    return merge(rec["outcome"], Dict("kh" => rec["driver"]["kh"]))
end

khs = (1.0, 0.5, 0.25)
const ETAHAT = 0.032
cases = [(st, kh, η) for (st, η) in (("release", 0.0), ("release", ETAHAT),
                                     ("tolman", ETAHAT)) for kh in khs]
rs = Vector{Any}(undef, length(cases))
@sync for (i, c) in enumerate(cases)
    @async rs[i] = run_case(c...)
end
rel = rs[1:3]
vis = rs[4:6]
tol = rs[7:9]

println("hydrostatic")
@printf("  %6s %9s %9s %9s %9s %9s %9s %9s\n", "kh", "accel", "ω/c_s k", "B", "Γ/Γ_hyd",
        "ω/ω_R", "Tolman", "ΔH/H")
for i in 1:3
    @printf("  %6.3f %9.5f %9.5f %9.5f %9.4f %9.5f %9.2e %9.1e\n", rel[i]["kh"],
            rel[i]["accel_ratio"], rel[i]["omega_ratio"], rel[i]["amp_ratio"],
            vis[i]["Gamma_ratio"], vis[i]["omega_ratio"], tol[i]["err_Mx"], vis[i]["dH"])
end
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    tables = Dict("release" => rel, "release_viscous" => vis, "tolman_viscous" => tol)
    open(io -> TOML.print(io, tables), joinpath(out, "hydrostatic.toml"), "w")
end

nfail = 0
function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || (global nfail += 1)
end

acc = [1 - r["accel_ratio"] for r in rel]
res = [r["err_Mx"] for r in tol]
dΓ = [r["Gamma_ratio"] - 1 for r in vis]
check(acc[3] < 6e-3,
      "initial acceleration within 0.6% of w Φ0 k at kh = 0.25 " *
      "($(round(acc[3], sigdigits=2)))")
check(acc[1] / acc[2] > 3 && acc[2] / acc[3] > 3,
      "its error falls like (kh)² (ratios $(round.(acc[1:2] ./ acc[2:3], digits=1)))")
check(abs(rel[3]["omega_ratio"] - 1) < 3e-3 && abs(rel[3]["amp_ratio"] - 1) < 6e-3,
      "at kh = 0.25: ω = c_s k to 0.3%, the amplitude w Φ0 k/ω to 0.6%")
check(abs(dΓ[3]) < 2e-2,
      "viscous: the damping Γ_s k²/2 to 2% at kh = 0.25 ($(round(dΓ[3], sigdigits=2)))")
check(dΓ[1] / dΓ[2] > 2.5 && dΓ[2] / dΓ[3] > 2.5,
      "its error falls like (kh)² (ratios $(round.(dΓ[1:2] ./ dΓ[2:3], digits=1)))")
check(all(r["dS"] > 0 for r in vis), "viscous: the entropy grows")
check(res[3] < 1e-2,
      "the Tolman state (viscous) at rest to 1% of the release at kh = 0.25 " *
      "($(round(res[3], sigdigits=2)))")
check(res[1] / res[2] > 3 && res[2] / res[3] > 3,
      "its residual falls like (kh)² (ratios $(round.(res[1:2] ./ res[2:3], digits=1)))")
check(all(abs(r["dH"]) < 1e-6 for r in rs) && all(r["ds"] == 0 for r in rel),
      "H = Σ N_a E_a conserved to 1e-6; the labels exactly in the ideal step")

println(nfail == 0 ? "hydrostatic.jl: all passed" : "hydrostatic.jl: $nfail FAILED")
nfail == 0 || exit(1)

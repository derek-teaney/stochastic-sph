# hydrostatic.jl — a static potential N = 1 + Φ0 cos kx in the ideal step (docs/gravity.tex,
# stage A1), at kh = 1, 0.5, 0.25, h/a = 3, Φ0 = 0.01.  Each case is a run of
# examples/hydrostatic.jl.
#
# release: the fluid starts uniform at rest.  Hydrodynamics: M_x = (w Φ0 k/ω) sin ωt sin kx
#   with ω = c_s k.  The initial acceleration is w Φ0 k (the geodesic acceleration, both
#   terms of the force); the SPH value is low by the smoothing of ∂N, which falls as (kh)².
# tolman: the state of Tolman, T_rel = T0/N, stays at rest; the residual motion, relative to
#   the peak of the release, falls as (kh)².
#
# Tolerances from the runs of 2026-11-30 (kh = 1, 0.5, 0.25: acceleration 0.9488, 0.9864,
# 0.9965; ω/c_s k 0.9560, 0.9903, 0.9986; Tolman residual 8.9e-2, 2.3e-2, 5.9e-3), with a
# margin.
using TOML, Printf

const DRIVER = joinpath(@__DIR__, "..", "..", "examples", "hydrostatic.jl")
const JULIA = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 2`

function run_case(start, kh; dir=mktempdir())
    tag = "$(start)_kh$(kh)"
    args = ["--start", start, "--kh", string(kh), "--tag", tag, "--noplot"]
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
cases = [(st, kh) for st in ("release", "tolman") for kh in khs]
rs = Vector{Any}(undef, length(cases))
@sync for (i, c) in enumerate(cases)
    @async rs[i] = run_case(c...)
end
rel = rs[1:3]
tol = rs[4:6]

println("hydrostatic")
@printf("  %6s %10s %10s %10s %10s %10s\n", "kh", "accel", "ω/c_s k", "B", "Tolman",
        "ΔH/H")
for i in 1:3
    @printf("  %6.3f %10.5f %10.5f %10.5f %10.2e %10.1e\n", rel[i]["kh"],
            rel[i]["accel_ratio"], rel[i]["omega_ratio"], rel[i]["amp_ratio"],
            tol[i]["err_Mx"], rel[i]["dH"])
end
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    open(io -> TOML.print(io, Dict("release" => rel, "tolman" => tol)),
         joinpath(out, "hydrostatic.toml"), "w")
end

nfail = 0
function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || (global nfail += 1)
end

acc = [1 - r["accel_ratio"] for r in rel]
res = [r["err_Mx"] for r in tol]
check(acc[3] < 6e-3, "initial acceleration within 0.6% of w Φ0 k at kh = 0.25 " *
                     "($(round(acc[3], sigdigits=2)))")
check(acc[1] / acc[2] > 3 && acc[2] / acc[3] > 3,
      "its error falls like (kh)² (ratios $(round.(acc[1:2] ./ acc[2:3], digits=1)))")
check(abs(rel[3]["omega_ratio"] - 1) < 3e-3 && abs(rel[3]["amp_ratio"] - 1) < 6e-3,
      "at kh = 0.25: ω = c_s k to 0.3%, the amplitude w Φ0 k/ω to 0.6%")
check(res[3] < 1e-2, "the Tolman state at rest to 1% of the release at kh = 0.25 " *
                     "($(round(res[3], sigdigits=2)))")
check(res[1] / res[2] > 3 && res[2] / res[3] > 3,
      "its residual falls like (kh)² (ratios $(round.(res[1:2] ./ res[2:3], digits=1)))")
check(all(abs(r["dH"]) < 1e-6 for r in rs) && all(r["ds"] == 0 for r in rs),
      "H = Σ N_a E_a conserved to 1e-6, the labels exactly")

println(nfail == 0 ? "hydrostatic.jl: all passed" : "hydrostatic.jl: $nfail FAILED")
nfail == 0 || exit(1)

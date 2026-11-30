# shear_shift.jl — a static shift N^x = A sin ky (docs/gravity.tex, stage B), at kh = 1,
# 0.7, 0.5, h/a = 3, A = 0.01, η̂ = 0.14 (η/s = 0.1), three e-folds of Γ_η.  Each case is
# a run of examples/shear_shift.jl.
#
# rest: the fluid starts at fiducial rest and is dragged to rest in the coordinates,
#   M_x = w A (1 − e^{−Γ_η t}) sin ky, Γ_η = (η/s) k²/T0 (Eq. shear).  The fitted Γ
#   approaches Γ_η as (kh)², the damping of SPH shear; the amplitude is w A at every kh.
#   Without the extrinsic curvature in the viscous step nothing would happen.
# equilibrium: the fluid starts at rest in the coordinates and stays there: with the
#   discrete K r (gravity.tex, Eq. Kdiscrete, the default) the equilibrium does not
#   dissipate.  (With K at the midpoint it drifted by 10% at kh = 1 and 3% at kh = 0.5.)
#
# Tolerances from the runs of 2026-11-30 with the discrete K r, with a margin (kh = 1, 0.5:
# Γ/Γ_η 1.129, 1.035; B/(w A) 1.0013, 1.0016; the drift of the equilibrium 8e-5 at all kh).
using TOML, Printf

const DRIVER = joinpath(@__DIR__, "..", "..", "examples", "shear_shift.jl")
const JULIA = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 2`

function run_case(start, kh; dir=mktempdir())
    tag = "$(start)_kh$(kh)"
    args = ["--start", start, "--kh", string(kh), "--tag", tag, "--noplot"]
    log = joinpath(dir, tag * ".log")
    env = ["SR_OUTDIR" => dir]
    ok = success(pipeline(addenv(`$JULIA $DRIVER $args`, env...); stdout=log, stderr=log))
    if !ok
        println(read(log, String))
        error("examples/shear_shift.jl failed ($start, kh = $kh); its output is above")
    end
    rec = TOML.parsefile(joinpath(dir, "shear_shift_" * tag * ".toml"))
    return merge(rec["outcome"], Dict("kh" => rec["driver"]["kh"]))
end

khs = (1.0, 0.7, 0.5)
cases = [(st, kh) for st in ("rest", "equilibrium") for kh in khs]
rs = Vector{Any}(undef, length(cases))
@sync for (i, c) in enumerate(cases)
    @async rs[i] = run_case(c...)
end
rest = rs[1:3]
eq = rs[4:6]

println("shear_shift")
@printf("  %6s %9s %9s %11s %9s\n", "kh", "Γ/Γ_η", "B/(w A)", "eq. drift", "ΔH/H")
for i in 1:3
    @printf("  %6.3f %9.4f %9.4f %11.3e %9.1e\n", rest[i]["kh"], rest[i]["Gamma_ratio"],
            rest[i]["amp_ratio"], eq[i]["drift"], rest[i]["dH"])
end
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    open(io -> TOML.print(io, Dict("rest" => rest, "equilibrium" => eq)),
         joinpath(out, "shear_shift.toml"), "w")
end

nfail = 0
function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || (global nfail += 1)
end

dΓ = [r["Gamma_ratio"] - 1 for r in rest]
dB = [1 - r["amp_ratio"] for r in rest]
drift = [-r["drift"] for r in eq]
check(abs(dΓ[3]) < 0.05 && abs(dB[3]) < 0.04,
      "rest, kh = 0.5: Γ = Γ_η to 5%, the amplitude w A to 4% " *
      "($(round(dΓ[3], sigdigits=2)), $(round(dB[3], sigdigits=2)))")
check(dΓ[1] / dΓ[3] > 2.5,
      "the error of Γ falls like (kh)² from kh = 1 to 0.5 (ratio " *
      "$(round(dΓ[1] / dΓ[3], digits=1)))")
check(all(abs.(dB) .< 0.01), "the amplitude is w A to 1% at every kh ($(round.(dB, sigdigits=2)))")
check(all(abs.(drift) .< 1e-3),
      "equilibrium: the drift below 1e-3 over three e-folds at every kh " *
      "($(round.(drift, sigdigits=2)))")
check(all(abs(r["dH"]) < 1e-4 for r in rs), "the Killing energy conserved to 1e-4")
check(all(r["dS"] > 0 for r in rs), "the entropy grows")

println(nfail == 0 ? "shear_shift.jl: all passed" : "shear_shift.jl: $nfail FAILED")
nfail == 0 || exit(1)

# driven.jl — fields that oscillate (docs/gravity.tex, stage C), at kh = 0.5, h/a = 3.
# Each case is a run of a driver.
#
# examples/driven_sound.jl: Φ = Φ0 cos kx cos ωt, Φ0 = 0.01, η̂ = 0.05, at ω/(c_s k) = 0.5,
#   1, 1.5.  The steady δe against Eq. driven in modulus and phase; the energy balance
#   H(T) − H(0) = ∫ ∂H/∂t dt.  At resonance the modulus is low by the error of SPH viscous
#   sound at this kh (stage A2: Γ 3.7% high).
# examples/shear_shift.jl: N^x = A sin ky cos ωt, A = 0.01, η̂ = 0.14, at ω = Γ_η.  The
#   steady v_x against Γ_η/(Γ_η − iω).
#
# Tolerances from the runs of 2026-11-30 (the shift with the discrete K r), with a margin
# (docs/gravity.tex, Stage C).
using TOML, Printf

const EXAMPLES = joinpath(@__DIR__, "..", "..", "examples")
const JULIA = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 2`

function run_driver(driver, base, args; dir=mktempdir())
    log = joinpath(dir, base * ".log")
    cmd = addenv(`$JULIA $(joinpath(EXAMPLES, driver)) $args`, "SR_OUTDIR" => dir)
    ok = success(pipeline(cmd; stdout=log, stderr=log))
    if !ok
        println(read(log, String))
        error("examples/$driver failed ($args); its output is above")
    end
    return TOML.parsefile(joinpath(dir, base * ".toml"))["outcome"]
end

omegas = (0.5, 1.0, 1.5)
sound = Vector{Any}(undef, length(omegas))
shear = Ref{Any}()
@sync begin
    for (i, w) in enumerate(omegas)
        let tag = "w$w", i = i
            args = ["--kh", "0.5", "--omega", string(w), "--tag", tag, "--noplot"]
            @async sound[i] = run_driver("driven_sound.jl", "driven_sound_" * tag, args)
        end
    end
    let args = ["--start", "rest", "--kh", "0.5", "--omega", "1", "--tag", "drv",
                "--noplot"]
        @async shear[] = run_driver("shear_shift.jl", "shear_shift_drv", args)
    end
end

println("driven")
@printf("  %12s %10s %10s %10s\n", "ω/(c_s k)", "|δe|/hyd", "Δphase", "balance")
for (w, r) in zip(omegas, sound)
    @printf("  %12.2f %10.4f %10.4f %10.1e\n", w, r["amp_ratio"], r["dphase"], r["balance"])
end
sh = shear[]
@printf("  shift, ω = Γ_η: |v|/hyd = %.4f, Δphase = %.4f, balance %.1e\n", sh["resp_ratio"],
        sh["dphase"], sh["balance"])
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    open(io -> TOML.print(io, Dict("sound" => sound, "shear" => [sh])),
         joinpath(out, "driven.toml"), "w")
end

nfail = 0
function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || (global nfail += 1)
end

check(abs(sound[1]["amp_ratio"] - 1) < 0.02 && abs(sound[3]["amp_ratio"] - 1) < 0.06,
      "sound off resonance: the modulus to 2% (ω = 0.5 c_s k) and 6% (1.5 c_s k)")
check(0.9 < sound[2]["amp_ratio"] < 1.0,
      "sound at resonance: the modulus within 10% (low by the SPH damping)")
check(all(abs(r["dphase"]) < 0.1 for r in sound), "the phases to 0.1 rad")
check(abs(sh["resp_ratio"] - 1) < 0.05 && abs(sh["dphase"]) < 0.05,
      "the shift: the response Γ_η/(Γ_η − iω) to 5% and 0.05 rad")
check(all(abs(r["balance"]) < 1e-2 for r in sound),
      "sound: the energy balance H(T) − H(0) = ∫ ∂H/∂t dt to 1%")
# The shift: with the discrete K r (gravity.tex, Eq. Kdiscrete, the default) the viscous
# step keeps H, and the balance closes to 3.6e-3 at ω = Γ_η (with K at the midpoint 3.6e-2).
check(abs(sh["balance"]) < 1e-2, "the shift: the energy balance to 1%")

println(nfail == 0 ? "driven.jl: all passed" : "driven.jl: $nfail FAILED")
nfail == 0 || exit(1)

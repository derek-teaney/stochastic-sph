# waves.jl — the physics tests' plane waves (test/physics/*.jl): run examples/sound.jl,
# read its record, report, check.
#
# The example is the test: each wave is a run of examples/sound.jl (a subprocess, figures
# off, in a scratch directory), and the test checks ω_R and Γ in its run record against
# linearized hydrodynamics (as testcheckpoint.jl does with examples/equilibrium.jl).
using TOML, Printf

const SOUND = joinpath(@__DIR__, "..", "..", "..", "examples", "sound.jl")
const JULIA = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 2`

# One run of examples/sound.jl at kh; returns its outcome.
#
# periods: 2 periods of the sound wave, 1 e-folding of the shear wave (the default).
# etas, zetas, cs2 (0: conformal, 1/d), d: the fluid, given as η/s and ζ/s, the numbers of
# linearized hydrodynamics (SR_CS2, SR_PHYS_DIM; to sound.jl as SR_ETAHAT = (η/s)/c_s and
# SR_ZETAHAT = (ζ/s)/c_s, docs/units_plan.tex).
#
# v, branch: the fluid moving at v along x and the sound wave of that branch
# (docs/gravity.tex, "The moving fluid"); v = 0 is the fluid at rest, the call of before.
#
# env: more settings for the run, e.g. ["SPH_KERNEL" => "wc4", "SPH_POSITIONAL" => "0"].
function sound_run(kind::Symbol, kh; L=1.0, ha=3.0, nx=1, ny=1,
                   periods=(kind === :sound ? 2.0 : 1.0), etas=0.0, zetas=0.0, cs2=0.0,
                   d=2, v=0.0, branch=1, env=Pair{String,String}[], dir=mktempdir())
    tag = v == 0 ? "$(kind)_kh$(kh)" : "$(kind)_kh$(kh)_n$(nx)$(ny)_v$(v)_b$(branch)"
    args = [string(L), string(ha), string(nx), string(ny), string(periods), tag]
    v == 0 || append!(args, ["--v", string(v), "--branch", string(branch)])
    cs = sqrt(cs2 == 0 ? 1 / d : cs2)
    envs = ["SR_WAVE" => string(kind), "SR_KH" => string(kh), "SR_ETAHAT" => string(etas / cs),
           "SR_ZETAHAT" => string(zetas / cs), "SR_CS2" => string(cs2),
           "SR_PHYS_DIM" => string(d), "SR_PLOT" => "0", "SR_OUTDIR" => dir, env...]
    log = joinpath(dir, tag * ".log")

    ok = success(pipeline(addenv(`$JULIA $SOUND $args`, envs...); stdout=log, stderr=log))
    if !ok
        println(read(log, String))
        error("examples/sound.jl failed ($kind, kh = $kh); its output is above")
    end

    rec = TOML.parsefile(joinpath(dir, tag * ".toml"))
    out = rec["outcome"]
    drv = rec["driver"]
    return (kind=kind, kh=drv["kh"], N=drv["N"], steps=drv["steps"], omega=out["omega"],
            omega_hydro=out["omega_hydro"], Gamma=out["Gamma"],
            Gamma_hydro=out["Gamma_hydro"], dH=out["dH"], dP=get(out, "dP", NaN), v=v,
            branch=branch, nx=nx, ny=ny,
            # the moving fluid (NaN at rest): the exact mode and the purity of the start
            omega_exact=get(out, "omega_exact", NaN), Gamma_exact=get(out, "Gamma_exact", NaN),
            start_other=get(out, "start_other", NaN))
end

# the runs at several kh, in parallel
function sound_runs(kind::Symbol, khs; kw...)
    rs = Vector{Any}(undef, length(khs))
    @sync for (i, kh) in enumerate(khs)
        @async rs[i] = sound_run(kind, kh; kw...)
    end
    return rs
end

# print a table, write it to $SR_TESTOUT/<name>.toml if set, return the results
function wave_report(name, rs)
    println(name)
    @printf("  %6s %7s %6s %9s %9s %10s %10s\n", "kh", "N", "steps", "ω/ω_hyd", "Γ/Γ_hyd",
            "ω", "Γ")
    for r in rs
        ωr = r.omega_hydro > 0 ? r.omega / r.omega_hydro : NaN
        Γr = r.Gamma_hydro > 0 ? r.Gamma / r.Gamma_hydro : NaN
        @printf("  %6.3f %7d %6d %9.5f %9.5f %10.5g %10.5g\n", r.kh, r.N, r.steps, ωr, Γr,
                r.omega, r.Gamma)
    end

    out = get(ENV, "SR_TESTOUT", "")
    if !isempty(out)
        mkpath(out)
        runs = [Dict(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(r))
                for r in rs]
        open(io -> TOML.print(io, Dict("run" => runs)), joinpath(out, name * ".toml"), "w")
    end

    return rs
end

# checks: print each, count failures; exit 1 at the end if any failed
const NFAIL = Ref(0)
function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || (NFAIL[] += 1)
    return ok
end
function finish(name)
    println(NFAIL[] == 0 ? "$name: PASS" : "$name: $(NFAIL[]) FAILED")
    return NFAIL[] == 0 || exit(1)
end

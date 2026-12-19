# sstar_rate.jl — the instantaneous decay rate of a smooth wave under the deterministic viscous
# step (docs/short_star.tex, S3): from the uniform state with a longitudinal wave
# m_x = V_c 10⁻³ sin(kx) on frozen positions, one step of Δt, the change of the projection on the
# wave, −ln(c₁/c₀)/Δt; then the state put back and the next realization.  Against the exact
# ν k², ν = (η/s)/T_rel of the fluid (s = 4, σ = 1: T_rel = 2; η/s = 0.5).
#
# Positions: RR_POS = poisson (default; RR_N realizations) or hmc (positions moved by hybrid
# Monte Carlo, one chain, a realization every 5 updates).
# Writes sstar_rate_<pos>.txt (case realization rate/exact) to SR_FIGDIR and the means.
using StaticArrays, LinearAlgebra, Printf, Random, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
const S = StochSPH

const L = 36.0
const k = 2π / L
const NUK2 = 0.25 * k^2                   # ν k², ν = 0.5/T_rel, T_rel = 2
const POS = get(ENV, "RR_POS", "poisson")
const NR = parse(Int, get(ENV, "RR_N", "20"))
wave(x) = SVector(1e-3 * sin(k * x[1]), 0.0)

cases = [("triangles", Dict("SR_QUAD_MOVES" => "tri"), :quads)]
for w in ("kernel", "flat"), R in ("1.5", "2.0", "2.5", "3.0")
    push!(cases, ("$(w)_$(R)a", Dict("SR_SSTAR_WEIGHT" => w, "SR_SSTAR_R" => R), :sstar))
end

eos = conformal_eos(2; η_by_s=0.5)
params, ps, cl, eos = setup_ic(3.0, 3.0, eos, (x, y) -> 4.0, (x, y) -> wave((x, y)); L,
                               lattice=:hex, phys_dim=2, jitter=0.3, seed=3)
particle_volumes!(ps, params, cl)
update_thermodynamics!(ps, eos)

# the positions of realization n
function positions!(n, rng)
    if POS == "poisson"
        for p in ps
            p.x = SVector(rand(rng) * params.L[1], rand(rng) * params.L[2])
        end
        rebuild_cell_list!(cl, ps)
        return
    end
    nupd = n == 1 ? 40 : 5
    tg0 = S.target_state(4.0, 0.0, eos)
    n == 1 && S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng)
    tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
    dtH = 0.35 * compute_dt(ps, params, eos; mode=:ideal)
    nH = round(Int, params.L[1] / sqrt(cs2(eos)) / dtH)
    S.hmc_equilibrate!(ps, params, cl, eos, tg, rng; nupdates=nupd, nsteps=nH, dt=dtH,
                       taujit=0.5)
end

# the uniform state with the wave on the present positions
function wavestate!()
    particle_volumes!(ps, params, cl)
    for p in ps
        p.s = 4.0 * p.V
        p.m = p.V * wave(p.x)
    end
    update_thermodynamics!(ps, eos)
end

proj() = sum(p.m[1] * sin(k * p.x[1]) for p in ps)

dt = 0.01
rng = Xoshiro(7)
io = open(joinpath(get(ENV, "SR_FIGDIR", pwd()), "sstar_rate_$POS.txt"), "w")
println(io, "case realization rate_over_exact")
res = Dict(c[1] => Float64[] for c in cases)
for n in 1:NR
    positions!(n, rng)
    for (lab, env, kind) in cases
        for (key, val) in env
            ENV[key] = val
        end
        wavestate!()
        c0 = proj()
        if kind === :quads
            S.quad_viscous_step!(ps, params, cl, dt, eos)
        else
            S.sstar_viscous_step!(ps, params, cl, dt, eos)
        end
        r = -log(proj() / c0) / dt / NUK2
        push!(res[lab], r)
        println(io, "$lab $n $r")
    end
    flush(io)
end
close(io)
for (lab, _, _) in cases
    x = res[lab]
    @printf("%-12s %s: rate/exact %.3f ± %.3f (sd %.3f, %d)\n", lab, POS, mean(x),
            std(x) / sqrt(length(x)), std(x), length(x))
end

# sstar_frozen.jl — S3 of docs/short_star.tex: the frozen decay of docs/set_coverage.tex
# with the short star.  A smooth longitudinal wave m_x = 1e-3 sin(kx) on a fixed lattice
# (L = 36, h = 3, h/a = 3, s = 4, η/s = 0.5), the deterministic viscous step alone (no
# ideal step, the positions frozen): the projection on the wave and the rough part left
# after the wave is subtracted, against t.  The exact rate is ν k², ν = (η/s)/T_rel
# (conformal, d = 2: the longitudinal coefficient η(2 − 2/d) + ζ = η).
#
# Cases: the triangles (nearest six), the short star kernel R_s = 2a, flat R_s = 1.5a, and
# kernel with the filter (τ_b = 2Δt); each on the lattice, with jitter 0.3a and 1a, and on
# positions equilibrated by hybrid Monte Carlo.
# Writes sstar_frozen.txt (columns: case t wave rough) to SR_FIGDIR.
using StaticArrays, LinearAlgebra, Printf, Random
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
const S = StochSPH

const L = 36.0
const k = 2π / L

wave(x) = SVector(1e-3 * sin(k * x[1]), 0.0)

# jit a number: the jittered lattice; jit = :hmc: positions equilibrated by hybrid Monte
# Carlo (40 updates, trajectories of a sound crossing), then the uniform state with the wave
function config(jit)
    eos = conformal_eos(2; η_by_s=0.5)
    j = jit isa Number ? jit : 0.3
    params, ps, cl, eos = setup_ic(3.0, 3.0, eos, (x, y) -> 4.0, (x, y) -> wave((x, y)); L,
                                   lattice=:hex, phys_dim=2, jitter=j, seed=3)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    jit isa Number && return params, ps, cl, eos

    # Poisson: uniform random positions (seed n of the realization), then the uniform state
    if jit isa Tuple
        rng = Xoshiro(500 + jit[2])
        for p in ps
            p.x = SVector(rand(rng) * params.L[1], rand(rng) * params.L[2])
        end
        rebuild_cell_list!(cl, ps)
        particle_volumes!(ps, params, cl)
        for p in ps
            p.s = 4.0 * p.V
            p.m = p.V * wave(p.x)
        end
        update_thermodynamics!(ps, eos)
        return params, ps, cl, eos
    end

    tg0 = S.target_state(4.0, 0.0, eos)
    S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(103))
    tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
    dtH = 0.35 * compute_dt(ps, params, eos; mode=:ideal)
    nH = round(Int, L / sqrt(cs2(eos)) / dtH)
    S.hmc_equilibrate!(ps, params, cl, eos, tg, Xoshiro(3); nupdates=40, nsteps=nH, dt=dtH,
                       taujit=0.5)

    # the uniform state with the wave on the equilibrated positions
    particle_volumes!(ps, params, cl)
    for p in ps
        p.s = 4.0 * p.V
        p.m = p.V * wave(p.x)
    end
    update_thermodynamics!(ps, eos)
    return params, ps, cl, eos
end

# (label, settings, the step)
cases = [("triangles", Dict("SR_QUAD_MOVES" => "tri"), :quads, 0.0),
         ("kernel_2a", Dict("SR_SSTAR_WEIGHT" => "kernel", "SR_SSTAR_R" => "2.0"), :sstar, 0.0),
         ("flat_1.5a", Dict("SR_SSTAR_WEIGHT" => "flat", "SR_SSTAR_R" => "1.5"), :sstar, 0.0),
         ("kernel_2a_filter", Dict("SR_SSTAR_WEIGHT" => "kernel", "SR_SSTAR_R" => "2.0"),
          :sstar, 2.0)]

# SF_CASES: replace the cases by short stars "weight:R_s,…" (e.g. "kernel:2.0,flat:3.0")
if haskey(ENV, "SF_CASES")
    cases = [(replace(c, ":" => "_") * "a", Dict("SR_SSTAR_WEIGHT" => split(c, ":")[1],
                                               "SR_SSTAR_R" => split(c, ":")[2]), :sstar, 0.0)
             for c in split(ENV["SF_CASES"], ",")]
end

dt = 0.01
nstep = 1600
io = open(joinpath(get(ENV, "SR_FIGDIR", pwd()), get(ENV, "SF_OUT", "sstar_frozen.txt")), "w")
println(io, "case t wave rough")
# SF_CONFIGS: the arrangements, e.g. "0.0,0.3,1.0,hmc" (default) or "poisson:10" (10 realizations)
function configs()
    out = Any[]
    for c in split(get(ENV, "SF_CONFIGS", "0.0,0.3,1.0,hmc"), ",")
        if c == "hmc"
            push!(out, :hmc)
        elseif startswith(c, "poisson")
            n = parse(Int, split(c, ":")[2])
            append!(out, [(:poisson, i) for i in 1:n])
        else
            push!(out, parse(Float64, c))
        end
    end
    return out
end
cname(jit) = jit isa Tuple ? "poisson$(jit[2])" : string(jit)

for jit in configs(), (lab, env, kind, τfac) in cases
    for (key, val) in env
        ENV[key] = val
    end
    params, ps, cl, eos = config(jit)
    Trel = ps[1].T * ps[1].γ
    ν = 0.5 / Trel

    proj() = sum(p.m[1] * sin(k * p.x[1]) for p in ps)
    nrm = sum(sin(k * p.x[1])^2 for p in ps)
    function rough()
        c = proj() / nrm
        return sqrt(sum((p.m[1] - c * sin(k * p.x[1]))^2 + p.m[2]^2 for p in ps) / length(ps))
    end

    c0 = proj()
    a0 = c0 / nrm
    name = "$(lab)_j$(cname(jit))"
    for i in 0:nstep
        if i > 0
            if kind === :quads
                S.quad_viscous_step!(ps, params, cl, dt, eos)
            else
                S.sstar_viscous_step!(ps, params, cl, dt, eos; τb=τfac * dt)
            end
        end
        i % 20 == 0 && println(io, "$name $(i * dt) $(proj() / c0) $(rough() / a0)")
    end
    @printf("%-22s rate at t = 16: %.5f  exact ν k² %.5f  rough %.2e\n", name,
            -log(proj() / c0) / (nstep * dt), ν * k^2, rough() / a0)
    flush(stdout)
end
close(io)

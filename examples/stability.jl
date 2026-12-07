# stability.jl — a uniform fluid at rest with the Hamiltonian step ON and the stochastic
# viscous step in the particle representation (docs/stochastic.tex), from zero momenta.
#
# The viscous step: stress and residual moves, each accepted by the single vote of its star
# (the variants det, stress and the bond vote were removed on 2026-11-27,
# docs/focus_plan.tex Q1; the tag pre-prune has them).
#
# Each time step: stochastic half step, leapfrog, stochastic half step (as generic_step!).
#
# Measured: the momentum spectrum ⟨|m_k|²⟩/(N V w T) versus k h at several times, the
# smoothed energy H and the particle energies Σe over time, and the lattice disorder.
#
# Environment:
#   SR_ETABYS (η/s, default sqrt(0.5)·0.35), SR_SREL0HD or SR_TRELH (the temperature, default
#   s_rel,0 h² = 2500: s_rel,0 = 10⁶ at h = 0.05; src/sph.jl run_fluid), SR_EOS_SIGMA (σ),
#   SR_HFIX=1 (after each stochastic step, rescale all s_a by one factor to restore H),
#   SR_OUTDIR (output directory, default: the current directory), SR_SEED0 (seed offset),
#   SR_START (hot | cold, default hot: the draw at the target state s_rel,0 at rest shifted
#   to the totals of the lattice, docs/eqstart.tex, src/measure.jl initial_state!; cold: the
#   uniform state at rest.  eq and thermal were removed on 2026-11-27,
#   docs/focus_plan.tex Q9),
#   The n-scheme (H = Σ e_a, docs/energystep.tex; suffix _energy).
#
# Default start: eq.  Stochastic runs need the energy Hamiltonian (docs/focus_plan.tex, Q2).

# Run:  julia -t auto --project examples/stability.jl [h/a (3)] [t_end] [nreal]
#           [kinds, e.g. full,det] [vote] [Δt factor] [split]
#   → <SR_OUTDIR>/stochrep_hamiltonian_ha<h/a>_t<t_end>….jls and .toml (the run record);
#     the figures: stability_plot.jl, stability_real_plot.jl
using StaticArrays, LinearAlgebra, Printf, Random, Serialization
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: compute_dt, default_phys_dim, eta_by_s, leapfrog_step!, run_fluid,
                 run_numbers,
                 minimum_image,
                 particle_energy, particle_volumes!,
                 rng_stream, rng_streams, setting, setup_fluid, start_run!,
                 stochastic_step!, StochCache, StochOptions,
                 target_state, update_thermodynamics!, write_record

const HA = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 3.0   # default since 2026-12-07
const TEND = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 4.0
const NREAL = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 1   # realizations per variant

# full: the only variant (kept as an argument for the file names)
const KINDS = Tuple(Symbol.(split(length(ARGS) > 3 ? ARGS[4] : "full", ",")))
if KINDS != (:full,)
    error("stability.jl: the kinds det and stress were removed (docs/focus_plan.tex, Q1; tag pre-prune); use full")
end

# :star, the single vote (the only one; kept for the file names)
const VOTE = length(ARGS) > 4 ? Symbol(ARGS[5]) : :star
if VOTE !== :star
    error("stability.jl: the bond vote was removed (docs/focus_plan.tex, Q1; tag pre-prune); use star")
end

const DTF = length(ARGS) > 5 ? parse(Float64, ARGS[6]) : 1.0   # Δt / default

# record the energy split (not SPLIT: that is the library's flag of SPH_RENORM=split,
# sph.jl)
const RECSPLIT = length(ARGS) > 6 && ARGS[7] == "split"

# H = Σ e_a (energystep.tex), the only Hamiltonian (the suffix _energy)
const ENERGYH = true

# the fluid at h = 0.05 (the box of this driver); the default η/s is the expression, the
# same floating-point number as before (η̂ = 0.35 at c_s² = 1/2)
const ETAS = setting("SR_ETABYS", sqrt(0.5) * 0.35)
const FLUID = run_fluid(; d=default_phys_dim(), h=0.05, η_by_s=ETAS)
const SREL0 = FLUID.srel0   # s_rel,0: the rest-frame entropy density (sets s_a)
const HFIX = setting("SR_HFIX")     # restore H after each stochastic step
const OUTD = abspath(setting("SR_OUTDIR", pwd()))      # default: the current directory
mkpath(OUTD)
const SEED0 = setting("SR_SEED0", 0)      # seeds SEED0+1 … SEED0+NREAL
const START = setting("SR_START", :hot)   # hot | cold (start_run!)
const SUF = (VOTE === :bonds ? "" : "_$(VOTE)") * (DTF == 1 ? "" : "_dt$(DTF)") *
            (ETAS == sqrt(0.5) * 0.35 ? "" : "_etas$(ETAS)") * (SREL0 == 1e6 ? "" : "_S$(SREL0)") *
            (HFIX ? "_hfix" : "") *
            (START === :hot ? "" : "_$(START)") * (ENERGYH ? "_energy" : "")

const RECORD = Ref{Any}(NamedTuple())
const RECORD_LOCK = ReentrantLock()   # for the run record

function Hof(ps, params, cl, eos)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return sum(p.H for p in ps)
end

function spec(ps, kvs)
    L = zeros(length(kvs))
    T = zeros(length(kvs))
    for (i, k) in enumerate(kvs)
        mk = sum(p.m * cis(-dot(k, p.x)) for p in ps)
        kh = k / norm(k)
        L[i] = abs2(dot(kh, mk))
        T[i] = abs2(kh[1] * mk[2] - kh[2] * mk[1])
    end
    return L, T
end

# Energy fix: rescale all particle entropies by one common factor c so that the smoothed
# energy H returns to Htarget (secant iteration; H grows with c through the temperature).
function restore_H!(ps, params, cl, eos, Htarget)
    s0 = [q.s for q in ps]
    function Hc(c)
        for (i, q) in enumerate(ps)
            q.s = c * s0[i]
        end
        return Hof(ps, params, cl, eos)
    end

    c0, c1 = 1.0, 1.0 + 1e-4
    H0 = Hc(c0) - Htarget
    H1 = Hc(c1) - Htarget
    for _ in 1:8
        (abs(H1) < 1e-11 * abs(Htarget) || H1 == H0) && break
        c2 = c1 - H1 * (c1 - c0) / (H1 - H0)
        c0, H0 = c1, H1
        c1 = c2
        H1 = Hc(c1) - Htarget
    end
    isfinite(c1) || error("restore_H!: no solution")
    return c1
end

function run(kind, seed=1)
    eos = FLUID.eos
    # the fluid at the target state at rest (src/run.jl, src/measure.jl): the normalization
    # of KE, 2(N−1) V w T, the start
    tgt = target_state(SREL0, 0.0, eos)
    params, ps, cl, cold = setup_fluid(tgt, eos; h=0.05, ha=HA, L=0.6, seed)
    N = params.N
    rngs = rng_streams(seed, :particles, N)
    rng = rng_stream(seed, :sweeps)
    p = ps[1]
    V = p.V
    w = tgt.w0
    T = tgt.Trel0
    eq = N * V * w * T
    if seed == 1
        @printf("%-7s h/a=%.1f η/s=%.2f s_a=%.1f  thermal |δv| per component=%.3f\n", kind,
                HA, eta_by_s(eos), p.s, sqrt(T / (V * w)))
    end

    # SR_START (default hot), at the target state
    start_run!(ps, params, cl, eos, tgt, cold, START; seed)
    dt = DTF * 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    nsteps = ceil(Int, TEND / dt)

    Lx, Ly = params.L
    nmx = round(Int, Lx / params.a / 2)
    nmy = round(Int, Ly / params.a / 2)
    kvs = SVector{2,Float64}[]
    for nx in 0:nmx, ny in (-nmy):nmy
        (nx == 0 && ny <= 0) && continue
        push!(kvs, SVector(2π * nx / Lx, 2π * ny / Ly))
    end

    x0 = [q.x for q in ps]
    # original nearest-neighbour pairs (hex lattice: distance a) for the local disorder
    pairs = [(i, j, norm(minimum_image(ps[j].x - ps[i].x, params.L))) for i in 1:N
             for j in (i + 1):N
             if norm(minimum_image(ps[j].x - ps[i].x, params.L)) < 1.2 * params.a]
    dotm = zeros(SVector{2,Float64}, N)
    cache = StochCache()      # reused arrays of the stochastic step
    opts = StochOptions()
    lock(RECORD_LOCK) do
        r = RECORD[]
        RECORD[] = (params=params, eos=eos,
                    opts=merge(get(r, :opts, Dict{Symbol,Any}()), Dict(kind => opts)))
    end

    E0 = sum(particle_energy(q, eos) for q in ps)
    H0 = Hof(ps, params, cl, eos)
    ts = Float64[]
    Hs = Float64[]
    Es = Float64[]
    KE = Float64[]
    dis = Float64[]
    loc = Float64[]
    acc = Float64[]
    snaps = Dict{Int,Any}()
    snapat = unique(round.(Int, exp.(range(0, log(nsteps); length=12))))
    late = nothing
    nlate = 0

    # energy split: cumulative changes of H and Σe from the stochastic half steps and the
    # leapfrog
    Eof(ps) = sum(particle_energy(q, eos) for q in ps)
    cH = zeros(2)
    cE = zeros(2)
    split_t = Float64[]
    split = NTuple{4,Float64}[]

    t0 = time()
    for n in 1:nsteps
        if RECSPLIT
            H1 = Hof(ps, params, cl, eos)
            E1 = Eof(ps)
        end
        Hpre = HFIX ? Hof(ps, params, cl, eos) : 0.0
        a1 = stochastic_step!(ps, params, cl, dt / 2, eos, opts; rng, rngs, flip=isodd(n),
                              cache)
        HFIX && restore_H!(ps, params, cl, eos, Hpre)
        if RECSPLIT
            H2 = Hof(ps, params, cl, eos)
            E2 = Eof(ps)
        end
        leapfrog_step!(ps, params, cl, dt, eos, dotm)
        if RECSPLIT
            H3 = Hof(ps, params, cl, eos)
            E3 = Eof(ps)
        end
        Hpre = HFIX ? Hof(ps, params, cl, eos) : 0.0
        a2 = stochastic_step!(ps, params, cl, dt / 2, eos, opts; rng, rngs, flip=!isodd(n),
                              cache)
        HFIX && restore_H!(ps, params, cl, eos, Hpre)
        if RECSPLIT
            H4 = Hof(ps, params, cl, eos)
            E4 = Eof(ps)
            cH .+= ((H2 - H1) + (H4 - H3), H3 - H2) ./ H0
            cE .+= ((E2 - E1) + (E4 - E3), E3 - E2) ./ E0
            if n % 5 == 0
                push!(split_t, n * dt)
                push!(split, (cH[1], cH[2], cE[1], cE[2]))
            end
        end
        if n % 5 == 0 || n == 1
            push!(ts, n * dt)
            push!(Hs, Hof(ps, params, cl, eos) / H0 - 1)
            push!(Es, sum(particle_energy(q, eos) for q in ps) / E0 - 1)
            push!(KE, sum(dot(q.m, q.m) for q in ps) / (2 * (N - 1) * V * w * T))
            push!(dis,
                  sqrt(sum(sum(abs2,
                               minimum_image(q.x - x0[i] -
                                             (sum(ps[j].x - x0[j] for j in 1:N) / N),
                                             params.L)) for (i, q) in enumerate(ps)) / N) /
                  params.a)

            # local disorder: rms change of the original nearest-neighbour distances / a
            msd = sum((norm(minimum_image(ps[j].x - ps[i].x, params.L)) - d0)^2
                      for (i, j, d0) in pairs) / length(pairs)
            push!(loc, sqrt(msd) / params.a)

            push!(acc, (a1.stress + a2.stress) / 2)
        end
        n in snapat && (snaps[n] = spec(ps, kvs) ./ eq)
        if n > nsteps ÷ 2 && n % 5 == 0
            s = spec(ps, kvs) ./ eq
            late = late === nothing ? collect(s) : late .+ s
            nlate += 1
        end
    end

    @printf("%-7s seed=%d h/a=%.1f N=%d dt=%.2e steps=%d  %.0f s   KE/eq(end)=%.3f  ΔH/H=%+.2e  ΔΣe/Σe=%+.2e  displacement=%.3f a  neighbour-distance change=%.3f a\n",
            kind, seed, HA, N, dt, nsteps, time() - t0, KE[end], Hs[end], Es[end], dis[end],
            loc[end])
    return (ks=norm.(kvs), h=params.h, a=params.a, dt=dt, ts=ts, Hs=Hs, Es=Es, KE=KE,
            dis=dis, loc=loc, acc=acc, split_t=split_t, split=split, snaps=snaps,
            late=late ./ nlate, N=N)
end

jobs = [(k, s) for s in SEED0 .+ (1:NREAL) for k in KINDS]
out = Vector{Any}(undef, length(jobs))

# the run record <base>.toml next to the output (src/runinfo.jl), at the start and at the
# end
const BASE = joinpath(OUTD,
                      "stochrep_hamiltonian_ha$(HA)_t$(isinteger(TEND) ? Int(TEND) : TEND)$(SUF)$(SEED0 == 0 ? "" : "_s$(SEED0)")")
function record(complete, wall)
    r = RECORD[]
    opts = length(KINDS) == 1 ? get(get(r, :opts, Dict()), KINDS[1], nothing) : nothing
    write_record(BASE;
                 run=(driver="stability.jl", args=ARGS, seeds=collect(SEED0 .+ (1:NREAL))),
                 params=get(r, :params, nothing), eos=get(r, :eos, nothing),
                 opts=opts,
                 # record key S0 = s_rel,0 (kept: the regression compares records)
                 driver=(h_over_a=HA, t_end=TEND, nreal=NREAL, kinds=collect(KINDS),
                         vote=VOTE, dt_factor=0.5 * DTF,
                         dt_mode="viscous", record_split=RECSPLIT, gradient=false, S0=SREL0,
                         stochastic_by_kind=Dict(string(k) => o
                                                 for (k, o) in get(r, :opts, Dict()))),
                 start=(type=string(START),), outcome=(complete=complete, wall_s=wall),
                 numbers=haskey(r, :params) ?
                         run_numbers(r.params, FLUID.eos; srel0=SREL0, Trel0=FLUID.Trel0,
                                     stochastic=true) : nothing)
end

record(false, 0.0)
tstart = time()
Threads.@threads for i in eachindex(jobs)
    out[i] = run(jobs[i]...)
end
record(true, time() - tstart)

# seed 1 → the detailed figure; all seeds → the realizations figure
res = Dict(k => out[i] for (i, (k, s)) in enumerate(jobs) if s == SEED0 + 1)
serialize(BASE * ".jls", res)
if NREAL > 1
    serialize(joinpath(OUTD,
                       "stochrep_hamiltonian_real_ha$(HA)_t$(isinteger(TEND) ? Int(TEND) : TEND)$(SUF)$(SEED0 == 0 ? "" : "_s$(SEED0)").jls"),
              Dict(jobs[i] => out[i] for i in eachindex(jobs)))
end
println("done")

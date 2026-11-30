# bench_step.jl — time the parts of one coupled time step (docs/plan.tex, "Where the
# time goes").  Run before and after every performance change:
#   julia -t 1 --project examples/bench_step.jl
using StaticArrays, LinearAlgebra, Printf, Random
const ROOT = joinpath(@__DIR__, "..")
isdefined(Main, :StochSPH) || include(joinpath(ROOT, "src", "load.jl"))
using .StochSPH: compute_dt, conformal_eos, default_phys_dim, eos_from_energy,
                 leapfrog_step!, make_phys_rng, particle_energy,
                 particle_entropy, particle_volumes!, setup_ic, stochastic_step!,
                 update_thermodynamics!
using .StochSPH: build_stars, color_groups, color_sweep!, shifted_cells     # internals (docs/module_plan.tex)
for ha in (2.0, 2.5)
    eos = conformal_eos(default_phys_dim(); η_by_s=0.2)
    params, ps, cl, eos = setup_ic(0.05, ha, eos, (x, y) -> 1e6,
                                   (x, y) -> SVector(0.0, 0.0); L=0.6, lattice=:hex)
    N = params.N
    rngs = make_phys_rng(N, 1)
    rng = Xoshiro(2)
    dotm = zeros(SVector{2,Float64}, N)
    dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    for n in 1:30   # warm up and thermalize a bit
        stochastic_step!(ps, params, cl, dt/2, eos; rng, rngs)
        leapfrog_step!(ps, params, cl, dt, 0.0, eos, dotm)
    end

    T = Dict{String,Float64}()
    add(k, t) = (T[k] = get(T, k, 0.0) + t)
    nrep = 10
    for n in 1:nrep
        add("leapfrog (ideal SPH)", @elapsed leapfrog_step!(ps, params, cl, dt, 0.0, eos, dotm))
        add("  smooth+thermo+velocities",
            @elapsed (particle_volumes!(ps, params, cl); update_thermodynamics!(ps, eos)))
        V = [pa.s / pa.S for pa in ps]
        add("  particle energies e_a (deepcopy+solve_eos)",
            @elapsed (e = [particle_energy(pa, eos) for pa in ps]))
        add("  build_stars (comoving weights, 4x4 solve)",
            @elapsed (stars = build_stars(ps, params, cl, eos, V)))
        m = [pa.m for pa in ps]
        Sc = [particle_entropy(e[a], m[a], V[a], eos) for a in 1:N]
        groups = color_groups(cl)
        cells = shifted_cells(ps, cl, SVector(0.01, 0.02))
        add("  stress sweep",
            @elapsed color_sweep!(m, Sc, e, V, stars, groups, cells, :stress, dt/2, eos,
                                  rngs, rng))
        add("  residual sweep",
            @elapsed color_sweep!(m, Sc, e, V, stars, groups, cells, :resid, dt/2, eos,
                                  rngs, rng))
        add("full stochastic_step! (one half step)",
            @elapsed stochastic_step!(ps, params, cl, dt/2, eos; rng, rngs))
    end

    ne = 200000
    e1 = ps[1].e
    tE = @elapsed (for i in 1:ne
                       eos_from_energy(1e8, SVector(1e3*rand(), 0.0), eos)
                   end)

    @printf("\nh/a = %.1f, N = %d, %d threads, ms per call (avg of %d)\n", ha, N,
            Threads.nthreads(), nrep)
    for k in sort(collect(keys(T)); by=k -> -T[k])
        @printf("  %-48s %8.1f ms\n", k, 1000T[k]/nrep)
    end
    bonds = sum(length(s.nb)
                for s in build_stars(ps, params, cl, eos, [pa.s / pa.S for pa in ps]))
    @printf("  one eos_from_energy call: %.2f μs;  bonds per star ≈ %d\n", 1e6tE/ne,
            round(Int, bonds/N))
end

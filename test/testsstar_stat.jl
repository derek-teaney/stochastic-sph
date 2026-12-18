# testsstar_stat.jl — S2 of docs/short_star.tex: stationarity of the short star at fixed
# positions (the test of B0, test/testquads_boost.jl section 3): the spreads of E_a, m_x, m_y
# and the covariance of E_a with m_x against the product of the single-particle weights, for
# the stress move alone, the redraw alone and both, at s_a ≈ 60 and 15, at QB_V (default 0.8).
#
# Settings: QB_V, QB_SEED, QUADS_NST (steps), SR_SSTAR_R, SR_SSTAR_WEIGHT.
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testsstar_stat.jl — stationarity of the short star (S2)")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

const VB = parse(Float64, get(ENV, "QB_V", "0.8"))
const NST = parse(Int, get(ENV, "QUADS_NST", "300"))

# A lattice in the lab with the fluid at rest-frame entropy density s0 moving at v along x:
# the lab density γ s0, (E_a, m_a) drawn at the boosted β^μ of target_state.
function config(s0, v; jitter=0.0, seed=1, ηs=0.125)
    eos = conformal_eos(2; η_by_s=ηs)
    tg0 = S.target_state(s0, v, eos)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> tg0.γ * s0,
                                   (x, y) -> tg0.M0; L=45.0, lattice=:hex, phys_dim=2,
                                   jitter, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(seed + 100))
    tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
    S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(seed); nmh=40)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return params, ps, cl, eos, tg0
end

function arrays(ps, eos)
    V = [pa.V for pa in ps]
    e = [S.particle_energy(pa, eos) for pa in ps]
    m = [pa.m for pa in ps]
    Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in eachindex(ps)]
    return V, e, m, Sc
end

# ── 3. stationarity at v = 0.8 ───────────────────────────────────────────────
# On the perfect lattice the stationary state is the product of the single-particle weights
# at the β^μ of the actual totals (the moves conserve E and M): (β0, β_x) by Newton from the
# target's, the moments by particle_moments; the spreads over the particles times (N−1)/N.
println("\n── 3. stationarity at v = $VB ──")
# The moments of exp[S_vote(E, m) − β0 E + β·m] by quadrature in the coordinates whitened by
# the Hessian, x = x̄ + L z (particle_moments uses a grid along the axes, which does not
# resolve the ridge of E and m_x at v = 0.8, where their correlation is 0.99).
function moments_white(V, β0, β, eos; nq=41)
    pm = S.particle_moments(V, β0, β, eos; nq=5)
    x̄ = SVector(pm.ē, pm.m̄[1], pm.m̄[2])
    L = pm.L
    zs = range(-8.0, 8.0; length=nq)
    X = SVector{3,Float64}[]
    lw = Float64[]
    for a in zs, b in zs, c in zs
        x = x̄ + L * SVector(a, b, c)
        push!(X, x)
        push!(lw, S.vote_entropy(x[1], SVector(x[2], x[3]), V, eos) - β0 * x[1] +
                  β[1] * x[2] + β[2] * x[3])
    end
    w = exp.(lw .- maximum(filter(isfinite, lw)))
    w[.!isfinite.(w)] .= 0
    Z = sum(w)
    μ = sum(w .* X) / Z
    C = sum(w .* [(x - μ) * (x - μ)' for x in X]) / Z
    return (mean=μ, cov=C)
end

function reference(V1, Ebar, Mbar, eos, tg0)
    f(x) = (pm = moments_white(V1, x[1], SVector(x[2], 0.0), eos);
            SVector(pm.mean[1] - Ebar, pm.mean[2] - Mbar))
    x = SVector(tg0.β0, tg0.β[1])
    for _ in 1:10
        f0 = f(x)
        h1 = 1e-5 * x[1]
        J = hcat((f(x + SVector(h1, 0.0)) - f0) / h1, (f(x + SVector(0.0, h1)) - f0) / h1)
        dx = J \ f0
        x = x - dx
        norm(dx) < 1e-11 * x[1] && break
    end
    return x, moments_white(V1, x[1], SVector(x[2], 0.0), eos)
end

for (s0, slab) in ((25.0, "s_a ≈ 60"), (6.25, "s_a ≈ 15"))
    for (kind, lab) in ((:stress, "stress alone"), (:redraw, "redraw alone"), (:both, "both"))
        ENV["SR_SSTAR_MOVES"] = string(kind)
        params, ps, cl, eos, tg0 = config(s0, VB; seed=parse(Int, get(ENV, "QB_SEED", "23")))
        N = params.N
        Ebar = sum(S.particle_energy(pa, eos) for pa in ps) / N
        Mbar = sum(pa.m[1] for pa in ps) / N
        x, pm = reference(ps[1].V, Ebar, Mbar, eos, tg0)
        rngs = [Xoshiro(2000 + a) for a in 1:N]
        rng = Xoshiro(29)
        opts = StochOptions(; diss=:sstar)
        dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
        rows = Vector{Float64}[]
        acc = zeros(2)
        grd = 0.0
        for n in 1:NST
            r = stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs)
            acc .+= (isnan(r.stress) ? 0.0 : r.stress, isnan(r.resid) ? 0.0 : r.resid) ./ NST
            grd += r.gstress / NST
            n <= NST ÷ 5 && continue
            particle_volumes!(ps, params, cl)
            update_thermodynamics!(ps, eos)
            e = [S.particle_energy(pa, eos) for pa in ps]
            mx = [pa.m[1] for pa in ps]
            my = [pa.m[2] for pa in ps]
            δe = e .- mean(e)
            δx = mx .- mean(mx)
            push!(rows, [sum(abs2, δe) / N, sum(abs2, δx) / N, sum(abs2, my) / N,
                         sum(δe .* δx) / N])
        end
        C = pm.cov .* (N - 1) / N
        ex = [C[1, 1], C[2, 2], C[3, 3], C[1, 2]]
        nb = 8
        bl = length(rows) ÷ nb
        bm = [sum(rows[((b - 1) * bl + 1):(b * bl)]) / bl ./ ex for b in 1:nb]
        r = sum(bm) / nb
        se = sqrt.(sum(y -> (y .- r) .^ 2, bm) / (nb - 1) / nb)
        @printf("  %s, %-13s: var E %.4f(%.0f) var m_x %.4f(%.0f) var m_y %.4f(%.0f) cov(E,m_x) %.4f(%.0f) /exact\n",
                slab, lab, r[1], 1e4se[1], r[2], 1e4se[2], r[3], 1e4se[3], r[4], 1e4se[4])
        @printf("  %s, %-13s: acceptance stress %.3f redraw %.3f; guard per anchor %.4f\n",
                slab, lab, acc..., grd)
        # the stress move alone keeps every E_a: the spreads of E stay those of the start draw
        fixedE = kind === :stress
        tol = fixedE ? 3 .* sqrt.(se .^ 2 .+ 2 / N) : 3 .* se .+ 0.01
        check("stationary at v = $VB ($slab, $lab)", all(abs.(r .- 1) .< tol),
              @sprintf("%.4f %.4f %.4f %.4f", r...))
    end
end

println()
@printf("%d passed, %d failed\n", npass, nfail)
nfail == 0 || exit(1)

# eres_sweep.jl — stage E2 of docs/energy_residual.tex: the stochastic energy sweep alone
# (stochastic.jl, eres_sweep!) on a perfect lattice, positions and momenta fixed, at the
# tree level.  The energies start from the single-particle weight e^{S(E) − ln T(E) − β̄E}
# (the vote entropy) and should stay there.
#
# Run:  julia -t auto --project=nersc examples/eres_sweep.jl
#   → eres_sweep_<case>.txt in SR_OUTDIR (default pwd): one row per sweep,
#     sweep, var E_a / var_weight, acceptance, max flux ratio, |ΔΣE/ΣE|
#   and eres_sweep_weight_<case>.txt: E, the weight, and the histogram of E_a over the
#     particles and the last half of the sweeps.
# Cases: rest at h_e/h = 1 and 0.5, moving (v ≈ 0.58) at h_e/h = 0.5; γ_E Δt = 0.1, and at
# rest, h_e/h = 0.5 also γ_E Δt = 0.03 and 0.3.
using StaticArrays, LinearAlgebra, Random, Printf
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
const S = StochSPH

const OUT = abspath(get(ENV, "SR_OUTDIR", pwd()))
const NSW = parse(Int, get(ENV, "ERES_NSW", "2000"))

function sweep_case(Mx, heh, γdt, name; seed=11)
    eos = conformal_eos(2; η_by_s=0.5)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> 25.0,
                                   (x, y) -> SVector(Mx, 0.0); L=45.0, lattice=:hex,
                                   phys_dim=2, jitter=0.0)
    N = params.N
    fz = S.stochastic_frozen(ps, params, cl, eos)
    V, e, stars = fz.V, copy(fz.e), fz.stars
    m = [pa.m for pa in ps]
    geo = S.eres_geometry(stars, V, params, heh * params.h)
    groups = S.color_groups(cl)
    ct2 = S.eres_curvature(e[1], m[1], V[1], eos)
    γE = 1.0
    dt = γdt / γE
    rng = Xoshiro(seed)
    rngs = [Xoshiro(1000seed + a) for a in 1:N]

    # the weight, its mean at Ē
    Ē = sum(e) / N
    Es = collect(range(Ē - 12sqrt(ct2), Ē + 12sqrt(ct2); length=4001))
    lw = [S.vote_entropy(E, m[1], V[1], eos) for E in Es]
    function moments(β)
        l = lw .- β .* Es
        w = exp.(l .- maximum(l))
        μ = sum(w .* Es) / sum(w)
        return μ, sum(w .* (Es .- μ) .^ 2) / sum(w), w
    end
    β = 1 / S.eres_T(Ē, m[1], V[1], eos)
    for _ in 1:50
        μ, v, _ = moments(β)
        β += (μ - Ē) / v
    end
    _, vth, wq = moments(β)
    vth *= (N - 1) / N

    # the start drawn from the weight
    cdf = cumsum(wq) ./ sum(wq)
    for a in 1:N
        e[a] = Es[min(searchsortedfirst(cdf, rand(rng)), length(Es))]
    end
    e .+= Ē - sum(e) / N
    Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in 1:N]
    E0 = sum(e)

    # sweeps; the histogram over the last half
    edges = range(Ē - 5sqrt(vth), Ē + 5sqrt(vth); length=61)
    hist = zeros(60)
    open(joinpath(OUT, "eres_sweep_$name.txt"), "w") do io
        @printf(io, "# %s: N = %d, |v| = %.4f, E_a = %.6g, C T^2 = %.6g, var_weight = %.6g, h_e/h = %.2f, gamma_E dt = %.3f, star %.2f\n",
                name, N, norm(ps[1].v), Ē, ct2, vth, heh, γdt,
                sum(length(g.b) for g in geo) / N)
        @printf(io, "%.6e 0 NaN 0 0\n", sum(abs2, e .- Ē) / N / vth)
        for n in 1:NSW
            u = SVector(rand(rng) * cl.cell_size[1], rand(rng) * cl.cell_size[2])
            cells = S.shifted_cells(ps, cl, u)
            out = S.eres_sweep!(e, Sc, m, V, geo, groups, cells, dt, γE, eos, rngs, rng)
            v = sum(abs2, e .- Ē) / N / vth
            @printf(io, "%d %.6e %.6f %.3e %.3e\n", n, v, out[1] / N, out[6],
                    abs(sum(e) - E0) / E0)
            if n > NSW ÷ 2
                for x in e
                    i = searchsortedlast(edges, x)
                    1 <= i <= 60 && (hist[i] += 1)
                end
            end
        end
    end
    open(joinpath(OUT, "eres_sweep_weight_$name.txt"), "w") do io
        Δ = step(edges)
        tot = sum(hist)
        wn = wq ./ (sum(wq) * (Es[2] - Es[1]))
        @printf(io, "# bin centre, histogram density (last %d sweeps), weight density at the centre\n",
                NSW ÷ 2)
        for i in 1:60
            c = edges[i] + Δ / 2
            j = clamp(searchsortedfirst(Es, c), 1, length(Es))
            @printf(io, "%.8e %.6e %.6e\n", c, hist[i] / (tot * Δ), wn[j])
        end
    end
    println("done ", name)
end

sweep_case(0.0, 1.0, 0.1, "rest_he1.0")
sweep_case(0.0, 0.5, 0.1, "rest_he0.5")
sweep_case(80.0, 0.5, 0.1, "move_he0.5")
sweep_case(0.0, 0.5, 0.03, "rest_he0.5_g0.03")
sweep_case(0.0, 0.5, 0.3, "rest_he0.5_g0.3")

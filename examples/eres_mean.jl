# eres_mean.jl — stage E3 of docs/energy_residual.tex, the mean of the stochastic move
# (stochastic.jl, eres_move!) on single stars, against
#   (i)   the deterministic step of E1:            Δt C β⁰,        β⁰ = 1/T
#   (ii)  the drift of the vote entropy:           Δt C β_v,       β_v = ∂(S − ln T)/∂E
#   (iii) with the drift of the coefficients:      Δt [C β_v + (d ln C_aT_a²/dE_a) C_{·,a}]
# C the covariance of the move over 2Δt on the variables (E_a, E_b…) of the star: for the
# members the conditional covariance K − K X R⁻¹ Xᵀ K, the centre minus their sum.
# (iii) is the small-Δt mean of a Metropolis–Hastings move with a covariance that depends on E_a
# only through the factor C_aT_a².
#
# Tree level, perfect lattice at rest, s_a = 60, energies drawn from the single-particle
# weight (as eres_sweep.jl); h_e/h = 0.5.  Each star is moved ERES_NDRAW times from the same
# state (the state restored after each draw).
#
# Run:  julia -t auto --project=nersc examples/eres_mean.jl
#   → eres_mean_g<γΔt>.txt (SR_OUTDIR): per variable of each star: star, centre?, measured mean,
#     its standard error, (i), (ii), (iii), all over Δt; and the acceptance per star.
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
const S = StochSPH

const OUT = abspath(get(ENV, "SR_OUTDIR", pwd()))
const NDRAW = parse(Int, get(ENV, "ERES_NDRAW", "200000"))
const NSTAR = parse(Int, get(ENV, "ERES_NSTAR", "16"))

eos = conformal_eos(2; η_by_s=0.5)
params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> 25.0, (x, y) -> SVector(0.0, 0.0);
                               L=45.0, lattice=:hex, phys_dim=2, jitter=0.0)
N = params.N
fz = S.stochastic_frozen(ps, params, cl, eos)
V, e0, stars = fz.V, copy(fz.e), fz.stars
m = [pa.m for pa in ps]
const HEH = parse(Float64, get(ENV, "ERES_HEH", "0.5"))
# SR_ERES_KAPPA's choice: state (the centre's C T², prediction (iii)) or star (the star's mean
# state, unchanged by the move: no Hastings factor and no drift of the coefficients, so (iii) = (ii))
const KMODE = Symbol(get(ENV, "ERES_KAPPA", "state"))
geo = S.eres_geometry(stars, V, params, HEH * params.h)
ct2_0 = S.eres_curvature(e0[1], m[1], V[1], eos)

# energies from the single-particle weight (eres_sweep.jl)
rng = Xoshiro(5)
Ē = sum(e0) / N
Es = collect(range(Ē - 12sqrt(ct2_0), Ē + 12sqrt(ct2_0); length=4001))
lw = [S.vote_entropy(E, m[1], V[1], eos) for E in Es]
β̄ = 1 / S.eres_T(Ē, m[1], V[1], eos)
w = exp.(lw .- β̄ .* Es .- maximum(lw .- β̄ .* Es))
cdf = cumsum(w) ./ sum(w)
e0 = [Es[min(searchsortedfirst(cdf, rand(rng)), length(Es))] for _ in 1:N]
Sc0 = [S.vote_entropy(e0[a], m[a], V[a], eos) for a in 1:N]

dS(E, a) = (S.vote_entropy(E * (1 + 1e-6), m[a], V[a], eos) -
            S.vote_entropy(E * (1 - 1e-6), m[a], V[a], eos)) / (2e-6 * E)

function star_case(a, γE, dt)
    g = geo[a]
    n = length(g.b)
    idx = [a; g.b]
    ct2 = KMODE === :star ? S.eres_star_curvature(e0, m, V, a, g, eos) :
          S.eres_curvature(e0[a], m[a], V[a], eos)
    dct2 = KMODE === :star ? 0.0 : (S.eres_curvature(e0[a] * (1 + 1e-4), m[a], V[a], eos) -
            S.eres_curvature(e0[a] * (1 - 1e-4), m[a], V[a], eos)) / (2e-4 * e0[a])

    # C on (E_a, E_b…)
    κ = γE * ct2 .* g.w
    X = reduce(vcat, [r' for r in g.r])
    K = Diagonal(κ)
    P = K - K * X * ((X' * K * X) \ (X' * K))
    C = zeros(n + 1, n + 1)
    C[2:end, 2:end] = P
    C[1, 2:end] = -vec(sum(P; dims=1))
    C[2:end, 1] = -vec(sum(P; dims=2))
    C[1, 1] = sum(P)

    β0 = [1 / S.eres_T(e0[c], m[c], V[c], eos) for c in idx]
    βv = [dS(e0[c], c) for c in idx]
    p1 = C * β0
    p2 = C * βv
    p3 = p2 .+ (dct2 / ct2) .* C[:, 1]

    # the draws, from the same state each time
    e = copy(e0)
    Sc = copy(Sc0)
    sum1 = zeros(n + 1)
    sum2 = zeros(n + 1)
    nacc = 0
    𝓔 = zeros(n)
    Snew = zeros(n)
    r = Xoshiro(1000 + a)
    for _ in 1:NDRAW
        ok, _, _, _ = S.eres_move!(e, Sc, m, V, a, g, dt, γE, eos, r, 𝓔, Snew;
                                   ekappa=KMODE)
        for (j, c) in enumerate(idx)
            d = e[c] - e0[c]
            sum1[j] += d
            sum2[j] += d^2
            e[c] = e0[c]
            Sc[c] = Sc0[c]
        end
        nacc += ok
    end
    μ = sum1 ./ NDRAW
    se = sqrt.(max.(sum2 ./ NDRAW .- μ .^ 2, 0) ./ NDRAW)
    return idx, μ ./ dt, se ./ dt, p1, p2, p3, nacc / NDRAW
end

const GDTS = parse.(Float64, split(get(ENV, "ERES_GDTS", "0.003,0.01,0.03,0.1,0.3"), ","))

for γdt in GDTS
    γE = 1.0
    dt = γdt
    centres = round.(Int, range(1, N; length=NSTAR))
    res = Vector{Any}(undef, NSTAR)
    Threads.@threads for i in 1:NSTAR
        res[i] = star_case(centres[i], γE, dt)
    end
    open(joinpath(OUT, @sprintf("eres_mean_%s_he%.2f_g%.3f.txt", KMODE, HEH, γdt)), "w") do io
        @printf(io, "# gamma_E dt = %.3f, h_e/h = %.2f, %d draws per star; star, is_centre, mean/dt, se/dt, (i), (ii), (iii), acceptance\n",
                γdt, HEH, NDRAW)
        for i in 1:NSTAR
            idx, μ, se, p1, p2, p3, A = res[i]
            for j in eachindex(idx)
                @printf(io, "%d %d %.8e %.4e %.8e %.8e %.8e %.4f\n", centres[i], j == 1, μ[j],
                        se[j], p1[j], p2[j], p3[j], A)
            end
        end
    end
    println("done γΔt = ", γdt)
end

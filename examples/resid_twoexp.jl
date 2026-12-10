# resid_twoexp.jl — does the shear correlator at N ≥ 4 have two time scales?
#
# For each set (as resid_firstlook.jl) and k_1..k_3 (along x and y averaged), the shear
# projection y(τ) = c(τ)/c(0) is fitted with
#     y = A e^{−Γ_f τ} + (1 − A) e^{−Γ_s τ}
# (least squares on τ ≤ τ_max, where the mean y first falls below YCUT; jackknife over the
# runs).  Γ_s/q² is the slow (hydrodynamic) viscosity, compared with the input ν0;
# Γ_f the fast rate, 1 − A the weight of the slow part.
#
# Run (login node): julia --project=. examples/resid_twoexp.jl ROOT
#   RF_SETS as resid_firstlook.jl; RT_YCUT (default 0.05).
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using StaticArrays, Printf, LinearAlgebra, TOML, HDF5, Statistics
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "RF_SETS", "rs_n1,rsA_n4,rsA_n16"), ","))
const YCUT = parse(Float64, get(ENV, "RT_YCUT", "0.05"))
const GF = exp.(range(log(0.05), log(50.0); length=161))   # the grid of Γ_f

# the best (A, Γ_f, Γ_s) for y(τ) on the grid of Γ_f and Γ_s ≤ Γ_f, A linear
function fit2(τ, y)
    best = (Inf, NaN, NaN, NaN)
    for gf in GF, gs in GF
        gs < gf || continue
        ef = exp.(-gf .* τ)
        es = exp.(-gs .* τ)
        d = ef .- es
        A = clamp(sum(d .* (y .- es)) / sum(abs2, d), 0.0, 1.0)
        r = sum(abs2, A .* ef .+ (1 - A) .* es .- y)
        r < best[1] && (best = (r, A, gf, gs))
    end
    return best
end
fit1(τ, y) = (g = -sum(τ .* log.(max.(y, 1e-12))) / sum(abs2, τ); g)

jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))

for set in SETS
    r = load_set(set, [set], 0.0, "k", ROOT; strict=false)
    @printf("\n%s  (%d runs)\n", set, length(r.C[(:par, 1)].Cs))
    for j in 1:3
        out = Dict{Symbol,Any}()
        ys = Vector{Vector{Float64}}[]
        local τ, q, νin
        for dir in (:par, :perp)
            c = r.C[(dir, j)]
            kv = SVector{2}(c.k)
            m = bath_modes(r.Trel, 0.0, r.etas, kv)
            a = mode_index(m, :shear)
            B = m.beta
            X(C) = real.([transpose(B[:, a]) * C[:, :, i] * conj(B[:, a]) for i in axes(C, 3)])
            push!(ys, [(x = X(C); x ./ x[1]) for C in c.Cs])
            τ = c.τ
            q = norm(kv)
            νin = -imag(m.omega[a]) / q^2
        end
        n = length(ys[1])
        Y = [(ys[1][i] .+ ys[2][i]) ./ 2 for i in 1:n]
        ym = mean(Y)
        iend = findfirst(<(YCUT), ym)
        it = 2:(iend === nothing ? length(ym) : iend)
        f = fit2(τ[it], ym[it])
        jk = [fit2(τ[it], (sum(Y) .- Y[i])[it] ./ (n - 1)) for i in 1:n]
        e(k) = jerr([x[k] for x in jk])
        @printf("  qh-index %d: A=%.2f(%.0f)  Γf/q²=%.2f(%.0f) ν0   Γs/q²=%.2f(%.0f) ν0   Γf/Γs=%.1f  rms=%.1e  (τ ≤ %.1f)\n",
                j, f[2], 100e(2), f[3] / q^2 / νin, 100e(3) / q^2 / νin, f[4] / q^2 / νin,
                100e(4) / q^2 / νin, f[3] / f[4], sqrt(f[1] / length(it)), τ[it[end]])
    end
end

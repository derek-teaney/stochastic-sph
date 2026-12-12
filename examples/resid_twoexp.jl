# resid_twoexp.jl — does the shear correlator at N ≥ 4 have two time scales?
#
# For each set (as resid_firstlook.jl) and k_1..k_3 (along x and y averaged), the shear
# projection y(τ) = c(τ)/c(0) is fitted with
#     y = A e^{−Γ_f τ} + (1 − A) e^{−Γ_s τ}
# (least squares on τ ≤ τ_max, where the mean y first falls below YCUT; jackknife over the
# runs).  Γ_s/q² is the slow (hydrodynamic) viscosity, compared with the input ν0;
# Γ_f the fast rate, 1 − A the weight of the slow part.
#
# The figure resid_shear_log.png: ln y against τ at k_1..k_3 (one panel each), the sets in
# colours with the jackknife band, the one-exponential fit on the same window (dashed), the
# input e^{−ν0 q² τ} (black dotted) and, with RT_HELF=set:ν_bare/ν0,..., e^{−ν_bare q² τ} (dash-dot;
# ν_bare = the running viscosity at about 5 t_mic).
# Units (owner, 2026-12): τ in t_mic = h√s_a, viscosities also in ν_mic = h/√s_a, per set (s_a
# from the run's .toml); the x axis is τ/t_mic of each set.
#
# Run (login node): julia --project=. examples/resid_twoexp.jl ROOT
#   RF_SETS as resid_firstlook.jl; RT_YCUT (default 0.05); RT_LABEL=set:label;... (sets split on ";")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using StaticArrays, Printf, LinearAlgebra, TOML, HDF5, Statistics
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "RF_SETS", "rs_n1,rsA_n4,rsA_n16"), ","))
const YCUT = parse(Float64, get(ENV, "RT_YCUT", "0.05"))
const HELF = Dict(String(split(p, ":")[1]) => parse(Float64, split(p, ":")[2])
                 for p in split(get(ENV, "RT_HELF", ""), ",") if !isempty(p))
const LABEL = Dict(String(split(p, ":"; limit=2)[1]) => String(split(p, ":"; limit=2)[2])
                   for p in split(get(ENV, "RT_LABEL", ""), ";") if !isempty(p))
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
# log y = log A - Γ τ with a free amplitude A, on the points with y < YLATE (past the first fall)
const YLATE = parse(Float64, get(ENV, "RT_YLATE", "0.7"))
function fitA(τ, y)
    i = findall(<(YLATE), y)
    length(i) < 3 && return (NaN, NaN)
    t = τ[i]; l = log.(max.(y[i], 1e-12))
    tm = mean(t); lm = mean(l)
    g = -sum((t .- tm) .* (l .- lm)) / sum(abs2, t .- tm)
    return (exp(lm + g * tm), g)
end

jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))

PL = Dict()
for set in SETS
    r = load_set(set, [set], 0.0, "k", ROOT; strict=false)
    f5 = first(filter(endswith(".h5"), readdir(joinpath(ROOT, set); join=true)))
    sa = TOML.parsefile(replace(f5, r"\.h5$" => ".toml"))["numbers"]["derived"]["s_a"]
    tmic = r.h * sqrt(sa)
    numic = r.h / sqrt(sa)
    @printf("\n%s  (%d runs)  s_a = %.2f  h = %.4g  t_mic = %.4g  nu_mic = %.4g  nu0 = %.4g = %.3f nu_mic\n",
            set, length(r.C[(:par, 1)].Cs), sa, r.h, tmic, numic, r.etas / r.Trel, r.etas / r.Trel / numic)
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
        ey = sqrt.((n - 1) / n .* sum(abs2.(y .- mean(Y)) for y in [(sum(Y) .- Y[i]) ./ (n - 1) for i in 1:n]))
        g1 = fit1(τ[it], ym[it])
        g1s = [fit1(τ[it], max.((sum(Y) .- Y[i])[it] ./ (n - 1), 1e-12)) for i in 1:n]
        @printf("  qh=%.2f: one exponential Γ/q² = %.2f(%.0f) ν0 = %.3f(%.0f) ν_mic  (to y = %.2f)\n", q * r.h,
                g1 / q^2 / νin, 100 * jerr(g1s) / q^2 / νin, g1 / q^2 / numic, 1000 * jerr(g1s) / q^2 / numic, ym[it[end]])
        # the local rate -dln y/dτ over successive bands of y, in units of ν0 q² (RT_BANDS=1)
        if get(ENV, "RT_BANDS", "0") == "1"
            bands = [(1.0, 0.8), (0.8, 0.6), (0.6, 0.4), (0.4, 0.25), (0.25, 0.12), (0.12, 0.05)]
            rate(y) = [(i = findall(x -> lo <= x < hi, y[it]); length(i) < 3 ? NaN :
                        -sum((τ[it][i] .- mean(τ[it][i])) .* (log.(max.(y[it][i], 1e-12)) .- mean(log.(max.(y[it][i], 1e-12))))) /
                        sum(abs2, τ[it][i] .- mean(τ[it][i])) / q^2 / νin) for (hi, lo) in bands]
            rm = rate(ym)
            rj = [rate((sum(Y) .- Y[i]) ./ (n - 1)) for i in 1:n]
            @printf("          local rate in bands of y (1-.8,.8-.6,.6-.4,.4-.25,.25-.12,.12-.05):")
            for b in eachindex(bands)
                @printf(" %.2f(%.0f)", rm[b], 100 * jerr([r[b] for r in rj]))
            end
            println()
        end
        fa = fitA(τ[it], ym[it])
        fas = [fitA(τ[it], max.((sum(Y) .- Y[i])[it] ./ (n - 1), 1e-12)) for i in 1:n]
        @printf("          free amplitude (y < %.2f): A = %.3f(%.0f)  Γ/q² = %.2f(%.0f) ν0 = %.3f(%.0f) ν_mic\n", YLATE,
                fa[1], 1000 * jerr(first.(fas)), fa[2] / q^2 / νin, 100 * jerr(last.(fas)) / q^2 / νin,
                fa[2] / q^2 / numic, 1000 * jerr(last.(fas)) / q^2 / numic)
        PL[(set, j)] = (; τ, ym, ey, q, νin, h=r.h, tmic, Γ1=fit1(τ[it], ym[it]), τmax=τ[it[end]])
        jk = [fit2(τ[it], (sum(Y) .- Y[i])[it] ./ (n - 1)) for i in 1:n]
        e(k) = jerr([x[k] for x in jk])
        @printf("  qh-index %d: A=%.2f(%.0f)  Γf/q²=%.2f(%.0f) ν0 = %.3f(%.0f) ν_mic   Γs/q²=%.2f(%.0f) ν0 = %.3f(%.0f) ν_mic   Γf/Γs=%.1f  rms=%.1e  (τ ≤ %.1f = %.2f t_mic)\n",
                j, f[2], 100e(2), f[3] / q^2 / νin, 100e(3) / q^2 / νin, f[3] / q^2 / numic, 1000e(3) / q^2 / numic,
                f[4] / q^2 / νin, 100e(4) / q^2 / νin, f[4] / q^2 / numic, 1000e(4) / q^2 / numic,
                f[3] / f[4], sqrt(f[1] / length(it)), τ[it[end]], τ[it[end]] / tmic)
    end
end

include(joinpath(@__DIR__, "plotsetup.jl"))
cols = ["C0", "C1", "C3", "C2", "C4", "C5", "C6", "C7"]
fig, axs = subplots(1, 3; figsize=(13, 3.8))
for j in 1:3
    ax = axs[j]
    for (i, set) in enumerate(SETS)
        p = PL[(set, j)]
        k = findfirst(>(min(3 * p.τmax, p.τ[end])), p.τ)
        r = 1:(k === nothing ? length(p.τ) : k)
        lab = get(LABEL, set, set)
        u = p.tmic
        ax.fill_between(p.τ[r] ./ u, max.(p.ym[r] .- p.ey[r], 1e-3), max.(p.ym[r] .+ p.ey[r], 1e-3);
                        color=cols[i], alpha=0.25, lw=0)
        ax.plot(p.τ[r] ./ u, max.(p.ym[r], 1e-3); color=cols[i], label=(j == 1 ? lab : nothing))
        tf = range(0, p.τmax; length=50)
        ax.plot(tf ./ u, exp.(-p.Γ1 .* tf); color=cols[i], ls="--", lw=1.2)
        if haskey(HELF, set)
            ax.plot(tf ./ u, exp.(-HELF[set] * p.νin * p.q^2 .* tf); color=cols[i], ls="-.", lw=1.0)
        end
    end
    # the input rate in t_mic units, once per distinct value (sets with another s_a or h differ)
    xmax = maximum(1.5 * PL[(s, j)].τmax / PL[(s, j)].tmic for s in SETS)
    rin = unique(round.([PL[(s, j)].νin * PL[(s, j)].q^2 * PL[(s, j)].tmic for s in SETS]; sigdigits=4))
    for (ir, g) in enumerate(rin)
        xf = range(0, xmax; length=50)
        # with several values, name each by the first set's label up to its first comma (e.g. h/a)
        s1 = first(s for s in SETS if round(PL[(s, j)].νin * PL[(s, j)].q^2 * PL[(s, j)].tmic; sigdigits=4) == g)
        ax.plot(xf, exp.(-g .* xf); color=(ir == 1 ? "k" : "0.5"), ls=":", lw=(ir == 1 ? 1.2 : 1.8),
                label=(j > 1 ? nothing : (length(rin) == 1 ? "input \$e^{-\\nu_0q^2\\tau}\$" :
                       "input \$e^{-\\nu_0q^2\\tau}\$, " * split(get(LABEL, s1, s1), ",")[1])))
    end
    p = PL[(SETS[1], j)]
    ax.axhline(YCUT; color="0.6", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.1)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("\$\\tau/t_{\\rm mic}\$")
    ax.set_title(@sprintf("shear, \$qh=%.2f\$", p.q * p.h))
end
axs[1].set_ylabel("shear projection \$c(\\tau)/c(0)\$")
axs[1].plot([], []; color="0.3", ls="--", label="one-exponential fit")
isempty(HELF) || axs[1].plot([], []; color="0.3", ls="-.", label="\$e^{-\\nu_{\\rm bare}q^2\\tau}\$")
fig.legend(; loc="center left", bbox_to_anchor=(1.0, 0.5))
tight_layout()
out = figpath("resid_shear_log.png")
savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)

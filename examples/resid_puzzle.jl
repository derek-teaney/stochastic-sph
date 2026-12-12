# resid_puzzle.jl — the checks of the set D mode puzzle on stored runs (docs/vacf_plan.tex,
# sec:puzzle, items 1 and 2).
#
# For each set:
#   1. the shear projection c(τ)/c(0) at k_1 (and k_2), along x and y averaged, on a linear
#      scale to the longest lag, with its jackknife band: does it cross zero or oscillate?
#   2. the Helfand moment η_H(τ)/η_0 of G^xy and G^yx (rows 10, 11 of HG) to lags of 0.6 of
#      the kept record, and the Green–Kubo running integral of the stress
#      autocorrelation, J = the increment of G per record:
#          η_GK(τ)/η_0 = [C_J(0)/2 + Σ_{l=1}^{τ/Δt} C_J(l)] / (Δt A T_rel η_0),
#      which is the same quantity as η_H at long τ.  No mean is removed: at rest it is zero,
#      and removing it per run biases both curves low by about (τ/T) η.
#
# Prints both at a set of lags with errors over the runs; writes resid_puzzle.png
# (SR_FIGDIR): (a) c(τ)/c(0) at k_1, linear; (b) η_H and η_GK against τ, log τ.
#
# Run (login node): julia --project=. examples/resid_puzzle.jl ROOT
#   RF_SETS=set,...; RT_LABEL=set:label;...; RP_TAUMAX (default 50) for η_GK
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using StaticArrays, Printf, LinearAlgebra, TOML, HDF5, Statistics
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "RF_SETS", "rsD_n1,rsD_n1_f9,rsD_n4_f1,rsD_n4_f9"), ","))
const LABEL = Dict(String(split(p, ":")[1]) => String(split(p, ":")[2])
                   for p in split(get(ENV, "RT_LABEL", ""), ";") if !isempty(p))
const TAUGK = parse(Float64, get(ENV, "RP_TAUMAX", "50"))
# the viscosity read by the shear modes, set:qh:Γ/(ν0q²),...: drawn as stars at τ = 1/Γ
const MODES = [(String(x[1]), parse(Float64, x[2]), parse(Float64, x[3]))
               for x in (split(p, ":") for p in split(get(ENV, "RP_MODES", ""), ",") if !isempty(p))]
const HLAGS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2560, 3072, 3584]   # in records

jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))
# no mean is removed (it is zero at rest): removing it biases both curves low by about τ/T
incvar(g, L) = mean(abs2, g[(L + 1):end] .- g[1:(end - L)])

# per run: η_H at HLAGS and the running Green–Kubo integral, both over η_0
function stress_curves(f)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        L = a("L")
        A = L[1] * L[2]
        η0 = a("etas") * a("w") / a("Trel")
        norm0 = A * a("Trel") * η0
        t = read(g["t"])
        drec = t[2] - t[1]
        HG = read(g["HG"])
        HG = HG[:, (size(HG, 2) ÷ 10):end]

        # the Helfand moment, xy and yx averaged
        nk = size(HG, 2)
        lags = filter(l -> l < 0.6 * nk, HLAGS)
        ηH = [(incvar(HG[10, :], l) + incvar(HG[11, :], l)) / 2 / (2 * l * drec * norm0)
              for l in lags]

        # the stress autocorrelation and its running integral
        nl = min(round(Int, TAUGK / drec), nk ÷ 2)
        CJ = zeros(nl + 1)
        for row in (10, 11)
            J = diff(HG[row, :])
            n = length(J)
            for l in 0:nl
                s = 0.0
                @inbounds for i in 1:(n - l)
                    s += J[i+l] * J[i]
                end
                CJ[l+1] += s / (n - l) / 2
            end
        end
        GK = (cumsum(CJ) .- CJ[1] / 2) ./ (drec * norm0)
        return (; τH=lags .* drec, ηH, τGK=collect(0:nl) .* drec, GK, CJ=CJ ./ (drec * norm0))
    end
end

# the shear projection per run at k index j, along x and y averaged, normalized per run
function shear_runs(r, j)
    ys = Vector{Vector{Float64}}[]
    local τ, q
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
    end
    n = length(ys[1])
    Y = [(ys[1][i] .+ ys[2][i]) ./ 2 for i in 1:n]
    jk = [(sum(Y) .- Y[i]) ./ (n - 1) for i in 1:n]
    ey = sqrt.((n - 1) / n .* sum(abs2.(y .- mean(jk)) for y in jk))
    return (; τ, ym=mean(Y), ey, qh=q * r.h)
end

PL = Dict()
for set in SETS
    fs = filter(endswith(".h5"), readdir(joinpath(ROOT, set); join=true))
    R = [stress_curves(f) for f in fs]
    nH = minimum(length(x.ηH) for x in R)
    nG = minimum(length(x.GK) for x in R)
    τH = R[1].τH[1:nH]
    τG = R[1].τGK[1:nG]
    mH = [mean(x.ηH[i] for x in R) for i in 1:nH]
    eH = [std([x.ηH[i] for x in R]) / sqrt(length(R)) for i in 1:nH]
    mG = [mean(x.GK[i] for x in R) for i in 1:nG]
    eG = [std([x.GK[i] for x in R]) / sqrt(length(R)) for i in 1:nG]

    @printf("\n%s  (%d runs)\n", set, length(R))
    @printf("  η_H/η0:  %s\n", join([@sprintf("τ=%.1f %.2f(%.0f)", τH[i], mH[i], 100eH[i]) for i in 1:nH], "  "))
    show = [0.5, 1, 2, 4, 8, 16, 25, 35, 50]
    idx = [findfirst(>=(s), τG) for s in show]
    @printf("  η_GK/η0: %s\n", join([@sprintf("τ=%.1f %.2f(%.0f)", τG[i], mG[i], 100eG[i])
                                       for i in idx if i !== nothing], "  "))

    r = load_set(set, [set], 0.0, "k", ROOT; strict=false)
    s1 = shear_runs(r, 1)
    s2 = shear_runs(r, 2)
    for s in (s1, s2)
        iz = findfirst(<(0), s.ym)
        imin = argmin(s.ym)
        @printf("  shear qh=%.2f: first crossing of 0 at τ = %s; min %.3f(%.0f) at τ = %.1f; τ_max = %.1f\n", s.qh,
                iz === nothing ? "none" : @sprintf("%.1f", s.τ[iz]), s.ym[imin], 1000 * s.ey[imin], s.τ[imin], s.τ[end])
    end
    ν0 = h5open(fs[1]) do g
        read(attributes(g)["etas"]) / read(attributes(g)["Trel"])
    end
    sa = TOML.parsefile(replace(fs[1], r"\.h5$" => ".toml"))["numbers"]["derived"]["s_a"]
    tmic = r.h * sqrt(sa)
    numic = r.h / sqrt(sa)
    show2 = [0.5, 1, 2, 4, 8, 16, 32, 64, 128]
    idx2 = [findfirst(>=(x * tmic), τG) for x in show2]
    @printf("  nu_GK/nu_mic at tau/t_mic: %s\n", join([@sprintf("%g: %.3f(%.0f)", show2[j], mG[i] * ν0 / numic,
                                                       1000 * eG[i] * ν0 / numic) for (j, i) in enumerate(idx2) if i !== nothing], "  "))
    PL[set] = (; τH, mH, eH, τG, mG, eG, s1, s2, ν0, h=r.h, tmic, numic)
end

include(joinpath(@__DIR__, "plotsetup.jl"))
cols = ["C0", "C1", "C2", "C3", "C4", "C5"]
fig, axs = subplots(1, 3; figsize=(14, 3.9))
for (i, set) in enumerate(SETS)
    p = PL[set]
    lab = get(LABEL, set, set)
    for (k, s) in enumerate((p.s1, p.s2))
        ax = axs[k]
        ax.fill_between(s.τ ./ p.tmic, s.ym .- s.ey, s.ym .+ s.ey; color=cols[i], alpha=0.25, lw=0)
        ax.plot(s.τ ./ p.tmic, s.ym; color=cols[i], label="\$$lab\$")
        ax.set_title(@sprintf("shear, \$qh=%.2f\$", s.qh))
    end
    ax = axs[3]
    k = findall(>(0.02), p.τG)
    u = p.ν0 / p.numic
    ax.fill_between(p.τG[k] ./ p.tmic, (p.mG[k] .- p.eG[k]) .* u, (p.mG[k] .+ p.eG[k]) .* u; color=cols[i], alpha=0.2, lw=0)
    ax.plot(p.τG[k] ./ p.tmic, p.mG[k] .* u; color=cols[i])
    for (ms, qh, v) in MODES
        ms == set || continue
        τm = 1 / (v * p.ν0 * (qh / p.h)^2)
        ax.plot(τm / p.tmic, v * u; marker="*", ms=12, color=cols[i], mec="k", mew=0.6, ls="none")
    end
end
for ax in axs[1:2]
    ax.axhline(0; color="0.5", lw=0.8)
    ax.set_xlabel("\$\\tau/t_{\\rm mic}\$")
    ax.set_ylabel("shear projection \$c(\\tau)/c(0)\$")
end
axs[3].plot([], []; color="k", label="Green–Kubo running sum of the stress autocorrelation")
for (i, set) in enumerate(SETS)
    axs[3].axhline(PL[set].ν0 / PL[set].numic; color=cols[i], ls=":", lw=1)
end
axs[3].plot([], []; color="k", ls=":", lw=1, label="\$\\nu_0\$ (per set)")
isempty(MODES) || axs[3].plot([], []; marker="*", ms=12, color="w", mec="k", ls="none",
                              label="shear mode \$\\Gamma/q^2\$ at \$\\tau=1/\\Gamma\$")
axs[3].set_xscale("log")
axs[3].set_xlabel("\$\\tau/t_{\\rm mic}\$")
axs[3].set_ylabel("\$\\nu(\\tau)\\;[\\nu_{\\rm mic}]\$")
axs[3].set_title("the running viscosity at \$q=0\$")
h1, l1 = axs[1].get_legend_handles_labels()
h3, l3 = axs[3].get_legend_handles_labels()
fig.legend(vcat(h1, h3), vcat(l1, l3); loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=false)
fig.tight_layout()
out = figpath("resid_puzzle.png")
savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)

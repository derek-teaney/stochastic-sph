# eres_mean_plots.jl — stage E3 of docs/energy_residual.tex: the mean of the energy move on single
# stars (examples/eres_mean.jl) against its small-step prediction, for κ at the centre's state
# (SR_ERES_KAPPA = state) and at the star's mean state (star), at h_e = h/2 and h.
#
# Files: columns star, is_centre, mean/Δt, s.e./Δt, (i), (ii), (iii), acceptance; the prediction
# is (iii) (for star, (iii) = (ii): no drift of the coefficients).
#
# Run: SR_FIGDIR=<dir> julia --project=. examples/eres_mean_plots.jl   (data in $SCRATCH/sph/eres)
using Printf, Statistics, DelimitedFiles
include(joinpath(@__DIR__, "plotsetup.jl"))

const E = joinpath(ENV["SCRATCH"], "sph", "eres")
const G = (0.003, 0.01, 0.03, 0.1, 0.3)
const CASES = [("state, h_e = h/2", g -> joinpath(E, "e3mean", @sprintf("eres_mean_g%.3f.txt", g)), "C0", "--"),
               ("state, h_e = h", g -> joinpath(E, "e3mean_he1", @sprintf("eres_mean_he1.00_g%.3f.txt", g)), "C3", "--"),
               ("star, h_e = h/2", g -> joinpath(E, "e3mean_star", @sprintf("eres_mean_star_he0.50_g%.3f.txt", g)), "C0", "-"),
               ("star, h_e = h", g -> joinpath(E, "e3mean_star", @sprintf("eres_mean_star_he1.00_g%.3f.txt", g)), "C3", "-")]

load(f) = readdlm(f; comments=true)

# weighted slope of measured against predicted over the members, its error (scaled by χ²) and χ²/dof
function slope(d)
    m = d[(d[:, 2] .== 0) .& (d[:, 4] .> 0), :]
    w = 1 ./ m[:, 4] .^ 2
    x = m[:, 7]
    y = m[:, 3]
    k = sum(w .* x .* y) / sum(w .* x .^ 2)
    e = 1 / sqrt(sum(w .* x .^ 2))
    χ = sum(w .* (y .- k .* x) .^ 2) / (length(x) - 1)
    return k, e * sqrt(max(χ, 1)), χ
end

fig, axs = subplots(1, 3; figsize=(14, 4.3))
println("slope of the measured mean against the prediction (members), acceptance:")
for (lab, path, c, ls) in CASES
    ks = Float64[]
    es = Float64[]
    as = Float64[]
    for g in G
        d = load(path(g))
        k, e, χ = slope(d)
        push!(ks, k)
        push!(es, e)
        push!(as, mean(d[d[:, 2] .== 1, 8]))
        @printf("  %-18s γΔt = %.3f  slope %.3f ± %.3f  χ²/dof %.2f  acceptance %.3f\n", lab, g, k, e, χ, as[end])
    end
    axs[2].errorbar(collect(G), ks; yerr=es, color=c, ls=ls, marker="o", ms=4, label=lab)
    axs[3].plot(collect(G), as; color=c, ls=ls, marker="o", ms=4, label=lab)
end
# (a) the raw comparison at γ_E Δt = 0.1, h_e = h, members
for (lab, path, c, mk) in ((CASES[2][1], CASES[2][2], "C1", "x"), (CASES[4][1], CASES[4][2], "C2", "."))
    d = load(path(0.1))
    m = d[d[:, 2] .== 0, :]
    axs[1].errorbar(m[:, 7], m[:, 3]; yerr=m[:, 4], fmt=mk, ms=3, color=c, alpha=0.6, lw=0.5, label=lab)
end
lim = axs[1].get_xlim()
axs[1].plot(collect(lim), collect(lim); color="k", lw=0.8, label="measured = predicted")
axs[1].set_xlabel("predicted mean transfer / Δt  (code units)")
axs[1].set_ylabel("measured mean transfer / Δt")
axs[1].set_title("(a) members, γ_E Δt = 0.1, h_e = h", fontsize=10)
axs[1].legend(fontsize=9)
axs[2].set_xscale("log")
axs[2].axhline(1; color="0.5", lw=0.6)
axs[2].set_xlabel("γ_E Δt")
axs[2].set_ylabel("slope: measured / predicted")
axs[2].set_title("(b) delivered fraction of the rate", fontsize=10)
axs[2].legend(fontsize=9)
axs[3].set_xscale("log")
axs[3].set_xlabel("γ_E Δt")
axs[3].set_ylabel("acceptance")
axs[3].set_title("(c) acceptance of the move", fontsize=10)
fig.suptitle("E3: the mean of the energy move on 32 stars at set D (h/a = 3, s_a = 60), 5×10⁵ draws per star")
fig.tight_layout()
fig.savefig(figpath("eres_e3_mean.png"); dpi=200)
println("wrote ", figpath("eres_e3_mean.png"))

# eres_e2_plots.jl — the figures of stage E2 of docs/energy_residual.tex, from the output of
# examples/eres_sweep.jl (SR_DATADIR, default pwd).  Figures through figpath (SR_FIGDIR):
#   eres_e2.png  (a) var E_a over the variance of the weight against the sweep;
#                (b) the histogram of E_a over the last half of the sweeps and the weight;
#                (c) the acceptance against γ_E Δt.
using Printf, DelimitedFiles, Statistics
include(joinpath(@__DIR__, "plotsetup.jl"))

const DATA = abspath(get(ENV, "SR_DATADIR", pwd()))
const CASES = [("rest_he1.0", "rest, h_e/h = 1", "C0"),
               ("rest_he0.5", "rest, h_e/h = 0.5", "C3"),
               ("move_he0.5", "v = 0.58, h_e/h = 0.5", "C2")]
const GSCAN = [("rest_he0.5_g0.03", 0.03), ("rest_he0.5", 0.1), ("rest_he0.5_g0.3", 0.3)]

rd(name) = readdlm(joinpath(DATA, "eres_sweep_$name.txt"); comments=true)
header(name) = readline(joinpath(DATA, "eres_sweep_$name.txt"))

fig, axs = subplots(1, 3; figsize=(14, 4.2))
for (name, lab, c) in CASES
    d = rd(name)
    d = d[2:end, :]                       # the first row is the start (written wrongly before ecfdfc8+1)
    n = d[:, 1]
    v = d[:, 2]
    axs[1].plot(n, v; color=c, lw=0.8, label=lab)
    h = n .> maximum(n) / 2
    acc = mean(d[:, 3])
    @printf("%-22s  var/weight: mean %.4f ± %.4f (last half %.4f), acceptance %.4f, max flux %.2e, max |dE| %.2e\n",
            name, mean(v), std(v) / sqrt(length(v) / 20), mean(v[h]), acc,
            maximum(d[:, 4]), maximum(d[:, 5]))
    println("   ", header(name))

    w = readdlm(joinpath(DATA, "eres_sweep_weight_$name.txt"); comments=true)
    μ = sum(w[:, 1] .* w[:, 3]) / sum(w[:, 3])
    sd = sqrt(sum((w[:, 1] .- μ) .^ 2 .* w[:, 3]) / sum(w[:, 3]))
    x = (w[:, 1] .- μ) ./ sd
    axs[2].plot(x, w[:, 2] .* sd, "o"; color=c, ms=3, label=lab)
    axs[2].plot(x, w[:, 3] .* sd, "-"; color=c, lw=1)
end
axs[1].axhline(1; color="k", lw=0.6)
axs[1].set_ylim(0.75, 1.25)
axs[1].set_xlabel("sweep")
axs[1].set_ylabel("var E_a / var of the weight")
axs[1].set_title("(a) the spread of the particle energies")
axs[1].legend(fontsize=9)
axs[2].set_yscale("log")
axs[2].set_ylim(1e-5, 1)
axs[2].set_xlabel("(E_a − ⟨E⟩) / σ_weight")
axs[2].set_ylabel("density × σ_weight")
axs[2].set_title("(b) E_a, last half (points), weight (lines)")
axs[2].legend(fontsize=9)

gs = Float64[]
as = Float64[]
for (name, g) in GSCAN
    d = rd(name)
    push!(gs, g)
    push!(as, mean(d[2:end, 3]))
    @printf("γ_E Δt = %.2f: acceptance %.4f, var/weight %.4f\n", g, as[end],
            mean(d[2:end, 2]))
end
axs[3].plot(gs, as, "o-"; color="C3")
axs[3].set_xscale("log")
axs[3].set_xticks([0.03, 0.1, 0.3])
axs[3].set_xticklabels(["0.03", "0.1", "0.3"])
axs[3].minorticks_off()
axs[3].set_ylim(0, 1)
axs[3].set_xlabel("γ_E Δt")
axs[3].set_ylabel("acceptance")
axs[3].set_title("(c) acceptance, rest, h_e/h = 0.5")
fig.tight_layout()
fig.savefig(figpath("eres_e2.png"); dpi=200)
println("wrote ", figpath("eres_e2.png"))

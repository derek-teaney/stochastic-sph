# sstar_helfand.jl — S4 of docs/short_star_results.tex: the Helfand viscosity against τ/t_mic for the
# short star, the triangles and the sets of four, from the text output of examples/helfand_analysis.jl
# (HELFAND_OUT: lines "set channel tau mean err"; the sets named <e>_<v>_<scheme>).
#
# Three panels for one η/s:
#   at rest, the shear η_H/η_0 from G^xy;
#   at rest, the trace (G^xx + G^yy)/2: a bulk viscosity ζ_H/η_0 (zero for this fluid);
#   at v = 0.8, the shear from (G^xx − G^yy)/2 times γ²: η_H(v) = η(k ∥ v)/γ² (kernel_dynamics.tex).
# G^xy in motion is not used: its increment carries v τ P^y, which grows as τ².
#
# Run:  julia --project=. examples/sstar_helfand.jl helfand.txt t_mic e05|e02   (SR_FIGDIR)
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

tmic = parse(Float64, ARGS[2])
E = ARGS[3]
const G2 = 1 / (1 - 0.8^2)

D = Dict{Tuple{String,String},Vector{NTuple{3,Float64}}}()
for l in eachline(ARGS[1])
    startswith(l, "#") && continue
    w = split(l)
    length(w) < 5 && continue
    push!(get!(D, (w[1], w[2]), NTuple{3,Float64}[]), Tuple(parse.(Float64, w[3:5])))
end

schemes = [("quads", "sets of four"), ("tri", "triangles"), ("ssk2st", "ss k2 st"),
           ("ssk2bo", "ss k2 bo"), ("ssf15st", "ss f15 st"), ("ssf15bo", "ss f15 bo")]
panels = [("v0", "xy", 1.0, "at rest, shear: \$\\eta_H/\\eta_0\$ from \$G^{xy}\$"),
          ("v0", "tr", 1.0, "at rest, trace: \$\\zeta_H/\\eta_0\$ (bulk; zero for this fluid)"),
          ("v08", "dev", G2, "\$v=0.8\$, shear: \$\\gamma^2\\eta_H/\\eta_0\$ from \$(G^{xx}-G^{yy})/2\$")]

fig, axs = subplots(1, 3; figsize=(15, 4.3))
for (j, (v, ch, f, ttl)) in enumerate(panels)
    ax = axs[j]
    for (i, (s, lab)) in enumerate(schemes)
        key = ("$(E)_$(v)_$(s)", ch)
        haskey(D, key) || continue
        r = sort(D[key])
        t = [x[1] for x in r] ./ tmic
        m = f .* [x[2] for x in r]
        e = f .* [x[3] for x in r]
        ax.fill_between(t, m .- e, m .+ e; color="C$(i-1)", alpha=0.2, lw=0)
        ax.plot(t, m, "o-"; color="C$(i-1)", ms=3, label=lab)
    end
    ch == "tr" ? ax.axhline(0; color="k", ls=":", lw=1) : ax.axhline(1; color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("\$\\tau/t_{\\rm mic}\$, \$t_{\\rm mic}=h\\sqrt{s_a}\$", fontsize=10)
    ax.set_title(ttl; fontsize=10)
    ax.tick_params(labelsize=9)
end
# the key lists every scheme present in any panel (the sets of four are not run in motion
# at η/s = 0.2)
present = [i for (i, (s, _)) in enumerate(schemes)
           if any(haskey(D, ("$(E)_$(v)_$(s)", ch)) for (v, ch, _, _) in panels)]
for i in present
    axs[3].plot([], [], "o-"; color="C$(i-1)", ms=3, label=schemes[i][2])
end
hs, ls = axs[3].get_legend_handles_labels()
keep = [k for k in eachindex(ls) if count(==(ls[k]), ls[k:end]) == 1]
axs[3].legend(hs[keep], ls[keep]; fontsize=9, frameon=false, loc="upper left",
              bbox_to_anchor=(1.02, 1))
key = "ss = short star; k2 = kernel weight, \$R_s=2a\$;\nf15 = flat weight, \$R_s=1.5a\$; " *
      "st = stress move alone;\nbo = both moves (+ four-member\nredraw, 13 per turn)"
axs[3].text(1.04, 0.45, key; transform=axs[3].transAxes, fontsize=9, va="top")
etas = E == "e05" ? "0.5" : "0.2"
fig.suptitle("Helfand viscosity, the standard set, \$\\eta/s=$(etas)\$ (16 runs; band: the spread " *
             "over the runs / \$\\sqrt{16}\$)"; fontsize=11)
fig.tight_layout()
out = figpath("sstar_helfand_$(E).png")
fig.savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)

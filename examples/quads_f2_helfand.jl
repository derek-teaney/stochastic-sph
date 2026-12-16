# quads_f2_helfand.jl — F2 (docs/four_particle_results.tex): the Helfand viscosity η_H(τ)/η_0
# against τ/t_mic for each set, shear (xy and yx, the same curve; and dev) and the trace channel
# (a bulk viscosity ζ_H/η_0), from the text output of examples/helfand_analysis.jl
# (HELFAND_OUT: lines "set channel tau mean err").
#
# Run:  julia --project=. examples/quads_f2_helfand.jl helfand.txt t_mic "set=label;…" set1,set2,…
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

tmic = parse(Float64, ARGS[2])
labels = Dict(p[1] => p[2] for p in split.(split(ARGS[3], ";"), "="))
sets = split(ARGS[4], ",")
D = Dict{Tuple{String,String},Vector{NTuple{3,Float64}}}()
for l in eachline(ARGS[1])
    startswith(l, "#") && continue
    w = split(l)
    length(w) < 5 && continue
    push!(get!(D, (w[1], w[2]), NTuple{3,Float64}[]), Tuple(parse.(Float64, w[3:5])))
end
fig, axs = subplots(1, 3; figsize=(14, 3.9))
for (j, (ch, ttl)) in enumerate((("xy", "shear, \$G^{xy}\$"), ("dev", "shear, \$(G^{xx}-G^{yy})/2\$"),
                                 ("tr", "trace, \$(G^{xx}+G^{yy})/2\$ (bulk)")))
    ax = axs[j]
    for (i, s) in enumerate(sets)
        r = sort(D[(s, ch)])
        t = [x[1] for x in r] ./ tmic
        m = [x[2] for x in r]
        e = [x[3] for x in r]
        ax.fill_between(t, m .- e, m .+ e; color="C$(i-1)", alpha=0.25, lw=0)
        ax.plot(t, m, "o-"; color="C$(i-1)", ms=3, label=labels[s])
    end
    ch == "tr" || ax.axhline(1; color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("\$\\tau/t_{\\rm mic}\$")
    ax.set_title(ttl; fontsize=10)
end
axs[1].set_ylabel("\$\\eta_H(\\tau)/\\eta_0\$")
axs[3].set_ylabel("\$\\zeta_H(\\tau)/\\eta_0\$")
axs[3].legend(; fontsize=9, frameon=false, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.tight_layout()
fig.savefig(figpath(get(ENV, "QF_FIG", "quads_f2_helfand") * ".png"); dpi=200)
println("wrote ", figpath(get(ENV, "QF_FIG", "quads_f2_helfand") * ".png"))

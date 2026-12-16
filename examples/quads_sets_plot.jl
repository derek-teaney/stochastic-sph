# quads_sets_plot.jl — the figure of the sets of four on equilibrium configurations
# (stage F0 of docs/four_particle.tex), from the <tag>_sets.txt of examples/quads_sets.jl.
#
# Run:  julia --project=. examples/quads_sets_plot.jl <tag>_sets.txt [label] [...]
#   writes quads_f0_sets.png in SR_FIGDIR: the histograms of the counts m_c, the lever arms
#   |r_c|/a, the smallest barycentric weight of the anchor and A V̄/a⁴, for the fixed
#   orientation (10°) and the random one (5 draws pooled), one row per file.
using Printf, Statistics
include(joinpath(@__DIR__, "plotsetup.jl"))

files = ARGS[1:2:end]
labels = length(ARGS) >= 2 ? ARGS[2:2:end] : basename.(files)

function read_sets(f)
    d = Dict{String,Dict{String,Vector{Float64}}}()
    lab = ""
    heads = String[]
    for l in eachline(f)
        if startswith(l, "#")
            lab = split(l)[2]
            push!(heads, l[3:end])
            haskey(d, lab) || (d[lab] = Dict{String,Vector{Float64}}())
        else
            w = split(l)
            v = parse.(Float64, w[2:end])
            append!(get!(d[lab], w[1], Float64[]), v)
        end
    end
    return d, heads
end

fig, axs = subplots(length(files), 4; figsize=(14, 3.1 * length(files)), squeeze=false)
for (i, f) in enumerate(files)
    d, heads = read_sets(f)
    for h in heads
        println(labels[i], ": ", h)
    end
    for (j, (key, xl, bins)) in enumerate((("mc", "\$m_c\$ (sets containing particle \$c\$)", -0.5:1:9.5),
                                          ("arms", "lever arm \$|r_c|/a\$", 0.3:0.025:1.8),
                                          ("wmin", "smallest barycentric weight of the anchor", 0.1:0.01:0.34),
                                          ("AV", "\$A\\bar V/a^4\$", 0:0.5:20)))
        ax = axs[i, j]
        for (lab, c) in (("fixed10", "C0"), ("random", "C3"))
            x = d[lab][key]
            ax.hist(x; bins=collect(bins), density=true, histtype="step", color=c, lw=1.3,
                    label=(lab == "fixed10" ? "fixed 10°" : "random per anchor (5 draws)"))
        end
        j == 1 && ax.set_ylabel("$(labels[i])\nprobability density")
        ax.set_xlabel(xl)
    end
end
axs[1, 1].legend(; fontsize=9, frameon=false)
fig.tight_layout()
fig.savefig(figpath("quads_f0_sets.png"); dpi=200)
println("wrote ", figpath("quads_f0_sets.png"))

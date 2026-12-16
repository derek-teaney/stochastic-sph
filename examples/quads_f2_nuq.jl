# quads_f2_nuq.jl — F2 (docs/four_particle_results.tex): the viscosity read from the damping of
# the shear and sound modes, ν_T = Γ_T/q² and ν_L = 2Γ_L/q² in units of ν_0, against qh, for
# each set, from the printout of examples/resid_firstlook.jl (the lines "qh = … nu_T: …").
#
# Run:  julia --project=. examples/quads_f2_nuq.jl firstlook.txt "set=label;…"
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

labels = Dict(p[1] => p[2] for p in split.(split(ARGS[2], ";"), "="))
num(s) = (m = match(r"([0-9.]+)\((\d+)\)", s); v = parse(Float64, m[1]);
          d = length(split(m[1], ".")[end]); (v, parse(Int, m[2]) * 10.0^(-d)))
data = Dict{String,Vector{NTuple{5,Float64}}}()
cur = ""
for l in eachline(ARGS[1])
    m = match(r"^(\S+)\s+\(N,f\)", l)
    m === nothing || (global cur = m[1]; continue)
    m = match(r"qh = ([0-9.]+)\s+nu_T:.*?([0-9.]+\(\d+\)) nu0 \| nu_L.*?([0-9.]+\(\d+\)) nu0", l)
    m === nothing && continue
    t = num(m[2]); L = num(m[3])
    push!(get!(data, cur, NTuple{5,Float64}[]), (parse(Float64, m[1]), t..., L...))
end
fig, axs = subplots(1, 2; figsize=(10, 3.8), sharey=true)
for (j, (k, ttl)) in enumerate(((2, "shear: \$\\nu_T=\\Gamma_T/q^2\$"), (4, "sound: \$\\nu_L=2\\Gamma_L/q^2\$")))
    ax = axs[j]
    for (i, s) in enumerate(split(ARGS[3], ","))
        r = data[s]
        ax.errorbar([x[1] for x in r] .+ 0.015 * (i - 2.5), [x[k] for x in r]; yerr=[x[k + 1] for x in r],
                    fmt="o-", ms=5, capsize=3, label=labels[s])
    end
    ax.axhline(1; color="k", ls=":", lw=1)
    ax.set_xlabel("\$qh\$")
    ax.set_title(ttl; fontsize=10)
end
axs[1].set_ylabel("\$\\nu/\\nu_0\$")
axs[1].set_yscale("log")
axs[2].legend(; fontsize=9, frameon=false, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.tight_layout()
fig.savefig(figpath(get(ENV, "QF_FIG", "quads_f2_nuq") * ".png"); dpi=200)
println("wrote ", figpath(get(ENV, "QF_FIG", "quads_f2_nuq") * ".png"))

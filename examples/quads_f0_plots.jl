# quads_f0_plots.jl — two figures of stage F0 (docs/four_particle_results.tex):
#   quads_f0_acc.png: the acceptance of the viscous move and the heat bath per step on the
#     HMC start (examples/quads_sets.jl, <tag>_acc.txt), with the guard rejections;
#   quads_f0_stat.png: the spreads of E_a, m_x, m_y over the particles against the exact
#     equilibrium, each move alone and both, at fixed positions (the printout of the
#     stationarity check: lines "sd=<sd> <move> step <n>: varE … var mx … var my …").
#
# Run:  julia --project=. examples/quads_f0_plots.jl acc_D.txt acc_s15.txt stat.out
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

function readacc(f)
    rows = [parse.(Float64, split(l)) for l in eachline(f) if !startswith(l, "#")]
    return [[r[j] for r in rows] for j in 1:5]
end

fig, axs = subplots(1, 2; figsize=(11, 3.6))
for (ax, f, lab) in zip(axs, ARGS[1:2], ("set D (\$s_a=60\$)", "\$s_a=15\$"))
    st, av, ab, gv, gb = readacc(f)
    ax.plot(st, av, "C0-"; label=@sprintf("viscous move, mean %.2f", sum(av) / length(av)))
    ax.plot(st, ab, "C3-"; label=@sprintf("heat bath, mean %.2f", sum(ab) / length(ab)))
    ax.plot(st, gv, "C0:"; label="viscous: guard rejections")
    ax.plot(st, gb, "C3:"; label="heat bath: guard rejections")
    ax.set_ylim(0, 1)
    ax.set_xlabel("step (\$\\Delta t/h=0.141\$)")
    ax.set_ylabel("fraction of the sets")
    ax.set_title(lab; fontsize=10)
    ax.legend(; fontsize=9, frameon=false)
end
fig.tight_layout()
fig.savefig(figpath("quads_f0_acc.png"); dpi=200)
println("wrote ", figpath("quads_f0_acc.png"))

D = Dict{Tuple{String,String},Vector{NTuple{4,Float64}}}()
for l in eachline(ARGS[3])
    m = match(r"^sd=([0-9.]+) (\w+) step +(\d+): varE ([0-9.]+) +var mx ([0-9.]+) +var my ([0-9.]+)", l)
    m === nothing && continue
    push!(get!(D, (m[1], m[2]), NTuple{4,Float64}[]),
          (parse(Float64, m[3]), parse(Float64, m[4]), parse(Float64, m[5]), parse(Float64, m[6])))
end
fig, axs = subplots(2, 3; figsize=(12, 6), sharex=true, sharey=true)
for (i, (sd, lab)) in enumerate((("25", "\$s_a\\approx60\$"), ("6.25", "\$s_a\\approx15\$")))
    for (j, mv) in enumerate(("bath", "visc", "both"))
        ax = axs[i, j]
        r = D[(sd, mv)]
        n = [x[1] for x in r]
        for (k, (nm, c)) in enumerate((("\$E_a\$", "C2"), ("\$m_x\$", "C0"), ("\$m_y\$", "C3")))
            ax.plot(n, [x[k + 1] for x in r], "o-"; color=c, ms=4, label=nm)
        end
        ax.axhline(1; color="gray", lw=0.6)
        ax.set_ylim(0.8, 1.2)
        ax.set_title("$lab, " * Dict("bath" => "heat bath alone", "visc" => "viscous move alone",
                                       "both" => "both moves")[mv]; fontsize=10)
        i == 2 && ax.set_xlabel("step")
        j == 1 && ax.set_ylabel("variance / exact")
    end
end
axs[1, 1].legend(; fontsize=9, frameon=false)
fig.tight_layout()
fig.savefig(figpath("quads_f0_stat.png"); dpi=200)
println("wrote ", figpath("quads_f0_stat.png"))

# ideal_memory.jl — item 3 of the list of 2026-12-17 (four_particle_results.tex, sec:tri): the velocity
# memory of the ideal step alone (no stochastic step, hybrid Monte Carlo start), against h/a and the kernel.
#
# For each set: the velocity autocorrelation C(t)/C(0) (SR_RECORD_VACF, components averaged, summed over
# the runs) and the memory time t_mem = D/C(0), D from the late slope of the particle MSD (the integral of C
# does not converge inside the record for the ideal step).  Times in t_mic = h √s_a and in a/v_th,
# v_th = √C(0).
#
# Run:  julia --project=. examples/ideal_memory.jl <root> set1,set2,...   (SR_FIGDIR: ideal_memory.png)
using HDF5, Printf, Statistics, TOML
include(joinpath(@__DIR__, "plotsetup.jl"))

const ROOT = ARGS[1]
const SETS = String.(split(ARGS[2], ","))

jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))

function read_run(f)
    h5open(f) do g
        a = attrs(g)
        rec = TOML.parsefile(replace(f, r"\.h5$" => ".toml"))
        sa = rec["numbers"]["derived"]["s_a"]
        ha = rec["numbers"]["cutoff"]["h_over_a"]
        F = read(g["vacf_fine_sums"])
        Fc = read(g["vacf_fine_count"])
        C = read(g["vacf_coarse_sums"])
        Cc = read(g["vacf_coarse_count"])
        M = (read(g["part_MSDx"]) .+ read(g["part_MSDy"])) ./ 2
        (; sa, ha, h=a["h"], N=a["N"], F, Fc, Ft=read(g["vacf_fine_t"]), C, Cc,
         Ct=read(g["vacf_coarse_t"]), tM=read(g["part_t"]), M)
    end
end

# the stitched C(t)/C(0), C(0) per component, and the MSD diffusion constant
function quantities(runs)
    r = runs[1]
    tot(S, c) = vec((S[1, :] .+ S[2, :])' ./ (2 .* r.N .* c'))
    f = tot(sum(x.F for x in runs), sum(x.Fc for x in runs))
    c = tot(sum(x.C for x in runs), sum(x.Cc for x in runs))
    kc = findall(>(r.Ft[end]), r.Ct)
    t = vcat(r.Ft, r.Ct[kc])
    y = vcat(f, c[kc]) ./ f[1]
    M = mean(x.M for x in runs)
    i0 = findfirst(>=(r.tM[end] / 2), r.tM)
    D = (M[end] - M[i0]) / (r.tM[end] - r.tM[i0]) / 2
    return (; t, y, C0=f[1], D, tmem=D / f[1])
end

res = []
@printf("%-20s %5s %6s %6s %9s %14s %14s\n", "set", "h/a", "s_a", "C0 s_a", "t1/e/tmic", "t_mem/t_mic", "t_mem/(a/v_th)")
for s in SETS
    runs = [read_run(f) for f in filter(endswith(".h5"), readdir(joinpath(ROOT, s); join=true))]
    n = length(runs)
    q = quantities(runs)
    jk = [quantities(runs[setdiff(1:n, [i])]) for i in 1:n]
    r = runs[1]
    tmic = r.h * sqrt(r.sa)
    a = r.h / r.ha
    tav = a / sqrt(q.C0)
    i = findfirst(<(exp(-1)), q.y)
    te = i === nothing ? NaN : q.t[i]
    et = jerr([x.tmem for x in jk])
    push!(res, (; s, ha=r.ha, sa=r.sa, q, tmic, tav, et, te))
    @printf("%-20s %5.1f %6.1f %6.3f %9.3f %8.3f(%3.0f) %8.3f(%3.0f)\n", s, r.ha, r.sa, q.C0 * r.sa,
            te / tmic, q.tmem / tmic, 1000et / tmic, q.tmem / tav, 1000et / tav)
end

fig, axs = subplots(1, 2; figsize=(10, 4.2))
ax = axs[1]
for (k, x) in enumerate(res)
    ax.plot(x.q.t ./ x.tav, x.q.y; color="C$(k - 1)", label=x.s)
end
ax.set_xscale("log")
ax.axhline(exp(-1); color="0.6", lw=0.8, ls=":")
ax.set_xlabel("\$t\\,v_{\\rm th}/a\$")
ax.set_ylabel("\$C(t)/C(0)\$")
ax.set_title("(a) velocity autocorrelation, ideal step"; fontsize=10)
ax.legend(; fontsize=8)
ax = axs[2]
for (lab, mk, pick) in (("wc4, s_a = 60", "o", x -> occursin("wc4", x.s) && x.sa < 80),
                        ("wc4, s_a = 100", "s", x -> occursin("wc4", x.s) && x.sa > 80),
                        ("wc6, s_a = 60", "^", x -> occursin("wc6", x.s) && x.sa < 80),
                        ("wc6, s_a = 100", "v", x -> occursin("wc6", x.s) && x.sa > 80))
    xs = filter(pick, res)
    isempty(xs) && continue
    ax.errorbar([x.ha for x in xs], [x.q.tmem / x.tav for x in xs], yerr=[x.et / x.tav for x in xs];
                fmt=mk, capsize=3, label=lab)
end
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([3, 4, 5])
ax.set_xticklabels(["3", "4", "5"])
ax.set_xlabel("\$h/a\$")
ax.set_ylabel("\$t_{\\rm mem}\\,v_{\\rm th}/a\$  (\$D/C(0)\$, MSD)")
ax.set_title("(b) memory time of the ideal step"; fontsize=10)
ax.legend(; fontsize=9)
fig.tight_layout()
out = figpath("ideal_memory.png")
fig.savefig(out; dpi=200)
println("wrote ", out)

# sstar_along.jl — S4 of docs/short_star_results.tex: the modes with k along the flow at v = 0.8
# only, from the mode_fits_<label>.csv of examples/mode_fits.jl (as std_compare.jl).
#
# Columns: the shear with k along the flow, the sound going down the flow (+1), the sound going up
# (−1).  Rows: η/s = 0.5 and 0.2, each as Γ/Γ_exact (against the exact modes of the moving fluid)
# and Γ/Γ_boost (against the scheme's own fit at rest, boosted).  Logarithmic vertical axis, so the
# runs with the redraw (up to 300 times) and those without (near 1) are on one figure.
#
# Run:  julia --project=. examples/sstar_along.jl DIR   (DIR: the csv; the figure in SR_FIGDIR)
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

function readcsv(f)
    fits = Dict()
    boost = Dict()
    inboost = false
    for l in eachline(f)
        if startswith(l, "# boost")
            inboost = true
            continue
        end
        (startswith(l, "sa,") || isempty(l)) && continue
        inboost && (l = lstrip(l, ['#', ' ']))
        x = split(l, ",")
        if inboost
            G = parse(Float64, x[7])
            dG = parse(Float64, x[8])
            isfinite(G) && isfinite(dG) || continue
            boost[(x[2], parse(Int, x[3]), x[4])] = (G=G, dG=dG)
        else
            G = parse(Float64, x[10])
            dG = parse(Float64, x[11])
            isfinite(G) && isfinite(dG) || continue
            fits[(parse(Float64, x[2]), x[3], parse(Int, x[4]), x[5])] =
                (kh=parse(Float64, x[6]), G=G, dG=dG, Gx=parse(Float64, x[13]))
        end
    end
    return fits, boost
end

DIR = ARGS[1]
csv(l) = joinpath(DIR, "mode_fits_" * replace(l, r"[^A-Za-z0-9]+" => "") * ".csv")
sets = Dict("e05" => ["quads", "triangles", "ss k2 st e05", "ss k2 bo e05", "ss f15 st e05",
                      "ss f15 bo e05"],
            "e02" => ["quads eta0.2", "triangles eta0.2", "ss k2 st e02", "ss k2 bo e02",
                      "ss f15 st e02", "ss f15 bo e02"])
names = ["sets of four", "triangles", "ss k2 st", "ss k2 bo", "ss f15 st", "ss f15 bo"]
chans = [("shear, k along the flow", "shear"), ("sound down the flow (+1)", "sound_plus"),
         ("sound up the flow (−1)", "sound_minus")]

fig, axs = subplots(4, 3; figsize=(15, 14))
for (r, e) in enumerate(("e05", "e02"))
    for (i, l) in enumerate(sets[e])
        isfile(csv(l)) || continue
        fits, boost = readcsv(csv(l))
        s = 0.012 * (i - 3.5)
        for (c, (ttl, m)) in enumerate(chans), j in 1:3
            haskey(fits, (0.8, "par", j, m)) || continue
            f = fits[(0.8, "par", j, m)]
            ax = axs[2r-1, c]
            ax.errorbar(f.kh + s, f.G / f.Gx; yerr=abs(f.dG / f.Gx), fmt="s", color="C$(i-1)",
                        ms=6, capsize=2, label=(j == 1 && c == 1 ? names[i] : nothing))
            haskey(boost, ("par", j, m)) || continue
            b = boost[("par", j, m)]
            q = f.G / b.G
            dq = abs(q) * sqrt((f.dG / f.G)^2 + (b.dG / b.G)^2)
            (isfinite(q) && q > 0) || continue
            axs[2r, c].errorbar(f.kh + s, q; yerr=min(dq, 0.9q), fmt="D", color="C$(i-1)",
                                ms=6, capsize=2)
        end
    end
    etas = e == "e05" ? "0.5" : "0.2"
    for (c, (ttl, _)) in enumerate(chans)
        axs[2r-1, c].set_title("\$\\eta/s=$(etas)\$, $(ttl): \$\\Gamma/\\Gamma_{\\rm exact}\$"; fontsize=10)
        axs[2r, c].set_title("\$\\eta/s=$(etas)\$, $(ttl): \$\\Gamma/\\Gamma_{\\rm boost}\$"; fontsize=10)
    end
end
for ax in axs
    ax.set_yscale("log")
    ax.axhline(1; color="k", ls=":", lw=1)
    ax.set_xlabel("kh (lab)", fontsize=10)
    ax.tick_params(labelsize=9)
end
axs[1, 1].legend(; fontsize=9, loc="upper left")
fig.suptitle("v = 0.8, the modes with k along the flow (log scale).  ss = short star; k2 = kernel " *
             "weight, \$R_s=2a\$; f15 = flat weight, \$R_s=1.5a\$;\nst = the stress move alone; " *
             "bo = both moves (+ four-member redraw, 13 per turn).  " *
             "\$\\Gamma_{\\rm boost}\$: the scheme's own fit at rest, boosted.", fontsize=11)
fig.tight_layout()
out = figpath("sstar_along.png")
fig.savefig(out; dpi=200)
println("wrote ", out)

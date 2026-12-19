# std_compare.jl — the standard set (four_particle_results.tex, sec:std): the schemes on the same
# axes, from the mode_fits_<label>.csv of examples/mode_fits.jl (the fits on the window |c| > 0.25
# of the projections on the exact modes; the raw curves are in fits_<label>_s<sa>_v<v>.png).
#
# One figure, two rows:
#   at rest:   Γ/Γ_exact of the shear, the sound (both signs), k along x and y, against qh
#              (Γ_exact = ν_0 q² and ν_0 q²/2: the ratio is ν/ν_0), and |Ω|/Ω_exact
#   v = 0.8:   Γ/Γ_exact against the lab kh, one panel per channel: the shear with k along the
#              flow and transverse, the sound along the flow (+1, −1), the sound transverse
#              (both signs), and Γ/Γ_boost: the fit over the boost of the same scheme's own
#              fit at rest (1: the moving fluid is the fluid at rest, boosted)
#
# SC_YMAX: cut the ratio panels at this value (the zoomed figure); SC_KEY: text added to the key.
#
# Run:  julia --project=. examples/std_compare.jl DIR label1 label2 …   (DIR: where the csv are;
#       the figure std_compare.png in SR_FIGDIR)
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

function readcsv(f)
    fits = Dict()
    boost = Dict()
    inboost = false
    for l in eachline(f)
        startswith(l, "# boost") && (inboost = true; continue)
        (startswith(l, "sa,") || isempty(l)) && continue
        inboost && (l = lstrip(l, ['#', ' ']))
        x = split(l, ",")
        # a fit that failed (NaN: the window too short) is left out
        if inboost
            G = parse(Float64, x[7])
            dG = parse(Float64, x[8])
            isfinite(G) && isfinite(dG) || continue
            boost[(x[2], parse(Int, x[3]), x[4])] = (qh=parse(Float64, x[6]), G=G, dG=dG)
        else
            isfinite(parse(Float64, x[10])) && isfinite(parse(Float64, x[11])) || continue
            fits[(parse(Float64, x[2]), x[3], parse(Int, x[4]), x[5])] =
                (kh=parse(Float64, x[6]), Om=parse(Float64, x[8]), dOm=parse(Float64, x[9]),
                 G=parse(Float64, x[10]), dG=parse(Float64, x[11]), Omx=parse(Float64, x[12]),
                 Gx=parse(Float64, x[13]))
        end
    end
    return fits, boost
end

DIR = ARGS[1]
labels = ARGS[2:end]
data = Dict(l => readcsv(joinpath(DIR, "mode_fits_" * replace(l, r"[^A-Za-z0-9]+" => "") * ".csv"))
            for l in labels)
cols = Dict(l => "C$(i-1)" for (i, l) in enumerate(labels))
shift(l) = 0.015 * (findfirst(==(l), labels) - (length(labels) + 1) / 2)

# the channels at v = 0.8: (title, direction, modes)
chans = [("shear, k along the flow", "par", ("shear",)),
         ("shear, k transverse", "perp", ("shear",)),
         ("sound along, +1 (down the flow)", "par", ("sound_plus",)),
         ("sound along, −1 (up the flow)", "par", ("sound_minus",)),
         ("sound transverse (both signs)", "perp", ("sound_plus", "sound_minus"))]

fig, axs = subplots(3, 5; figsize=(22, 12))
for l in labels
    fits, boost = data[l]
    c = cols[l]
    s = shift(l)

    # at rest: ν/ν_0 for the shear and the sound, k along x (open) and y (filled)
    for (i, (md, ttl)) in enumerate((("shear", "rest: shear"), ("sound", "rest: sound (both signs)")))
        ax = axs[1, i]
        for d in ("par", "perp"), j in 1:3,
            m in (md == "shear" ? ("shear",) : ("sound_plus", "sound_minus"))
            haskey(fits, (0.0, d, j, m)) || continue
            f = fits[(0.0, d, j, m)]
            ax.errorbar(f.kh + s, f.G / f.Gx; yerr=f.dG / f.Gx, fmt="o", color=c, ms=5, capsize=2,
                        mfc=d == "par" ? "white" : c)
        end
        ax.set_title(ttl * ": \$\\Gamma/\\Gamma_{\\rm exact}=\\nu/\\nu_0\$"; fontsize=10)
    end
    ax = axs[1, 3]
    for d in ("par", "perp"), j in 1:3, m in ("sound_plus", "sound_minus")
        haskey(fits, (0.0, d, j, m)) || continue
        f = fits[(0.0, d, j, m)]
        ax.errorbar(f.kh + s, abs(f.Om / f.Omx); yerr=f.dOm / abs(f.Omx), fmt="o", color=c, ms=5,
                    capsize=2, mfc=d == "par" ? "white" : c)
    end
    ax.set_title("rest: the sound frequency \$|\\Omega|/\\Omega_{\\rm exact}\$"; fontsize=10)

    # v = 0.8: Γ/Γ_exact per channel (row 2) and Γ/Γ_boost (row 3)
    for (i, (ttl, d, ms)) in enumerate(chans), m in ms, j in 1:3
        haskey(fits, (0.8, d, j, m)) || continue
        f = fits[(0.8, d, j, m)]
        axs[2, i].errorbar(f.kh + s, f.G / f.Gx; yerr=abs(f.dG / f.Gx), fmt="s", color=c, ms=5,
                           capsize=2)
        axs[2, i].set_title("v = 0.8, " * ttl * ": \$\\Gamma/\\Gamma_{\\rm exact}\$"; fontsize=10)
        haskey(boost, (d, j, m)) || continue
        b = boost[(d, j, m)]
        r = f.G / b.G
        dr = r * sqrt((f.dG / f.G)^2 + (b.dG / b.G)^2)
        isfinite(r) && isfinite(dr) || continue
        axs[3, i].errorbar(f.kh + s, r; yerr=abs(dr), fmt="D", color=c, ms=5, capsize=2)
        axs[3, i].set_title("v = 0.8, " * ttl * ": \$\\Gamma/\\Gamma_{\\rm boost}\$"; fontsize=10)
    end
end
for (i, ax) in enumerate(axs)
    ax in (axs[1, 4], axs[1, 5]) && continue
    ax.axhline(1; color="k", ls=":", lw=1)
    ax.set_xlabel("kh (lab)")
end
# SC_YMAX: the zoomed version, the ratios cut at this value (points above it fall off the
# panel); the sound frequency panel keeps its scale
ymax = parse(Float64, get(ENV, "SC_YMAX", "Inf"))
if isfinite(ymax)
    for ax in axs
        ax in (axs[1, 3], axs[1, 4], axs[1, 5]) && continue
        ax.set_ylim(0, ymax)
    end
end
axs[1, 4].axis("off")
axs[1, 5].axis("off")
for l in labels
    axs[1, 4].plot([], [], "o"; color=cols[l], label=l)
end
axs[1, 4].plot([], [], "o"; color="gray", mfc="white", label="k along x (open)")
axs[1, 4].plot([], [], "o"; color="gray", label="k along y (filled)")
axs[1, 4].legend(; loc="upper left", fontsize=11)
axs[1, 5].text(0, 0.9, "row 2: against the exact modes of the moving fluid, \$\\nu_0\$ in its frame\n" *
                       "row 3: against the scheme's own fit at rest, boosted\n" *
                       "(1 = the moving fluid is the fluid at rest, boosted)" *
                       (isfinite(ymax) ? "\n\nzoomed: ratios above $(ymax) are off the panels" : "") *
                       get(ENV, "SC_KEY", "");
               fontsize=10, va="top", transform=axs[1, 5].transAxes)
fig.tight_layout()
out = figpath(get(ENV, "SC_NAME", "std_compare") * ".png")
fig.savefig(out; dpi=200)
println("wrote ", out)

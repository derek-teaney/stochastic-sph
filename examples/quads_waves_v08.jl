# quads_waves_v08.jl — stage B1 of docs/four_particle_boost.tex: the deterministic waves at v = 0.8
# (h/a = 3, C4) for the stars, the sets of four and the triangles on the same axes, from the
# tables that examples/defaults_waves_v08.jl prints (one file per scheme).
#
# The five waves: sound along the flow (+1, −1), sound transverse, shear with k along and
# transverse.  For each scheme and wave, the fits through (0, 1)
#     Γ/Γ_exact = 1 + α (kh)²,   Ω/Ω_exact = 1 + c₂ (kh)²
# (shear: the rate over the first tenth of the run).
#
# Run:  julia --project=. examples/quads_waves_v08.jl "label=table.txt;…"
#       (QW_FIG=1: quads_v08_waves.png in SR_FIGDIR)
using Printf, Statistics

const WAVES = ("sound_xp", "sound_xm", "sound_y", "shear_x", "shear_y")

function readtable(f)
    rs = []
    for l in eachline(f)
        x = split(l)
        length(x) >= 14 || continue
        x[1] == "c4h3" || continue

        # set wave l/h kl kh | G G1 pred | W pred | Gt  (G1: shear over the first tenth)
        n = parse.(Float64, x[[3, 4, 5, 8, 11, 14]])
        push!(rs, (wave=x[2], lh=n[1], kl=n[2], kh=n[3], G=n[4], O=n[5], Gt=n[6]))
    end
    return rs
end

# the least-squares slope of (y − 1) against (kh)², through the origin
function slope(r, fld)
    x = [q.kh^2 for q in r if isfinite(getfield(q, fld))]
    y = [getfield(q, fld) - 1 for q in r if isfinite(getfield(q, fld))]
    isempty(x) && return NaN
    return sum(x .* y) / sum(x .* x)
end

sets = [(lab=String(p[1]), rs=readtable(p[2])) for p in split.(split(ARGS[1], ";"), "=")]

println("quads_waves_v08.jl: the fits through (0, 1), Γ/Γ_exact = 1 + α (kh)², Ω/Ω_exact = 1 + c₂ (kh)²")
@printf("%-14s", "scheme")
for w in WAVES
    @printf(" %10s α", w)
end
for w in WAVES[1:3]
    @printf(" %10s c₂", w)
end
println()
for s in sets
    @printf("%-14s", s.lab)
    for w in WAVES
        @printf(" %12.4f", slope(filter(r -> r.wave == w, s.rs), :G))
    end
    for w in WAVES[1:3]
        @printf(" %13.4f", slope(filter(r -> r.wave == w, s.rs), :O))
    end
    @printf("   (%d runs)\n", length(s.rs))
end

if get(ENV, "QW_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    lhs = sort(unique(r.lh for s in sets for r in s.rs))
    cmap = get_cmap("viridis")
    col(lh) = cmap((findfirst(==(lh), lhs) - 1) / max(1, length(lhs) - 1))
    mks = ("s", "o", "^")
    lss = ("--", "-", ":")
    title = Dict("sound_xp" => "sound along, +1", "sound_xm" => "sound along, \$-1\$",
                 "sound_y" => "sound transverse", "shear_x" => "shear, \$k\$ along",
                 "shear_y" => "shear, \$k\$ transverse")
    fig, axs = subplots(2, 5; figsize=(19, 7.2), sharex=true)
    for (j, w) in enumerate(WAVES), (i, fld) in enumerate((:G, :O))
        ax = axs[i, j]
        if i == 2 && startswith(w, "shear")
            ax.axis("off")
            continue
        end
        for (n, s) in enumerate(sets)
            R = sort(filter(r -> r.wave == w, s.rs); by=r -> r.kh)
            for r in R
                ax.plot(r.kh, getfield(r, fld), mks[n]; color=col(r.lh),
                        mfc=n == 2 ? col(r.lh) : "white", ms=6)
            end
            a = slope(R, fld)
            xs = range(0, 1.05; length=50)
            ax.plot(xs, 1 .+ a .* xs .^ 2; color="k", ls=lss[n], lw=1)
        end
        ax.axhline(1; color="gray", lw=0.6)
        ax.set_title(string(title[w], i == 1 ? ": \$\\Gamma/\\Gamma_{\\rm exact}\$" :
                                              ": \$\\Omega/\\Omega_{\\rm exact}\$"))
        i == 2 || startswith(w, "shear") ? ax.set_xlabel("\$kh\$") : nothing
    end
    for (n, s) in enumerate(sets)
        axs[1, 5].plot([], [], mks[n]; color="k", mfc=n == 2 ? "k" : "white",
                       ls=lss[n], label=s.lab)
    end
    for lh in lhs
        axs[1, 5].plot([], [], "o"; color=col(lh), label="\$\\ell/h=$(lh)\$")
    end
    axs[1, 5].legend(; loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    out = figpath(get(ENV, "QW_NAME", "quads_v08_waves") * ".png")
    fig.savefig(out; dpi=200)
    println("wrote ", out)
end

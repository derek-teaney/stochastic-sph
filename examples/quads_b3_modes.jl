# quads_b3_modes.jl — stage B3 of docs/four_particle_boost.tex: the viscosity read from each
# equilibrium mode, ν/ν_0 = Γ/Γ_exact (the exact modes of the moving fluid, ν_0 of the fluid's
# frame), against qh, at rest and at v = 0.8, for the sets of four, the triangles and the stars.
#
# Reads the printouts of examples/defaults_cross.jl (the lines "par|perp kh=… mode Γ/(ν0 q²) =
# … (exact Γ/(ν0q²) …)"): "par" is k along x (along the flow at v > 0), "perp" k along y.
#
# Run:  julia --project=. examples/quads_b3_modes.jl rest.txt v08.txt "rest_set=v_set=label;…"
#       (QB_FIG=1: quads_b3_modes.png in SR_FIGDIR)
using Printf, Statistics

function readcross(f)
    d = Dict{String,Vector{Any}}()
    cur = ""
    for l in eachline(f)
        m = match(r"^== (\S+): \d+ runs", l)
        if m !== nothing
            cur = m[1]
            continue
        end
        m = match(r"^\s+(par|perp)\s+kh=([0-9.]+)\s+(\S+)\s+Γ/\(ν0 q²\) =\s+([-0-9.]+) ± ([0-9.]+).*exact Γ/\(ν0q²\) ([0-9.]+)", l)
        m === nothing && continue
        ex = parse(Float64, m[6])
        push!(get!(d, cur, Any[]), (dir=m[1], kh=parse(Float64, m[2]), mode=m[3],
                                    r=parse(Float64, m[4]) / ex, e=parse(Float64, m[5]) / ex))
    end
    return d
end

rest = readcross(ARGS[1])
mov = readcross(ARGS[2])
cases = [split(c, "=") for c in split(ARGS[3], ";")]

# the channels: shear along, shear transverse, sound along (−1, +1), sound transverse (both)
chans = [("shear, k along", "par", ("shear",)), ("shear, k transverse", "perp", ("shear",)),
         ("sound along, −1", "par", ("sound_minus",)), ("sound along, +1", "par", ("sound_plus",)),
         ("sound transverse", "perp", ("sound_plus", "sound_minus"))]

wmean(r) = (w = [1 / x.e^2 for x in r]; (sum(w .* [x.r for x in r]) / sum(w), 1 / sqrt(sum(w))))

println("ν/ν_0 = Γ/Γ_exact, the weighted mean over the three q (and both signs for the transverse sound)")
@printf("%-22s", "")
for c in cases
    @printf(" %22s", c[3])
end
println()
@printf("%-22s", "")
for _ in cases
    @printf(" %10s  %10s", "rest", "v = 0.8")
end
println()
for (lab, dir, ms) in chans
    @printf("%-22s", lab)
    for c in cases
        for (D, s) in ((rest, c[1]), (mov, c[2]))
            r = filter(x -> x.dir == dir && x.mode in ms, D[s])
            m, e = wmean(r)
            @printf("  %5.2f(%2.0f)", m, 100e)
        end
        print(" ")
    end
    println()
end

if get(ENV, "QB_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    cols = ("C0", "C1", "C2", "C3", "C4")
    fig, axs = subplots(1, length(cases); figsize=(5.2 * length(cases), 4.2), sharey=true)
    for (j, c) in enumerate(cases)
        ax = axs[j]
        for (i, (lab, dir, ms)) in enumerate(chans), (D, s, mk, sh) in
                                                        ((rest, c[1], "o", -0.012), (mov, c[2], "s", 0.012))
            r = sort(filter(x -> x.dir == dir && x.mode in ms, D[s]); by=x -> x.kh)
            ax.errorbar([x.kh for x in r] .+ sh .+ 0.008 * (i - 3), [x.r for x in r];
                        yerr=[x.e for x in r], fmt=mk, color=cols[i], ms=5, capsize=2,
                        mfc=mk == "o" ? "white" : cols[i],
                        label=(j == length(cases) && mk == "s") ? lab : nothing)
        end
        ax.axhline(1; color="k", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("\$qh\$")
        ax.set_title(c[3])
    end
    axs[1].set_ylabel("\$\\nu/\\nu_0=\\Gamma/\\Gamma_{\\rm exact}\$")
    axs[end].plot([], [], "o"; color="gray", mfc="white", label="at rest (open)")
    axs[end].plot([], [], "s"; color="gray", label="\$v=0.8\$ (filled)")
    axs[end].legend(; loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    out = figpath(get(ENV, "QB_NAME", "quads_b3_modes") * ".png")
    fig.savefig(out; dpi=200)
    println("wrote ", out)
end

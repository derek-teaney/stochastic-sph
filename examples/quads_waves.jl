# quads_waves.jl — stage F1 of docs/four_particle.tex: the window of the deterministic viscous
# step on sets of four (SR_DISSIPATION=quads, nersc/campaign_quads_f1.txt) against the exact
# Navier–Stokes modes, with the present scheme (the stars, nersc/campaign_defaults_s2.txt) on
# the same axes, as examples/defaults_waves.jl.
#
# Reads:  <QROOT>/q_<tag>[_mx|_y]/…toml and <SROOT>/<tag>/<tag>.toml (the c4h3 runs);
#         variants (the filter, the jittered lattice) in QW_VARIANTS = "lab=root:prefix;…":
#         the runs <root>/<prefix><tag>, <tag> as above.
# Writes: to stdout the table of every run and the fits Γ/Γ_exact = 1 + α (kh)²,
#         Ω/Re ω_exact = 1 + c₂ (kh)² for each scheme; the waves along +x, −x and y;
#         with QW_FIG=1 the figure quads_f1_waves.png in SR_FIGDIR (needs PyPlot).
#
# The shear rate is that of the first tenth of the run (<tag>_mode.csv), as defaults_waves.jl;
# the whole-run rate and the last tenth are in the table.
#
# Run:  julia --project=. examples/quads_waves.jl QROOT SROOT
using TOML, Printf, Statistics

const QROOT = ARGS[1]
const SROOT = ARGS[2]
const VARIANTS = [(lab=split(v, "=")[1], root=split(split(v, "=")[2], ":")[1],
                   prefix=split(split(v, "=")[2], ":")[2])
                  for v in split(get(ENV, "QW_VARIANTS", ""), ";") if !isempty(v)]

slope(x, y) = (xm = mean(x); sum((x .- xm) .* (log.(y) .- mean(log.(y)))) / sum((x .- xm) .^ 2))

function load_runs(root, scheme; prefix="")
    rs = []
    isdir(root) || return rs
    for d in sort(readdir(root))
        f = joinpath(root, d, d * ".toml")
        isfile(f) || continue
        r = TOML.parsefile(f)
        haskey(r, "outcome") && haskey(r["outcome"], "Gamma") || continue
        startswith(d, prefix) || continue
        m = match(r"^(?:q_)?c4h3_(sound|shear)_lh([0-9.]+)_kl([0-9.]+)(_mx|_y)?$", d[(length(prefix) + 1):end])
        m === nothing && continue
        c = r["numbers"]["cutoff"]
        o = r["outcome"]
        Ωx = get(o, "omega_exact", o["omega_hydro"])
        Γx = get(o, "Gamma_exact", o["Gamma_hydro"])
        G1, G9 = NaN, NaN
        csv = joinpath(root, d, d * "_mode.csv")
        if m[1] == "shear" && isfile(csv)
            t, a = Float64[], Float64[]
            for (i, l) in enumerate(eachline(csv))
                i == 1 && continue
                v = parse.(Float64, split(l, ","))
                push!(t, v[1])
                push!(a, hypot(v[8], v[9]))
            end
            n = length(t)
            j = max(2, (n - 1) ÷ 10 + 1)
            G1 = -slope(t[1:j], a[1:j]) / Γx
            G9 = -slope(t[(end - j + 1):end], a[(end - j + 1):end]) / Γx
        end
        dir = m[4] === nothing ? "+x" : (m[4] == "_mx" ? "-x" : "y")
        push!(rs, (tag=d, scheme, wave=m[1], lh=parse(Float64, m[2]), kl=parse(Float64, m[3]),
                   kh=c["kh"], dir, G=o["Gamma"] / Γx, G1, G9,
                   O=Ωx == 0 ? NaN : o["omega"] / Ωx, steps=r["driver"]["steps"]))
    end
    return rs
end

grate(r) = r.wave == "shear" && !isnan(r.G1) ? r.G1 : r.G

function fit_k2(x, y)
    c = sum(x .^ 2 .* (y .- 1)) / sum(x .^ 4)
    return c, y .- 1 .- c .* x .^ 2
end

Q = load_runs(QROOT, "quads")
S = filter(r -> r.dir == "+x", load_runs(SROOT, "stars"))
XS = [(lab=v.lab, R=load_runs(v.root, v.lab; prefix=v.prefix)) for v in VARIANTS]
println("quads_waves.jl: $(length(Q)) quads runs, $(length(S)) star runs; variants ",
        join(["$(x.lab) $(length(x.R))" for x in XS], ", "))

println("\n== every run (+x): Γ/Γ_exact (shear: first tenth G1; G the whole run; G9 the last tenth), Ω/Re ω_exact")
@printf("%-8s %-6s %6s %6s %6s | %8s %8s %8s %8s | %8s %8s %8s %8s\n", "", "wave", "l/h", "kl", "kh",
        "q G1", "q G", "q G9", "q W", "s G1", "s G", "s G9", "s W")
for r in sort(filter(r -> r.dir == "+x", Q); by=r -> (r.wave, r.lh, r.kl))
    s = findfirst(t -> t.wave == r.wave && t.lh == r.lh && t.kl == r.kl, S)
    sr = s === nothing ? (G1=NaN, G=NaN, G9=NaN, O=NaN) : S[s]
    @printf("%-8s %-6s %6g %6g %6.3f | %8.4f %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f %8.4f\n", "", r.wave,
            r.lh, r.kl, r.kh, r.G1, r.G, r.G9, r.O, sr.G1, sr.G, sr.G9, sr.O)
end

println("\n== fits through (0, 1): Γ/Γ_exact = 1 + α (kh)², Ω/Re ω_exact = 1 + c₂ (kh)²  (rms residual ×1e3)")
fits = Dict()
for (lab, R0) in vcat([("quads", Q), ("stars", S)], [(x.lab, x.R) for x in XS])
    for wave in ("sound", "shear")
        R = filter(r -> r.wave == wave && r.dir == "+x", R0)
        isempty(R) && continue
        α, res = fit_k2([r.kh for r in R], [grate(r) for r in R])
        line = @sprintf("%-8s %-6s α = %+.4f (rms %.2f)", lab, wave, α, 1e3 * sqrt(mean(res .^ 2)))
        c2 = NaN
        if wave == "sound"
            c2, resO = fit_k2([r.kh for r in R], [r.O for r in R])
            line *= @sprintf("   c₂ = %+.5f (rms %.2f)", c2, 1e3 * sqrt(mean(resO .^ 2)))
        end
        fits[(lab, wave)] = (α=α, c2=c2)
        println(line)
    end
end

for x in XS
    println("\n== variant $(x.lab): Γ/Γ_exact (shear: first tenth; whole run; last tenth), Ω/Re ω_exact, against quads")
    for r in sort(x.R; by=r -> (r.wave, r.lh, r.kl))
        i = findfirst(t -> t.wave == r.wave && t.lh == r.lh && t.kl == r.kl && t.dir == "+x", Q)
        q = i === nothing ? (G1=NaN, G=NaN, O=NaN) : Q[i]
        @printf("  %-6s l/h %-5g kl %-5g kh %.3f   Γ %.4f (%.4f, %.4f)  Ω %.4f   | quads Γ %.4f Ω %.4f\n",
                r.wave, r.lh, r.kl, r.kh, grate(r), r.G, r.G9, r.O, grate(q), q.O)
    end
end

println("\n== the direction of the wave (quads, ℓ/h = 0.3): Γ/Γ_exact (shear: first tenth) and Ω/Re ω_exact")
for wave in ("sound", "shear"), kl in (0.05, 0.1, 0.2)
    R = filter(r -> r.wave == wave && r.lh == 0.3 && r.kl == kl, Q)
    isempty(R) && continue
    parts = String[]
    for dir in ("+x", "-x", "y")
        i = findfirst(r -> r.dir == dir, R)
        i === nothing && continue
        push!(parts, @sprintf("%s: Γ %.5f%s", dir, grate(R[i]), wave == "sound" ? @sprintf(", Ω %.5f", R[i].O) : ""))
    end
    @printf("  %-6s kℓ = %-5g kh = %.3f   %s\n", wave, kl, R[1].kh, join(parts, "   "))
end

if get(ENV, "QW_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    lhs = sort(unique(r.lh for r in vcat(Q, S)))
    cmap = get_cmap("viridis")
    col(lh) = cmap((findfirst(==(lh), lhs) - 1) / max(1, length(lhs) - 1))
    fig, axs = subplots(1, 3; figsize=(13, 3.9))
    panels = (("sound", :G, "\$\\Gamma/\\Gamma_{\\rm exact}\$, sound"),
              ("shear", :G, "\$\\Gamma/\\Gamma_{\\rm exact}\$, shear (first tenth)"),
              ("sound", :O, "\$\\Omega/{\\rm Re}\\,\\omega_{\\rm exact}\$, sound"))
    for (j, (wave, field, ttl)) in enumerate(panels)
        ax = axs[j]
        for (R0, mk, ls, lab) in vcat([(Q, "o", "-", "quads"), (S, "s", "--", "stars")],
                                      [(x.R, ("^", "v", "D", "P")[i], ":", x.lab) for (i, x) in enumerate(XS)])
            for lh in lhs
                R = sort(filter(r -> r.wave == wave && r.dir == "+x" && r.lh == lh, R0); by=r -> r.kh)
                isempty(R) && continue
                y = field === :O ? [r.O for r in R] : [grate(r) for r in R]
                ax.plot([r.kh for r in R], y, mk * ls; color=col(lh), mfc=R0 === Q ? col(lh) : "none",
                        ms=6, lw=1, label=(R0 === Q ? "\$\\ell/h=$lh\$" : nothing))
            end
            f = get(fits, (lab, wave), nothing)
            if f !== nothing
                x = range(0, 1; length=50)
                c = field === :O ? f.c2 : f.α
                isnan(c) || ax.plot(x, 1 .+ c .* x .^ 2, "k" * ls; lw=0.8)
            end
        end
        ax.axhline(1; color="gray", lw=0.6)
        ax.set_title(ttl; fontsize=10)
        ax.set_xlabel("\$kh\$")
    end
    axs[1].plot([], [], "ko-"; label="quads (filled, —)")
    axs[1].plot([], [], "ks--"; mfc="none", label="stars (open, - -)")
    for (i, x) in enumerate(XS)
        axs[1].plot([], [], "k" * ("^", "v", "D", "P")[i] * ":"; mfc="none", label="$(x.lab) (open, ⋯)")
    end
    fig.legend(axs[1].get_legend_handles_labels()...; loc="center right", fontsize=9, frameon=false)
    fig.tight_layout(; rect=(0, 0, 0.83, 1))
    fig.savefig(figpath(get(ENV, "QW_NAME", "quads_f1_waves") * ".png"); dpi=200)
    println("wrote ", figpath(get(ENV, "QW_NAME", "quads_f1_waves") * ".png"))
end

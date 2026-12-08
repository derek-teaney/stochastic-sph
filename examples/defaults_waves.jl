# defaults_waves.jl — stage 2 of docs/defaults_plan.tex: the window of the deterministic viscous
# step.  The plane waves of examples/sound.jl (nersc/campaign_defaults_s2.txt) against the exact
# Navier–Stokes modes (the record's omega_hydro, Gamma_hydro at rest).
#
# Reads:  the run records <ROOT>/<tag>/<tag>.toml (default ROOT = $SCRATCH/sph/defaults_s2): the
#         labels [numbers.cutoff] (ℓ/h, h/a, kh, kℓ, the kernel), [driver] dt, [outcome] omega,
#         Gamma, omega_hydro, Gamma_hydro; the set (c4h3, c4h2, c2h2) and the wave from the tag.
# Writes: to stdout the table of every run (Γ/Γ_exact, for shear also over the first and last
#         tenth of the run from <tag>_mode.csv, Ω/Re ω_exact, Δt and the limit that set it) and the
#         fits by set and wave (shear: the first-tenth rate, since long runs drift),
#             Γ/Γ_exact = 1 + α (kh)²,   Ω/Re ω_exact = 1 + c₂ (kh)²   (least squares through 1),
#         with the residuals by ℓ/h (nothing should depend on ℓ/h at fixed kh but through Δt);
#         with DW_TEX=<file> the LaTeX rows of the table; with DW_FIG=1 the figures
#         defaults_s2_gamma.png and defaults_s2_omega.png in SR_FIGDIR (needs PyPlot:
#         --project=.).
#
# The limits of Δt (src/ideal.jl compute_dt, CFL = 0.2, at T_rel = 1): acoustic 0.2 h/c_s,
# diffusive 0.2 h²/(η/s) (d = 2, ζ = 0), else the bound on the rate of the viscous step.  The
# run's Δt is t_end/n with n = ⌈t_end/Δt⌉, at most 1/n below the limit.
#
# Run:  julia --project=nersc examples/defaults_waves.jl [ROOT]
using TOML, Printf, Statistics

const ROOT = length(ARGS) >= 1 ? ARGS[1] : joinpath(ENV["SCRATCH"], "sph", "defaults_s2")

function load_runs(root)
    rs = []
    for d in sort(readdir(root))
        f = joinpath(root, d, d * ".toml")
        isfile(f) || continue
        r = TOML.parsefile(f)
        haskey(r, "outcome") && haskey(r["outcome"], "Gamma") || continue
        c = r["numbers"]["cutoff"]
        o = r["outcome"]
        m = match(r"^(c\d)h(\d)_(sound|shear)_lh([0-9.]+)_kl([0-9.]+)$", d)
        m === nothing && continue
        ηs = r["numbers"]["derived"]["eta_by_s"]
        h = r["numbers"]["fluid"]["ell"] / c["ell_over_h"]
        cs = sqrt(r["numbers"]["fluid"]["cs2"])
        dt = r["driver"]["dt"]
        steps = r["driver"]["steps"]
        lim = (acoustic=0.2 * h / cs, diffusive=0.2 * h^2 / ηs)
        lo = min(lim.acoustic, lim.diffusive)
        which = dt < lo * (1 - 1.5 / steps) ? "rate" : (lim.acoustic <= lim.diffusive ? "acoustic" : "diffusive")
        # at rest sound.jl records the exact modes as omega_hydro, Gamma_hydro (ω = (c_s²k² − Γ²)^½,
        # Γ = νk²/2 for sound, νk² for shear); in motion as omega_exact, Gamma_exact
        Ωx = get(o, "omega_exact", o["omega_hydro"])
        Γx = get(o, "Gamma_exact", o["Gamma_hydro"])
        Ωr = Ωx == 0 ? NaN : o["omega"] / Ωx
        # shear: the rate over the first and the last tenth of the run from <tag>_mode.csv (the
        # transverse momentum |M_y(k)|).  Long runs drift as the particle arrangement evolves;
        # the first tenth is the clean measure of the deterministic step.
        G1, G9 = NaN, NaN
        csv = joinpath(root, d, d * "_mode.csv")
        if m[3] == "shear" && isfile(csv)
            t, a = Float64[], Float64[]
            for (i, l) in enumerate(eachline(csv))
                i == 1 && continue
                v = parse.(Float64, split(l, ","))
                push!(t, v[1]); push!(a, hypot(v[8], v[9]))
            end
            n = length(t); j = max(2, (n - 1) ÷ 10 + 1)
            slope(x, y) = (xm = mean(x); sum((x .- xm) .* (log.(y) .- mean(log.(y)))) / sum((x .- xm) .^ 2))
            G1 = -slope(t[1:j], a[1:j]) / Γx
            G9 = -slope(t[end-j+1:end], a[end-j+1:end]) / Γx
        end
        push!(rs, (tag=d, set=m[1] * "h" * m[2], wave=m[3], lh=c["ell_over_h"], lh_nom=parse(Float64, m[4]),
                   kl=c["kell"], kl_nom=parse(Float64, m[5]), kh=c["kh"], ha=c["h_over_a"],
                   kernel=c["kernel"], G=o["Gamma"] / Γx, G1=G1, G9=G9, O=Ωr, dt=dt,
                   dt_h=dt / h, which=which, steps=steps, wall=get(o, "wall_s", NaN)))
    end
    return rs
end

rs = load_runs(ROOT)
println("defaults_waves.jl: $(length(rs)) runs in $ROOT")
println("\n== every run")
@printf("%-30s %6s %6s %6s %9s %9s %9s %9s %8s  %-9s %6s\n", "tag", "l/h", "kl", "kh", "G/Gex",
        "G1/Gex", "G9/Gex", "W/Wex", "dt/h", "dt limit", "steps")
for r in sort(rs; by=r -> (r.set, r.wave, r.lh_nom, r.kl_nom))
    @printf("%-30s %6.3g %6.3g %6.3g %9.5f %9.5f %9.5f %9.5f %8.4f  %-9s %6d\n", r.tag, r.lh, r.kl,
            r.kh, r.G, r.G1, r.G9, r.O, r.dt_h, r.which, r.steps)
end

# the fit y − 1 = c x², x = kh, through the point (0, 1)
function fit_k2(x, y)
    c = sum(x .^ 2 .* (y .- 1)) / sum(x .^ 4)
    res = y .- 1 .- c .* x .^ 2
    return c, res
end

println("\n== fits: Γ/Γ_exact = 1 + α (kh)², Ω/Re ω_exact = 1 + c₂ (kh)²; residuals by ℓ/h (×1e3)")
println("   (sound: the record's fit over the run; shear: the rate over the first tenth, G1; α_run is the")
println("    fit to the whole-run rate G, which long runs bias)")
# the rate the fits use: sound the record's, shear the first tenth's
grate(r) = r.wave == "shear" && !isnan(r.G1) ? r.G1 : r.G
fits = Dict()
for set in sort(unique(r.set for r in rs)), wave in ("sound", "shear")
    R = filter(r -> r.set == set && r.wave == wave, rs)
    isempty(R) && continue
    α, resG = fit_k2([r.kh for r in R], [grate(r) for r in R])
    line = @sprintf("%-6s %-6s α = %+.4f", set, wave, α)
    wave == "shear" && (line *= @sprintf("   (α_run = %+.4f)", fit_k2([r.kh for r in R], [r.G for r in R])[1]))
    if wave == "sound"
        c2, resO = fit_k2([r.kh for r in R], [r.O for r in R])
        line *= @sprintf("   c₂ = %+.5f", c2)
        fits[(set, wave)] = (α=α, c2=c2)
    else
        fits[(set, wave)] = (α=α, c2=NaN)
    end
    println(line)
    for lh in sort(unique(r.lh_nom for r in R))
        i = findall(r -> r.lh_nom == lh, R)
        @printf("        ℓ/h = %-5g  Γ residuals %s   (Δt: %s)\n", lh,
                join([@sprintf("%+.2f", 1e3 * resG[j]) for j in i], " "),
                join(unique(R[j].which for j in i), ", "))
    end
end

if haskey(ENV, "DW_TEX")
    open(ENV["DW_TEX"], "w") do io
        println(io, "% rows: set & wave & l/h & kl & kh & G/Gex (run) & G/Gex (first tenth) & W/Wex & dt/h & limit (examples/defaults_waves.jl)")
        for r in sort(rs; by=r -> (r.set, r.wave, r.lh_nom, r.kl_nom))
            Ω = isnan(r.O) ? "--" : @sprintf("%.4f", r.O)
            G1 = isnan(r.G1) ? "--" : @sprintf("%.4f", r.G1)
            @printf(io, "%s & %s & %g & %g & %.3f & %.4f & %s & %s & %.3f & %s \\\\\n", r.set, r.wave, r.lh_nom,
                    r.kl_nom, r.kh, r.G, G1, Ω, r.dt_h, r.which)
        end
    end
end

if get(ENV, "DW_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    sets = sort(unique(r.set for r in rs))
    lhs = sort(unique(r.lh_nom for r in rs))
    cmap = get_cmap("viridis")
    col(lh) = cmap((findfirst(==(lh), lhs) - 1) / max(1, length(lhs) - 1))
    for (name, field, waves, lab) in (("gamma", :G, ("sound", "shear"), "\$\\Gamma/\\Gamma_{\\rm exact}\$"),
                                      ("omega", :O, ("sound",), "\$\\Omega/{\\rm Re}\\,\\omega_{\\rm exact}\$"))
        fig, axs = subplots(length(waves), length(sets); figsize=(4 * length(sets), 3.4 * length(waves)),
                            squeeze=false, sharex=true)
        for (i, wave) in enumerate(waves), (j, set) in enumerate(sets)
            ax = axs[i, j]
            R = filter(r -> r.set == set && r.wave == wave, rs)
            for lh in lhs
                S = sort(filter(r -> r.lh_nom == lh, R); by=r -> r.kh)
                isempty(S) && continue
                if field === :G && wave == "shear"
                    # filled: the first tenth (fitted); open: the whole run (drifts in long runs)
                    ax.plot([r.kh for r in S], [r.G1 for r in S], "o-"; color=col(lh), label="\$\\ell/h=$lh\$")
                    ax.plot([r.kh for r in S], [r.G for r in S], "o"; mfc="none", color=col(lh), ms=7)
                else
                    ax.plot([r.kh for r in S], [getfield(r, field) for r in S], "o-"; color=col(lh),
                            label="\$\\ell/h=$lh\$")
                end
            end
            f = get(fits, (set, wave), nothing)
            if f !== nothing
                x = range(0, 1; length=50)
                c = field === :G ? f.α : f.c2
                ax.plot(x, 1 .+ c .* x .^ 2, "k:"; lw=0.8)
            end
            ax.axhline(1; color="gray", lw=0.6)
            # the whole-run C2 shear rates reach 2.7 (an instability of the lattice): clip
            field === :G && wave == "shear" && ax.set_ylim(0.85, 1.25)
            ax.set_title("$set, $wave"; fontsize=11)
            i == length(waves) && ax.set_xlabel("\$kh\$")
            j == 1 && ax.set_ylabel(lab)
        end
        hs, ls = axs[1, 1].get_legend_handles_labels()
        for a in axs; h_, l_ = a.get_legend_handles_labels(); length(l_) > length(ls) && ((hs, ls) = (h_, l_)); end
        fig.legend(hs, ls; loc="lower center", ncol=length(ls), fontsize=10, frameon=false)
        fig.tight_layout(; rect=(0, 0.07 * 2 / (length(waves) + 1), 1, 1))
        fig.savefig(figpath("defaults_s2_$name.png"); dpi=200)
    end
end

# defaults_waves.jl — stage 2 of docs/defaults_plan.tex: the window of the deterministic viscous
# step.  The plane waves of examples/sound.jl (nersc/campaign_defaults_s2.txt) against the exact
# Navier–Stokes modes (the record's omega_hydro, Gamma_hydro at rest).
#
# Reads:  the run records <ROOT>/<tag>/<tag>.toml (default ROOT = $SCRATCH/sph/defaults_s2): the
#         labels [numbers.cutoff] (ℓ/h, h/a, kh, kℓ, the kernel), [driver] dt, [outcome] omega,
#         Gamma, omega_hydro, Gamma_hydro; the set (c4h3, c4h2, c2h2) and the wave from the tag.
# Writes: to stdout the table of every run (Γ/Γ_exact, Ω/Re ω_exact, Δt and the limit that set
#         it) and the fits by set and wave,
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
        push!(rs, (tag=d, set=m[1] * "h" * m[2], wave=m[3], lh=c["ell_over_h"], lh_nom=parse(Float64, m[4]),
                   kl=c["kell"], kl_nom=parse(Float64, m[5]), kh=c["kh"], ha=c["h_over_a"],
                   kernel=c["kernel"], G=o["Gamma"] / Γx, O=Ωr, dt=dt,
                   dt_h=dt / h, which=which, steps=steps, wall=get(o, "wall_s", NaN)))
    end
    return rs
end

rs = load_runs(ROOT)
println("defaults_waves.jl: $(length(rs)) runs in $ROOT")
println("\n== every run")
@printf("%-30s %6s %6s %6s %9s %9s %8s  %-9s %6s\n", "tag", "l/h", "kl", "kh", "G/Gex", "W/Wex",
        "dt/h", "dt limit", "steps")
for r in sort(rs; by=r -> (r.set, r.wave, r.lh_nom, r.kl_nom))
    @printf("%-30s %6.3g %6.3g %6.3g %9.5f %9.5f %8.4f  %-9s %6d\n", r.tag, r.lh, r.kl, r.kh, r.G,
            r.O, r.dt_h, r.which, r.steps)
end

# the fit y − 1 = c x², x = kh, through the point (0, 1)
function fit_k2(x, y)
    c = sum(x .^ 2 .* (y .- 1)) / sum(x .^ 4)
    res = y .- 1 .- c .* x .^ 2
    return c, res
end

println("\n== fits: Γ/Γ_exact = 1 + α (kh)², Ω/Re ω_exact = 1 + c₂ (kh)²; residuals by ℓ/h (×1e3)")
fits = Dict()
for set in sort(unique(r.set for r in rs)), wave in ("sound", "shear")
    R = filter(r -> r.set == set && r.wave == wave, rs)
    isempty(R) && continue
    α, resG = fit_k2([r.kh for r in R], [r.G for r in R])
    line = @sprintf("%-6s %-6s α = %+.4f", set, wave, α)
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
        println(io, "% rows: set & wave & l/h & kl & kh & G/Gex & W/Wex & dt/h & limit (examples/defaults_waves.jl)")
        for r in sort(rs; by=r -> (r.set, r.wave, r.lh_nom, r.kl_nom))
            Ω = isnan(r.O) ? "--" : @sprintf("%.4f", r.O)
            @printf(io, "%s & %s & %g & %g & %.3f & %.4f & %s & %.3f & %s \\\\\n", r.set, r.wave, r.lh_nom,
                    r.kl_nom, r.kh, r.G, Ω, r.dt_h, r.which)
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
                ax.plot([r.kh for r in S], [getfield(r, field) for r in S], "o-"; color=col(lh),
                        label="\$\\ell/h=$lh\$")
            end
            f = get(fits, (set, wave), nothing)
            if f !== nothing
                x = range(0, 1; length=50)
                c = field === :G ? f.α : f.c2
                ax.plot(x, 1 .+ c .* x .^ 2, "k:"; lw=0.8)
            end
            ax.axhline(1; color="gray", lw=0.6)
            ax.set_title("$set, $wave"; fontsize=10)
            i == length(waves) && ax.set_xlabel("\$kh\$")
            j == 1 && ax.set_ylabel(lab)
        end
        axs[1, end].legend(; fontsize=9)
        fig.tight_layout()
        fig.savefig(figpath("defaults_s2_$name.png"); dpi=200)
    end
end

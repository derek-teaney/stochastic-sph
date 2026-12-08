# mode_analysis.jl — docs/kernel_dynamics.tex, A1–A3: every measured correlator projected on
# the exact linearized modes of the moving fluid, the three modes fitted at every recorded k.
#
# For a wave vector k the measured C(k,τ) = ⟨U_k(t+τ) U_k†(t)⟩, U = (E, M_x, M_y), projected
# on mode n (shear, sound with the flow, sound against it) with its exact eigenvector δβ_n at
# the bath (src/linear_modes.jl; the matrices are complex symmetric, so δβ_nᵀ is the left
# eigenvector):
#     c_n(τ) = δβ_nᵀ C(k,τ) δβ_n*,     c_n(τ)/c_n(0) = e^{−iω_n τ}   (hydrodynamics).
# On the window where the mean has |c_n/c_n(0)| > 0.25 (the same window for every jackknife
# sample): Ω_n = −d arg c_n/dτ, Γ_n = −d ln|c_n|/dτ (least squares), against the exact
# ω_n and the first order ω_n^(1).
#
# Also per mode:
#   the purity: the cross terms |δβ_mᵀ C δβ_n*| / √|c_m(0) c_n(0)|, m ≠ n, at τ = 0 and the
#     largest over the window of mode n;
#   the tail: √⟨|c_n/c_n(0)|²⟩ over the second half of the lags (τ ∈ [τ_max/2, τ_max]), with
#     the jackknife error; the noise and any late ringing; beside it the same for
#     e^{−Γτ} of hydrodynamics (tail_exact) and of the fit (tail_fit).
#
# The run sets come from a manifest (A2; docs/kernel_dynamics_sets.toml).  The state
# (T_rel, v: the bath of the HMC start, or the conserved totals), η/s, c_s² and T_scale are
# read from each set's runs, old units and new alike (A3).  The check of A3: sets in other
# units at the same s_a, v0, h/a (the old ssmw and C2) have the same exact modes.
#
# Output (MODE_OUT, default $SCRATCH/sph/hastings_kernel/modes):
#   <campaign>_<dir>_modes.csv per set, all_modes[_s<sa>].csv, and the figures
#   modes_gamma_s<sa>.png   Γ/Γ_exact against kh, the three modes (rows), v0 and direction
#                           (columns), one colour per line
#   modes_omega_s<sa>.png   the phase velocity Ω/k likewise, the exact Re ω/k dashed
#   modes_tail_s<sa>.png    the tail of each mode at the smallest k
#
# Run (login node): julia --project examples/mode_analysis.jl [manifest]
#   MODE_SA=16 (one s_a only), MODE_LINES="C2,C4" (some lines only)
using PyPlot, StaticArrays, LinearAlgebra, Printf, Random, HDF5, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const MANIFEST = length(ARGS) > 0 ? ARGS[1] :
                 joinpath(@__DIR__, "..", "docs", "kernel_dynamics_sets.toml")
const OUT = get(ENV, "MODE_OUT", joinpath(ENV["SCRATCH"], "sph", "hastings_kernel", "modes"))
const SAONLY = haskey(ENV, "MODE_SA") ? parse(Int, ENV["MODE_SA"]) : nothing
const LINES = haskey(ENV, "MODE_LINES") ? split(ENV["MODE_LINES"], ",") : nothing
mkpath(OUT)

const MODES = (:shear, :sound_plus, :sound_minus)
const MODENAME = Dict(:shear => "shear", :sound_plus => "sound +", :sound_minus => "sound −")
const WCUT = 0.25

# least-squares slope
function slope(x, z)
    xm = mean_(x)
    return sum((x .- xm) .* (z .- mean_(z))) / sum(abs2, x .- xm)
end

# ── the sets of the manifest ────────────────────────────────────────────────────────────
man = TOML.parsefile(MANIFEST)
sets = []
for ln in man["line"]
    LINES === nothing || ln["label"] in LINES || continue
    for sa in ln["sa"], v in ln["v"]
        SAONLY === nothing || sa == SAONLY || continue
        d = replace(ln["dir"], "{sa}" => string(sa), "{v}" => v)
        push!(sets, (; line=ln["label"], campaign=ln["campaign"],
                     root=joinpath(ENV["SCRATCH"], "sph", ln["root"]), dir=d,
                     kernel=ln["kernel"], ha=ln["ha"], H=ln["H"], commits=ln["commits"],
                     colour=ln["colour"], sa, v0=parse(Float64, v)))
    end
end
println("manifest $MANIFEST: $(length(sets)) sets")

# ── A1: the projections and the fits ────────────────────────────────────────────────────
rows = []
for s in sets
    r = load_set(s.line * " v=$(s.v0) s$(s.sa)", [s.dir], s.v0, s.colour, s.root; strict=false)
    if r === nothing
        println("  $(s.campaign)/$(s.dir): no complete runs, skipped")
        continue
    end
    cms = unique(run_commit.(r.files))
    all(c -> c in s.commits, cms) ||
        @warn "$(s.dir): run commits $cms, manifest $(s.commits)"
    setrows = []
    for dir in (:par, :perp), j in 1:3
        haskey(r.C, (dir, j)) || continue
        c = r.C[(dir, j)]
        kv = c.k
        m = bath_modes(r.Trel, r.v, r.etas, kv)
        idx = [mode_index(m, n) for n in MODES]
        B = m.beta                                    # exact δβ_n in columns
        X(C, a, b) = [transpose(B[:, a]) * C[:, :, i] * conj(B[:, b]) for i in axes(C, 3)]
        c0 = Dict(a => X(c.C, a, a)[1] for a in idx)
        nτ = length(c.τ)
        itail = (nτ ÷ 2):nτ
        for (mn, a) in zip(MODES, idx)
            y0 = X(c.C, a, a) ./ c0[a]
            iend = findfirst(i -> abs(y0[i]) < WCUT, eachindex(y0))
            it = 2:(iend === nothing ? nτ : iend - 1)
            ok = length(it) >= 3
            τ = c.τ[it]
            fΩ(C) = (P = X(C, a, a); -slope(τ, unwrap(angle.(P[it] ./ P[1]))))
            fΓ(C) = (P = X(C, a, a); -slope(τ, log.(abs.(P[it] ./ P[1]))))
            ftail(C) = (P = X(C, a, a); sqrt(mean_(abs2.(P[itail] ./ P[1]))))
            Ω, dΩ = ok ? jack(fΩ, c.Cs) : (NaN, NaN)
            Γ, dΓ = ok ? jack(fΓ, c.Cs) : (NaN, NaN)
            tl, dtl = jack(ftail, c.Cs)
            # the same measure for a single exponential: hydrodynamics, and the fit
            τt = c.τ[itail]
            tailx = sqrt(mean_(exp.(-2 * -imag(m.omega[a]) .* τt)))
            tailf = ok ? sqrt(mean_(exp.(-2Γ .* τt))) : NaN
            # the purity: the cross terms with the other two modes
            p0 = 0.0
            pw = 0.0
            for b in idx
                b == a && continue
                nrm = sqrt(abs(c0[a] * c0[b]))
                xab = abs.(X(c.C, b, a)) ./ nrm
                p0 = max(p0, xab[1])
                pw = max(pw, maximum(xab[it]; init=0.0))
            end
            ω = m.omega[a]
            ω1 = m.omega1[a]
            row = (; set=s.campaign * "/" * s.dir, line=s.line, campaign=s.campaign,
                   kernel=s.kernel, H=s.H, ha=s.ha, sa=s.sa, v0=s.v0, v=r.v, Trel=r.Trel,
                   etas=r.etas, nu=r.etas / r.Trel, cs2=r.cs2, Tscale=r.Tscale,
                   commit=join(cms, "+"), nruns=r.n, dir=dir, j=j, k=norm(kv),
                   kh=norm(kv) * r.h, mode=mn, Omega=Ω, dOmega=dΩ, Gamma=Γ, dGamma=dΓ,
                   Re_omega=real(ω), Gamma_exact=-imag(ω), Re_omega1=real(ω1),
                   Gamma1=-imag(ω1), tau_w=ok ? τ[end] : NaN, purity0=p0, purity_w=pw,
                   tail=tl, dtail=dtl, tail_exact=tailx, tail_fit=tailf,
                   tau_max=c.τ[end])
            push!(setrows, row)
        end
    end
    tag = s.campaign * "_" * s.dir
    open(joinpath(OUT, tag * "_modes.csv"), "w") do io
        println(io, join(string.(keys(setrows[1])), ","))
        for q in setrows
            println(io, join([x isa AbstractString || x isa Symbol ? string(x) :
                              x isa Integer ? string(x) : @sprintf("%.6g", x) for x in values(q)], ","))
        end
    end
    append!(rows, setrows)
end
open(joinpath(OUT, "all_modes" * (SAONLY === nothing ? "" : "_s$SAONLY") * ".csv"), "w") do io
    println(io, join(string.(keys(rows[1])), ","))
    for q in rows
        println(io, join([x isa AbstractString || x isa Symbol ? string(x) :
                          x isa Integer ? string(x) : @sprintf("%.6g", x) for x in values(q)], ","))
    end
end

# ── the table on the terminal ───────────────────────────────────────────────────────────
println("\nΓ/Γ_exact (Γ/Γ_first), Ω/k (exact), purity at 0 / in the window, tail (fit, hydro); kh, mode")
for q in rows
    @printf("%-14s s%-2d v=%.1f %-4s kh=%.2f %-11s Γ/Γx=%6.2f±%.2f (Γ/Γ1=%6.2f)  Ω/k=%+.3f±%.3f (%+.3f)  pur=%.2f/%.2f  tail=%.3f±%.3f (%.3f, %.3f)  τw=%.1f\n",
            q.line, q.sa, q.v0, q.dir, q.kh, MODENAME[q.mode], q.Gamma / q.Gamma_exact,
            q.dGamma / q.Gamma_exact, q.Gamma / q.Gamma1,
            q.Omega / q.k, q.dOmega / q.k, q.Re_omega / q.k, q.purity0, q.purity_w,
            q.tail, q.dtail, q.tail_fit, q.tail_exact, q.tau_w)
end

# ── A3: the state of each set, and the check of the units ───────────────────────────────
println("\nthe state read from the runs (A3)")
for s in unique([(q.set, q.line, q.sa, q.v0, q.ha, q.Trel, q.v, q.etas, q.nu, q.cs2, q.Tscale)
                 for q in rows])
    @printf("  %-36s %-12s s%-2d v0=%.1f h/a=%d  T_rel=%7.2f v=%.4f η/s=%.5f ν=%.6e c_s²=%.2f T_scale=%.4f\n",
            s...)
end
println("\nthe check: sets in other units at the same s_a, v0, h/a, kh, mode (the exact ω)")
for g in unique([(q.sa, q.v0, q.ha, q.dir, q.j, q.mode) for q in rows])
    qs = [q for q in rows if (q.sa, q.v0, q.ha, q.dir, q.j, q.mode) == g]
    length(unique(round.([q.Tscale for q in qs]; digits=8))) > 1 || continue
    ω = [complex(q.Re_omega, -q.Gamma_exact) for q in qs]
    @printf("  s%-2d v0=%.1f h/a=%d %-4s k%d %-11s max |Δω|/|ω| = %.2e over %d sets\n",
            g[1], g[2], g[3], g[4], g[5], MODENAME[g[6]],
            maximum(abs(x - ω[1]) for x in ω) / abs(ω[1]), length(qs))
end

# ── figures ─────────────────────────────────────────────────────────────────────────────
lines = unique([q.line for q in rows])
colour = Dict(s.line => s.colour for s in sets)
cols = [(0.0, :par), (0.0, :perp), (0.8, :par), (0.8, :perp)]
coltitle(v, d) = v == 0 ? (d === :par ? "v0 = 0, k ∥ x" : "v0 = 0, k ∥ y") :
                 (d === :par ? "v0 = 0.8, k along the flow" : "v0 = 0.8, k transverse")
for sa in unique([q.sa for q in rows])
    for (what, f, ylab, ref) in
        (("gamma", q -> (q.Gamma / q.Gamma_exact, q.dGamma / q.Gamma_exact), "Γ / Γ_exact", 1.0),
         ("omega", q -> (q.Omega / q.k, q.dOmega / q.k), "Ω / k  (exact: dashed)", nothing))
        fig, axs = subplots(3, 4; figsize=(16, 10.5), squeeze=false)
        for (im_, mn) in enumerate(MODES), (ic, (v0, d)) in enumerate(cols)
            ax = axs[im_, ic]
            for (il, l) in enumerate(lines)
                qs = sort([q for q in rows if q.sa == sa && q.line == l && q.v0 == v0 &&
                           q.dir === d && q.mode === mn]; by=q -> q.kh)
                isempty(qs) && continue
                yv = [f(q) for q in qs]
                ax.errorbar([q.kh for q in qs] .+ 0.012 * (il - (length(lines) + 1) / 2),
                            first.(yv); yerr=last.(yv), fmt="o-", ms=4, capsize=2,
                            color=colour[l], label=l)
                ref === nothing && ax.plot([q.kh for q in qs], [q.Re_omega / q.k for q in qs], "--";
                                           color=colour[l], lw=1)
            end
            ref === nothing || ax.axhline(ref; color="k", lw=0.5)
            ax.set_title("$(MODENAME[mn]): $(coltitle(v0, d))"; fontsize=9)
            ic == 1 && ax.set_ylabel(ylab)
            im_ == 3 && ax.set_xlabel("kh")
            what == "gamma" && ax.set_ylim(bottom=0)
        end
        axs[1, 1].legend(; fontsize=7)
        fig.suptitle("mode_analysis.jl, s_a = $sa: the projection on the exact modes, fit on |c/c(0)| > $WCUT"; fontsize=10)
        tight_layout(rect=(0, 0, 1, 0.97))
        savefig(joinpath(OUT, "modes_$(what)_s$(sa).png"); dpi=200)
        close()
    end
    # the tail at the smallest k: one group per mode and column, one bar per line
    fig, axs = subplots(1, 4; figsize=(16, 4), squeeze=false, sharey=true)
    for (ic, (v0, d)) in enumerate(cols)
        ax = axs[1, ic]
        for (il, l) in enumerate(lines), (im_, mn) in enumerate(MODES)
            qs = [q for q in rows if q.sa == sa && q.line == l && q.v0 == v0 && q.dir === d &&
                  q.mode === mn && q.j == 1]
            isempty(qs) && continue
            q = qs[1]
            x = im_ + 0.8 * (il - (length(lines) + 1) / 2) / length(lines)
            ax.bar(x, q.tail; width=0.8 / length(lines), yerr=q.dtail, color=colour[l],
                   label=im_ == 1 ? l : nothing, capsize=2)
            ax.plot([x], [q.tail_fit], "k_"; ms=8, mew=2)
            ax.plot([x], [q.tail_exact], "r_"; ms=8, mew=2)
        end
        ax.set_xticks(1:3)
        ax.set_xticklabels([MODENAME[m] for m in MODES])
        ax.set_title(coltitle(v0, d) * ", smallest k"; fontsize=9)
    end
    axs[1, 1].set_ylabel("tail √⟨|c/c(0)|²⟩, τ ∈ [τmax/2, τmax]\n(black: the fit e^{−Γτ}; red: hydrodynamics)")
    axs[1, 1].legend(; fontsize=7)
    tight_layout()
    savefig(joinpath(OUT, "modes_tail_s$(sa).png"); dpi=200)
    close()
end
println("\nwritten to $OUT")

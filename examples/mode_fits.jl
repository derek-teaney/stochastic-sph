# mode_fits.jl — docs/kernel_dynamics.tex, sec:c4fits: one line of the manifest (default C4,
# ω, h/a = 2) in detail.  The fits of the three modes themselves, and the comparison of the
# damping Γ and the frequency Ω across s_a, v0 and direction.
#
# The projection and the fit are those of mode_analysis.jl: c_n(τ) = δβ_nᵀ C(k,τ) δβ_n* with
# the exact δβ_n at the bath; on the window |c_n/c_n(0)| > 0.25, Ω_n = −d arg c_n/dτ and
# Γ_n = −d ln|c_n|/dτ; jackknife over the runs.
#
# The test of the moving fluid: is it the fluid at rest, boosted, with the measured
# (renormalized) coefficients?  From the fits at v0 = 0 (k along x and y together) the
# dispersion at rest, as a function of the wave number q:
#     shear   Γ(q) = q² [a + b ln(qh)],
#     sound   ω'(q) = ±c(q) q − iΓ_s(q),   c(q) = c0 + c2 (qh)²,   Γ_s(q) = q² [a_s + b_s ln(qh)].
# For a lab wave vector k at v0 = 0.8 the lab frequency ω (complex) solves
#     ω' = γ(ω − v k_x),   q_x = γ(k_x − v ω),   q_y = k_y,   ω' = ω'(q),   q = √(q·q),
# the rest-frame dispersion at the rest-frame wave vector of the lab wave.  With the
# hydrodynamic coefficients this gives the first-order modes of the moving fluid (checked).
# The prediction carries the jackknife of the runs at rest.
#
# Output (MODE_OUT, default $SCRATCH/sph/hastings_kernel/modes):
#   fits_<label>_s<sa>_v<v0>.png   the projections and their fits, demodulated by the exact
#                                  frequency (hydrodynamics: e^{−Γτ}, real); rows the three
#                                  modes, columns k along x (or the flow), then along y
#   boost_<label>.png              per s_a: the dispersion at rest (Γ/(νq²), c/c_s), and at
#                                  v0 = 0.8 Γ / Γ_boost and (Ω − Ω_boost)/k against the
#                                  rest-frame qh
#   mode_fits_<label>.csv          the fits, and the prediction of the boost
#
# Run (login node): julia --project examples/mode_fits.jl [label] [manifest]
using PyPlot, StaticArrays, LinearAlgebra, Printf, Random, HDF5, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const LABEL = length(ARGS) > 0 ? ARGS[1] : "C4"
const MANIFEST = length(ARGS) > 1 ? ARGS[2] :
                 joinpath(@__DIR__, "..", "docs", "kernel_dynamics_sets.toml")
const OUT = get(ENV, "MODE_OUT", joinpath(ENV["SCRATCH"], "sph", "hastings_kernel", "modes"))
const TAG = replace(LABEL, r"[^A-Za-z0-9]+" => "")
mkpath(OUT)

const MODES = (:shear, :sound_plus, :sound_minus)
const MODENAME = Dict(:shear => "shear", :sound_plus => "sound +", :sound_minus => "sound −")
const WCUT = 0.25

function slope(x, z)
    xm = mean_(x)
    return sum((x .- xm) .* (z .- mean_(z))) / sum(abs2, x .- xm)
end

# the jackknife samples of f over the runs: the value on all runs, and the n samples
function jsamples(f, Cs)
    n = length(Cs)
    tot = sum(Cs)
    return f(tot / n), [f((tot - Cs[i]) / (n - 1)) for i in 1:n]
end
jerr(vals) = sqrt((length(vals) - 1) / length(vals) * sum(abs2, vals .- mean_(vals)))

# weighted least squares, y ≈ A p
wls(A, y, w) = (A .* sqrt.(w)) \ (y .* sqrt.(w))

# ── the sets of the line ────────────────────────────────────────────────────────────────
man = TOML.parsefile(MANIFEST)
ln = only([l for l in man["line"] if l["label"] == LABEL])
root = joinpath(ENV["SCRATCH"], "sph", ln["root"])

# fit of every mode, k, direction; the curves kept for the figures
fits = Dict()
info = Dict()
for sa in ln["sa"], v in ln["v"]
    d = replace(ln["dir"], "{sa}" => string(sa), "{v}" => v)
    v0 = parse(Float64, v)
    r = load_set("$LABEL v=$v0 s$sa", [d], v0, ln["colour"], root; strict=false)
    r === nothing && error("$d: no complete runs")
    info[(sa, v0)] = (; r.Trel, r.v, r.etas, r.h, r.n, r.cs2, r.Tscale, dir=d,
                      commit=join(unique(run_commit.(r.files)), "+"))
    for dir in (:par, :perp), j in 1:3
        c = r.C[(dir, j)]
        kv = SVector{2}(c.k)
        m = bath_modes(r.Trel, r.v, r.etas, kv)
        B = m.beta
        X(C, a) = [transpose(B[:, a]) * C[:, :, i] * conj(B[:, a]) for i in axes(C, 3)]
        for mn in MODES
            a = mode_index(m, mn)
            yall = X(c.C, a)
            y = yall ./ yall[1]
            iend = findfirst(i -> abs(y[i]) < WCUT, eachindex(y))
            it = 2:(iend === nothing ? length(y) : iend - 1)
            τ = c.τ[it]
            fΩ(C) = (P = X(C, a); -slope(τ, unwrap(angle.(P[it] ./ P[1]))))
            fΓ(C) = (P = X(C, a); -slope(τ, log.(abs.(P[it] ./ P[1]))))
            fy(C) = (P = X(C, a); P ./ P[1])
            Ω, Ωs = jsamples(fΩ, c.Cs)
            Γ, Γs = jsamples(fΓ, c.Cs)
            _, ys = jsamples(fy, c.Cs)
            # the phase of the fit at τ = 0 (the intercepts), for the figure
            φ0 = mean_(unwrap(angle.(y[it])) .+ Ω .* τ)
            l0 = mean_(log.(abs.(y[it])) .+ Γ .* τ)
            fits[(sa, v0, dir, j, mn)] = (; k=kv, kh=norm(kv) * r.h, τall=c.τ, y, ys,
                                          τw=(c.τ[it[1]], c.τ[it[end]]), Ω, Ωs, Γ, Γs,
                                          dΩ=jerr(Ωs), dΓ=jerr(Γs), φ0, l0,
                                          ω=m.omega[mode_index(m, mn)],
                                          ω1=m.omega1[mode_index(m, mn)])
        end
    end
end
SAS = ln["sa"]
VS = [parse(Float64, v) for v in ln["v"]]
# a line at rest only: the fits and the csv, no boost
HASV = 0.8 in VS

# ── the figures of the fits ─────────────────────────────────────────────────────────────
for sa in SAS, v0 in VS
    fig, axs = subplots(3, 6; figsize=(21, 9.5), squeeze=false)
    for (im_, mn) in enumerate(MODES), (ic, (dir, j)) in enumerate([(d, j) for d in (:par, :perp) for j in 1:3])
        f = fits[(sa, v0, dir, j, mn)]
        ax = axs[im_, ic]
        τmax = min(f.τall[end], 2.2 * f.τw[2])
        sel = f.τall .<= τmax
        τ = f.τall[sel]
        ax.axvspan(f.τw...; color="0.92")
        # demodulated by the exact frequency: hydrodynamics is then e^{−Γτ}, real
        ph = exp.(im .* real(f.ω) .* τ)
        z = f.y[sel] .* ph
        zs = [q[sel] .* ph for q in f.ys]
        n = length(zs)
        for (part, col, lab) in ((real, "C0", "Re"), (imag, "C2", "Im"), (abs, "0.4", "| |"))
            dz = sqrt.((n - 1) / n .* sum(abs2.(part.(q) .- part.(z)) for q in zs))
            ax.fill_between(τ, part.(z) .- dz, part.(z) .+ dz; color=col, alpha=0.3, lw=0)
            ax.plot(τ, part.(z); color=col, lw=1, label="$lab c/c(0)·e^{iRe ω τ}")
        end
        zf = exp.(f.l0 .- f.Γ .* τ .+ im .* (f.φ0 .- (f.Ω - real(f.ω)) .* τ))
        ax.plot(τ, real.(zf), "k--"; lw=1, label="fit")
        ax.plot(τ, imag.(zf), "k--"; lw=0.8)
        ax.plot(τ, exp.(imag(f.ω) .* τ), "r:"; lw=1.4, label="hydro (exact)")
        ax.axhline(0; color="k", lw=0.4)
        ax.set_ylim(-0.6, 1.05)
        dname = dir === :par ? (v0 == 0 ? "k∥x" : "k along") : (v0 == 0 ? "k∥y" : "k transv.")
        ax.set_title(@sprintf("%s, %s, kh=%.2f\nΓ=%.4f±%.4f (hydro %.4f), Ω/k=%+.3f (%+.3f)",
                              MODENAME[mn], dname, f.kh, f.Γ, f.dΓ, -imag(f.ω),
                              f.Ω / norm(f.k), real(f.ω) / norm(f.k)); fontsize=8)
        im_ == 3 && ax.set_xlabel("τ")
    end
    axs[1, 1].legend(; fontsize=7, loc="lower left")
    fig.suptitle("mode_fits.jl: $LABEL ($(ln["dir"])), s_a = $sa, v0 = $v0, $(info[(sa, v0)].n) runs, " *
                 "commit $(info[(sa, v0)].commit); window |c/c(0)| > $WCUT shaded"; fontsize=10)
    tight_layout(rect=(0, 0, 1, 0.97))
    savefig(joinpath(OUT, "fits_$(TAG)_s$(sa)_v$(v0).png"); dpi=200)
    close()
end

# ── the dispersion at rest, per jackknife sample ────────────────────────────────────────
# returns the parameters (a, b, a_s, b_s, c0, c2) from the fits at v0 = 0 of sample s
# (s = 0: all runs)
function rest_dispersion(sa, s)
    h = info[(sa, 0.0)].h
    get(f, q) = s == 0 ? getfield(f, q) : getfield(f, Symbol(q, :s))[s]
    rows_sh = [fits[(sa, 0.0, d, j, :shear)] for d in (:par, :perp), j in 1:3][:]
    rows_s = [fits[(sa, 0.0, d, j, mn)] for d in (:par, :perp), j in 1:3,
              mn in (:sound_plus, :sound_minus)][:]
    q(f) = norm(f.k)
    A = hcat(ones(6), [log(q(f) * h) for f in rows_sh])
    y = [get(f, :Γ) / q(f)^2 for f in rows_sh]
    w = [(q(f)^2 / f.dΓ)^2 for f in rows_sh]
    ab = wls(A, y, w)
    A = hcat(ones(12), [log(q(f) * h) for f in rows_s])
    y = [get(f, :Γ) / q(f)^2 for f in rows_s]
    w = [(q(f)^2 / f.dΓ)^2 for f in rows_s]
    abs_ = wls(A, y, w)
    A = hcat(ones(12), [(q(f) * h)^2 for f in rows_s])
    y = [abs(get(f, :Ω)) / q(f) for f in rows_s]
    w = [(q(f) / f.dΩ)^2 for f in rows_s]
    cc = wls(A, y, w)
    return (; a=ab[1], b=ab[2], as=abs_[1], bs=abs_[2], c0=cc[1], c2=cc[2], h)
end

# the hydrodynamic dispersion in the same form (the check): ν q², (1/2)·(sound) from the
# first-order modes at rest
function hydro_dispersion(sa)
    f = fits[(sa, 0.0, :par, 1, :shear)]
    g = fits[(sa, 0.0, :par, 1, :sound_plus)]
    q = norm(f.k)
    return (; a=-imag(f.ω1) / q^2, b=0.0, as=-imag(g.ω1) / q^2, bs=0.0,
            c0=sqrt(info[(sa, 0.0)].cs2), c2=0.0, h=info[(sa, 0.0)].h)
end

# the lab frequency of mode mn at the lab wave vector k for the fluid moving at v along x,
# given the dispersion at rest p; Newton from the guess ω0
function boosted(p, mn, k, v, ω0)
    γ = 1 / sqrt(1 - v^2)
    sgn = sign(γ * (real(ω0) - v * k[1]))
    function F(ω)
        ωr = γ * (ω - v * k[1])
        q = sqrt(complex(γ * (k[1] - v * ω))^2 + k[2]^2)
        lq = log(q * p.h)
        mn === :shear && return ωr + im * q^2 * (p.a + p.b * lq)
        return ωr - sgn * (p.c0 + p.c2 * (q * p.h)^2) * q + im * q^2 * (p.as + p.bs * lq)
    end
    ω = complex(ω0)
    for _ in 1:50
        ε = 1e-7 * abs(ω) + 1e-12
        dω = -F(ω) * ε / (F(ω + ε) - F(ω))
        ω += dω
        abs(dω) < 1e-13 * abs(ω) && break
    end
    return ω
end

# ── the boost: measured at v0 = 0.8 against the fluid at rest, boosted ─────────────────
rows = []
for sa in (HASV ? SAS : [])
    v = info[(sa, 0.8)].v
    p = rest_dispersion(sa, 0)
    nj = info[(sa, 0.0)].n
    ps = [rest_dispersion(sa, s) for s in 1:nj]
    ph = hydro_dispersion(sa)
    @printf("\ns_a = %d, the dispersion at rest: Γ_shear/q² = %.4e + %.4e ln(qh), Γ_sound/q² = %.4e + %.4e ln(qh), c = %.4f %+.4f (qh)²  (hydro: %.4e, %.4e, %.4f)\n",
            sa, p.a, p.b, p.as, p.bs, p.c0, p.c2, ph.a, ph.as, ph.c0)
    @printf("  jackknife errors: %.1e %.1e %.1e %.1e %.4f %.4f\n",
            (jerr([getfield(q, s) for q in ps]) for s in (:a, :b, :as, :bs, :c0, :c2))...)
    for dir in (:par, :perp), j in 1:3, mn in MODES
        f = fits[(sa, 0.8, dir, j, mn)]
        ωp = boosted(p, mn, f.k, v, f.ω)
        ωps = [boosted(q, mn, f.k, v, f.ω) for q in ps]
        ωh = boosted(ph, mn, f.k, v, f.ω)
        γ = 1 / sqrt(1 - v^2)
        qr = sqrt((γ * (f.k[1] - v * real(f.ω)))^2 + f.k[2]^2)
        push!(rows, (; sa, dir, j, mode=mn, kh=f.kh, qh=qr * p.h, k=norm(f.k),
                     Gamma=f.Γ, dGamma=f.dΓ, Omega=f.Ω, dOmega=f.dΩ,
                     Gamma_exact=-imag(f.ω), Gamma1=-imag(f.ω1), Re_omega=real(f.ω),
                     Gamma_boost=-imag(ωp), dGamma_boost=jerr(-imag.(ωps)),
                     Omega_boost=real(ωp), dOmega_boost=jerr(real.(ωps)),
                     Gamma_hcheck=-imag(ωh), Omega_hcheck=real(ωh)))
    end
end

println("\nv0 = 0.8: measured against the fluid at rest boosted (and the check: hydro boosted vs first order)")
for q in rows
    @printf("s%-2d %-4s kh=%.2f qh=%.2f %-11s Γ/Γx = %5.2f±%.2f  boost %5.2f±%.2f  (Δ = %+.1fσ)   Ω/k = %+.4f±%.4f  boost %+.4f±%.4f  exact %+.4f   check Γ %.4f/%.4f Ω %.5f/%.5f\n",
            q.sa, q.dir, q.kh, q.qh, MODENAME[q.mode], q.Gamma / q.Gamma_exact,
            q.dGamma / q.Gamma_exact, q.Gamma_boost / q.Gamma_exact,
            q.dGamma_boost / q.Gamma_exact,
            (q.Gamma - q.Gamma_boost) / hypot(q.dGamma, q.dGamma_boost),
            q.Omega / q.k, q.dOmega / q.k, q.Omega_boost / q.k, q.dOmega_boost / q.k,
            q.Re_omega / q.k, q.Gamma_hcheck / q.Gamma1, 1.0, q.Omega_hcheck / q.Re_omega, 1.0)
end

open(joinpath(OUT, "mode_fits_$(TAG).csv"), "w") do io
    println(io, "sa,v0,dir,j,mode,kh,k,Omega,dOmega,Gamma,dGamma,Re_omega,Gamma_exact,Re_omega1,Gamma1")
    for (key, f) in sort(collect(fits); by=x -> string(x[1]))
        sa, v0, dir, j, mn = key
        @printf(io, "%d,%.1f,%s,%d,%s,%.4f,%.6g,%.6g,%.3g,%.6g,%.3g,%.6g,%.6g,%.6g,%.6g\n",
                sa, v0, dir, j, mn, f.kh, norm(f.k), f.Ω, f.dΩ, f.Γ, f.dΓ, real(f.ω),
                -imag(f.ω), real(f.ω1), -imag(f.ω1))
    end
    println(io, "# boost: sa,dir,j,mode,kh,qh,Gamma_boost,dGamma_boost,Omega_boost,dOmega_boost")
    for q in rows
        @printf(io, "# %d,%s,%d,%s,%.4f,%.4f,%.6g,%.3g,%.6g,%.3g\n", q.sa, q.dir, q.j, q.mode,
                q.kh, q.qh, q.Gamma_boost, q.dGamma_boost, q.Omega_boost, q.dOmega_boost)
    end
end

HASV || exit()

# ── the figure of the boost, and of the dispersion at rest ──────────────────────────────
MK = Dict(:shear => "o", :sound_plus => "^", :sound_minus => "v")
COL = Dict(:shear => "C0", :sound_plus => "C3", :sound_minus => "C2")
fig, axs = subplots(length(SAS), 4; figsize=(18, 4.3 * length(SAS)), squeeze=false)
for (is, sa) in enumerate(SAS)
    p = rest_dispersion(sa, 0)
    ph = hydro_dispersion(sa)
    xs = range(0.15, 2.3; length=100)

    # at rest: Γ/(νq²) against qh (open k ∥ x, filled k ∥ y), the fits a + b ln(qh)
    ax = axs[is, 1]
    for mn in MODES, d in (:par, :perp)
        fs = [fits[(sa, 0.0, d, j, mn)] for j in 1:3]
        q = norm.(getfield.(fs, :k))
        ax.errorbar(getfield.(fs, :kh) .* (d === :par ? 0.99 : 1.01),
                    getfield.(fs, :Γ) ./ q .^ 2 ./ ph.a, getfield.(fs, :dΓ) ./ q .^ 2 ./ ph.a;
                    fmt=MK[mn], color=COL[mn], ms=5, capsize=2,
                    mfc=d === :par ? "none" : COL[mn])
    end
    ax.plot(xs, (p.a .+ p.b .* log.(xs)) ./ ph.a, "C0-"; lw=1, label="shear: a + b ln(qh)")
    ax.plot(xs, (p.as .+ p.bs .* log.(xs)) ./ ph.a, "C3-"; lw=1, label="sound: a_s + b_s ln(qh)")
    ax.axhline(1; color="C0", lw=0.8, ls=":")
    ax.axhline(ph.as / ph.a; color="C3", lw=0.8, ls=":")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("qh")
    ax.set_ylabel("Γ / (ν q²)")
    ax.set_title("s_a = $sa, v0 = 0: the damping (hydro dotted: 1 shear, 1/2 sound)"; fontsize=9)
    ax.legend(; fontsize=7)

    # at rest: the sound speed
    ax = axs[is, 2]
    for mn in (:sound_plus, :sound_minus), d in (:par, :perp)
        fs = [fits[(sa, 0.0, d, j, mn)] for j in 1:3]
        q = norm.(getfield.(fs, :k))
        ax.errorbar(getfield.(fs, :kh) .* (d === :par ? 0.99 : 1.01),
                    abs.(getfield.(fs, :Ω)) ./ q ./ ph.c0, getfield.(fs, :dΩ) ./ q ./ ph.c0;
                    fmt=MK[mn], color=COL[mn], ms=5, capsize=2,
                    mfc=d === :par ? "none" : COL[mn])
    end
    ax.plot(xs, (p.c0 .+ p.c2 .* xs .^ 2) ./ ph.c0, "k-"; lw=1, label="c0 + c2 (qh)²")
    ax.axhline(1; color="k", lw=0.5, ls=":")
    ax.set_xlabel("qh")
    ax.set_ylabel("|Ω| / (c_s q)")
    ax.set_title("s_a = $sa, v0 = 0: the sound speed"; fontsize=9)
    ax.legend(; fontsize=7)

    # at v0 = 0.8 against the rest boosted, at the rest-frame qh (open along the flow,
    # filled transverse); the error of the boost (from the runs at rest) as a band
    rs = [q for q in rows if q.sa == sa]
    for (ic, what) in enumerate(("Γ / Γ_boost", "(Ω − Ω_boost) / k"))
        ax = axs[is, 2+ic]
        for q in rs
            if ic == 1
                y = q.Gamma / q.Gamma_boost
                dy = y * hypot(q.dGamma / q.Gamma, q.dGamma_boost / q.Gamma_boost)
            else
                y = (q.Omega - q.Omega_boost) / q.k
                dy = hypot(q.dOmega, q.dOmega_boost) / q.k
            end
            ax.errorbar([q.qh], [y]; yerr=[dy], fmt=MK[q.mode], color=COL[q.mode], ms=6,
                        capsize=2, mfc=q.dir === :par ? "none" : COL[q.mode])
        end
        ax.axhline(ic == 1 ? 1 : 0; color="k", lw=0.5)
        ax.set_xlabel("qh, the rest frame")
        ax.set_title("s_a = $sa, v0 = 0.8: $what"; fontsize=9)
    end
    for mn in MODES
        axs[is, 3].plot([], [], MK[mn]; color=COL[mn], label=MODENAME[mn])
    end
    axs[is, 3].plot([], [], "ko"; mfc="none", label="k along the flow")
    axs[is, 3].plot([], [], "ko"; label="k transverse")
    axs[is, 3].legend(; fontsize=7)
end
tight_layout()
savefig(joinpath(OUT, "boost_$(TAG).png"); dpi=200)
close()
println("\nwritten to $OUT")

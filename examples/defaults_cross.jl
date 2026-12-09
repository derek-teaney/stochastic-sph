# defaults_cross.jl — stage 3 of docs/defaults_plan.tex: the stochastic cross at rest.  For each set
# of nersc/campaign_defaults_s3.txt (the centre, the λ and ℓ/h arms, the centre at h/a = 2, the centre
# without the viscous step) the three modes at the three smallest k along x and y, their fits, the
# dispersion at rest and the measured viscosity against the input and the laws of the plan.
#
# Reads:  the run sets <ROOT>/<set>/equilibrium_*.h5 and .toml (default ROOT = $SCRATCH/sph/defaults_s3);
#         the labels from the records ([numbers.fluid], [numbers.cutoff], [numbers.derived]), the
#         acceptances of the two sweeps ([outcome.monitor] acc_resid, acc_stress).  With
#         DC_HELFAND=<file> also the η_H(τ)/η_0 of helfand_analysis.jl (its HELFAND_OUT) at
#         τ = DC_TAU (default the τ nearest 2.2).
# Writes: to stdout, per set, the fits of every mode (Γ, Ω with the jackknife over the runs) and the
#         dispersion at rest (as mode_fits.jl):
#             shear  Γ(q) = q² [a + b ln(qh)],   sound  Γ_s(q) = q² [a_s + b_s ln(qh)],
#             |Ω|/q = c0 + c2 (qh)²;
#         then the table of the cross: δη/η_0 = Γ_shear(k_1)/(ν_0 k_1²) − 1 at the smallest k,
#         a/ν_0, b/ν_0 against the loop −λ/16π, Γ_sound/Γ_shear, c0/c_s, η_H/η_0, the acceptances;
#         DC_TEX=<file> the LaTeX rows; DC_FIG=1 the figures defaults_s3_dispersion.png and
#         defaults_s3_lambda.png in SR_FIGDIR.
#
# ν_0 = (η/s)/T_rel with T_rel the state of the runs (corr_lib.jl measured_state; the target T_rel,0 for
# the HMC starts, which do not record the totals).
#
# Run (login node): julia --project examples/defaults_cross.jl [ROOT]
using PyPlot, StaticArrays, LinearAlgebra, Printf, Random, HDF5, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const ROOT = length(ARGS) > 0 ? ARGS[1] : joinpath(ENV["SCRATCH"], "sph", "defaults_s3")
# DC_SETS=a,b,...: another list of sets under ROOT
const SETS = haskey(ENV, "DC_SETS") ? String.(split(ENV["DC_SETS"], ",")) :
             ["s3_centre", "s3_lam16", "s3_lam1", "s3_lh03", "s3_lh12", "s3_centre_ha2", "s3_centre_nv"]
const MODES = (:shear, :sound_plus, :sound_minus)
# DC_V=v: the sets of a fluid moving at v along x (SR_BOOST); the modes are then those of the moving
# fluid, δη/η_0 is the shear damping over the exact one of the moving fluid, and a damping Γ is a
# viscosity through the rest frame: Γ = ν|k'|²/γ for the shear, k' = (k_x/γ, k_y)
const V = parse(Float64, get(ENV, "DC_V", "0"))
const GAMMA = 1 / sqrt(1 - V^2)
nu_shear(Γ, k) = GAMMA * Γ / ((k[1] / GAMMA)^2 + k[2]^2)
const WCUT = 0.25

slope(x, z) = (xm = mean_(x); sum((x .- xm) .* (z .- mean_(z))) / sum(abs2, x .- xm))
function jsamples(f, Cs)
    n = length(Cs)
    tot = sum(Cs)
    return f(tot / n), [f((tot - Cs[i]) / (n - 1)) for i in 1:n]
end
jerr(vals) = sqrt((length(vals) - 1) / length(vals) * sum(abs2, vals .- mean_(vals)))
wls(A, y, w) = (A .* sqrt.(w)) \ (y .* sqrt.(w))

# the labels and the monitors of a set, from its records
function set_records(d)
    ts = [TOML.parsefile(f) for f in readdir(d; join=true) if endswith(f, ".toml") && startswith(basename(f), "equilibrium_")]
    ts = filter(t -> get(t["outcome"], "complete", false), ts)
    t = ts[1]
    mon(k) = mean_([t["outcome"]["monitor"][k] for t in ts])
    return (; lh=t["numbers"]["cutoff"]["ell_over_h"], ha=t["numbers"]["cutoff"]["h_over_a"],
            lam=t["numbers"]["fluid"]["lambda"], sa=t["numbers"]["derived"]["s_a"],
            etas=t["numbers"]["derived"]["eta_by_s"], loop=t["numbers"]["derived"]["loop_shear"],
            novisc=get(get(t["settings"], "SR_NOVISC", Dict()), "value", "0") in ("1", 1, true),
            acc_resid=mon("acc_resid"), acc_stress=mon("acc_stress"),
            KE=mean_([t["outcome"]["KE_over_eq"] for t in ts]),
            wall=mean_([t["outcome"]["wall_s"] for t in ts]), n=length(ts))
end

# the fits of the modes of one set (as mode_fits.jl)
function set_fits(name)
    r = load_set(name, [name], V, "k", ROOT; strict=false)
    r === nothing && error("$name: no complete runs")
    fits = Dict()
    for dir in (:par, :perp), j in 1:3
        c = r.C[(dir, j)]
        kv = SVector{2}(c.k)
        m = bath_modes(r.Trel, V, r.etas, kv)
        B = m.beta
        X(C, a) = [transpose(B[:, a]) * C[:, :, i] * conj(B[:, a]) for i in axes(C, 3)]
        for mn in MODES
            a = mode_index(m, mn)
            y = X(c.C, a)
            y = y ./ y[1]
            iend = findfirst(i -> abs(y[i]) < WCUT, eachindex(y))
            it = 2:(iend === nothing ? length(y) : iend - 1)
            τ = c.τ[it]
            fΩ(C) = (P = X(C, a); -slope(τ, unwrap(angle.(P[it] ./ P[1]))))
            fΓ(C) = (P = X(C, a); -slope(τ, log.(abs.(P[it] ./ P[1]))))
            Ω, Ωs = jsamples(fΩ, c.Cs)
            Γ, Γs = jsamples(fΓ, c.Cs)
            fits[(dir, j, mn)] = (; k=kv, q=norm(kv), kh=norm(kv) * r.h, Ω, Ωs, Γ, Γs, dΩ=jerr(Ωs),
                                  dΓ=jerr(Γs), ω=m.omega[a])
        end
    end
    return r, fits
end

# the dispersion at rest of jackknife sample s (0: all runs); with k1 the Γ at the smallest k
# DC_ALPHA=α: divide every Γ by the deterministic cutoff factor 1 + α (qh)² of stage 2
# (sec:s2waves; α ≈ 0.10 for C4, shear and sound, at h/a = 2 and 3) before the fits
const ALPHA = parse(Float64, get(ENV, "DC_ALPHA", "0"))
function dispersion(fits, h, s)
    g0(f, q) = s == 0 ? getfield(f, q) : getfield(f, Symbol(q, :s))[s]
    g(f, q) = q === :Γ ? g0(f, q) / (1 + ALPHA * (f.q * h)^2) : g0(f, q)
    sh = [fits[(d, j, :shear)] for d in (:par, :perp), j in 1:3][:]
    so = [fits[(d, j, mn)] for d in (:par, :perp), j in 1:3, mn in (:sound_plus, :sound_minus)][:]
    lin(rows, x, y, w) = wls(hcat(ones(length(rows)), x), y, w)
    ab = lin(sh, [log(f.q * h) for f in sh], [g(f, :Γ) / f.q^2 for f in sh], [(f.q^2 / f.dΓ)^2 for f in sh])
    as = lin(so, [log(f.q * h) for f in so], [g(f, :Γ) / f.q^2 for f in so], [(f.q^2 / f.dΓ)^2 for f in so])
    cc = lin(so, [(f.q * h)^2 for f in so], [abs(g(f, :Ω)) / f.q for f in so], [(f.q / f.dΩ)^2 for f in so])
    # at the smallest k: the mean over the two directions (shear), the four sounds
    G1 = mean_([g(fits[(d, 1, :shear)], :Γ) for d in (:par, :perp)])
    S1 = mean_([g(fits[(d, 1, mn)], :Γ) for d in (:par, :perp), mn in (:sound_plus, :sound_minus)])
    # the shear at k_1 over the exact damping of the (moving) fluid, the mean of the two directions
    G1r = mean_([g(fits[(d, 1, :shear)], :Γ) / -imag(fits[(d, 1, :shear)].ω) for d in (:par, :perp)])
    return (; a=ab[1], b=ab[2], as=as[1], bs=as[2], c0=cc[1], c2=cc[2], G1, S1, G1r)
end

# η_H/η_0 of helfand_analysis.jl at the τ nearest DC_TAU
function helfand(file)
    file === nothing && return Dict()
    τt = parse(Float64, get(ENV, "DC_TAU", "2.2"))
    rows = [split(l) for l in eachline(file) if !startswith(l, "#")]
    out = Dict()
    for set in unique(r[1] for r in rows), ch in ("xy", "dev")
        R = [r for r in rows if r[1] == set && r[2] == ch]
        isempty(R) && continue
        i = argmin([abs(parse(Float64, r[3]) - τt) for r in R])
        out[(set, ch)] = (τ=parse(Float64, R[i][3]), m=parse(Float64, R[i][4]), e=parse(Float64, R[i][5]))
    end
    return out
end
HF = helfand(get(ENV, "DC_HELFAND", nothing))

res = []
for name in SETS
    d = joinpath(ROOT, name)
    isdir(d) || continue
    info = set_records(d)
    r, fits = set_fits(name)
    ν0 = r.etas / r.Trel
    k1 = fits[(:par, 1, :shear)].q
    p = dispersion(fits, r.h, 0)
    ps = [dispersion(fits, r.h, s) for s in 1:(r.n)]
    e(f) = jerr([f(q) for q in ps])
    cs = sqrt(r.cs2)
    q = (; name, info..., ν0, h=r.h, Trel=r.Trel, kh1=k1 * r.h, n=r.n,
         dη=p.G1r - 1, ddη=e(q -> q.G1r),
         a=p.a / ν0, da=e(q -> q.a) / ν0, b=p.b / ν0, db=e(q -> q.b) / ν0,
         as=p.as / ν0, das=e(q -> q.as) / ν0, bs=p.bs / ν0, dbs=e(q -> q.bs) / ν0,
         rs=p.S1 / p.G1, drs=e(q -> q.S1 / q.G1), c0=p.c0 / cs, dc0=e(q -> q.c0) / cs,
         c2=p.c2 / cs, dc2=e(q -> q.c2) / cs,
         ηH=get(HF, (name, "xy"), (m=NaN, e=NaN, τ=NaN)), ηHd=get(HF, (name, "dev"), (m=NaN, e=NaN, τ=NaN)),
         fits)
    push!(res, q)
    @printf("\n== %s: %d runs, ℓ/h = %.3g, λ = %.3g, h/a = %g, s_a = %.1f, T_rel = %.2f (measured), ν_0 = %.4g, h = %.3g%s\n",
            name, q.n, q.lh, q.lam, q.ha, q.sa, q.Trel, ν0, q.h, q.novisc ? ", SR_NOVISC=1" : "")
    for dir in (:par, :perp), j in 1:3, mn in MODES
        f = fits[(dir, j, mn)]
        @printf("   %-4s kh=%.3f %-11s Γ/(ν0 q²) = %6.3f ± %.3f   Ω/(c_s q) = %+.4f ± %.4f  (exact Γ/(ν0q²) %.3f)\n",
                dir, f.kh, mn, f.Γ / (ν0 * f.q^2), f.dΓ / (ν0 * f.q^2), f.Ω / (cs * f.q), f.dΩ / (cs * f.q),
                -imag(f.ω) / (ν0 * f.q^2))
    end
    if q.novisc     # no ℓ: the shear damping in its own units, ν_int = Γ/q² against h/√s_a
        for j in 1:3
            fs = [fits[(d, j, :shear)] for d in (:par, :perp)]
            ν = mean_([nu_shear(f.Γ, f.k) for f in fs]);  dν = sqrt(sum(abs2, [nu_shear(f.dΓ, f.k) for f in fs])) / 2
            @printf("   nv: qh = %.3f  ν_int = Γ/q² = %.5f ± %.5f   ν_int/(h/√s_a) = %.3f ± %.3f\n", fs[1].kh, ν, dν,
                    ν / (q.h / sqrt(q.sa)), dν / (q.h / sqrt(q.sa)))
        end
    end
    if haskey(ENV, "DC_NUFILE")     # the shear ν = Γ/q² at the three smallest q, for defaults_floor.jl
        open(ENV["DC_NUFILE"], "a") do io
            for j in 1:3
                fs = [fits[(d, j, :shear)] for d in (:par, :perp)]
                ν = mean_([nu_shear(f.Γ, f.k) for f in fs]);  dν = sqrt(sum(abs2, [nu_shear(f.dΓ, f.k) for f in fs])) / 2
                # then ν with k along x (along the flow at DC_V > 0) and along y, each with its error
                νx = nu_shear(fs[1].Γ, fs[1].k)
                dνx = nu_shear(fs[1].dΓ, fs[1].k)
                νy = nu_shear(fs[2].Γ, fs[2].k)
                dνy = nu_shear(fs[2].dΓ, fs[2].k)
                @printf(io, "%s %g %g %g %g %d %d %.4f %.6g %.6g %.6g %.6g %.6g %.6g\n", name, q.sa, q.ha, q.h,
                        q.novisc ? 0.0 : ν0, q.novisc, j, fs[1].kh, ν, dν, νx, dνx, νy, dνy)
            end
        end
    end
    @printf("   shear Γ/(ν0q²) = %.3f(%.0f) + %.3f(%.0f) ln(qh);  sound %.3f(%.0f) + %.3f(%.0f) ln(qh);  c/c_s = %.4f(%.0f) %+.4f(%.0f)(qh)²\n",
            q.a, 1e3q.da, q.b, 1e3q.db, q.as, 1e3q.das, q.bs, 1e3q.dbs, q.c0, 1e4q.dc0, q.c2, 1e4q.dc2)
end

println("\n== the cross: δη/η_0 = Γ_shear(k_1)/(ν_0 k_1²) − 1 (k_1 h = 2π h/L); b/ν_0 against the loop −λ/16π;")
println("   7λℓ/h the law (eq:intrinsic) of the plan; η_H/η_0 − 1 (xy, dev) from the Helfand moment")
@printf("%-14s %5s %6s %3s %6s | %13s %8s | %13s %8s | %12s %12s | %13s %13s | %6s %6s\n", "set", "l/h", "lam", "h/a",
        "s_a", "deta/eta0", "7lam l/h", "b/nu0", "-lam/16pi", "Gs/Gsh(k1)", "c0/cs", "etaH-1 xy", "etaH-1 dev",
        "acc_r", "acc_s")
for q in res
    @printf("%-14s %5.3g %6.3g %3g %6.1f | %6.3f(%4.0f) %8.3f | %6.3f(%4.0f) %8.4f | %6.3f(%3.0f) %7.4f(%2.0f) | %6.3f(%4.0f) %6.3f(%4.0f) | %6.3f %6.3f\n",
            q.name, q.lh, q.lam, q.ha, q.sa, q.dη, 1e3q.ddη, 7q.lam * q.lh, q.b, 1e3q.db, -q.loop, q.rs, 1e3q.drs,
            q.c0, 1e4q.dc0, q.ηH.m - 1, 1e3q.ηH.e, q.ηHd.m - 1, 1e3q.ηHd.e, q.acc_resid, q.acc_stress)
end

if haskey(ENV, "DC_TEX")
    open(ENV["DC_TEX"], "w") do io
        println(io, "% rows: set & l/h & lambda & h/a & s_a & deta/eta0 & 7 lambda l/h & b/nu0 & -lambda/16pi & Gs/Gsh & c0/cs & etaH/eta0-1 & acc_r & acc_s (examples/defaults_cross.jl)")
        pm(x, dx, nd) = @sprintf("%.*f(%.0f)", nd, x, dx * 10^nd)
        for q in res
            @printf(io, "%s & %g & %.3g & %g & %.0f & %s & %.2f & %s & %.4f & %s & %s & %s & %.2f & %.2f \\\\\n",
                    replace(q.name, "_" => "\\_"), round(q.lh; digits=3), q.lam, q.ha, q.sa, pm(q.dη, q.ddη, 2),
                    7q.lam * q.lh, pm(q.b, q.db, 2), -q.loop, pm(q.rs, q.drs, 2), pm(q.c0, q.dc0, 3),
                    isnan(q.ηH.m) ? "--" : pm(q.ηH.m - 1, q.ηH.e, 2), q.acc_resid, q.acc_stress)
        end
    end
end

if get(ENV, "DC_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    # the colours by set name (the sets of campaign_defaults_s3.txt); the η/s scan at s_a = 60 one colour
    cols = Dict("s3_centre" => "k", "s3_lam16" => "C3", "s3_lam1" => "C0", "s3_lh03" => "C2", "s3_lh12" => "C1",
                "s3_centre_ha2" => "C4", "s3_centre_nv" => "0.55", "s3_l89_ha2" => "C6",
                "s3_l89_lh021" => "C5")
    for n in SETS
        haskey(cols, n) || (cols[n] = startswith(n, "s3_s60") ? "C9" : "0.4")
    end
    # the figures are in units of the input ν_0: the run without the viscous step (nv) has none, so it
    # is left out (its own units are h/√s_a; the text)
    res_all = res
    res = filter(q -> !occursin("_nv", q.name), res_all)
    # the dispersion at rest: Γ/(ν_0 q²) for the shear and 2Γ/(ν_0 q²) for the sound, |Ω|/(c_s q)
    fig, axs = subplots(1, 3; figsize=(12, 4.6))
    xs = range(0.42, 1.8; length=60)
    for q in res, (ia, mns, fac) in ((1, (:shear,), 1), (2, (:sound_plus, :sound_minus), 2))
        fs = [q.fits[(d, j, mn)] for d in (:par, :perp), j in 1:3, mn in mns][:]
        axs[ia].errorbar([f.kh for f in fs], [fac * f.Γ / (q.ν0 * f.q^2) for f in fs],
                         [fac * f.dΓ / (q.ν0 * f.q^2) for f in fs]; fmt="o", ms=5, capsize=2, color=cols[q.name])
        a, b = ia == 1 ? (q.a, q.b) : (q.as, q.bs)
        axs[ia].plot(xs, fac .* (a .+ b .* log.(xs)), "-"; color=cols[q.name], lw=1.2,
                     label=ia == 2 ? nothing : @sprintf("%s: \$\\ell/h=%.2g,\\ \\lambda=%.2g,\\ h/a=%g\$", q.name, q.lh, q.lam, q.ha))
    end
    # the Helfand moment (k → 0) at the left edge of the shear panel, against the modes
    for (i, q) in enumerate(res)
        isnan(q.ηH.m) && continue
        axs[1].errorbar([0.3 + 0.012 * i], [q.ηH.m], [q.ηH.e]; fmt="s", ms=6, mfc="none", capsize=2,
                        color=cols[q.name])
    end
    axs[1].axvline(0.38; color="0.7", lw=0.6, ls="--")
    for q in res
        fs = [q.fits[(d, j, mn)] for d in (:par, :perp), j in 1:3, mn in (:sound_plus, :sound_minus)][:]
        axs[3].errorbar([f.kh for f in fs], [abs(f.Ω) / (sqrt(0.5) * f.q) for f in fs],
                        [f.dΩ / (sqrt(0.5) * f.q) for f in fs]; fmt="o", ms=5, capsize=2, color=cols[q.name])
    end
    for (ax, yl) in zip(axs, ("shear: \$\\Gamma/(\\nu_0q^2)\$", "sound: \$2\\Gamma/(\\nu_0q^2)\$",
                              "sound: \$|\\Omega|/(c_sq)\$"))
        ax.axhline(1; color="gray", lw=0.6)
        ax.set_xlabel("\$qh\$")
        ax.set_ylabel(yl)
    end
    fig.legend(; loc="lower center", ncol=4, fontsize=9, frameon=false)
    fig.tight_layout(; rect=(0, 0.13, 1, 1))
    fig.savefig(figpath("defaults_s3_dispersion.png"); dpi=200)
    # the shift against λ, the label that orders it (the plan's 7λℓ/h is not followed; the text).  Open
    # symbols: the sets at s_a = 15, the borderline of applicability.  The sets at λ = 4/9 are spread a
    # little in x to be seen, as are those at λ = 8/9.
    fig, ax = subplots(1, 1; figsize=(7.5, 5.0))
    for q in res
        same = [r for r in res if abs(r.lam / q.lam - 1) < 1e-3]
        j = findfirst(r -> r === q, same)
        x = q.lam * (1 + 0.06 * (j - (length(same) + 1) / 2))
        open_ = q.sa < 30
        scan = startswith(q.name, "s3_s60")
        first_scan = scan && q === first(filter(r -> startswith(r.name, "s3_s60"), res))
        lab = scan ? (first_scan ? "\$\\eta/s\$ scan at \$s_a=60\$, \$h/a=3\$ (\$\\ell/h\\propto1/\\sqrt{\\lambda}\$)" : nothing) :
              @sprintf("%s: \$\\ell/h=%.2g,\\ h/a=%g,\\ s_a=%.0f\$", q.name, q.lh, q.ha, q.sa)
        ax.errorbar([x], [q.dη], [q.ddη]; fmt=scan ? "D" : "o", color=cols[q.name], mfc=open_ ? "none" : cols[q.name],
                    capsize=2, ms=scan ? 5 : 6, label=lab)
        isnan(q.ηH.m) || ax.errorbar([x * 1.03], [q.ηH.m - 1], [q.ηH.e]; fmt="s", mfc="none", color=cols[q.name],
                                     capsize=2, ms=5)
    end
    ax.axhline(0; color="gray", lw=0.6)
    ax.set_xscale("log")
    lams = maximum(q.lam for q in res) > 2 ? [1, 4, 8, 16, 64, 256] ./ 9 : [1, 4, 16] ./ 9
    ax.set_xticks(lams)
    ax.set_xticklabels([string(round(Int, 9l), "/9") for l in lams])
    ax.minorticks_off()
    ax.set_xlabel("\$\\lambda=1/[\\sigma(\\eta/s)^2]\$")
    ax.set_ylabel(!haskey(ENV, "DC_HELFAND") ? "\$\\delta\\eta/\\eta_0\$ (shear mode at \$k_1\$)" :
                  "\$\\delta\\eta/\\eta_0\$ (circles: modes at \$k_1\$, squares: Helfand)")
    ax.legend(; fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    maximum(q.lam for q in res) > 2 && ax.set_yscale("symlog"; linthresh=0.3)
    fig.tight_layout()
    fig.savefig(figpath("defaults_s3_lambda.png"); dpi=200)
end

# nv_streaming.jl — is the damping without the viscous step free streaming?  (kernel_dynamics.tex,
# sec:s3floor, the owner's hypothesis of 2026-12-08.)
#
# Without the viscous step the particles may be a collisionless gas in a mean field: the shear mode
# then decays by phase mixing.  For Gaussian velocities with ⟨v_x²⟩ = 1/s_a the normalized shear
# correlator is
#     C(q, τ) = exp(−x²/2),   x = q τ / √s_a,
# with no free parameter.  An exponential fitted on the window |C| > 0.25 (as defaults_cross.jl) then
# gives Γ ≈ 0.83 q/√s_a (the least-squares slope of x²/2 on [0, √(2 ln 4)]).  Collisions with a time τ_c
# turn this over to diffusion, ν = τ_c/s_a, at small q τ_c/√s_a.  The crossover model used here is the
# memory-function (Maxwell) form for the transverse current,
#     C' = −M,   M' = ω_0² C − M/τ_c,   ω_0² = q²/s_a,   C(0) = 1, M(0) = 0,
# which starts as 1 − x²/2 and is diffusive, Γ = ω_0² τ_c = q² τ_c/s_a, for ω_0 τ_c ≪ 1 (at τ_c → ∞ it is
# cos x, not the Gaussian: the fit decides only τ_c).
#
# Reads:  the sets <ROOT>/<set> (equilibrium_*.h5, .toml) of NS_SETS (default the four nv sets and
#         s3_s60_eta0.125); the shear projection of the correlators at the three smallest k along x and y
#         (corr_lib.jl, as defaults_cross.jl), averaged over the two directions; the particle mean
#         square displacement part_MSD (unwrapped, mean drift removed).
# Writes: the tables to stdout; in SR_FIGDIR nv_streaming_shape.png (ln|C| against x),
#         nv_streaming_axes.png (against τ² and τ), nv_streaming_gamma.png (Γ_fit √s_a/q against qh),
#         nv_streaming_msd.png (s_a MSD/2t² against t/h: ⟨v_x²⟩ s_a, and the end of free flight).
#
# Run (login node): julia --project=. examples/nv_streaming.jl <ROOT>
using PyPlot, StaticArrays, LinearAlgebra, Printf, HDF5, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))
include(joinpath(@__DIR__, "plotsetup.jl"))

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "NS_SETS",
                                "s3_nv_s15,s3_centre_nv,s3_nv_s240,s3_nv_ha2,s3_s60_eta0.125"), ","))
const XFS = sqrt(2 * log(4))                 # the window |C| > 0.25 of the Gaussian, in x
const CFS = XFS / 2                          # Γ √s_a / q of the exponential fitted to it (0.833)

slope(x, z) = (xm = sum(x) / length(x); sum((x .- xm) .* (z .- sum(z) / length(z))) / sum(abs2, x .- xm))

# the labels of a set from a record
function labels(d)
    f = first(filter(f -> endswith(f, ".toml") && startswith(basename(f), "equilibrium_"), readdir(d; join=true)))
    t = TOML.parsefile(f)
    c = t["numbers"]["cutoff"]
    h = t["numbers"]["fluid"]["ell"] / c["ell_over_h"]
    nv = get(get(t["settings"], "SR_NOVISC", Dict()), "value", "0") in ("1", 1, true)
    return (; sa=t["numbers"]["derived"]["s_a"], ha=c["h_over_a"], h, nv)
end

# the Maxwell (memory-function) correlator at ω0 = q/√s_a and τ_c, at the lags τ
function maxwell(τ, ω0, τc)
    d = sqrt(complex(1 / (4τc^2) - ω0^2))
    r1, r2 = -1 / (2τc) + d, -1 / (2τc) - d
    abs(r1 - r2) < 1e-12 && return @. (1 - r1 * τ) * exp(r1 * τ)
    return real.(@. (r2 * exp(r1 * τ) - r1 * exp(r2 * τ)) / (r2 - r1))
end

# the normalized shear correlator of a set at the three k, the mean of the two directions
function shear_correlators(name)
    r = load_set(name, [name], 0.0, "k", ROOT; strict=false)
    out = []
    for j in 1:3
        ys = []
        local τ, q
        for dir in (:par, :perp)
            c = r.C[(dir, j)]
            kv = SVector{2}(c.k)
            m = bath_modes(r.Trel, 0.0, r.etas, kv)
            B = m.beta
            a = mode_index(m, :shear)
            y = [transpose(B[:, a]) * c.C[:, :, i] * conj(B[:, a]) for i in axes(c.C, 3)]
            push!(ys, real.(y ./ y[1]))
            τ = c.τ
            q = norm(kv)
        end
        n = minimum(length.(ys))
        push!(out, (; q, τ=τ[1:n], C=(ys[1][1:n] .+ ys[2][1:n]) ./ 2))
    end
    return r, out
end

# the exponential fit of defaults_cross.jl: ln|C| on 2:(first |C| < 0.25) − 1
function expfit(τ, C)
    iend = findfirst(x -> abs(x) < 0.25, C)
    it = 2:(iend === nothing ? length(C) : iend - 1)
    return -slope(τ[it], log.(abs.(C[it])))
end

# the window of a fit: up to the first |C| < cut
window(C, cut) = 1:(something(findfirst(x -> abs(x) < cut, C), length(C) + 1) - 1)

data = []
for name in SETS
    isdir(joinpath(ROOT, name)) || continue
    L = labels(joinpath(ROOT, name))
    r, cs = shear_correlators(name)

    # the particle MSD, the mean over the runs on a common log grid of t (the runs of a set have
    # different Δt, hence different record times)
    fs = filter(f -> endswith(f, ".h5"), readdir(joinpath(ROOT, name); join=true))
    runs = []
    for f in fs
        h5open(f) do io
            haskey(io, "part_MSD") && push!(runs, (t=read(io["part_t"]), m=read(io["part_MSD"])))
        end
    end
    t0 = maximum(r.t[1] for r in runs)
    t1 = minimum(r.t[end] for r in runs)
    tm = exp.(range(log(t0), log(t1); length=300))
    lin(t, m, x) = (i = clamp(searchsortedlast(t, x), 1, length(t) - 1);
                    m[i] + (m[i+1] - m[i]) * (x - t[i]) / (t[i+1] - t[i]))
    msd = [sum(lin(r.t, r.m, x) for r in runs) / length(runs) for x in tm]

    # τ_c of the Maxwell form, one per set, on the window |C| > 0.1 of the three q
    τgrid = exp.(range(log(0.2 * L.h), log(200 * L.h); length=600))
    cost(τc) = sum(sum(abs2, maxwell(c.τ[window(c.C, 0.1)], c.q / sqrt(L.sa), τc) .- c.C[window(c.C, 0.1)]) for c in cs)
    τc = τgrid[argmin(cost.(τgrid))]

    # the rms misfit of the three forms on the window |C| > 0.1
    rms(f) = sqrt(sum(sum(abs2, f(c)[window(c.C, 0.1)] .- c.C[window(c.C, 0.1)]) for c in cs) /
                  sum(length(window(c.C, 0.1)) for c in cs))
    rfs = rms(c -> exp.(-(c.q .* c.τ) .^ 2 ./ (2L.sa)))
    rex = rms(c -> exp.(-expfit(c.τ, c.C) .* c.τ))
    rmx = rms(c -> maxwell(c.τ, c.q / sqrt(L.sa), τc))

    # the end of free flight from the MSD: D from the second half, τ_self = D s_a (= D/⟨v_x²⟩ at 1/s_a)
    v2 = L.sa * msd[1] / (2 * tm[1]^2)
    h2 = findall(t -> t > tm[end] / 2, tm)
    D = slope(tm[h2], msd[h2]) / 4
    push!(data, (; name, L..., cs, τc, rfs, rex, rmx, msd, tm, v2, D, τself=D * L.sa))
end

println("nv_streaming.jl: the shear correlator against free streaming exp(−x²/2), x = qτ/√s_a")
@printf("%-17s %6s %4s | %-26s | %-26s | %8s %8s | %6s %6s %6s | %8s %8s\n", "set", "s_a", "h/a", "Γfit √s_a/q at qh (0.83 = fs)",
        "ν/(h/√s_a): fit, τ_c/s_a", "τ_c/h", "ν_c/u", "rms fs", "exp", "Maxw", "v_x²s_a", "τ_self/h")
for d in data
    G = [expfit(c.τ, c.C) for c in d.cs]
    gs = join([@sprintf("%.2f@%.2f", G[i] * sqrt(d.sa) / d.cs[i].q, d.cs[i].q * d.h) for i in 1:3], " ")
    nus = join([@sprintf("%.2f", G[i] / d.cs[i].q^2 / (d.h / sqrt(d.sa))) for i in 1:3], " ")
    @printf("%-17s %6.1f %4g | %-26s | %-14s %10.2f | %8.2f %8.2f | %6.3f %6.3f %6.3f | %8.3f %8.2f\n", d.name, d.sa,
            d.ha, gs, nus, (d.τc / d.sa) / (d.h / sqrt(d.sa)), d.τc / d.h, (d.τc / d.sa) / (d.h / sqrt(d.sa)),
            d.rfs, d.rex, d.rmx, d.v2, d.τself / d.h)
end

cols = ("C0", "C1", "C2")
lab(d) = @sprintf("%s: \$s_a=%.0f\$, \$h/a=%g\$%s", d.name, d.sa, d.ha, d.nv ? "" : ", with viscous step")

# 1. ln|C| against x = qτ/√s_a, one panel per set
fig, axs = subplots(1, length(data); figsize=(4.2 * length(data), 4.4), sharey=true)
for (k, d) in enumerate(data)
    ax = axs[k]
    x = range(0, 3.5; length=100)
    ax.plot(x, -x .^ 2 ./ 2, "k-"; lw=2, alpha=0.35, label="free streaming \$-x^2/2\$")
    for (i, c) in enumerate(d.cs)
        xs = c.q .* c.τ ./ sqrt(d.sa)
        w = window(c.C, 0.03)
        ax.plot(xs[w], log.(abs.(c.C[w])), "-"; color=cols[i], label=@sprintf("\$qh=%.2f\$", c.q * d.h))
        G = expfit(c.τ, c.C)
        ax.plot(x, -G * sqrt(d.sa) / c.q .* x, "--"; color=cols[i], lw=1)
        ax.plot(xs[w], log.(abs.(maxwell(c.τ[w], c.q / sqrt(d.sa), d.τc))), ":"; color=cols[i], lw=1.5)
    end
    ax.set_xlim(0, 3.5)
    ax.set_ylim(-3.5, 0.1)
    ax.set_xlabel("\$x=q\\tau/\\sqrt{s_a}\$")
    k == 1 && ax.set_ylabel("\$\\ln|C(q,\\tau)/C(q,0)|\$ (shear)")
    ax.set_title(@sprintf("%s\n\$s_a=%.0f,\\ h/a=%g\$%s", d.name, d.sa, d.ha, d.nv ? "" : ", viscous step"); fontsize=10)
end
hs = [axs[1].plot([], [], "k-"; lw=2, alpha=0.35)[1], axs[1].plot([], [], "-"; color="C0")[1],
      axs[1].plot([], [], "-"; color="C1")[1], axs[1].plot([], [], "-"; color="C2")[1],
      axs[1].plot([], [], "k--"; lw=1)[1], axs[1].plot([], [], "k:"; lw=1.5)[1]]
fig.legend(hs, ["free streaming \$-x^2/2\$", "smallest \$q\$ (\$qh\\approx0.52\$)", "\$qh\\approx1.05\$", "\$qh\\approx1.57\$",
                "exponential fitted on \$|C|>0.25\$", "Maxwell form, one \$\\tau_c\$ per set"];
           loc="lower center", ncol=6, fontsize=10, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(figpath("nv_streaming_shape.png"); dpi=200)

# 2. the middle q of each set against τ² and against τ (which is straight?)
fig, axs = subplots(1, 2; figsize=(11, 4.4))
for (k, d) in enumerate(data)
    c = d.cs[2]
    w = window(c.C, 0.03)
    axs[1].plot((c.τ[w] ./ d.h) .^ 2, log.(abs.(c.C[w])), "-"; color="C$(k-1)", label=@sprintf("%s (\$qh=%.2f\$)", d.name, c.q * d.h))
    axs[2].plot(c.τ[w] ./ d.h, log.(abs.(c.C[w])), "-"; color="C$(k-1)")
end
axs[1].set_xlabel("\$(\\tau/h)^2\$");  axs[2].set_xlabel("\$\\tau/h\$")
axs[1].set_ylabel("\$\\ln|C|\$ (shear, \$qh\\approx1.05\$)")
axs[1].set_title("against \$\\tau^2\$: straight if free streaming");  axs[2].set_title("against \$\\tau\$: straight if diffusive")
for ax in axs
    ax.set_ylim(-3.5, 0.1)
end
fig.legend(; loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(figpath("nv_streaming_axes.png"); dpi=200)

# 3. panel (b) in the free-streaming unit
fig, ax = subplots(figsize=(6.5, 4.6))
for (k, d) in enumerate(data)
    G = [expfit(c.τ, c.C) * sqrt(d.sa) / c.q for c in d.cs]
    ax.plot([c.q * d.h for c in d.cs], G, (d.nv ? "o" : "D") * "-"; color="C$(k-1)",
            mfc=d.nv ? "C$(k-1)" : "white", label=@sprintf("%s (\$s_a=%.0f\$, \$h/a=%g\$)", d.name, d.sa, d.ha))
end
ax.axhline(CFS; color="k", ls="--", lw=1, label=@sprintf("free streaming, %.2f", CFS))
ax.set_xlabel("\$qh\$")
ax.set_ylabel("\$\\Gamma_{\\rm fit}\\sqrt{s_a}/q\$")
ax.set_ylim(0, 1.0)
ax.legend(; loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(figpath("nv_streaming_gamma.png"); dpi=200)

# 4. the particle velocities and the end of free flight: s_a MSD/(2t²) (= ⟨v_x²⟩ s_a while ballistic)
fig, ax = subplots(figsize=(6.5, 4.6))
for (k, d) in enumerate(data)
    ax.loglog(d.tm ./ d.h, d.sa .* d.msd ./ (2 .* d.tm .^ 2), "-"; color="C$(k-1)",
              label=@sprintf("%s (\$s_a=%.0f\$, \$h/a=%g\$)", d.name, d.sa, d.ha))
end
ax.axhline(1; color="k", ls="--", lw=1)
ax.set_xlabel("\$t/h\$")
ax.set_ylabel("\$s_a\\,\\langle|u|^2\\rangle/2t^2\$")
ax.set_title("ballistic: \$\\langle v_x^2\\rangle s_a\$; diffusive: \$\\propto1/t\$"; fontsize=11)
ax.legend(; loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(figpath("nv_streaming_msd.png"); dpi=200)
println("wrote the figures in ", figpath(""))

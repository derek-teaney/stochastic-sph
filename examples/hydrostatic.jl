# hydrostatic.jl — a fluid in a static potential, N = 1 + Φ0 cos kx (docs/gravity.tex,
# "What each field drives"; stages A1, A2).  Deterministic hydrodynamics: the ideal step,
# and the viscous step when η̂ or ζ̂ > 0.
#
# Two experiments (--start):
#   release   the fluid starts uniform and at rest at T_rel = T0, and the potential is on
#             from t = 0.  Linearized hydrodynamics (gravity.tex, Eq. release):
#               M_x = (w Φ0 k/ω_R) e^{−Γt} sin(ω_R t) sin kx,
#               δe  = −(w Φ0/c_s²) [1 − e^{−Γt} (cos ω_R t + (Γ/ω_R) sin ω_R t)] cos kx,
#             with Γ = Γ_s k²/2, Γ_s = [2(1 − 1/d) η/s + ζ/s]/T0, ω_R = √(c_s²k² − Γ²).
#             Without viscosity Γ = 0 (stage A1).
#             The numbers: the initial acceleration of M_x against w Φ0 k (the geodesic
#             acceleration, both terms of the force; no free parameter), and a fit
#             M_x = B e^{−Γt} sin ωt: ω against ω_R and Γ against Γ_s k²/2 (as in sound.jl)
#             and B against w Φ0 k/ω (the amplitude at the frequency of the run); and δe at
#             the end against hydrodynamics (the hydrostatic state when Γ t ≫ 1).
#   tolman    the fluid starts in the state of Tolman, T_rel(x) = T0/N(x), at rest on the
#             lattice: it should stay at rest, with the viscosity as well (stage A2).  The residual motion is the error of the
#             discrete pressure gradient, expected to fall as (kh)².
#
# The measurement: the Fourier modes of the momenta and of the particle energies at k,
#   M_x(t) = −(2/A) Im Σ_a m_a,x e^{−ikx_a},   δe(t) = (2/A) Re Σ_a E_a e^{−ikx_a},
# the amplitudes of sin kx and cos kx (A the area of the box), recorded every step.
#
# Run:  julia --project examples/hydrostatic.jl [options]    (--help for the options)
#
# Outputs, in SR_OUTDIR (default: the current directory), base hydrostatic_<tag>:
#   .toml               the run record: the arguments, the prediction, the measured
#                       amplitudes, the conservation of H = Σ_a N_a E_a
#   _modes.png          M_x(t) and δe(t) against hydrodynamics
#   _particles.png      the particles at the end, colored by m_x and by T_rel N − T0
# The figures need PyPlot (the full project); --noplot turns them off.

using ArgParse

function parse_arguments(argv)
    about = "A fluid in a static potential N = 1 + Φ0 cos kx (docs/gravity.tex)."
    s = ArgParseSettings(; description=about)
    @add_arg_table! s begin
        "--start"
        help = "release (uniform at rest, the potential on at t = 0) or tolman"
        default = "release"
        range_tester = x -> x in ("release", "tolman")
        "--phi0"
        help = "the amplitude Φ0 of the potential"
        arg_type = Float64
        default = 0.01
        "--L"
        help = "the box (Lx = L, Ly ≈ L, snapped to the lattice)"
        arg_type = Float64
        default = 1.0
        "--nx"
        help = "the wave vector k = 2π nx/Lx along x"
        arg_type = Int
        default = 1
        "--kh"
        help = "k h, which sets the kernel scale h"
        arg_type = Float64
        default = 0.5
        "--ha"
        help = "h over the lattice spacing"
        arg_type = Float64
        default = 3.0
        "--periods"
        help = "the length of the run, in periods 2π/(c_s k) of sound"
        arg_type = Float64
        default = 2.0
        "--T0"
        help = "the temperature T_rel at N = 1"
        arg_type = Float64
        default = 1.0
        "--etahat"
        help = "the shear viscosity η̂: η/s = c_s η̂ (0: the ideal step alone)"
        arg_type = Float64
        default = 0.0
        "--zetahat"
        help = "the bulk viscosity ζ̂: ζ/s = c_s ζ̂"
        arg_type = Float64
        default = 0.0
        "--cs2"
        help = "c_s² (0: the conformal fluid, 1/d)"
        arg_type = Float64
        default = 0.0
        "--d"
        help = "the physical dimension, 2 or 3"
        arg_type = Int
        default = 2
        "--cfl"
        help = "the CFL factor of the time step"
        arg_type = Float64
        default = 0.2
        "--tag"
        help = "the name of the outputs (default <start>_kh<kh>_phi<phi0>)"
        default = ""
        "--noplot"
        help = "no figures"
        action = :store_true
    end
    return parse_args(argv, s; as_symbols=true)
end

const ARGS_ = parse_arguments(ARGS)

# Deterministic mode: the tree-level Hamiltonian.
get(ENV, "SPH_MODE", "deterministic") == "deterministic" ||
    error("hydrostatic.jl is deterministic: unset SPH_MODE (it is $(ENV["SPH_MODE"]))")
ENV["SPH_MODE"] = "deterministic"

using Printf, LinearAlgebra, StaticArrays
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH

const PLOT = !ARGS_[:noplot]
PLOT && include(joinpath(@__DIR__, "plotsetup.jl"))

# ── The fluid in its potential ───────────────────────────────────────────────
# The background at T_rel = T0, s0 = s(T0), w = T0 s0, for the EOS of constant c_s² with
# η/s = c_s η̂ and ζ/s = c_s ζ̂.
function setup(a)
    d = a[:d]
    cs2v = a[:cs2] > 0 ? a[:cs2] : 1 / d
    etas = sqrt(cs2v) * a[:etahat]
    zetas = sqrt(cs2v) * a[:zetahat]
    if cs2v == 1 / d
        eos = conformal_eos(d; η_by_s=etas, ζ_by_s=zetas)
    else
        eos = constant_cs2_eos(; d, cs2=cs2v, s_Λ=a[:T0]^d, η_by_s=etas, ζ_by_s=zetas)
    end
    s0 = (a[:T0] / trel_of_srel(eos, 1.0))^(1 / cs2v)
    w = a[:T0] * s0

    # h from kh at the nominal box; then k at the box of the run
    k_nominal = 2π * a[:nx] / a[:L]
    h = a[:kh] / k_nominal
    p0 = redirect_stdout(() -> SimParams(a[:L], a[:L], h, a[:ha]; phys_dim=d), devnull)
    kv = SVector(2π * a[:nx] / p0.L[1], 0.0)
    g = static_lapse(a[:phi0], kv)

    if a[:start] == "release"
        S = (x, y) -> s0
    else
        S = hydrostatic_entropy(g, eos, a[:T0])
    end
    M = (x, y) -> SVector(0.0, 0.0)
    params, ps, cl, eos = setup_ic(h, a[:ha], eos, S, M; L=a[:L], phys_dim=d, gravity=g)
    # linearized hydrodynamics: the damping of sound
    Γs = (2 * (d - 1) / d * etas + zetas) / a[:T0]
    Γ = Γs * kv[1]^2 / 2
    Γ < sqrt(cs2v) * kv[1] || error("the sound wave is overdamped: lower η̂, ζ̂ or k")
    ωR = sqrt(cs2v * kv[1]^2 - Γ^2)
    return (; params, ps, cl, eos, g, kv, k=kv[1], cs2=cs2v, s0, w, d, etas, zetas, Γ, ωR)
end

# the amplitudes of sin kx in M_x and of cos kx in δe
function modes(f)
    area = f.params.L[1] * f.params.L[2]
    cm = sum(q.m[1] * cis(-dot(f.kv, q.x)) for q in f.ps)
    ce = sum(q.H * cis(-dot(f.kv, q.x)) for q in f.ps)
    return (Mx=-2 * imag(cm) / area, de=2 * real(ce) / area)
end

# Linearized hydrodynamics: the release from uniform rest (gravity.tex, Eq. release).
function release_hydro(f, Φ0, t)
    ω = f.ωR
    decay = exp(-f.Γ * t)
    Mx = f.w * Φ0 * f.k / ω * decay * sin(ω * t)
    de = -f.w * Φ0 / f.cs2 * (1 - decay * (cos(ω * t) + f.Γ / ω * sin(ω * t)))
    return (; Mx, de)
end

# The minimum of f on [lo, hi] by golden section.
function golden(f, lo, hi; iters=60)
    φ = (sqrt(5) - 1) / 2
    for _ in 1:iters
        m1 = hi - φ * (hi - lo)
        m2 = lo + φ * (hi - lo)
        if f(m1) < f(m2)
            hi = m2
        else
            lo = m1
        end
    end
    return (lo + hi) / 2
end

# The fit M_x = B e^{−Γt} sin ωt: B by least squares at each (ω, Γ), Γ by golden section
# at each ω in [Γ0 − 0.2ω0, Γ0 + 0.2ω0], ω by golden section in [0.7, 1.3] ω0.
function fit_damped(t, y, ω0, Γ0)
    function resid(ω, Γ)
        sn = exp.(-Γ .* t) .* sin.(ω .* t)
        B = dot(sn, y) / dot(sn, sn)
        return sum(abs2, y .- B .* sn), B
    end
    best_Γ(ω) = golden(Γ -> resid(ω, Γ)[1], Γ0 - 0.2ω0, Γ0 + 0.2ω0)

    ω = golden(ω -> resid(ω, best_Γ(ω))[1], 0.7ω0, 1.3ω0)
    Γ = best_Γ(ω)
    r, B = resid(ω, Γ)
    return (; omega=ω, Gamma=Γ, B, rms=sqrt(r / length(t)))
end

# ── The run ──────────────────────────────────────────────────────────────────
a = ARGS_
f = setup(a)
(; params, ps, cl, eos, g) = f
tag = isempty(a[:tag]) ? @sprintf("%s_kh%g_phi%g", a[:start], a[:kh], a[:phi0]) : a[:tag]
outdir = abspath(setting("SR_OUTDIR", pwd()))
mkpath(outdir)
base = joinpath(outdir, "hydrostatic_" * tag)

ω = f.ωR
t_end = a[:periods] * 2π / ω
dt = compute_dt(ps, params, eos; mode=:viscous, CFL=a[:cfl])
n = ceil(Int, t_end / dt)
dt = t_end / n
@printf("hydrostatic.jl: %s, Φ0 = %g, k = %.4g, kh = %.3g, N = %d, c_s² = %.4g\n",
        a[:start], a[:phi0], f.k, f.k * params.h, params.N, f.cs2)
@printf("η/s = %.4g, ζ/s = %.4g: Γ = %.4g, ω_R = %.4g (Γ/ω_R = %.3g)\n", f.etas, f.zetas,
        f.Γ, f.ωR, f.Γ / f.ωR)
@printf("%d steps of %.4g\n", n, dt)

t = zeros(n + 1)
Mx = zeros(n + 1)
de = zeros(n + 1)
m0 = modes(f)
Mx[1] = m0.Mx
de[1] = m0.de
H0 = total_energy(g, ps, 0.0)
s0 = [q.s for q in ps]
S0 = sum(s0)

dotm = zeros(SVector{2,Float64}, params.N)
wall0 = time()
for i in 1:n
    generic_step!(ps, params, cl, dt, (i - 1) * dt, eos, dotm)
    t[i+1] = i * dt
    m = modes(f)
    Mx[i+1] = m.Mx
    de[i+1] = m.de
end
wall = time() - wall0
H1 = total_energy(g, ps, t_end)
dH = (H1 - H0) / H0
ds = maximum(abs.([q.s for q in ps] .- s0))
dS = (sum(q.s for q in ps) - S0) / S0                 # the entropy produced

# ── The comparison ───────────────────────────────────────────────────────────
# The scale of the response: the peak amplitudes of the release without damping, w Φ0/c_s
# in M_x and 2 w Φ0/c_s² in δe.
Mx_scale = f.w * a[:phi0] / sqrt(f.cs2)
de_scale = 2 * f.w * a[:phi0] / f.cs2
if a[:start] == "release"
    hyd = [release_hydro(f, a[:phi0], ti) for ti in t]
    Mx_hyd = [h.Mx for h in hyd]
    de_hyd = [h.de for h in hyd]
else
    Mx_hyd = zeros(n + 1)
    de_hyd = fill(de[1], n + 1)            # the state of Tolman stays as it is
end
err_Mx = maximum(abs.(Mx .- Mx_hyd)) / Mx_scale
err_de = maximum(abs.(de .- de_hyd)) / de_scale
@printf("the largest deviation from hydrodynamics, relative to the peak of the release:\n")
@printf("  M_x: %.3e   δe: %.3e\n", err_Mx, err_de)
@printf("conservation: ΔH/H = %+.2e; the labels to %.1e, ΔS/S = %+.2e\n", dH, ds, dS)
@printf("%d steps, %.1f s\n", n, wall)

# the release: the initial acceleration and the fit
accel_ratio = NaN
omega_ratio = NaN
Gamma = NaN
Gamma_ratio = NaN
amp_ratio = NaN
de_end_ratio = NaN
if a[:start] == "release"
    # M_x(Δt) against hydrodynamics at Δt, w Φ0 k Δt (1 − ΓΔt − (ωΔt)²/6 + …): the
    # initial acceleration, with the decay and the curvature within the first step
    # divided out
    accel_ratio = Mx[2] / release_hydro(f, a[:phi0], dt).Mx
    fit = fit_damped(t, Mx, ω, f.Γ)
    omega_ratio = fit.omega / ω
    Gamma = fit.Gamma
    Gamma_ratio = f.Γ > 0 ? fit.Gamma / f.Γ : NaN
    amp_ratio = fit.B / (f.w * a[:phi0] * f.k / fit.omega)
    if f.Γ > 0                          # without damping δe returns to 0 each period
        de_end_ratio = de[end] / de_hyd[end]
    end
    @printf("initial acceleration / (w Φ0 k) = %.5f\n", accel_ratio)
    @printf("fit M_x = B e^{−Γt} sin ωt:  ω/ω_R = %.5f   Γ = %.4g (Γ/Γ_hyd = %.4f)\n",
            omega_ratio, fit.Gamma, Gamma_ratio)
    @printf("  B/(w Φ0 k/ω) = %.5f   rms %.1e\n", amp_ratio, fit.rms / Mx_scale)
    @printf("δe at the end / hydrodynamics = %.5f\n", de_end_ratio)
end

# the initial δe of the Tolman state against hydrostatics, −w Φ0/c_s² (Eq. release)
de0_ratio = de[1] / (-f.w * a[:phi0] / f.cs2)
a[:start] == "tolman" && @printf("the initial δe / (−w Φ0/c_s²) = %.5f\n", de0_ratio)

write_record(base;
             run=(driver="hydrostatic.jl", tag=tag),
             config=(args=Dict(string(k) => v for (k, v) in a),),
             params=params, eos=eos,
             driver=(k=f.k, kh=f.k * params.h, h=params.h, N=params.N, T0=a[:T0], s0=f.s0,
                     w=f.w, cs2=f.cs2, etas=f.etas, zetas=f.zetas, Gamma_hydro=f.Γ,
                     omega_hydro=f.ωR, t_end=t_end, dt=dt, steps=n),
             outcome=(accel_ratio=accel_ratio, omega_ratio=omega_ratio, Gamma=Gamma,
                      Gamma_ratio=Gamma_ratio, amp_ratio=amp_ratio,
                      de_end_ratio=de_end_ratio, err_Mx=err_Mx, err_de=err_de,
                      Mx_scale=Mx_scale, de_scale=de_scale, de0_ratio=de0_ratio, dH=dH,
                      ds=ds, dS=dS, wall_s=wall))
println("wrote $base.toml")

# ── The figures ──────────────────────────────────────────────────────────────
if PLOT
    title = @sprintf("%s  Φ0 = %g  kh = %.2f  N = %d  η/s = %.3g", a[:start], a[:phi0],
                     f.k * params.h, params.N, f.etas)
    fig, (ax1, ax2) = subplots(2, 1; figsize=(8, 7), sharex=true)
    ax1.plot(t .* ω ./ 2π, Mx ./ Mx_scale; label="SPH")
    if f.Γ > 0
        envelope = exp.(-f.Γ .* t) .* (sqrt(f.cs2) * f.k / ω)
        ax1.plot(t .* ω ./ 2π, envelope, "k:"; linewidth=0.7)
        ax1.plot(t .* ω ./ 2π, -envelope, "k:"; linewidth=0.7)
    end
    ax1.plot(t .* ω ./ 2π, Mx_hyd ./ Mx_scale, "k--"; label="hydrodynamics")
    ax1.set_ylabel("M_x (sin kx) / (w Φ0/c_s)")
    ax1.legend()
    ax1.set_title(title)
    ax2.plot(t .* ω ./ 2π, de ./ de_scale; label="SPH")
    ax2.plot(t .* ω ./ 2π, de_hyd ./ de_scale, "k--"; label="hydrodynamics")
    ax2.set_ylabel("δe (cos kx) / (2 w Φ0/c_s²)")
    ax2.set_xlabel("t ω_R / 2π")
    tight_layout()
    savefig(base * "_modes.png"; dpi=150)

    fig, (ax1, ax2) = subplots(1, 2; figsize=(11, 4.5))
    fig.suptitle("end: " * title)
    plot_particles(ps, params; field=q -> q.m[1], clabel="m_x", title="m_x", ax=ax1)
    plot_particles(ps, params; field=q -> q.T * q.γ * lapse(g, q.x, t_end) - a[:T0],
                   clabel="T_rel N − T0", title="T_rel N − T0", ax=ax2)
    tight_layout()
    savefig(base * "_particles.png"; dpi=150)
    println("wrote the figures $(base)_{modes,particles}.png")
end

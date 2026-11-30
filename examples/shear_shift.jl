# shear_shift.jl — a fluid in a static transverse shift, N^x = A sin ky (docs/gravity.tex,
# "What each field drives", Eq. shear; stage B).  Deterministic hydrodynamics: the ideal
# step and the viscous step.
#
# Two experiments (--start):
#   rest         the fluid starts at fiducial rest, p_i = 0, at T_rel = T0.  The ideal step
#                leaves the momenta alone (the particles drift with ẋ = −N^x), and the
#                viscosity drags the fluid to rest in the coordinates (Eq. shear):
#                  w ∂_t v_x = η ∂_y² (v_x − N_x),   v_x = A (1 − e^{−Γ_η t}) sin ky,
#                Γ_η = (η/s) k²/T0.  It needs the extrinsic curvature in the viscous step:
#                without it nothing happens.
#   equilibrium  the fluid starts at rest in the coordinates, v = N^i, at T_rel = T0 (the
#                equilibrium β^μ = (∂_t)^μ/T0): it should stay, up to a dissipation that
#                falls as (kh)² (gravity.tex, Stage B).
#
# With --omega > 0 the shift oscillates, N^x = A sin ky cos ωt (stage C), and the fluid
# starts at fiducial rest.  After the transient, which decays at Γ_η, the response is
# (gravity.tex, Eq. driven)
#   v_x = A Re[Γ_η e^{−iωt}/(Γ_η − iω)] sin ky ,
# fitted as M_x = a cos ωt + b sin ωt over the last --fitperiods periods: (a + ib)/(w A)
# against Γ_η/(Γ_η − iω), in modulus and phase.
#
# The measurement: the Fourier mode of the momentum density along sin ky,
#   M_x(t) = −(2/A) Im Σ_a m_a,x e^{−iky_a}   (A the area of the box),
# recorded every step; for the rest start a fit M_x = B (1 − e^{−Γt}), with B against w A
# and Γ against Γ_η.  The Killing energy H = Σ_a (E_a − N^x_a m_a,x) is conserved.
#
# Run:  julia --project examples/shear_shift.jl [options]    (--help for the options)
#
# Outputs, in SR_OUTDIR (default: the current directory), base shear_shift_<tag>:
#   .toml           the run record: the arguments, the prediction, the fit, the conservation
#   _mode.png       M_x(t) against hydrodynamics
# The figure needs PyPlot (the full project); --noplot turns it off.

using ArgParse

function parse_arguments(argv)
    about = "A fluid in a static shift N^x = A sin ky (docs/gravity.tex, Eq. shear)."
    s = ArgParseSettings(; description=about)
    @add_arg_table! s begin
        "--start"
        help = "rest (fiducial rest, p = 0) or equilibrium (rest in the coordinates)"
        default = "rest"
        range_tester = x -> x in ("rest", "equilibrium")
        "--amp"
        help = "the amplitude A of the shift"
        arg_type = Float64
        default = 0.01
        "--L"
        help = "the box (Lx = L, Ly ≈ L, snapped to the lattice)"
        arg_type = Float64
        default = 1.0
        "--ny"
        help = "the wave vector k = 2π ny/Ly along y"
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
        "--omega"
        help = "the frequency of the shift over Γ_η (0: static)"
        arg_type = Float64
        default = 0.0
        "--fitperiods"
        help = "with --omega: the fit window, in periods of the shift"
        arg_type = Float64
        default = 2.0
        "--efolds"
        help = "the length of the run, in units of 1/Γ_η"
        arg_type = Float64
        default = 3.0
        "--T0"
        help = "the temperature T_rel"
        arg_type = Float64
        default = 1.0
        "--etahat"
        help = "the shear viscosity η̂: η/s = c_s η̂"
        arg_type = Float64
        default = 0.14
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
        help = "the name of the outputs (default <start>_kh<kh>_A<amp>)"
        default = ""
        "--noplot"
        help = "no figure"
        action = :store_true
    end
    return parse_args(argv, s; as_symbols=true)
end

const ARGS_ = parse_arguments(ARGS)

# Deterministic mode: the tree-level Hamiltonian.
get(ENV, "SPH_MODE", "deterministic") == "deterministic" ||
    error("shear_shift.jl is deterministic: unset SPH_MODE (it is $(ENV["SPH_MODE"]))")
ENV["SPH_MODE"] = "deterministic"

using Printf, LinearAlgebra, StaticArrays
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH

const PLOT = !ARGS_[:noplot]
PLOT && include(joinpath(@__DIR__, "plotsetup.jl"))

# ── The fluid in its shift ───────────────────────────────────────────────────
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
    k_nominal = 2π * a[:ny] / a[:L]
    h = a[:kh] / k_nominal
    p0 = redirect_stdout(() -> SimParams(a[:L], a[:L], h, a[:ha]; phys_dim=d), devnull)
    k = 2π * a[:ny] / p0.L[2]

    Γη = etas * k^2 / a[:T0]
    ω = a[:omega] * Γη

    # N^x = ∂_y χ = A sin ky cos ωt for χ = (A/k) cos(ky + π) cos ωt
    chi = FieldMode(a[:amp] / k, SVector(0.0, k); phase=π, omega=ω)
    g = NewtonianGravity(; chi)

    # the start: fiducial rest, or rest in the coordinates (v = N^i at T_rel = T0)
    if a[:start] == "rest"
        S = (x, y) -> s0
        M = (x, y) -> SVector(0.0, 0.0)
    else
        vx(y) = a[:amp] * sin(k * y)
        γ(y) = 1 / sqrt(1 - vx(y)^2)
        S = (x, y) -> γ(y) * s0
        M = (x, y) -> SVector(w * γ(y)^2 * vx(y), 0.0)
    end
    params, ps, cl, eos = setup_ic(h, a[:ha], eos, S, M; L=a[:L], phys_dim=d, gravity=g)

    return (; params, ps, cl, eos, g, k, cs2=cs2v, s0, w, d, etas, zetas, Γη, ω)
end

# the amplitude of sin ky in M_x
function mode(f)
    area = f.params.L[1] * f.params.L[2]
    c = sum(q.m[1] * cis(-f.k * q.x[2]) for q in f.ps)
    return -2 * imag(c) / area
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

# The fit M_x = B (1 − e^{−Γt}): B by least squares at each Γ, Γ by golden section in
# [0.3, 3] Γ0.
function fit_rise(t, y, Γ0)
    function resid(Γ)
        u = 1 .- exp.(-Γ .* t)
        B = dot(u, y) / dot(u, u)
        return sum(abs2, y .- B .* u), B
    end
    Γ = golden(Γ -> resid(Γ)[1], 0.3Γ0, 3Γ0)
    r, B = resid(Γ)
    return (; Gamma=Γ, B, rms=sqrt(r / length(t)))
end

# ── The run ──────────────────────────────────────────────────────────────────
a = ARGS_
f = setup(a)
(; params, ps, cl, eos, g) = f
tag = isempty(a[:tag]) ? @sprintf("%s_kh%g_A%g", a[:start], a[:kh], a[:amp]) : a[:tag]
outdir = abspath(setting("SR_OUTDIR", pwd()))
mkpath(outdir)
base = joinpath(outdir, "shear_shift_" * tag)

driven = f.ω > 0
t_fit = driven ? a[:fitperiods] * 2π / f.ω : 0.0
t_end = a[:efolds] / f.Γη + t_fit
dt = compute_dt(ps, params, eos; mode=:viscous, CFL=a[:cfl])
n = ceil(Int, t_end / dt)
dt = t_end / n
@printf("shear_shift.jl: %s, A = %g, k = %.4g, kh = %.3g, N = %d, η/s = %.4g\n",
        a[:start], a[:amp], f.k, f.k * params.h, params.N, f.etas)
@printf("Γ_η = %.4g; %d steps of %.4g to t = %.4g\n", f.Γη, n, dt, t_end)

t = zeros(n + 1)
Mx = zeros(n + 1)
Mx[1] = mode(f)
H0 = total_energy(g, ps, 0.0)
S0 = sum(q.s for q in ps)
rate0 = energy_rate(g, ps, 0.0)
work = 0.0

dotm = zeros(SVector{2,Float64}, params.N)
wall0 = time()
for i in 1:n
    generic_step!(ps, params, cl, dt, (i - 1) * dt, eos, dotm)
    t[i+1] = i * dt
    Mx[i+1] = mode(f)
    rate1 = energy_rate(g, ps, t[i+1])
    global work += dt * (rate0 + rate1) / 2
    global rate0 = rate1
end
wall = time() - wall0
ΔH = total_energy(g, ps, t_end) - H0
dH = ΔH / H0
balance = driven ? (ΔH - work) / max(abs(work), abs(ΔH)) : NaN
dS = (sum(q.s for q in ps) - S0) / S0

# ── The comparison ───────────────────────────────────────────────────────────
# w A is the amplitude of M_x at rest in the coordinates
scale = f.w * a[:amp]
response = f.Γη / (f.Γη - im * f.ω)               # the driven steady state, over w A
if driven
    hydro = scale .* real.(response .* cis.(-f.ω .* t))
elseif a[:start] == "rest"
    hydro = scale .* (1 .- exp.(-f.Γη .* t))
else
    hydro = fill(Mx[1], n + 1)
end
window = t .>= t_end - t_fit
err = maximum(abs.(Mx .- hydro)[driven ? window : trues(n + 1)]) / scale

Gamma = NaN
Gamma_ratio = NaN
amp_ratio = NaN
drift = NaN
resp_ratio = NaN
dphase = NaN
if driven
    X = hcat(cos.(f.ω .* t[window]), sin.(f.ω .* t[window]))
    c = X \ Mx[window]
    measured = complex(c[1], c[2]) / scale
    resp_ratio = abs(measured) / abs(response)
    dphase = angle(measured / response)
    @printf("driven, ω/Γ_η = %g: |response| / hydrodynamics = %.5f\n", a[:omega],
            resp_ratio)
    @printf("  phase − hydrodynamics = %+.4f rad (hydrodynamics: %.4f, %+.4f)\n", dphase,
            abs(response), angle(response))
    @printf("energy balance: ΔH = %.4e, ∫∂H/∂t = %.4e, miss %.2e\n", ΔH, work, balance)
elseif a[:start] == "rest"
    fit = fit_rise(t, Mx, f.Γη)
    Gamma = fit.Gamma
    Gamma_ratio = fit.Gamma / f.Γη
    amp_ratio = fit.B / scale
    @printf("fit M_x = B (1 − e^{−Γt}):  Γ/Γ_η = %.5f   B/(w A) = %.5f   rms %.1e\n",
            Gamma_ratio, amp_ratio, fit.rms / scale)
else
    # the change of the mode over the run, relative to w A
    drift = (Mx[end] - Mx[1]) / scale
    @printf("equilibrium: M_x(0)/(w A) = %.5f, change over the run %.3e\n", Mx[1] / scale,
            drift)
end
@printf("largest deviation from hydrodynamics / (w A): %.3e\n", err)
@printf("H: ΔH/H = %+.2e; ΔS/S = %+.2e\n", dH, dS)
@printf("%d steps, %.1f s\n", n, wall)

write_record(base;
             run=(driver="shear_shift.jl", tag=tag),
             config=(args=Dict(string(k) => v for (k, v) in a),),
             params=params, eos=eos,
             driver=(k=f.k, kh=f.k * params.h, h=params.h, N=params.N, T0=a[:T0], s0=f.s0,
                     w=f.w, cs2=f.cs2, etas=f.etas, Gamma_eta=f.Γη, t_end=t_end, dt=dt,
                     steps=n),
             outcome=(Gamma=Gamma, Gamma_ratio=Gamma_ratio, amp_ratio=amp_ratio,
                      drift=drift, resp_ratio=resp_ratio, dphase=dphase, err=err,
                      Mx0=Mx[1] / scale, dH=dH, work=work, balance=balance, dS=dS,
                      wall_s=wall))
println("wrote $base.toml")

# ── The figure ───────────────────────────────────────────────────────────────
if PLOT
    title = @sprintf("%s  A = %g  kh = %.2f  N = %d  η/s = %.3g", a[:start], a[:amp],
                     f.k * params.h, params.N, f.etas)
    _, ax = subplots(1, 1; figsize=(7, 4.5))
    ax.plot(t .* f.Γη, Mx ./ scale; label="SPH")
    ax.plot(t .* f.Γη, hydro ./ scale, "k--"; label="hydrodynamics")
    ax.set_xlabel("Γ_η t")
    ax.set_ylabel("M_x (sin ky) / (w A)")
    ax.set_title(title)
    ax.legend()
    tight_layout()
    savefig(base * "_mode.png"; dpi=150)
    println("wrote the figure $(base)_mode.png")
end

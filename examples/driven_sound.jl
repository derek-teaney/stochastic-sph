# driven_sound.jl — sound driven by an oscillating potential, Φ = Φ0 cos kx cos ωt
# (docs/gravity.tex, "What each field drives", Eq. driven; stage C), or by an oscillating
# volume factor, Ψ = Ψ0 cos kx cos ωt (--field psi; stage D2).  Deterministic
# hydrodynamics: the ideal step and the viscous step.
#
# The fluid starts uniform and at rest at T_rel = T0.  After the transients, which decay at
# Γ, the energy density oscillates with the drive (Eq. driven):
#   δe = Re[δe_ω e^{−iωt}] cos kx,   δe_ω = −w k² Φ0 / (c_s²k² − ω² − 2iωΓ),
# Γ = Γ_s k²/2, Γ_s = [2(1 − 1/d) η/s + ζ/s]/T0: a resonance at ω ≈ c_s k with width Γ.
#
# With Ψ (linearized hydrodynamics in the Newtonian gauge, N = 1; gravity.tex, Stage D):
#   ∂_t δe + ∂_x M = −2w ∂_tΨ,   ∂_t M + c_s² ∂_x δe = Γ_s w ∂_x² v − ∂_x Π_Ψ,
#   Π_Ψ = −κ_Ψ ∂_tΨ,   κ_Ψ = 2η(1 − 2/d) + 2ζ  (the extrinsic curvature −∂_tΨ δ_ij in the
#   strain; zero for the conformal fluid at d = 2),
#   δe_ω = [2wω² + iωk² (2wΓ_s − κ_Ψ)] Ψ0 / (c_s²k² − ω² − 2iωΓ).
# The particle energies measure the energy per coordinate area, √g e = (1 + 2Ψ) e, whose
# mode is δe + 2 e0 Ψ.
#
# The measurement: the mode of the particle energies along cos kx,
#   δe(t) = (2/A) Re Σ_a E_a e^{−ikx_a}   (A the area of the box),
# recorded every step, and a fit δe = a cos ωt + b sin ωt over the last --fitperiods
# periods of the drive: δe_ω = a + ib, against hydrodynamics in modulus and phase.  The
# energy balance H(T) − H(0) = ∫ ∂H/∂t dt + W_visc is recorded (the trapezoid rule on the
# steps), with W_visc the change of H in the viscous half steps: with Ψ(t) the work of the
# metric on the viscous stress, ∫ N √g K_ij Π^ij, zero otherwise.
#
# Run:  julia --project examples/driven_sound.jl [options]    (--help for the options)
#
# Outputs, in SR_OUTDIR (default: the current directory), base driven_sound_<tag>:
#   .toml           the run record: the arguments, the prediction, the fit, the balance
#   _mode.png       δe(t) with the steady response of hydrodynamics
# The figure needs PyPlot (the full project); --noplot turns it off.

using ArgParse

function parse_arguments(argv)
    about = "Sound driven by Φ = Φ0 cos kx cos ωt (docs/gravity.tex, Eq. driven)."
    s = ArgParseSettings(; description=about)
    @add_arg_table! s begin
        "--field"
        help = "phi (the potential) or psi (the volume factor)"
        default = "phi"
        range_tester = x -> x in ("phi", "psi")
        "--amp"
        help = "the amplitude Φ0 or Ψ0 of the field"
        arg_type = Float64
        default = 0.01
        "--omega"
        help = "the frequency of the drive over c_s k"
        arg_type = Float64
        default = 1.0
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
        "--etahat"
        help = "the shear viscosity η̂: η/s = c_s η̂"
        arg_type = Float64
        default = 0.05
        "--zetahat"
        help = "the bulk viscosity ζ̂: ζ/s = c_s ζ̂"
        arg_type = Float64
        default = 0.0
        "--transients"
        help = "the time before the fit window, in units of 1/Γ"
        arg_type = Float64
        default = 6.0
        "--fitperiods"
        help = "the fit window, in periods of the drive"
        arg_type = Float64
        default = 2.0
        "--T0"
        help = "the temperature T_rel"
        arg_type = Float64
        default = 1.0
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
        help = "the name of the outputs (default kh<kh>_w<omega>_A<amp>)"
        default = ""
        "--nobalance"
        help = "no energy balance: ∂H/∂t is not computed (with Ψ it re-smooths the volumes " *
               "twice a step; the physics test uses this)"
        action = :store_true
        "--noplot"
        help = "no figure"
        action = :store_true
    end
    return parse_args(argv, s; as_symbols=true)
end

const ARGS_ = parse_arguments(ARGS)

# Deterministic mode: the tree-level Hamiltonian.
get(ENV, "SPH_MODE", "deterministic") == "deterministic" ||
    error("driven_sound.jl is deterministic: unset SPH_MODE (it is $(ENV["SPH_MODE"]))")
ENV["SPH_MODE"] = "deterministic"

using Printf, LinearAlgebra, StaticArrays
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH

const PLOT = !ARGS_[:noplot]
PLOT && include(joinpath(@__DIR__, "plotsetup.jl"))

# ── The fluid and the drive ──────────────────────────────────────────────────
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
    h = a[:kh] / (2π * a[:nx] / a[:L])
    p0 = redirect_stdout(() -> SimParams(a[:L], a[:L], h, a[:ha]; phys_dim=d), devnull)
    kv = SVector(2π * a[:nx] / p0.L[1], 0.0)
    k = kv[1]

    Γ = (2 * (d - 1) / d * etas + zetas) / a[:T0] * k^2 / 2
    ω = a[:omega] * sqrt(cs2v) * k
    mode = FieldMode(a[:amp], kv; omega=ω)
    g = a[:field] == "phi" ? NewtonianGravity(; phi=mode) : NewtonianGravity(; psi=mode)

    S = (x, y) -> s0
    M = (x, y) -> SVector(0.0, 0.0)
    params, ps, cl, eos = setup_ic(h, a[:ha], eos, S, M; L=a[:L], phys_dim=d, gravity=g)

    # the steady response of hydrodynamics (Eq. driven; with Ψ the header)
    denominator = cs2v * k^2 - ω^2 - 2im * ω * Γ
    if a[:field] == "phi"
        response = -w * k^2 * a[:amp] / denominator
        response_noK = response
    else
        η = etas * s0
        ζ = zetas * s0
        Γs = 2Γ / k^2
        κΨ = 2η * (1 - 2 / d) + 2ζ
        e0 = w / (1 + cs2v)
        δe(κ) = (2w * ω^2 + im * ω * k^2 * (2w * Γs - κ)) * a[:amp] / denominator
        response = δe(κΨ) + 2 * e0 * a[:amp]
        response_noK = δe(0.0) + 2 * e0 * a[:amp]    # without the curvature in the strain
    end
    return (; params, ps, cl, eos, g, kv, k, cs2=cs2v, s0, w, d, etas, zetas, Γ, ω,
            response, response_noK)
end

# the amplitude of cos kx in the energy density
function mode(f)
    area = f.params.L[1] * f.params.L[2]
    c = sum(q.H * cis(-dot(f.kv, q.x)) for q in f.ps)
    return 2 * real(c) / area
end

# The fit y = a cos ωt + b sin ωt (+ a constant) by least squares; returns a + ib.
function fit_steady(t, y, ω)
    X = hcat(cos.(ω .* t), sin.(ω .* t), ones(length(t)))
    c = X \ y
    rms = sqrt(sum(abs2, y .- X * c) / length(t))
    return (; amp=complex(c[1], c[2]), offset=c[3], rms)
end

# ── The run ──────────────────────────────────────────────────────────────────
a = ARGS_
f = setup(a)
(; params, ps, cl, eos, g) = f
if isempty(a[:tag])
    tag = @sprintf("%s_kh%g_w%g_A%g", a[:field], a[:kh], a[:omega], a[:amp])
else
    tag = a[:tag]
end
outdir = abspath(setting("SR_OUTDIR", pwd()))
mkpath(outdir)
base = joinpath(outdir, "driven_sound_" * tag)

period = 2π / f.ω
t_fit = a[:fitperiods] * period
t_end = a[:transients] / f.Γ + t_fit
dt = compute_dt(ps, params, eos; mode=:viscous, CFL=a[:cfl])
n = ceil(Int, t_end / dt)
dt = t_end / n
@printf("driven_sound.jl: %s, amplitude %g, ω/(c_s k) = %g, k = %.4g, kh = %.3g, N = %d\n",
        a[:field], a[:amp], a[:omega], f.k, f.k * params.h, params.N)
@printf("η/s = %.4g, Γ = %.4g (Γ/(c_s k) = %.3g); %d steps of %.4g to t = %.4g\n", f.etas,
        f.Γ, f.Γ / (sqrt(f.cs2) * f.k), n, dt, t_end)

t = zeros(n + 1)
de = zeros(n + 1)
de[1] = mode(f)
H0 = total_energy(g, ps, 0.0)
const BALANCE = !a[:nobalance]
rate0 = BALANCE ? energy_rate(ps, params, cl, eos, 0.0) : NaN
work = 0.0
viscous_work = 0.0

# One viscous half step at time τ, and the change of H that it makes: the work of the
# metric on the viscous stress (with Ψ(t), ∫ N √g K_ij Π^ij; zero otherwise, up to the
# error of the step), which ∂H/∂t at fixed state does not contain.
function viscous_half!(τ)
    Hpre = total_energy(g, ps, τ)
    viscous_step!(ps, params, cl, dt / 2, τ, eos)
    update_state!(ps, params, cl, eos; t=τ)
    return total_energy(g, ps, τ) - Hpre
end

dotm = zeros(SVector{2,Float64}, params.N)
wall0 = time()
for i in 1:n
    # generic_step!, with the viscous half steps booked
    t0 = (i - 1) * dt
    global viscous_work += viscous_half!(t0)
    leapfrog_step!(ps, params, cl, dt, t0, eos, dotm)
    global viscous_work += viscous_half!(t0 + dt)
    t[i+1] = i * dt
    de[i+1] = mode(f)
    if BALANCE
        rate1 = energy_rate(ps, params, cl, eos, t[i+1])
        global work += dt * (rate0 + rate1) / 2
        global rate0 = rate1
    end
end
wall = time() - wall0
ΔH = total_energy(g, ps, t_end) - H0
balance = BALANCE ? (ΔH - work - viscous_work) / max(abs(work), abs(ΔH)) : NaN

# ── The comparison ───────────────────────────────────────────────────────────
window = t .>= t_end - t_fit
fit = fit_steady(t[window], de[window], f.ω)
ratio = abs(fit.amp) / abs(f.response)
dphase = angle(fit.amp / f.response)
ratio_noK = abs(fit.amp) / abs(f.response_noK)
dphase_noK = angle(fit.amp / f.response_noK)
@printf("steady response: |δe_ω| / hydrodynamics = %.5f, phase − hydrodynamics = %+.4f rad\n",
        ratio, dphase)
@printf("  hydrodynamics: |δe_ω| = %.4e, phase %+.4f; the fit rms %.1e of |δe_ω|\n",
        abs(f.response), angle(f.response), fit.rms / abs(fit.amp))
if a[:field] == "psi"
    @printf("  against hydrodynamics without the curvature term κ_Ψ: %.5f, %+.4f rad\n",
            ratio_noK, dphase_noK)
end
@printf("energy balance: ΔH = %.4e, ∫∂H/∂t = %.4e, the viscous work %.4e, miss %.2e\n",
        ΔH, work, viscous_work, balance)
@printf("%d steps, %.1f s\n", n, wall)

write_record(base;
             run=(driver="driven_sound.jl", tag=tag),
             config=(args=Dict(string(k) => v for (k, v) in a),),
             params=params, eos=eos,
             driver=(k=f.k, kh=f.k * params.h, h=params.h, N=params.N, T0=a[:T0], w=f.w,
                     cs2=f.cs2, etas=f.etas, Gamma_hydro=f.Γ, omega=f.ω, t_end=t_end,
                     t_fit=t_fit, dt=dt, steps=n),
             outcome=(amp_ratio=ratio, dphase=dphase, amp_ratio_noK=ratio_noK,
                      dphase_noK=dphase_noK, amp_re=real(fit.amp),
                      amp_im=imag(fit.amp), hydro_re=real(f.response),
                      hydro_im=imag(f.response), fit_rms=fit.rms / abs(fit.amp),
                      dH=ΔH, work=work, viscous_work=viscous_work, balance=balance,
                      wall_s=wall))
println("wrote $base.toml")

# ── The figure ───────────────────────────────────────────────────────────────
if PLOT
    title = @sprintf("Φ0 = %g  ω/(c_s k) = %g  kh = %.2f  N = %d  η/s = %.3g", a[:amp],
                     a[:omega], f.k * params.h, params.N, f.etas)
    steady = real.(f.response .* cis.(-f.ω .* t))
    scale = abs(f.response)
    _, ax = subplots(1, 1; figsize=(8, 4.5))
    ax.plot(t ./ period, de ./ scale; label="SPH")
    ax.plot(t ./ period, steady ./ scale, "k--"; label="steady response, hydrodynamics")
    ax.axvspan((t_end - t_fit) / period, t_end / period; color="0.9")
    ax.set_xlabel("t ω / 2π")
    ax.set_ylabel("δe (cos kx) / |δe_ω|")
    ax.set_title(title)
    ax.legend(; fontsize=8)
    tight_layout()
    savefig(base * "_mode.png"; dpi=150)
    println("wrote the figure $(base)_mode.png")
end

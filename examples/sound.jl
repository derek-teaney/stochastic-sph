# sound.jl — a plane wave in deterministic hydrodynamics, with figures, against linearized
# hydrodynamics: the damped sound wave (default) or the shear wave.
#
# It shows and checks the ideal step (the speed of sound, any constant c_s²) and the
# viscous step (the damping by η and ζ), in physical dimension d = 2 or 3 (the simulation
# is 2D).  It replaces testsound.jl and testsound_viscous.jl (examples/legacy).
#
# It is also the physics tests' wave: test/physics/*.jl run it (SR_PLOT=0) at several kh
# and check the ratios in its record against tolerances.
#
# Run:  julia --project examples/sound.jl L h/a nx ny periods [tag] [--v v] [--branch ±1]
#   (-h for the options)
#   L        the box (Lx = L, Ly ≈ L, snapped to the lattice)
#   h/a      the kernel scale over the lattice spacing (h from SR_H, or SR_KH)
#   nx ny    the wave vector k = 2π (nx/Lx, ny/Ly), two integers
#   periods  the length of the run: periods of the sound wave, e-foldings of the shear wave
#            (and of a sound wave that damps faster than it turns, |ω0| < Γ)
#   tag      the name of the outputs (default <wave>_<nx><ny>_d<d>)
#   --v      the velocity of the fluid along x (default 0: the fluid at rest, the path and
#            the record of before)
#   --branch the sound wave of the moving fluid, +1 or −1: the root of Eq. mv:quadratic
#            (+1 runs with the flow for k_x > 0; default +1)
#
# The moving fluid (docs/moving.tex): the background moves at v along
# x, the wave starts as the eigenmode built in the rest frame of the fluid and boosted, and
# the prediction is Eq. mv:damp (to first order in the viscosity; Tab. tab:moving).
#
# Outputs, in SR_OUTDIR (default: the current directory):
#   <tag>.toml                the run record: inputs, ω_R and Γ measured and from
#                             hydrodynamics, the conservation of H
#   <tag>_ic.png              the particles at the start, colored by M_x and M_y
#   <tag>_evolution.png       M·e along x at y = L/2 at several times, with hydrodynamics
#   <tag>_decay.png           the Fourier mode c(t): log|c| and its unwrapped phase, with
#                             the fitted lines and hydrodynamics
#   <tag>_fields.png          the modes of E, M_x and M_y against time, with hydrodynamics
#   <tag>_mode.csv            c(t) (|c|, the unwrapped phase) and the modes of E, M_x, M_y
#   <tag>_final.png           M·e along x at the end, with hydrodynamics
#   <tag>_final_particles.png the particles at the end
# The figures need PyPlot (the full project); SR_PLOT=0 turns them off.
#
# The inputs (src/settings.jl, `julia src/settings.jl --list`):
#   SR_WAVE      sound (default) or shear
#   SR_WAVE_AMP  the amplitude ε: δs/s (sound) or the speed (shear) (default 1e-3)
#   SR_H         the kernel scale h (default 0.05)
#   SR_KH        kh instead: h = kh/k (default 0: h from SR_H)
#   SR_ETABYS    η/s (default 0.02), SR_ZETABYS ζ/s (default 0)
#   SR_CS2       c_s² (default 0: the conformal fluid of dimension d, 1/d)
#   SR_PHYS_DIM  d = 2 (default) or 3
#   SR_OUTDIR, SR_PLOT
#
# The fluid is at rest at T_rel = 1, so the sound wave damps at Γ_s k²/2 with
# Γ_s = 2(1 − 1/d) η/s + ζ/s.
#
# Deterministic mode (SPH_MODE=deterministic): the tree-level Hamiltonian.
get(ENV, "SPH_MODE", "deterministic") == "deterministic" ||
    error("sound.jl is deterministic: unset SPH_MODE (it is $(ENV["SPH_MODE"]))")
ENV["SPH_MODE"] = "deterministic"

using ArgParse

function parse_arguments(argv)
    about = "A plane wave in deterministic hydrodynamics against linearized hydrodynamics, " *
            "in a fluid at rest or moving along x (the header of examples/sound.jl)."
    s = ArgParseSettings(; description=about)
    @add_arg_table! s begin
        "L"
        help = "the box (Lx = L, Ly ≈ L, snapped to the lattice)"
        arg_type = Float64
        required = true
        "ha"
        help = "h/a, the kernel scale over the lattice spacing"
        arg_type = Float64
        required = true
        "nx"
        help = "the wave vector k = 2π (nx/Lx, ny/Ly)"
        arg_type = Int
        required = true
        "ny"
        arg_type = Int
        required = true
        "periods"
        help = "periods of the sound wave, e-foldings of the shear wave"
        arg_type = Float64
        required = true
        "tag"
        help = "the name of the outputs (default <wave>_<nx><ny>_d<d>)"
        default = ""
        "--v"
        help = "the velocity of the fluid along x"
        arg_type = Float64
        default = 0.0
        "--branch"
        help = "the sound wave of the moving fluid, +1 or -1"
        arg_type = Int
        default = 1
        range_tester = b -> b in (-1, 1)
        "--level"
        help = "the moving fluid: the start, the projection and the prediction of the " *
               "linearized mode: exact; first (eigenvector and frequency to first order " *
               "in the viscosity); minimal (the ideal eigenvector, the frequency to first " *
               "order: the zeroth order with the secular terms resummed)"
        arg_type = Symbol
        default = :exact
        range_tester = l -> l in (:exact, :first, :minimal)
        "--jitter"
        help = "the jitter of the lattice sites, uniform in ±jitter·a/2 per component " *
               "(default 0: the lattice)"
        arg_type = Float64
        default = 0.0
    end
    return parse_args(argv, s; as_symbols=true)
end

const PARSED = parse_arguments(ARGS)
abs(PARSED[:v]) < 1 || error("sound.jl: |v| = $(abs(PARSED[:v])) ≥ 1")

using Printf, LinearAlgebra, StaticArrays
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH

# ── The plane wave ──────────────────────────────────────────────────────────
# The fluid: at rest at T_rel = T0 = 1, on the hexagonal lattice in a periodic box, with
# one plane wave of wave vector k = 2π (nx/Lx, ny/Ly).
#
# Linearized hydrodynamics in d physical dimensions (phys_dim; the simulation is 2D):
#   sound   ω = ω_R − iΓ,   ω_R = √(c_s²k² − Γ²),   Γ = Γ_s k²/2,
#           Γ_s = (2(1 − 1/d) η/s + ζ/s) / T0
#   shear   ω_R = 0,   Γ = (η/s) k² / T0
#
# The sound wave starts as the exact damped eigenmode, so that its Fourier mode is one
# exponential.
#
# The measurement: the Fourier mode of the particle momenta along e,
#   c(t) = Σ_a (m_a·e) e^{−i k·x_a},   e = k̂ (sound) or k̂⊥ (shear),
# recorded every step and fitted to c₀ e^{−iω_R t − Γt}: ω_R from the slope of its
# unwrapped phase, Γ from the slope of log|c|.

# Linearized hydrodynamics: ω_R, Γ and Γ_s of the wave.
#
# The sound wave must propagate: Γ < c_s k.
function wave_hydro(kind::Symbol, k, cs2, etas, zetas, d, T0)
    if kind === :sound
        Γs = (2 * (d - 1) / d * etas + zetas) / T0
        Γ = Γs * k^2 / 2
        if Γ >= sqrt(cs2) * k
            error("sound wave overdamped: Γ = Γ_s k²/2 = $Γ ≥ c_s k = $(sqrt(cs2) * k); " *
                  "lower η/s, ζ/s or k")
        end
        return (omega=sqrt(cs2 * k^2 - Γ^2), Gamma=Γ, Gamma_s=Γs)
    elseif kind === :shear
        return (omega=0.0, Gamma=etas * k^2 / T0, Gamma_s=NaN)
    else
        error("wave_hydro: kind = :$kind; the waves are :sound and :shear")
    end
end

# The waves of the fluid moving at v along x (moving.tex), to first
# order in the viscosity.  The phase φ = k·x − ωt is the same in the rest frame, where
#   ω' = γ(ω − v k_x),  k'_x = γ(k_x − v ω),  k'_y = k_y            (Eq. mv:boost)
# and the waves are those at rest (Eq. mv:rest).  The ideal frequency ω0: the shear wave is
# advected, ω0 = v k_x; the sound waves are the roots of Eq. mv:quadratic, branch ±1.  The
# damping, Eq. mv:damp:  Γ = Γ' / (γ (1 + v ∂Ω/∂k'_x)), with Γ' the rest-frame damping at
# the ideal k' and Ω the ideal rest-frame frequency.  Returns ω0, Γ, Γ_s, the ideal k', and
# the complex ω' and k' at ω = ω0 − iΓ (for the eigenmode).
function wave_hydro_moving(kind::Symbol, kv, v, branch, cs2, etas, zetas, d, T0)
    γ = 1 / sqrt(1 - v^2)
    kx, ky = kv
    if kind === :shear
        ω0 = v * kx
        kpx = γ * (kx - v * ω0)
        Γ = etas / T0 * (kpx^2 + ky^2) / γ                  # ∂Ω/∂k'_x = 0
        Γs = NaN
    elseif kind === :sound
        a = 1 - cs2 * v^2
        b = -2 * v * kx * (1 - cs2)
        c = (v^2 - cs2) * kx^2 - cs2 * (1 - v^2) * ky^2
        ω0 = (-b + branch * sqrt(b^2 - 4 * a * c)) / (2 * a)
        Ω = γ * (ω0 - v * kx)
        kpx = γ * (kx - v * ω0)
        Γs = (2 * (d - 1) / d * etas + zetas) / T0
        Γp = Γs * Ω^2 / (2 * cs2)
        Γ = Γp / (γ * (1 + v * cs2 * kpx / Ω))
    else
        error("wave_hydro_moving: kind = :$kind; the waves are :sound and :shear")
    end
    ω = ω0 - im * Γ
    return (omega=ω0, Gamma=Γ, Gamma_s=Γs, kprime=SVector(kpx, ky), gamma=γ,
            omega_c=γ * (ω - v * kx), kprime_c=SVector(γ * (kx - v * ω), complex(ky)))
end

# The ideal eigenmode of the moving fluid, in the rest frame of the background:
# δs/s0 = ε e^{iφ} and δv' = ε Ω k'/|k'|² e^{iφ} (sound), or δs = 0 and
# δv' = ε (−k'_y, k'_x)/|k'| e^{iφ} (shear), at the ideal Ω and k' (hyd of
# wave_hydro_moving with η = ζ = 0).  It fixes the normalization of the start, which is the
# projection of this mode on the linearized mode (moving_start).  Returns the amplitudes
# (δs/s0, δv') of e^{iφ}.
function moving_amplitudes(kind, hyd, eps)
    kp = hyd.kprime_c
    kk = kp[1]^2 + kp[2]^2                                  # k'·k', not |k'|²
    if kind === :sound
        return (eps + 0im, eps * hyd.omega_c * kp / kk)
    else
        return (0.0 + 0im, eps * SVector(-kp[2], kp[1]) / sqrt(kk))
    end
end

# The lab momentum density of the eigenmode to first order, the complex amplitude of e^{iφ}:
# M = w γ_u² u, w = T s with T ∝ s^{c_s²}, so δw/w0 = (1 + c_s²) δs/s0, and
# δu = (δv'_x/γ², δv'_y/γ).
function moving_dM(amp, v, w0, cs2)
    γ = 1 / sqrt(1 - v^2)
    δs, δv = amp
    return w0 * SVector((1 + cs2) * δs * γ^2 * v + γ^2 * (1 + v^2) * δv[1], γ * δv[2])
end

# The lab energy density of the eigenmode to first order, the complex amplitude of e^{iφ}:
# E = w γ_u² − p, with δe' = w0 δs/s0 in the rest frame (de = T ds), δw = (1 + c_s²) δe',
# δp = c_s² δe' and δ(γ_u²) = 2γ⁴ v δu_x = 2γ² v δv'_x.
function moving_dE(amp, v, w0, cs2)
    γ = 1 / sqrt(1 - v^2)
    δs, δv = amp
    return w0 * ((γ^2 * (1 + cs2) - cs2) * δs + 2 * γ^2 * v * δv[1])
end

# The start of the moving fluid: the linearized mode n of the moving fluid
# (src/linear_modes.jl) of the level (:exact, :first, :minimal), with the amplitude it has in
# the ideal eigenmode of moving_amplitudes.  Returns δβ_μ, the
# complex amplitude of e^{iφ}, and the lab densities (δE, δM_x, δM_y) = χ0 δβ.
function moving_start(modes, n, kind, ideal, v, w0, cs2, eps; level=:exact)
    amp = moving_amplitudes(kind, ideal, eps)
    dM = moving_dM(amp, v, w0, cs2)
    dU0 = SVector(moving_dE(amp, v, w0, cs2), dM[1], dM[2])

    dβ = mode_amplitude(modes, n, dU0; order=level) * mode_beta(modes, n; order=level)
    return dβ, modes.chi0 * dβ
end

# The predicted amplitudes (E, M_x, M_y) of e^{iφ} in the lab at t = 0, at rest or moving;
# in time each goes as e^{−iω_R t − Γt}.
function wave_amplitudes(w)
    (; kind, hyd, kv, k, eps, v, w0, cs2) = w
    if w.moving
        return (E=w.dU[1], Mx=w.dU[2], My=w.dU[3])
    elseif kind === :sound
        ω = hyd.omega - im * hyd.Gamma
        amp = (eps + 0im, eps * ω * kv / k^2)
    else
        amp = (0.0 + 0im, eps * SVector(-kv[2], kv[1]) / k .+ 0im)
    end
    dM = moving_dM(amp, v, w0, cs2)
    return (E=moving_dE(amp, v, w0, cs2), Mx=dM[1], My=dM[2])
end

# The Fourier amplitude of a density from the particles' shares X_a (energies, momenta):
# f(x) = Re[A e^{ik·x}] gives A = (2/area) Σ_a X_a e^{−ik·x_a}
field_mode(ps, kv, area, X) = 2 / area * sum(X(p) * cis(-dot(kv, p.x)) for p in ps)

# The background entropy density at T_rel = T0 for the constant-c_s² EOS:
# T ∝ s^{c_s²}, so s0 = s1 (T0/T1)^{1/c_s²} with T1 the temperature at s1 = 1.
function wave_background(eos, T0)
    cs2v = cs2(eos)
    s0 = (T0 / trel_of_srel(eos, 1.0))^(1 / cs2v)
    return s0
end

# The fluid with its wave.
#
# The background is at T_rel = T0.
#
# h is given, or kh (then h = kh/k at the box's k; the kh reached is in the result).
# cs2 = 0 is the conformal fluid of dimension d, c_s² = 1/d.  eps is the amplitude:
# δs/s for the sound wave, the speed for the shear wave.
#
# v ≠ 0: the background moves at v along x (lab densities S = γ s0, M = w0 γ² v) and the
# wave is the linearized mode of that fluid of the given kind and branch (moving_start; exact
# or to first order or minimal, level); the state is β_μ + Re[δβ_μ e^{iφ}] exactly: T and
# u^μ from β, then S = s u^0 and M = T s u^0 u^i.  hyd holds the frequency of the level,
# and the exact and first-order ones, with Eq. mv:damp.
function wave_setup(kind::Symbol; L=1.0, ha=3.0, h=nothing, kh=nothing, nx=1, ny=1,
                    cs2=0.0, etas=0.0, zetas=0.0, d=2, eps=1e-3, T0=1.0, v=0.0,
                    branch=1, jitter=0.0, level=:exact)
    cs2v = cs2 > 0 ? cs2 : 1 / d
    # s = T^d (σ = 1); a fluid off conformal has its scale at the background, Λ = T0.  The
    # linear waves depend on T0, η/s, ζ/s and c_s² only.
    eos = cs2v == 1 / d ? conformal_eos(d; η_by_s=etas, ζ_by_s=zetas) :
          constant_cs2_eos(; d, cs2=cs2v, s_Λ=T0^d, η_by_s=etas, ζ_by_s=zetas)

    s0 = wave_background(eos, T0)
    w0 = T0 * s0                            # e + p at rest

    # h from kh, at the nominal box (the lattice snaps Ly a little)
    if h === nothing
        kh === nothing && error("wave_setup: give h or kh")
        h = kh / (2π * sqrt(nx^2 + ny^2) / L)
    end

    # the box of the run, then the wave vector
    p0 = redirect_stdout(() -> SimParams(L, L, h, ha; phys_dim=d), devnull)
    kv = SVector(2π * nx / p0.L[1], 2π * ny / p0.L[2])
    k = norm(kv)
    k̂ = kv / k
    k̂⊥ = SVector(-k̂[2], k̂[1])
    moving = v != 0
    hyd = moving ? wave_hydro_moving(kind, kv, v, branch, cs2v, etas, zetas, d, T0) :
          wave_hydro(kind, k, cs2v, etas, zetas, d, T0)

    # the moving fluid: its linearized modes, and the mode of the wave
    modes = nothing
    n = 0
    if moving
        modes = linear_modes(T0, s0, cs2v, etas * s0, zetas * s0, SVector(v, 0.0), kv; d)
        modekind = kind === :shear ? :shear : branch == 1 ? :sound_plus : :sound_minus
        n = mode_index(modes, modekind)
        ω = mode_omega(modes, n, level)
        first_order = hyd
        hyd = (omega=real(ω), Gamma=-imag(ω), Gamma_s=first_order.Gamma_s,
               kprime=first_order.kprime, gamma=first_order.gamma,
               omega_exact=modes.omega[n], omega_first=modes.omega1[n],
               omega_mv=first_order.omega, Gamma_mv=first_order.Gamma)
    end

    # the initial condition: the damped eigenmode (sound) or a transverse flow (shear)
    A = eps * w0
    phase(x, y) = dot(kv, SVector(x, y))
    Mbg = SVector(0.0, 0.0)                 # the momentum density of the background
    dM = SVector(0.0im, 0.0im)              # the lab δM of the eigenmode, of e^{iφ}
    dU = SVector(0.0im, 0.0im, 0.0im)       # the lab (δE, δM_x, δM_y)
    if moving
        γ = hyd.gamma
        Mbg = SVector(w0 * γ^2 * v, 0.0)
        ideal = wave_hydro_moving(kind, kv, v, branch, cs2v, 0.0, 0.0, d, T0)
        dβ, dU = moving_start(modes, n, kind, ideal, v, w0, cs2v, eps; level)
        dM = SVector(dU[2], dU[3])
        β0 = beta_of_state(T0, SVector(v, 0.0))
        function state(x, y)
            β = β0 + real.(dβ .* cis(phase(x, y)))
            T, u = state_of_beta(β)
            sr = s0 * (T / T0)^(1 / cs2v)
            return sr * u[1], T * sr * u[1] * SVector(u[2], u[3])
        end
        S = (x, y) -> state(x, y)[1]
        M = (x, y) -> state(x, y)[2]
        # e along the lab momentum density of the eigenmode
        er = real.(dM)
        e = norm(er) > 1e-3 * norm(dM) ? er / norm(er) : imag.(dM) / norm(imag.(dM))
    elseif kind === :sound
        S = (x, y) -> s0 * (1 + eps * cos(phase(x, y)))
        M = (x, y) -> A * ((hyd.omega / k) * cos(phase(x, y)) +
                           (hyd.Gamma / k) * sin(phase(x, y))) * k̂
        e = k̂
    else
        S = (x, y) -> s0
        M = (x, y) -> A * cos(phase(x, y)) * k̂⊥
        e = k̂⊥
    end

    params, ps, cl, eos = setup_ic(h, ha, eos, S, M; L, phys_dim=d, jitter)
    return (; kind, params, ps, cl, eos, kv, k, e, hyd, T0, s0, w0, A, eps, cs2=cs2v,
            etas, zetas, d, nx, ny, v, branch, moving, Mbg, dM, dU, modes, n, level)
end

# the Fourier mode of the momenta along e
wave_mode(ps, kv, e) = sum(dot(p.m, e) * cis(-dot(kv, p.x)) for p in ps)

# Evolve the wave with the deterministic step (generic_step!: viscous half steps around the
# leapfrog) to t_end, recording c(t) every step.
#
# t_end: `periods` periods of the sound wave, or `periods` e-foldings of the shear wave.
#
# each(step, t), if given, is called after every step (the table and the figures).
function wave_evolve!(w; periods=2.0, CFL=0.2, each=nothing)
    (; params, ps, cl, eos, kv, e, hyd) = w
    t_end = periods * wave_tunit(w)
    isfinite(t_end) || error("wave_evolve!: the shear wave needs η/s > 0")

    dt = compute_dt(ps, params, eos; mode=:viscous, CFL)
    # the moving fluid: compute_dt takes the signal speed to be c_s; it is
    # v_sig = (v + c_s)/(1 + v c_s)
    if w.moving
        cs = sqrt(w.cs2)
        dt *= cs * (1 + abs(w.v) * cs) / (abs(w.v) + cs)
    end
    n = ceil(Int, t_end / dt)
    dt = t_end / n

    t = zeros(n + 1)
    c = zeros(ComplexF64, n + 1)
    c[1] = wave_mode(ps, kv, e)

    # the modes of E, M_x and M_y, for the figure of the fields
    area = params.L[1] * params.L[2]
    fields = zeros(ComplexF64, n + 1, 3)
    shares = (p -> p.H, p -> p.m[1], p -> p.m[2])
    function record_fields(i)
        for (j, X) in enumerate(shares)
            fields[i, j] = field_mode(ps, kv, area, X)
        end
    end
    record_fields(1)
    H0 = sum(p.H for p in ps)
    S0 = sum(entropy_of(p) for p in ps)
    P0 = sum(p.m for p in ps)

    dotm = zeros(SVector{2,Float64}, params.N)
    for i in 1:n
        generic_step!(ps, params, cl, dt, (i - 1) * dt, eos, dotm)
        t[i+1] = i * dt
        c[i+1] = wave_mode(ps, kv, e)
        record_fields(i + 1)
        each === nothing || each(i, t[i+1])
    end

    H1 = sum(p.H for p in ps)
    S1 = sum(entropy_of(p) for p in ps)
    # the change of the total momentum, over the momentum of the background (moving) or
    # over Σ|m_a| (at rest)
    P1 = sum(p.m for p in ps)
    Pscale = w.moving ? norm(P0) : sum(norm(p.m) for p in ps)
    return (; t, c, fields, dt, steps=n, t_end, dH=(H1 - H0) / abs(H0), dS=(S1 - S0) / S0,
            dP=norm(P1 - P0) / Pscale)
end

# The unit of time: the period 2π/|ω0| of a sound wave, or the e-folding time 1/Γ of the
# shear wave and of a sound wave that damps faster than it turns
function wave_tunit(w)
    (; hyd) = w
    turns = w.kind === :sound && (!w.moving || abs(hyd.omega) > hyd.Gamma)
    return turns ? 2π / abs(hyd.omega) : 1 / hyd.Gamma
end

# ω_R and Γ from c(t): least-squares slopes of the unwrapped phase and of log|c|.
#
# floor > 0: only the points before |c| first falls below floor·|c(0)| (a wave that damps
# fast reaches the level of the other modes and of the noise); the phase is unwrapped over
# the whole run.
function wave_fit(t, c; floor=0.0)
    φ = angle.(c)
    for i in 2:length(φ)
        φ[i] = φ[i-1] + rem2pi(φ[i] - φ[i-1], RoundNearest)
    end

    below = findfirst(abs.(c) .< floor * abs(c[1]))
    nfit = below === nothing ? length(t) : max(below - 1, 3)
    X = hcat(ones(nfit), t[1:nfit])
    amp_line = X \ log.(abs.(c[1:nfit]))
    phase_line = X \ φ[1:nfit]
    Γ = -amp_line[2]
    ω = -phase_line[2]

    # the lines themselves, for the figure: log|c| = a0 − Γt, φ = φ0 − ωt
    return (omega=ω, Gamma=Γ, logc0=amp_line[1], phi0=phase_line[1], phase=φ,
            t_fit=t[nfit])
end

# ── The inputs ───────────────────────────────────────────────────────────────
function read_inputs(argv, parsed)
    wave = setting("SR_WAVE")
    d = setting("SR_PHYS_DIM")
    args = (L=parsed[:L], ha=parsed[:ha], nx=parsed[:nx], ny=parsed[:ny],
            periods=parsed[:periods], argv=collect(argv))
    tag = isempty(parsed[:tag]) ? "$(wave)_$(args.nx)$(args.ny)_d$(d)" : parsed[:tag]

    cs2 = setting("SR_CS2", 0.0)
    cs = sqrt(cs2 > 0 ? cs2 : 1 / d)
    etas = setting("SR_ETABYS", 0.02)
    zetas = setting("SR_ZETABYS")
    physics = (wave=wave, d=d, etahat=etas / cs, zetahat=zetas / cs, etas=etas,
               zetas=zetas, cs2=cs2, h=setting("SR_H"), kh=setting("SR_KH"),
               eps=setting("SR_WAVE_AMP"))
    output = (outdir=setting("SR_OUTDIR", pwd()), plot=setting("SR_PLOT"), tag=tag)
    return (; args, physics, output)
end

const CFG = read_inputs(ARGS, PARSED)
const VEL = PARSED[:v]
const BRANCH = PARSED[:branch]
const JITTER = PARSED[:jitter]
const LEVEL = PARSED[:level]
for g in (:args, :physics, :output)
    t = getfield(CFG, g)
    items = ["$k = $v" for (k, v) in pairs(t) if k !== :argv]
    println(rpad("config $g:", 18), join(items, ", "))
end

# PyPlot first, so that a missing PyPlot stops the run before it starts
CFG.output.plot && include(joinpath(@__DIR__, "plotsetup.jl"))

# ── The fluid and its wave ───────────────────────────────────────────────────
const A = CFG.args
const P = CFG.physics
w = wave_setup(P.wave; L=A.L, ha=A.ha, nx=A.nx, ny=A.ny, cs2=P.cs2, etas=P.etas,
               zetas=P.zetas, d=P.d, eps=P.eps,
               h=(P.kh > 0 ? nothing : P.h), kh=(P.kh > 0 ? P.kh : nothing), v=VEL,
               branch=BRANCH, jitter=JITTER, level=LEVEL)
hyd = w.hyd
mkpath(CFG.output.outdir)
base = joinpath(CFG.output.outdir, CFG.output.tag)

@printf("k = 2π(%d/Lx, %d/Ly) = (%.4g, %.4g), |k| = %.4g, kh = %.3g\n", A.nx, A.ny,
        w.kv[1], w.kv[2], w.k, w.k * w.params.h)
# the dimensionless numbers (src/runinfo.jl run_numbers); L the box along k
const NUMBERS = run_numbers(w.params, w.eos; srel0=w.s0, Trel0=w.T0,
                            v=VEL, stochastic=false, k=w.k, L=2π / w.k * hypot(A.nx, A.ny))
print_numbers(NUMBERS)
@printf("c_s² = %.4g  η/s = %.4g  ζ/s = %.4g  d = %d\n", w.cs2, w.etas, w.zetas, w.d)
if w.moving
    @printf("moving fluid: v = %.4g (γ = %.4g), branch %+d; k' = (%.4g, %.4g)\n", w.v,
            hyd.gamma, w.branch, hyd.kprime[1], hyd.kprime[2])
    ωx, ω1 = hyd.omega_exact, hyd.omega_first
    @printf("linearized hydrodynamics, exact:       ω_R = %.6g  Γ = %.6g\n", real(ωx), -imag(ωx))
    @printf("                          first order: ω_R = %.6g  Γ = %.6g\n", real(ω1), -imag(ω1))
    @printf("the start, the projection and the prediction: --level %s\n", LEVEL)
elseif P.wave === :sound
    @printf("hydrodynamics: ω_R = %.6g  Γ = %.6g  (Γ/ω_R = %.3g)\n", hyd.omega, hyd.Gamma,
            hyd.Gamma / hyd.omega)
else
    @printf("hydrodynamics: Γ = %.6g\n", hyd.Gamma)
end

# the analytic momentum density along e (sound: the damped eigenmode; shear: its decay)
function analytic_Me(x, y, t)
    φ = dot(w.kv, SVector(x, y)) - hyd.omega * t
    decay = exp(-hyd.Gamma * t)
    if w.moving
        return dot(w.Mbg, w.e) + real(dot(w.dM, w.e) * cis(φ)) * decay
    elseif P.wave === :sound
        return w.A * ((hyd.omega / w.k) * cos(φ) + (hyd.Gamma / w.k) * sin(φ)) * decay
    else
        return w.A * cos(φ) * decay
    end
end

# M·e along x at y = L/2: the SPH kernel average and hydrodynamics
const YSLICE = w.params.L[2] / 2
function slice(t)
    xs, fs = plot_slice(w.ps, w.params, w.cl; field=p -> dot(p.M, w.e), dim=:x)
    return (; t, xs, fs, hydro=[analytic_Me(x, YSLICE, t) for x in xs])
end

# the particles colored by M_x and M_y
function particles_figure(title, file)
    fig, (ax1, ax2) = subplots(1, 2; figsize=(11, 4.5))
    fig.suptitle(title)
    plot_particles(w.ps, w.params; field=p -> p.M[1], clabel="M_x", title="M_x", ax=ax1)
    plot_particles(w.ps, w.params; field=p -> p.M[2], clabel="M_y", title="M_y", ax=ax2)
    tight_layout()
    savefig(file; dpi=150)
end

title = @sprintf("%s  k=2π(%d,%d)  d=%d  c_s²=%.3g  η/s=%.3g  ζ/s=%.3g  kh=%.2f", P.wave,
                 A.nx, A.ny, w.d, w.cs2, w.etas, w.zetas, w.k * w.params.h)
CFG.output.plot && particles_figure("start: " * title, base * "_ic.png")

# ── The run ──────────────────────────────────────────────────────────────────
# the unit of time: the period (sound) or the e-folding time (shear)
tunit = wave_tunit(w)
tname = tunit == 1 / hyd.Gamma ? "t·Γ" : "t/period"

# the table about every 10% of the run, a slice for the figures about every 12%
nominal = ceil(Int, A.periods * tunit / compute_dt(w.ps, w.params, w.eos; mode=:viscous))
every_row = max(1, nominal ÷ 10)
every_slice = max(1, nominal ÷ 8)
slices = CFG.output.plot ? [slice(0.0)] : []

c0 = abs(wave_mode(w.ps, w.kv, w.e))
H0 = sum(p.H for p in w.ps)
@printf("  %8s  %10s  %10s  %10s  %12s\n", "step", tname, "|c|/|c₀|", "e^{−Γt}", "ΔH/H₀")
function each_step(step, t)
    if step % every_row == 0
        c = abs(wave_mode(w.ps, w.kv, w.e))
        H = sum(p.H for p in w.ps)
        @printf("  %8d  %10.4f  %10.6f  %10.6f  %+12.3e\n", step, t / tunit, c / c0,
                exp(-hyd.Gamma * t), (H - H0) / abs(H0))
    end
    if CFG.output.plot && step % every_slice == 0
        push!(slices, slice(t))
    end
end

wall0 = time()
ev = wave_evolve!(w; periods=A.periods, each=each_step)
wall = time() - wall0

# the moving fluid: the amplitude of the mode in the measured (δE, δM_x, δM_y), projected
# with the eigenvector of the level (the other two modes drop out), and with that of the
# other level;
# the fit is that of the projection, down to 1% of the start (FIT_FLOOR), and the momenta
# along e are kept for comparison
const FIT_FLOOR = 1e-2
function project(level)
    return [mode_amplitude(w.modes, w.n, SVector{3}(ev.fields[i, :]); order=level)
            for i in eachindex(ev.t)]
end
cfit = ev.c
fits_moving = (;)
if w.moving
    cfit = project(LEVEL)
    other = wave_fit(ev.t, project(LEVEL === :exact ? :first : :exact); floor=FIT_FLOOR)
    # (the other projection: first for the level exact, exact for the others)
    along_e = wave_fit(ev.t, ev.c; floor=FIT_FLOOR)
    fits_moving = (omega_other=other.omega, Gamma_other=other.Gamma,
                   omega_e=along_e.omega, Gamma_e=along_e.Gamma)

    # the purity of the start: the largest amplitude of the other two modes in the measured
    # densities at t = 0, over that of the mode
    U0 = SVector{3}(ev.fields[1, :])
    others = (m for m in 1:3 if m != w.n)
    start_other = maximum(abs(mode_amplitude(w.modes, m, U0; order=LEVEL)) for m in others)
    fits_moving = merge(fits_moving, (start_other=start_other / abs(cfit[1]),))
end
fit = w.moving ? wave_fit(ev.t, cfit; floor=FIT_FLOOR) : wave_fit(ev.t, cfit)

# ── The comparison ───────────────────────────────────────────────────────────
ωr = hyd.omega != 0 ? fit.omega / hyd.omega : NaN
Γr = hyd.Gamma > 0 ? fit.Gamma / hyd.Gamma : NaN
println()
@printf("measured:      ω_R = %.6g  Γ = %.6g\n", fit.omega, fit.Gamma)
@printf("hydrodynamics: ω_R = %.6g  Γ = %.6g\n", hyd.omega, hyd.Gamma)
@printf("ratio:         ω_R/ω_hyd = %.5f  Γ/Γ_hyd = %.5f\n", ωr, Γr)
@printf("conservation:  ΔH/H = %+.2e  ΔS/S = %+.2e (the entropy produced)\n", ev.dH, ev.dS)
if w.moving
    @printf("               |ΔP|/|P| = %.2e (the total momentum)\n", ev.dP)
    @printf("the other projection: ω_R = %.6g  Γ = %.6g;  the momenta along e: ω_R = %.6g  Γ = %.6g\n",
            fits_moving.omega_other, fits_moving.Gamma_other, fits_moving.omega_e,
            fits_moving.Gamma_e)
    @printf("the start: the other two modes at %.2e of the mode\n", fits_moving.start_other)
end
@printf("%d steps, dt = %.4g, %.1f s\n", ev.steps, ev.dt, wall)

# ── The record ───────────────────────────────────────────────────────────────
# the moving fluid adds v, the branch, k' and the direction e; at rest the record is that
# of before
moving_record = w.moving ?
                (v=w.v, branch=w.branch, level=string(LEVEL), gamma=hyd.gamma,
                 kprime=collect(hyd.kprime), e=collect(w.e)) : (;)
moving_outcome = (;)
if w.moving
    moving_outcome = merge((dP=ev.dP,
                            omega_exact=real(hyd.omega_exact),
                            Gamma_exact=-imag(hyd.omega_exact),
                            omega_first=real(hyd.omega_first),
                            Gamma_first=-imag(hyd.omega_first), Gamma_mv=hyd.Gamma_mv,
                            t_fit=fit.t_fit),
                           fits_moving)
end
jitter_record = JITTER > 0 ? (jitter=JITTER, seed=w.params.seed) : (;)
write_record(base;
             run=(driver="sound.jl", tag=CFG.output.tag, args=A.argv),
             config=(args=A, physics=P, output=CFG.output),
             params=w.params, eos=w.eos, numbers=NUMBERS,
             driver=merge((k=collect(w.kv), kh=w.k * w.params.h, N=w.params.N, T0=w.T0,
                           s0=w.s0, eps=w.eps, t_end=ev.t_end, dt=ev.dt, steps=ev.steps),
                          moving_record, jitter_record),
             outcome=merge((omega=fit.omega, omega_hydro=hyd.omega, Gamma=fit.Gamma,
                            Gamma_hydro=hyd.Gamma, omega_ratio=ωr, Gamma_ratio=Γr,
                            dH=ev.dH, dS=ev.dS, wall_s=wall),
                           moving_outcome))
println("wrote $base.toml")

# the modes, so that a run can be plotted again: c(t) (|c|, the unwrapped phase; for the
# moving fluid the projection on the mode) and the complex amplitudes of E, M_x and M_y
open(base * "_mode.csv", "w") do io
    println(io, "t,abs_c,phase,re_E,im_E,re_Mx,im_Mx,re_My,im_My")
    for i in eachindex(ev.t)
        f = ev.fields[i, :]
        row = (ev.t[i], abs(cfit[i]), fit.phase[i], real(f[1]), imag(f[1]), real(f[2]),
               imag(f[2]), real(f[3]), imag(f[3]))
        println(io, join(row, ","))
    end
end

# ── The figures ──────────────────────────────────────────────────────────────
if CFG.output.plot
    # the evolution: SPH (colors, early to late) and hydrodynamics (dotted)
    _, ax = subplots(1, 1; figsize=(9, 5))
    cmap = get_cmap("plasma")
    for (i, s) in enumerate(slices)
        color = cmap(0.05 + 0.85 * (i - 1) / max(length(slices) - 1, 1))
        ax.plot(s.xs, s.fs; color=color, label=@sprintf("%s = %.2f", tname, s.t / tunit))
        ax.plot(s.xs, s.hydro, "k:"; linewidth=0.7)
    end
    ax.set_xlabel("x")
    ax.set_ylabel("M·e at y = L/2")
    ax.set_title(title)
    ax.legend(; fontsize=7, ncol=2)
    tight_layout()
    savefig(base * "_evolution.png"; dpi=150)

    # the Fourier mode and the fits: log|c| (the damping) and the unwrapped phase (the
    # frequency), each with the least-squares line of wave_fit and hydrodynamics
    c0 = abs(cfit[1])
    tt = ev.t ./ tunit
    fig, (ax1, ax2) = subplots(1, 2; figsize=(12, 4.5))
    fig.suptitle(title)

    ax1.semilogy(tt, abs.(cfit) ./ c0; lw=2, label="SPH")
    ax1.semilogy(tt, exp.(fit.logc0 .- fit.Gamma .* ev.t) ./ c0, "-"; color="C1", lw=1,
                 label=@sprintf("fit, Γ = %.4g", fit.Gamma))
    ax1.semilogy(tt, exp.(-hyd.Gamma .* ev.t), "k--"; lw=1,
                 label=@sprintf("hydrodynamics, Γ = %.4g", hyd.Gamma))
    ax1.set_xlabel(tname)
    ax1.set_ylabel("|c(t)| / |c(0)|")
    ax1.set_title(@sprintf("damping: fit/hydrodynamics = %.4f", Γr))
    ax1.legend(; fontsize=8)

    φh = fit.phase[1] .- hyd.omega .* ev.t
    ax2.plot(tt, fit.phase; lw=2, label="SPH")
    ax2.plot(tt, fit.phi0 .- fit.omega .* ev.t, "-"; color="C1", lw=1,
             label=@sprintf("fit, ω = %.5g", fit.omega))
    ax2.plot(tt, φh, "k--"; lw=1, label=@sprintf("hydrodynamics, ω0 = %.5g", hyd.omega))
    ax2.set_xlabel(tname)
    ax2.set_ylabel("phase of c(t) (unwrapped)")
    ax2.set_title(@sprintf("frequency: fit/hydrodynamics = %.5f", ωr))
    ax2.legend(; fontsize=8)
    tight_layout()
    savefig(base * "_decay.png"; dpi=150)

    # the fields: the real parts of the modes of E, M_x and M_y against the eigenmode of
    # hydrodynamics, Re[A e^{−iω_R t − Γt}], in units of w0 ε
    pred = wave_amplitudes(w)
    unit = w.w0 * w.eps
    decay = exp.((-im * hyd.omega - hyd.Gamma) .* ev.t)
    fig, axs = subplots(3, 1; figsize=(11, 8), sharex=true)
    fig.suptitle(title)
    for (j, (name, A)) in enumerate((("E", pred.E), ("M_x", pred.Mx), ("M_y", pred.My)))
        ax = axs[j]
        ax.plot(tt, real.(ev.fields[:, j]) ./ unit; lw=1.5, label="SPH")
        ax.plot(tt, real.(A .* decay) ./ unit, "k--"; lw=1, label="hydrodynamics")
        ax.set_ylabel("Re δ$name / (w0 ε)")
        ax.axhline(0; color="0.8", lw=0.5)
    end
    axs[1].legend(; fontsize=8, loc="upper right")
    axs[3].set_xlabel(tname)
    tight_layout()
    savefig(base * "_fields.png"; dpi=150)

    # the end
    s = slice(ev.t_end)
    _, ax = subplots(1, 1; figsize=(7, 4.5))
    ax.plot(s.xs, s.fs; label="SPH")
    ax.plot(s.xs, s.hydro, "--"; label="hydrodynamics")
    ax.set_xlabel("x")
    ax.set_ylabel("M·e at y = L/2")
    ax.set_title(@sprintf("end, %s = %.2f: %s", tname, ev.t_end / tunit, title))
    ax.legend()
    tight_layout()
    savefig(base * "_final.png"; dpi=150)

    particles_figure("end: " * title, base * "_final_particles.png")
    println("wrote the figures $(base)_{ic,evolution,decay,fields,final,final_particles}.png")
end

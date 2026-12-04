# ideal.jl — the ideal (Hamiltonian) step: smoothing, velocities, the Hamiltonian force,
# the time step and the leapfrog.
#
# The n-scheme (volume_n.tex, energystep.tex):
#   H = Σ_a e_a(s_a, m_a, V_a),   V_a = 1/n_a,   n_a = Σ_b W_ab.
#
# Other Hamiltonians and volumes: tag pre-prune.

# The particle volumes: the number density n_a = Σ_b W_ab (the only kernel sum),
# V_a = 1/n_a, and the particle's own densities S_a = s_a/V_a, M_a = m_a/V_a.
#
# Stored as S = s_a n_a.  The round trip V_a = s_a/S is kept: removing it changes the last
# bits.
#
# The momentum density is the particle's own, M = m_a / V_a, so solve_eos! returns, unchanged,
# the particle's own T_a, v_a, p_a and e_a/s_a.
#
# In a background with Ψ (stage D): particle_volumes_psi!.  t is the time of Ψ; it may be
# left out in flat space and for a static Ψ.
function particle_volumes!(particles::Vector{Particle}, params::SimParams,
                           cl::CellList2D; t=nothing)
    if has_psi(params.gravity)
        return particle_volumes_psi!(particles, params, cl, psi_time(params.gravity, t))
    end

    nl = neighbor_list!(cl, particles, params.h)
    Threads.@threads for a in eachindex(particles)
        S_acc = 0.0
        for b in neighbors(nl, a)
            r_mic = minimum_image(particles[a].x - particles[b].x, params.L)
            r_mag = sqrt(r_mic[1]^2 + r_mic[2]^2)
            S_acc += 1.0 * kernel_Wv(r_mic, r_mag, params.h, params.kernel)
        end
        # V_a = 1/n_a; S the target's entropy density (the label can be ≤ 0)
        if SSCHEME
            pa = particles[a]
            pa.V = 1 / S_acc
            pa.M = pa.m * S_acc
            pa.S = pa.St * S_acc
            continue
        end
        S_acc *= particles[a].s
        particles[a].S = S_acc
        particles[a].M = particles[a].m * (S_acc / particles[a].s)
        particles[a].V = particles[a].s / S_acc   # s_a/S_a, not 1/n_a: bit-identical
    end
end

# The volumes with Ψ (gravity.tex, Eq. proper): n_a = Σ_b W(ℓ_ab), with the proper length
# ℓ_ab of the bond (gravity.jl, proper_length), and the momentum density in the orthonormal
# frame at a, M = (m_a/√(1 + 2Ψ_a)) n_a: the EOS solve sees |p| = √(g^ij p_i p_j) and
# returns the velocity v̂ in that frame (pa.v).  The tree level (deterministic runs).
function particle_volumes_psi!(particles::Vector{Particle}, params::SimParams,
                               cl::CellList2D, t::Float64)
    g = params.gravity
    nl = neighbor_list!(cl, particles, params.h * cutoff_scale(g))
    Threads.@threads for a in eachindex(particles)
        pa = particles[a]
        n_a = 0.0
        for b in neighbors(nl, a)
            d = minimum_image(pa.x - particles[b].x, params.L)
            dmag = sqrt(d[1]^2 + d[2]^2)
            ℓ = dmag > 0 ? proper_length(g, pa.x, d, dmag, t) : 0.0
            n_a += kernel_W(ℓ, params.h, params.kernel)
        end
        scale = metric_scale(g, pa.x, t)
        pa.S = pa.s * n_a
        pa.M = (pa.m / scale) * n_a
        pa.V = 1 / n_a
    end
end

# In the n-scheme ∂H/∂m_a = v_a and ∂H/∂s_a = T_a exactly (V_a does not depend on s;
# energystep.tex, volume_n.tex): the velocity and the temperature of the Hamiltonian are the
# particle's own fields v and T, set by solve_eos!.

# energystep.tex, eq. mdot, with V_a = 1/n_a (volume_n.tex): the symmetric SPH pressure
# force
#   ṁ_a = −∂H/∂x_a = −Σ_b (p_a V_a² + p_b V_b²) ∂W_ab/∂x_a ,
# odd under a ↔ b, so Σ_a ṁ_a = 0 up to roundoff.
#
# In a background (gravity.tex, Eq. pdot), H = Σ_a N_a E_a: each pressure factor carries
# the lapse of its particle, and each particle feels gravity on its energy, −E_a ∂N:
#   ṁ_a = −E_a ∂N(x_a) − Σ_b (N_a p_a V_a² + N_b p_b V_b²) ∂W_ab/∂x_a .
# In flat space N = 1 and the gravity term is absent (gravity.jl).
#
# t is the time of the fields.
#
# Each particle gathers its own force over its neighbours (threads over particles).
function hamiltonian_force!(dotm::Vector{SVector{2,Float64}},
                            particles::Vector{Particle},
                            params::SimParams, cl::CellList2D, t::Float64)
    g = params.gravity
    has_psi(g) && return hamiltonian_force_psi!(dotm, particles, params, cl, t)

    nl = neighbor_list!(cl, particles, params.h)
    Threads.@threads for a in eachindex(particles)
        pSa = lapse(g, particles[a].x, t) * particles[a].p * particles[a].V^2
        acc = zero(SVector{2,Float64})
        for b in neighbors(nl, a)
            b == a && continue
            r_vec = minimum_image(particles[a].x - particles[b].x, params.L)
            r_mag = sqrt(r_vec[1]^2 + r_vec[2]^2)
            r_mag >= 2params.h && continue
            grad = kernel_gradW(r_vec, r_mag, params.h, params.kernel)
            pb = particles[b]
            pSb = lapse(g, pb.x, t) * pb.p * pb.V^2
            acc -= (pSa + pSb) * grad
        end
        dotm[a] = gravity_force(acc, g, particles[a], t)
    end
end

# The force with Ψ (stage D): the kernel at the proper length ℓ_ab, so that the gradient
# of W_ab with respect to x_a is W′(ℓ_ab) ∂ℓ_ab/∂x_a (gravity.jl, proper_length_gradient),
# which carries the gradient of Ψ at the midpoint; and gravity_force, with the kinetic
# term of Ψ.
function hamiltonian_force_psi!(dotm::Vector{SVector{2,Float64}},
                                particles::Vector{Particle},
                                params::SimParams, cl::CellList2D, t::Float64)
    g = params.gravity
    h = params.h
    nl = neighbor_list!(cl, particles, h * cutoff_scale(g))
    Threads.@threads for a in eachindex(particles)
        pa = particles[a]
        pSa = lapse(g, pa.x, t) * pa.p * pa.V^2
        acc = zero(SVector{2,Float64})
        for b in neighbors(nl, a)
            b == a && continue
            d = minimum_image(pa.x - particles[b].x, params.L)
            dmag = sqrt(d[1]^2 + d[2]^2)
            ℓ = proper_length(g, pa.x, d, dmag, t)
            ℓ >= 2h && continue

            dW = kernel_gradW(SVector(ℓ, 0.0), ℓ, h, params.kernel)[1]    # W′(ℓ)
            grad = dW * proper_length_gradient(g, pa.x, d, dmag, t)
            pb = particles[b]
            pSb = lapse(g, pb.x, t) * pb.p * pb.V^2
            acc -= (pSa + pSb) * grad
        end
        dotm[a] = gravity_force(acc, g, pa, t)
    end
end

# ∂H/∂t at the present positions, momenta and labels, with the volumes of the run: the
# lapse and the shift analytically (gravity.jl, energy_rate), and with a Ψ that depends on
# time by a central difference in t, since H depends on Ψ through the volumes and |p|.
# The state is left as it was, at the time t.
function energy_rate(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                     eos::AbstractEOS, t::Float64)
    g = params.gravity
    (has_psi(g) && !is_static(g.psi)) || return energy_rate(g, particles, t)

    ε = 1e-4 / max(g.psi.omega, 1.0)
    H(τ) = begin
        particle_volumes!(particles, params, cl; t=τ)
        update_thermodynamics!(particles, eos)
        total_energy(g, particles, τ)
    end
    rate = (H(t + ε) - H(t - ε)) / 2ε
    particle_volumes!(particles, params, cl; t)
    update_thermodynamics!(particles, eos)
    return rate
end

# ── Timestep ─────────────────────────────────────────────────────────────────
# mode=:ideal  → acoustic CFL only: dt = CFL * h / (N_max cs + |N^i|_max), the largest
#   lapse and shift (the largest coordinate speed is N c_s + |N^i|; gravity.jl)
# mode=:viscous → min(acoustic, diffusive) where diffusive uses minimum T_rel
#   T0=nothing  : scan particles (ignoring those with s < s_thresh * s_mean)
#   T0=<value>  : use a fixed rest-frame temperature T_rel (uniform background, tests)

function compute_dt(particles, params, eos;
                    mode=:viscous,
                    CFL=0.2,
                    T0=nothing,
                    s_thresh=1e-4)
    cs = sqrt(cs2(eos))
    g = params.gravity
    dt_acoustic = CFL * params.h / (cs * max_lapse(g) + max_shift(g))

    mode == :ideal && return dt_acoustic

    η_s = eta_by_s(eos)
    ζ_s = zeta_by_s(eos)
    d = params.phys_dim
    # longitudinal viscosity 2η(1 − 1/d) + ζ  (4/3 η + ζ at d = 3)
    visc = 2 * (d - 1) / d * η_s + ζ_s
    visc == 0.0 && return dt_acoustic

    if T0 !== nothing
        Trel_min = T0
    else
        s_mean = sum(entropy_of(pa) for pa in particles) / length(particles)
        s_cut = s_thresh * s_mean
        Trel_min = minimum(target_trel(pa, eos)
                           for pa in particles if entropy_of(pa) > s_cut)   # T_rel = γ T
    end

    # in a background the rates in coordinate time are N times the flat ones (gravity.jl)
    Nmax = max_lapse(params.gravity)
    Γ_s = visc / Trel_min
    dt_diffusive = CFL * params.h^2 / (Γ_s * Nmax)
    dt = min(dt_acoustic, dt_diffusive)

    # The viscous step damps the shortest modes at up to Γ_max (changerep.tex, "The time
    # step").
    #
    # generic_step! applies two viscous half steps of Δt/2 each; require Γ_bound Δt/2 ≤ 1,
    # with Γ_bound ≥ Γ_max.
    dt = min(dt, 2 / (viscous_rate_bound(params, eos, Trel_min) * Nmax))
    return dt
end

# Upper bound on the damping rate of the viscous step.
#
# Gershgorin on the bond coefficients: Γ_max ≤ 4 (κ_b/w) max_a Σ_b w_ab, and for the
# Wendland bond weight ψ ∝ (1 − ρ/2h)³ in two dimensions
#   Σ_b w_ab ≤ 2 ∫ψ / ∫ψ ρ² = c_2 / h²,   c_2 = 7/2 .
# The continuum integral includes ρ → 0, which the bond sum omits, so it bounds the lattice
# sum.
#
# κ_b is the largest viscosity carried by the bonds: 2η + ζ_eff.  κ_b/w = (κ_b/s)/T_rel.
function viscous_rate_bound(params::SimParams, eos::AbstractEOS, Trel::Float64)
    d = params.phys_dim
    η_s, ζ_s = eta_by_s(eos), zeta_by_s(eos)
    κb_s = 2η_s + zeta_eff_by_s(eos, d)
    c_d = 7 / 2
    return 4 * (κb_s / Trel) * c_d / params.h^2       # the bond length is h
end

# The ideal step from t to t + dt: the generalized leapfrog (hmc.jl, generalized_step!;
# implicit, symplectic and reversible for the non-separable H; equilibrium_positions.tex).
function leapfrog_step!(particles::Vector{Particle}, params::SimParams,
                        cl::CellList2D, dt::Float64, t::Float64, eos::AbstractEOS,
                        dotm::Vector{SVector{2,Float64}}; hg=nothing)
    return generalized_step!(particles, params, cl, dt, t, eos, dotm; hg)   # hmc.jl
end

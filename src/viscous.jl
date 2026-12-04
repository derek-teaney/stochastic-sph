# viscous.jl — the deterministic viscous step on the particle variables: the inverse-moment
# bond dissipation (docs/inverse_moment.tex; docs/commonkernel.tex for the resolved part,
# docs/bond_dissipation.tex for the notation).
#
# Other dissipations: tag pre-prune.
#
#   r_ab = x_b − x_a,  Δb_ab = b_b − b_a,  b_a = v_a/T_a, v_a the fiducial velocity (ẋ_a in flat space)
#   ψ_ab  the bond weight of the SPH kernel at the lab distance, −W′(r_ab)/r_ab
#   w_ab  = V_b ψ_ab / n_a
#   G_a   = (∇b)_a, the least-squares fit with the weights ψ_ab
#   θ_a   = ℓ_a:G_a / ⟨Pℓ⟩_a,   Y_a = sym G_a − θ_a P_a
#   K_a   = V_a T_a [η tr(ℓYℓY) + ½ ζ_eff θ²] + ½ Σ_b c_ab δ_ab·ℓ δ_ab
#   δ_ab  = Δb_ab − X_a r_ab, the residual of the fit X_a with the weights
#           c_ab = 2 V_a T_a η w_ab (r̂·ℓ r̂)²
#
# The force is F_a = −∂K/∂b_a: the residual tractions and, through the fit G_a, the resolved
# stress E_a = ∂K_a/∂G_a.
#
# The simulation is two-dimensional: P and the subtracted dilation use d_s = 2, and the shear
# of the d − 2 unresolved directions of the d-dimensional fluid goes into
# ζ_eff = ζ + 2η (1/2 − 1/d).

# The comoving metric ℓ = δ − v vᵀ, its inverse δ + γ² v vᵀ, and the scalar projector
# P (2×2 block) and ⟨Pℓ⟩ for dimension d.
function comoving_structures(v::SVector{2,Float64}, cs2v::Float64, d::Int)
    v = cap_velocity(v)                               # |v|² ≤ 1 − 1/γ_max² (sph.jl)
    vv = v * v'
    γ2 = 1 / (1 - dot(v, v))
    ℓ = SMatrix{2,2,Float64}(I) - vv
    ℓi = SMatrix{2,2,Float64}(I) + γ2 * vv
    P = -cs2v * γ2 * vv + (SMatrix{2,2,Float64}(I) + γ2 * vv) / d
    Pℓ = 1 - cs2v * dot(v, v)
    return ℓ, ℓi, P, Pℓ
end

# The bond weight of the SPH kernel itself (commonkernel.tex): ψ(r) = −W′(r; h)/r for
# params.kernel, so that ψ_ab r_ab = D_ab, the kernel gradient of the ideal step.
#
# Its normalization is divided out by n_a.
function common_bond_weight(params::SimParams)
    h = params.h
    K = params.kernel
    K isa MetricKernel && return MetricBondWeight(K, h)
    return r -> r > 0 ? -kernel_gradW(SVector(r, 0.0), r, h, K)[1] / r : 0.0
end

# The bond weight of the metric kernel: ψ = γ₀(−W′(d)/d), so that ∇W_Δ = −ψ Δr
# (kernel_dynamics.tex, the test of the kernel metric).
struct MetricBondWeight{K}
    K::K
    h::Float64
end

function (f::MetricBondWeight)(r_vec, r)
    K = f.K
    d = sqrt(dot(r_vec, K.Δ * r_vec))
    d > 0 || return 0.0
    return -K.γ0 * kernel_gradW(SVector(d, 0.0), d, f.h, K.base)[1] / d
end

# ψ_ab of bond r (|r| = rr): a round weight takes the length only
bond_psi(ψfun, r, rr) = ψfun(rr)
bond_psi(ψfun::MetricBondWeight, r, rr) = ψfun(r, rr)

# The lab weights (inverse_moment.tex): ψ_ab = ψfun(r_ab), and n_a with
#   tr Σ_b V_b ψ_ab r_ab r_abᵀ = 2 n_a,
# so that the normalized moment 𝓜_a = Σ_b w_ab r rᵀ has trace 2 (𝟙 on a perfect lattice).
#
# Returns (ψ, n_a).
function bond_weights_lab(nb, particles, ψfun;
                          ψ0=Vector{Float64}(undef, length(nb)),
                          Vb=Vector{Float64}(undef, length(nb)))
    resize!(ψ0, length(nb))
    resize!(Vb, length(nb))
    tr2 = 0.0
    for (k, (b, r, rr)) in enumerate(nb)
        ψ0[k] = bond_psi(ψfun, r, rr)
        Vb[k] = particles[b].V
        tr2 += Vb[k] * ψ0[k] * rr^2
    end
    return ψ0, tr2 / 2
end

# the factor of the residual of bond r in the metric ℓ, (r̂·ℓ r̂)² (commonkernel.tex, eq. fab)
resid_factor(params::SimParams, ℓ, r) = (dot(r, ℓ * r) / dot(r, r))^2

# The force F = −∂K/∂b into dotm, with the fields at time t.  Optional bv: the b-field
# (default b = v/T; the tests pass their own), and bτ: β^τ = 1/T (default 1/pa.T), which
# enters only with a shift.
#
# With a shift, dKdτ (if given) receives ∂K/∂β^τ_a, the rate of the energy delivered to
# each particle (gravity.tex, Eq. incrB).
#
# bond_dissipation(...) returns K itself (same arguments).  Kvec, if given, receives each
# particle's share of K (its bonds plus its bulk term).
function bond_dissipative_force!(dotm::Vector{SVector{2,Float64}},
                                 particles::Vector{Particle},
                                 params::SimParams, cl::CellList2D,
                                 eos::AbstractEOS, t::Float64,
                                 bv::AbstractVector=[pa.v / pa.T for pa in particles],
                                 bτ=nothing; dKdτ=nothing)
    return _bond_dissipation!(dotm, particles, params, cl, eos, t, bv, bτ, nothing, dKdτ)
end

function bond_dissipation(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                          eos::AbstractEOS, t::Float64,
                          bv::AbstractVector=[pa.v / pa.T for pa in particles],
                          bτ=nothing; Kvec=nothing)
    return _bond_dissipation!(nothing, particles, params, cl, eos, t, bv, bτ, Kvec, nothing)
end

# Shared kernel: returns K; if dotm !== nothing also writes F = −∂K/∂b into it.
#
# One loop over particles a; each builds its star, weights and fit, and adds its
# contributions to g = ∂K/∂b over the star (bond_dissipation.tex, Sect. "Implementation").
#
# In a background each particle's term carries its lapse N_a, because the step advances
# by the proper time (gravity.tex, Eq. Kpart; stage A2).  All of K_a, its residual
# tractions and its resolved stress scale with V_a T_a, so T_a is replaced by N_a T_a
# (N_a = 1 exactly in flat space).  t is the time of the fields.
#
# With a shift (stage B) the fit, the residual and K use the covariant bond difference
# D_ab β = Δβ_ab − β^τ K_ab r_ab in place of Δβ_ab (gravity.tex, Eq. covdiffB; gravity.jl,
# covariant_difference), and the total traction of each bond, residual minus mean field,
# delivers ∂K_a/∂β^τ = (pab − q)·K_ab r_ab, with the weights of the β^τ of its two ends
# (Eq. incrB), into dKdτ.  In flat space D_ab β = Δβ_ab exactly.
function _bond_dissipation!(dotm, particles::Vector{Particle},
                            params::SimParams, cl::CellList2D,
                            eos::AbstractEOS, t::Float64, bv::AbstractVector, bτ, Kvec,
                            dKdτ)
    N = length(particles)
    ncx = cl.ncx
    ncy = cl.ncy
    h = params.h
    L = params.L
    d = params.phys_dim
    cs2v = cs2(eos)

    g = zeros(SVector{2,Float64}, N)                     # g_a = ∂K/∂b_a
    K = 0.0
    Kvec === nothing || fill!(Kvec, 0.0)
    dKdτ === nothing || fill!(dKdτ, 0.0)

    # the bond differences of a star, and with a shift their directions K_ab r_ab
    background = params.gravity
    shifted = has_shift(background)
    Ds = SVector{2,Float64}[]
    Krs = SVector{2,Float64}[]
    Ws = Tuple{Float64,Float64}[]                 # the weights of β^τ_a and β^τ_b

    nb = Tuple{Int,SVector{2,Float64},Float64}[]          # star: (b, r_ab, |r_ab|), |r_ab| < 2h
    for a in 1:N
        pa = particles[a]
        empty!(nb)
        ix, iy = cell_index(pa.x, cl)
        for dx in -1:1, dy in neighbor_range(ncy)
            jx = mod(ix + dx - 1, ncx) + 1
            jy = mod(iy + dy - 1, ncy) + 1
            for b in particles_in_cell(cl, jx, jy)
                b == a && continue
                r_vec = minimum_image(particles[b].x - pa.x, L)
                r_mag = sqrt(r_vec[1]^2 + r_vec[2]^2)
                r_mag < 2h && push!(nb, (b, r_vec, r_mag))
            end
        end

        # local data
        Va = pa.V
        Ta = lapse(params.gravity, pa.x, t) * target_trel(pa, eos)     # N_a T_a
        sr = srel(eos, pa.e)
        η = eta_by_s(eos) * sr
        ζ = zeta_by_s(eos) * sr
        va = pa.v                    # the fiducial velocity ∂E/∂m_a (ẋ_a in flat space)
        ℓ, ℓi, P, Pℓ = comoving_structures(va, cs2v, 2)          # P with d_s = 2

        # weights ψ_ab and n_a
        ψs, n_a = bond_weights_lab(nb, particles, common_bond_weight(params))
        n_a > 0 || continue

        # the bond differences: Δb_ab, or with a shift the covariant D_ab β
        resize!(Ds, length(nb))
        resize!(Krs, length(nb))
        resize!(Ws, length(nb))
        for (k, (b, r, rr)) in enumerate(nb)
            Δb = bv[b] - bv[a]
            if shifted
                βτa = bτ === nothing ? 1 / pa.T : bτ[a]
                βτb = bτ === nothing ? 1 / particles[b].T : bτ[b]
                D, Kr, wa, wb = covariant_difference(background, Δb, βτa, βτb, pa.x, r, t)
                Ds[k] = D
                Krs[k] = Kr
                Ws[k] = (wa, wb)
            else
                Ds[k] = Δb
            end
        end

        # fit G_a = (Σ_b V_b ψ_ab Δb rᵀ) M_a⁻¹,  M_a = Σ_b V_b ψ_ab r rᵀ  (= n_a ℓ_a)
        M = zero(SMatrix{2,2,Float64})
        Gt = zero(SMatrix{2,2,Float64})
        for (k, (b, r, rr)) in enumerate(nb)
            cb = ψs[k] * particles[b].V
            M += cb * (r * r')
            Gt += cb * (Ds[k] * r')
        end
        Mi = inv(M)
        G = Gt * Mi                             # G[i,j] = ∂_j b_i
        θa = sum(ℓ .* G) / Pℓ                    # comoving dilation
        cbond = 2 * Ta * η * Va / n_a               # 2 V_a T_a η_a w_ab = cbond V_b ψ_ab

        # commonkernel.tex, eq. Knew:
        #   K_a = V_a T_a [η tr(ℓYℓY) + ½ ζ_eff θ² + η Σ_b w_ab δ_ab·ℓ δ_ab],
        #   Y = sym G − θ P.
        #
        # The residual (inverse_moment.tex, eq. Kresid): tractions p_ab = −c_ab ℓ δ_ab, with
        # f_ab = (r̂·ℓ r̂)² in c_ab, and δ_ab = Δb_ab − X_a r_ab with the least-squares fit
        #   X_a = Σ_b c_ab Δb rᵀ R_a⁻¹,   R_a = Σ_b c_ab r rᵀ,
        # whose derivative through X_a vanishes.
        #
        # Through the fit G_a, E_a = ∂K_a/∂G_a is the resolved part.
        ζeff = ζ + 2η * (1 / 2 - 1 / d)
        Y = (G + G') / 2 - θa * P
        Ka = Va * Ta * (η * tr(ℓ * Y * ℓ * Y) + 0.5 * ζeff * θa^2)
        # Eres is zero; kept in E for bit-identity with the regression
        Eres = zero(SMatrix{2,2,Float64})

        # the residual fit X_a
        R = zero(SMatrix{2,2,Float64})
        Xt = zero(SMatrix{2,2,Float64})
        for (k, (b, r, rr)) in enumerate(nb)
            ψ = ψs[k]
            ψ == 0 && continue
            c = cbond * (particles[b].V) * ψ * resid_factor(params, ℓ, r)
            R += c * (r * r')
            Xt += c * (Ds[k] * r')
        end
        # η = 0 (bulk viscosity only): the residual has no tractions, and its weights,
        # all ∝ η, give R = 0
        X = η == 0 ? zero(SMatrix{2,2,Float64}) : Xt * inv(R)

        # the residual tractions
        for (k, (b, r, rr)) in enumerate(nb)
            ψ = ψs[k]
            ψ == 0 && continue
            c = cbond * (particles[b].V) * ψ * resid_factor(params, ℓ, r)
            δ = Ds[k] - X * r
            pab = -c * (ℓ * δ)
            Ka -= 0.5 * dot(δ, pab)
            g[b] -= pab
            g[a] += pab
            if shifted && dKdτ !== nothing
                energy = dot(pab, Krs[k])
                dKdτ[a] += Ws[k][1] * energy
                dKdτ[b] += Ws[k][2] * energy
            end
        end

        # the resolved stress E_a
        LYL = ℓ * Y * ℓ
        E = 2 * Va * Ta * η * (LYL - (sum(P .* LYL) / Pℓ) * ℓ) +
            (Va * Ta * ζeff * θa / Pℓ) * ℓ + Eres

        # q_ab = V_b ψ_ab E_a M_a⁻¹ r_ab:  ∂K/∂b_b += q_ab,  ∂K/∂b_a −= q_ab
        qsum = zero(SVector{2,Float64})
        for (k, (b, r, rr)) in enumerate(nb)
            q = (ψs[k] * particles[b].V) * (E * (Mi * r))
            g[b] += q
            qsum += q
            if shifted && dKdτ !== nothing
                energy = dot(q, Krs[k])
                dKdτ[a] -= Ws[k][1] * energy
                dKdτ[b] -= Ws[k][2] * energy
            end
        end
        g[a] -= qsum

        K += Ka
        Kvec === nothing || (Kvec[a] = Ka)
    end

    if dotm !== nothing
        for a in 1:N
            dotm[a] = -g[a]
        end
    end
    return K
end

# One dissipative half/full step at fixed positions (viscous_step_energy!).
#
# compute_dt bounds the damping rate of the shortest modes (viscous_rate_bound), so that
# each viscous half step of generic_step!, of length Δt/2, decays every mode monotonically.
#
# t is the time of the fields (the step is at fixed positions and time).
function viscous_step!(particles::Vector{Particle}, params::SimParams,
                       cl::CellList2D, dt::Float64, t::Float64, eos::AbstractEOS)
    eta_by_s(eos) == 0.0 && zeta_by_s(eos) == 0.0 && return
    viscous_step_energy!(particles, params, cl, dt, t, eos)
    return
end

# The viscous step on the particle variables (energystep.tex, eq. viscstep).
#
# β_a = v_a/T_a, T_a = ∂H/∂s_a;
#   Δm_a = −Δt ∂K/∂β_a ,   Δs_a = −β_a·Δm_a ,
# so ΔH = 0 to first order in Δt and ΣΔs_a = 2K Δt ≥ 0.
#
# In a static lapse the same (gravity.tex, Eq. disseom with K_ij = 0): β_a is the fiducial
# v_a/T_a, the fiducial energy E_a of each particle is kept, and so is N_a E_a.
#
# With a shift the tractions also deliver energies, ΔE_a = Δt ∂K/∂β^τ_a (Eq. incrB), and
#   Δs_a = ΔE_a/T_a − β_a·Δm_a ,
# so that ΣΔs_a = 2K Δt still (Euler's theorem; gravity.tex, Stage B).
#
# Returns (K, ΣΔs).
function viscous_step_energy!(particles::Vector{Particle}, params::SimParams,
                              cl::CellList2D, dt::Float64, t::Float64,
                              eos::AbstractEOS)
    N = length(particles)
    dotm = zeros(SVector{2,Float64}, N)

    particle_volumes!(particles, params, cl; t)
    update_thermodynamics!(particles, eos)

    β = [pa.v / pa.T for pa in particles]
    dKdτ = has_shift(params.gravity) ? zeros(N) : nothing
    K = bond_dissipation(particles, params, cl, eos, t, β)
    bond_dissipative_force!(dotm, particles, params, cl, eos, t, β; dKdτ)

    ΣΔs = 0.0
    for a in 1:N
        Δm = dt .* dotm[a]
        Δs = -dot(β[a], Δm)
        if dKdτ !== nothing
            ΔE = dt * dKdτ[a]
            Δs += ΔE / particles[a].T
        end
        particles[a].m += Δm
        particles[a].s += Δs
        ΣΔs += Δs
    end
    return K, ΣΔs
end

# Full GENERIC step from t to t + dt: Strang splitting D(dt/2) · H(dt) · D(dt/2).
function generic_step!(particles::Vector{Particle}, params::SimParams,
                       cl::CellList2D, dt::Float64, t::Float64, eos::AbstractEOS,
                       dotm::Vector{SVector{2,Float64}})
    viscous_step!(particles, params, cl, dt/2, t, eos)
    leapfrog_step!(particles, params, cl, dt, t, eos, dotm)
    viscous_step!(particles, params, cl, dt/2, t + dt, eos)
end

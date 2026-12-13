# energy_residual.jl — the residual move of the energies, its deterministic step
# (docs/residual_moves.tex, sec:energy and sec:edet; docs/energy_residual.tex, E0 and E1).
#
# At fixed positions and momenta, energy is transferred along the bonds of a star with no
# first moment in the bond vector, so that the total energy and Σ_c x_c E_c are conserved:
#
#   κ_ab  = γ_E C_a T_a² w_ab,   w_ab = V_b ψ(r_ab; h_e) / Σ_c V_c ψ(r_ac; h_e)
#   β⁰_c  = 1/T_c = ∂S_c/∂E_c at fixed m_c, V_c
#   δ_ab  = Δβ⁰_ab − Y_a·r_ab,   Y_a = R_a⁻¹ Σ_b κ_ab Δβ⁰_ab r_ab,   R_a = Σ_b κ_ab r rᵀ
#   K_E   = ½ Σ_a Σ_b κ_ab δ_ab²
#
# C_a T_a² = (−∂²S_a/∂E_a²)⁻¹ is the variance of the energy of particle a.
#
# The deterministic step is δE_c = Δt ∂K_E/∂β⁰_c at frozen κ.  The new labels follow from the
# new energies exactly (particle_inverse), so ΣE is conserved to the tolerance of the solve.
#
# The star of the move is the neighbours within 2h_e, h_e ≤ h (the cells are sized for 2h).
#
# The stochastic move (E2) is not implemented here.

# One star of the move: the centre a, its members b, the bond vectors r_ab and the
# coefficients κ_ab.
struct EnergyStar
    a::Int
    b::Vector{Int}
    r::Vector{SVector{2,Float64}}
    κ::Vector{Float64}
end

# T_a at energy E, momentum m and volume V (the inverse of the scheme in use).
eres_T(E, m, V, eos) = particle_inverse(E, m, V, eos)[3]

# C T² = (−∂²S/∂E²)⁻¹ = T²/(∂T/∂E) at fixed m and V, by a central difference.
function eres_curvature(E, m, V, eos; rel=1e-5)
    dE = rel * E
    Tp = eres_T(E + dE, m, V, eos)
    Tm = eres_T(E - dE, m, V, eos)
    T0 = eres_T(E, m, V, eos)
    dTdE = (Tp - Tm) / (2dE)
    return T0^2 / dTdE
end

# The bond weight of the kernel at the length h_e, ψ(r; h_e) = −W′(r; h_e)/r.
function eres_bond_weight(params::SimParams, he)
    K = params.kernel
    return r -> r > 0 ? -kernel_gradW(SVector(r, 0.0), r, he, K)[1] / r : 0.0
end

# The stars of every particle, with κ_ab = γ_E C_a T_a² w_ab.  The particles' H, V, T must
# be current.  ct2 (optional) gives C_a T_a² per particle.
function eres_stars(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                    eos::AbstractEOS, γE, he; ct2=nothing)
    he <= params.h ||
        error("energy residual: h_e = $he > h = $(params.h); the cells are sized for 2h")
    N = length(particles)
    L = params.L
    ψfun = eres_bond_weight(params, he)
    stars = Vector{EnergyStar}(undef, N)

    Threads.@threads for a in 1:N
        pa = particles[a]
        bs = Int[]
        rs = SVector{2,Float64}[]
        ws = Float64[]
        ix, iy = cell_index(pa.x, cl)
        for dx in -1:1, dy in neighbor_range(cl.ncy)
            jx = mod(ix + dx - 1, cl.ncx) + 1
            jy = mod(iy + dy - 1, cl.ncy) + 1
            for b in particles_in_cell(cl, jx, jy)
                b == a && continue
                r = minimum_image(particles[b].x - pa.x, L)
                rr = sqrt(r[1]^2 + r[2]^2)
                rr < 2he || continue
                push!(bs, b)
                push!(rs, r)
                push!(ws, particles[b].V * ψfun(rr))
            end
        end

        cta = ct2 === nothing ? eres_curvature(pa.H, pa.m, pa.V, eos) : ct2[a]
        κs = (γE * cta / sum(ws)) .* ws
        stars[a] = EnergyStar(a, bs, rs, κs)
    end
    return stars
end

# The fit of one star: Y_a and R_a, for the field f (β⁰ or anything else).
function eres_fit(st::EnergyStar, f)
    R = zero(SMatrix{2,2,Float64})
    Yt = zero(SVector{2,Float64})
    for k in eachindex(st.b)
        Δ = f[st.b[k]] - f[st.a]
        R += st.κ[k] * (st.r[k] * st.r[k]')
        Yt += st.κ[k] * Δ * st.r[k]
    end
    return R \ Yt, R
end

# K_E = ½ Σ_a Σ_b κ_ab δ_ab² at the field β (κ frozen in the stars).
function eres_K(stars, β)
    K = 0.0
    for st in stars
        Y, _ = eres_fit(st, β)
        for k in eachindex(st.b)
            δ = (β[st.b[k]] - β[st.a]) - dot(Y, st.r[k])
            K += 0.5 * st.κ[k] * δ^2
        end
    end
    return K
end

# ∂K_E/∂β_c at frozen κ (eq. estep without Δt): what c receives as a member, less what it
# gives as a centre.
function eres_grad(stars, β, N)
    g = zeros(N)
    for st in stars
        Y, _ = eres_fit(st, β)
        for k in eachindex(st.b)
            δ = (β[st.b[k]] - β[st.a]) - dot(Y, st.r[k])
            t = st.κ[k] * δ
            g[st.b[k]] += t
            g[st.a] -= t
        end
    end
    return g
end

# The conditioned transfers of one star (eq. emove): 𝓔 = 𝔢 − κ (Σ 𝔢 r)·R⁻¹ r.
function eres_condition(𝔢, r, κ)
    R = zero(SMatrix{2,2,Float64})
    s = zero(SVector{2,Float64})
    for k in eachindex(𝔢)
        R += κ[k] * (r[k] * r[k]')
        s += 𝔢[k] * r[k]
    end
    u = R \ s
    return [𝔢[k] - κ[k] * dot(u, r[k]) for k in eachindex(𝔢)]
end

# The Hastings log ratio of eq. elnq: the reverse proposal −𝓔 with κ′ over the forward 𝓔
# with κ.
function eres_lnq(𝓔, r, κ, κ′, dt)
    R = zero(SMatrix{2,2,Float64})
    R′ = zero(SMatrix{2,2,Float64})
    for k in eachindex(r)
        R += κ[k] * (r[k] * r[k]')
        R′ += κ′[k] * (r[k] * r[k]')
    end
    q = 0.0
    for k in eachindex(r)
        q -= (1 / κ′[k] - 1 / κ[k]) * 𝓔[k]^2 / (4dt)
        q -= 0.5 * log(κ′[k] / κ[k])
    end
    q += 0.5 * log(det(R′) / det(R))
    return q
end

# The deterministic energy step (eq. estep), at fixed positions and momenta.
#
# Returns (K_E, ΣΔs, the stars) with ΣΔs the change of the summed labels.
function energy_residual_step!(particles::Vector{Particle}, params::SimParams,
                               cl::CellList2D, dt::Float64, eos::AbstractEOS;
                               γE::Float64, he::Float64)
    N = length(particles)
    particle_volumes!(particles, params, cl)
    update_thermodynamics!(particles, eos)

    β = [1 / pa.T for pa in particles]
    stars = eres_stars(particles, params, cl, eos, γE, he)
    K = eres_K(stars, β)
    g = eres_grad(stars, β, N)

    # the new labels at the new energies, momenta and volumes unchanged
    ΣΔs = 0.0
    for c in 1:N
        pa = particles[c]
        s_new = particle_inverse(pa.H + dt * g[c], pa.m, pa.V, eos)[1]
        isfinite(s_new) || error("energy residual: particle $c has no state at its new energy")
        ΣΔs += s_new - pa.s
        pa.s = s_new
    end

    particle_volumes!(particles, params, cl)
    update_thermodynamics!(particles, eos)
    return K, ΣΔs, stars
end

# The settings of the deterministic step, read only when set, so that the default path is
# untouched: (γ_E, h_e).  γ_E = 0 is off.
function eres_settings(params::SimParams)
    haskey(ENV, "SR_ERES_GAMMA") || return (0.0, params.h)
    γE = setting("SR_ERES_GAMMA")
    he = setting("SR_ERES_HE") * params.h
    return (γE, he)
end

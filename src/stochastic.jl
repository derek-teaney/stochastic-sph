# stochastic.jl — the stochastic viscous step on the particle variables
# (docs/stochastic.tex, docs/inverse_moment.tex).
#
# Other forms of the step: tag pre-prune.
#
# During the step the positions, the particle volumes V_a and the particle energies e_a
# are fixed; only the momenta move.  The total particle entropy
#     𝕊[m] = Σ_a S_a(e_a, m_a),      ∂S_a/∂m_a = −β_a ,
# is a sum of single-particle terms.
#
# Two sweeps, each over a checkerboard of cells:
#   stress sweep    particle a draws a random symmetric stress ξ_a with
#                   ⟨ξξ⟩ = 2Δt T_a κ_a / V_a and gives the traction ξ_a A_ab to each
#                   bond b.  Mean: the resolved part of the bond force.
#   residual sweep  particle a draws a random vector y_ab on each bond, ⟨y yᵀ⟩ = 2Δt c_ab,
#                   conditioned on zero virial Σ_b y_ab r_abᵀ.
#                   Mean: the residual part of the bond force.
#
# Each move is accepted with one vote of the star, min(1, exp ΔS), ΔS = Σ_c ΔS_c, all or
# nothing; with the Hastings correction, min(1, exp(ΔS + ln q′/q)).
#
# The geometry of the stars (w_ab, faces) is frozen at the start of the step, at the
# particle velocities of that moment, in the comoving forms of docs/stochastic.tex
# ("A moving fluid").  Without the Hastings correction the coefficients (T_rel, η, ζ, c_ab,
# ℓ, P) are frozen too; with it they are recomputed at each proposal.
#
# Moves in cells of the same color touch disjoint sets of particles and run in parallel;
# within a cell the moves are sequential, each seeing the current momenta.
#
# The random numbers of the move of particle a come from rngs[a]; the sweep orders from the
# master rng.
#
# Loaded by load.jl (uses pointwise.jl and rng.jl).

# ℓ^{1/2} for ℓ = 𝟙 − v vᵀ (|v| < 1)
function sqrt_comoving(v::SVector{2,Float64})
    v = cap_velocity(v)                                 # |v|² ≤ 1 − 1/γ_max² (sph.jl)
    v2 = dot(v, v)
    v2 == 0 && return SMatrix{2,2,Float64}(I)
    return SMatrix{2,2,Float64}(I) - (1 - sqrt(1 - v2)) * (v * v') / v2
end

# ── Frozen star data ─────────────────────────────────────────────────────────
struct Star
    nb::Vector{Int}                   # bonds b with w_ab > 0
    r::Vector{SVector{2,Float64}}    # r_ab = x_b − x_a (minimum image)
    w::Vector{Float64}               # w_ab = V_b ψ_ab / n_a;  Σ_b w_ab r_ab r_abᵀ has trace 2
    c::Vector{Float64}               # residual coefficient: K_a ⊃ ½ Σ_b c_ab |δ_ab|²
    V::Float64                       # V_a
    T::Float64                       # T_rel,a  (rest-frame temperature, not pa.T = T_rel/γ)
    κs::Float64                       # η_a
    κb::Float64                       # ζ_eff,a
    A::Vector{SVector{2,Float64}}    # face A_ab = V_a w_ab 𝓜_a⁻¹ r_ab (moment_faces!)
    B::NTuple{3,SMatrix{2,2,Float64,4}}  # stress basis: ξ = √(2Δt T_rel/V) Σ_k z_k B_k
    ℓ::SMatrix{2,2,Float64,4}        # comoving metric ℓ_a = 𝟙 − v vᵀ
    ℓh::SMatrix{2,2,Float64,4}        # ℓ_a^{1/2}
    ℓi::SMatrix{2,2,Float64,4}        # ℓ_a⁻¹
    U::Vector{SVector{2,Float64}}    # the conditioning vectors u_ab = c_ab R_a⁻¹ r_ab,
    # R_a = Σ_b c_ab r rᵀ (inverse_moment.tex, eq. condition)
end

# Storage kept between steps so that the per-particle arrays are reused.
#
# Pass the same StochCache to every stochastic_step! of one simulation; one cache per
# simulation.
mutable struct StochCache
    stars::Vector{Star}
end
StochCache() = StochCache(Star[])

# With `cache`, the stars are written into cache.stars, reusing the arrays of the
# previous step's stars.
function build_stars(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                     eos::AbstractEOS, V::Vector{Float64}; cache=nothing)
    N = length(particles)
    h = params.h
    L = params.L
    d = params.phys_dim
    check_stochastic_dims(params)
    e1 = SMatrix{2,2,Float64}(1, 0, 0, -1) / sqrt(2)
    e2 = SMatrix{2,2,Float64}(0, 1, 1, 0) / sqrt(2)
    stars = cache === nothing ? Vector{Star}(undef, N) : resize!(cache.stars, N)
    nl = neighbor_list!(cl, particles, h)
    threaded_chunks(N) do range
        nb = Tuple{Int,SVector{2,Float64},Float64}[]
        ψ0b = Float64[]
        Vbb = Float64[]
        for a in range
            pa = particles[a]
            empty!(nb)
            begin                                            # neighbours in cell-scan order
                for b in neighbors(nl, a)
                    b == a && continue
                    r = minimum_image(particles[b].x - pa.x, L)
                    rm = norm(r)
                    rm < 2h && push!(nb, (b, r, rm))
                end
            end

            # comoving forms at the particle's velocity (docs/stochastic.tex, "A moving
            # fluid"); ẋ_a (sscheme: the target's velocity, as star_coef)
            va = SSCHEME ? sscheme_target_velocity(pa, eos) : pa.v
            ℓ, ℓi, P, Pℓ = comoving_structures(va, cs2(eos), 2)

            # the bond weights of the SPH kernel at the lab distance (inverse_moment.tex)
            ψs, n_a = bond_weights_lab(nb, particles, common_bond_weight(params); ψ0=ψ0b,
                                       Vb=Vbb)
            Ta = target_trel(pa, eos)
            sr = srel(eos, pa.e)   # T_rel = γ T, pa.T = ∂H/∂s (sscheme: the target's T_rel)

            # ζ_eff with the floor ε η (sph.jl, dimension.tex)
            κs = eta_by_s(eos) * sr
            κb = zeta_eff_by_s(eos, d) * sr
            ℓh = sqrt_comoving(va)

            # E_k = ℓ^{1/2} e_k ℓ^{1/2} − (P:ℓ^{1/2}e_kℓ^{1/2}/⟨Pℓ⟩) ℓ;  bulk ℓ/⟨Pℓ⟩
            function E(ek)
                X = ℓh * ek * ℓh
                return X - (sum(P .* X) / Pℓ) * ℓ
            end
            B = (sqrt(2κs) * E(e1), sqrt(2κs) * E(e2), sqrt(κb) * ℓ / Pℓ)

            nk = n_a > 0 ? count(>(0), ψs) : 0                 # arrays at their exact size
            if cache !== nothing && isassigned(stars, a)
                o = stars[a]
                bs = resize!(o.nb, nk)
                rs = resize!(o.r, nk)
                ws = resize!(o.w, nk)
                cs = resize!(o.c, nk)
                As = resize!(o.A, nk)
                Us = resize!(o.U, nk)
            else
                bs = Vector{Int}(undef, nk)
                rs = Vector{SVector{2,Float64}}(undef, nk)
                ws = Vector{Float64}(undef, nk)
                cs = Vector{Float64}(undef, nk)
                As = Vector{SVector{2,Float64}}(undef, nk)
                Us = Vector{SVector{2,Float64}}(undef, nk)
            end

            j = 0
            for (k, (b, r, rr)) in enumerate(nb)
                (ψs[k] > 0 && n_a > 0) || continue
                wab = V[b] * ψs[k] / n_a
                j += 1
                bs[j] = b
                rs[j] = r
                ws[j] = wab
                cs[j] = 2κs * Ta * V[a] * wab * resid_factor(params, ℓ, r)
                As[j] = V[a] * wab * r
            end

            # faces A_ab = V_a w_ab 𝓜_a⁻¹ r_ab (Σ_b A_ab r_abᵀ = V_a 𝟙);
            # u_ab = c_ab R_a⁻¹ r_ab
            moment_faces!(As, Us, ws, cs, rs)
            stars[a] = Star(bs, rs, ws, cs, V[a], Ta, κs, κb, As, B, ℓ, ℓh, ℓi, Us)
        end
    end
    return stars
end

@noinline function moment_faces!(As, Us, ws, cs, rs)
    Mm = zero(SMatrix{2,2,Float64})
    R = zero(SMatrix{2,2,Float64})
    for k in eachindex(rs)
        Mm += ws[k] * (rs[k] * rs[k]')
        R += cs[k] * (rs[k] * rs[k]')
    end
    Mi = inv(Mm)
    Ri = inv(R)
    for k in eachindex(rs)
        As[k] = Mi * As[k]
        Us[k] = cs[k] * (Ri * rs[k])
    end
end

# ── Checkerboard ─────────────────────────────────────────────────────────────
# Colors along one direction of n cells: cells of the same color are at least two
# cells (≥ 4h) apart, including across the periodic wrap.
function cell_colors_1d(n::Int)
    n < 3 && return collect(0:(n - 1))
    m = 3 * (n ÷ 3)
    return [i <= m ? (i - 1) % 3 : 3 + (i - m - 1) for i in 1:n]
end

# Members of each cell after a shift of the grid by u (positions are fixed; only the
# partition into cells moves).  Same cell sizes, so cells stay ≥ 2h and tile the box.
function shifted_cells(particles::Vector{Particle}, cl::CellList2D, u::SVector{2,Float64})
    cells = [Int[] for _ in 1:cl.ncx, _ in 1:cl.ncy]
    for (a, pa) in enumerate(particles)
        ix, iy = cell_index(mod.(pa.x + u, cl.L), cl)
        push!(cells[ix, iy], a)
    end
    return cells
end

# Groups of cells (ix, iy) by color.
function color_groups(cl::CellList2D)
    cx = cell_colors_1d(cl.ncx)
    cy = cell_colors_1d(cl.ncy)
    nxc = maximum(cx) + 1
    groups = Dict{Int,Vector{Tuple{Int,Int}}}()
    for iy in 1:cl.ncy, ix in 1:cl.ncx
        push!(get!(groups, cx[ix] + nxc * cy[iy], Tuple{Int,Int}[]), (ix, iy))
    end
    return [groups[k] for k in sort(collect(keys(groups)))]
end

# ── Moves ────────────────────────────────────────────────────────────────────
# Proposed kicks of the move of particle a: δ[k] to bond k (a gives up their sum).
function propose_stress!(δ, st::Star, dt, rng)
    amp = sqrt(2dt * st.T / st.V)
    ξ = amp * (randn(rng) * st.B[1] + randn(rng) * st.B[2] + randn(rng) * st.B[3])
    for k in eachindex(st.nb)
        δ[k] = ξ * st.A[k]                          # t^i_ab = ξ^{ik} A_ab,k
    end
end

# The residual move (inverse_moment.tex): the draws conditioned on zero virial,
#   y_ab − Y_a u_ab,   Y_a = Σ_b y_ab r_abᵀ,   u_ab = c_ab R_a⁻¹ r_ab.
#
# A separate @noinline function for bit-identity: the compiler's fusion of muladd depends on
# the surrounding code.
@noinline function propose_resid_moment!(δ, st::Star, dt, rng)
    Y = zero(SMatrix{2,2,Float64})
    for k in eachindex(st.nb)
        y = sqrt(2dt * st.c[k]) * (st.ℓh * SVector(randn(rng), randn(rng)))   # ⟨yyᵀ⟩ ∝ ℓ
        δ[k] = y
        Y += y * st.r[k]'
    end
    for k in eachindex(st.nb)
        δ[k] -= Y * st.U[k]
    end
end

propose_resid!(δ, st::Star, dt, rng) = propose_resid_moment!(δ, st, dt, rng)

# Particle entropy S_a(e, m) at volume V (the inverse map, pointwise.jl).
#
# −Inf for a state no fluid can have: the inversion fails, or γ > γ_max, i.e.
# |v|² > 1 − 1/γ_max² (sph.jl, SPH_GAMMA_MAX).  Such states have zero weight under e^𝕊,
# so a move that reaches one is rejected (docs/plan.tex, "Guarding against superluminal
# proposals").
particle_entropy(e, m, V, eos; guess=nothing) = particle_inverse(e, m, V, eos; guess)[1]

# The entropy that weights a state in the votes (the Liouville measure,
# equilibrium_positions.tex, Appendix A).  The measure is flat in s_a; at fixed e_a and V_a
# it induces e^{S_a}/T_a in m_a, so the votes use S_a − ln T_a.
#
# T_a = ∂e_a/∂s_a is the bare temperature (the third return of eos_from_energy).
#
# −Inf as particle_entropy.
function particle_entropy_lnT(e, m, V, eos; guess=nothing)
    s, _, T = particle_inverse(e, m, V, eos; guess)
    return (isfinite(s) && T > 0) ? s - log(T) : -Inf
end

# SPH_RENORM is recorded here.  sph.jl reads it: sscheme (the default since 2026-12-07), split, or 0 (the
# tree level).
SSCHEME ? setting("SPH_RENORM", :sscheme) : SPLIT ? setting("SPH_RENORM", :split) : setting("SPH_RENORM", false)

# The vote entropy is chosen at load time, so that at the tree level the code is unchanged
# (bit-identical regression).
if SSCHEME
    vote_entropy(e, m, V, eos; guess=nothing) = sscheme_vote_entropy(e, m, V, eos)
elseif SPLIT
    vote_entropy(e, m, V, eos; guess=nothing) = split_vote_entropy(e, m, V, eos, true;
                                                                   guess)
else
    vote_entropy(e, m, V, eos; guess=nothing) = particle_entropy_lnT(e, m, V, eos; guess)
end

# SPH_RENORM=split: the state of each particle at the start of a stochastic step (its label
# and the target's rest-frame energy density), the starting point of the inverse solves of
# its votes and coefficients.
#
# A guess changes the Newton iterations, not the result.
#
# vg(a) is nothing otherwise, and the target's inverse ignores it.
const VOTE_GUESS = Tuple{Float64,SVector{2,Float64}}[]
@inline vg(a) = SPLIT ? @inbounds(VOTE_GUESS[a]) : nothing

# Events guarded against, summed over the run (reset with reset_guards!()).
const GUARD_REJECTED = Threads.Atomic{Int}(0)    # moves rejected for an unphysical state
# failed leapfrog steps retried as two half steps (hmc.jl)
const GUARD_LEAPFROG = Threads.Atomic{Int}(0)

function reset_guards!()
    GUARD_REJECTED[] = 0
    GUARD_LEAPFROG[] = 0
end

guards() = (rejected=GUARD_REJECTED[], leapfrog_retries=GUARD_LEAPFROG[])

# Restore the counters from a checkpoint (the NamedTuple returned by guards()).
#
# Older checkpoints have no leapfrog_retries.
function restore_guards!(g)
    GUARD_REJECTED[] = g.rejected
    GUARD_LEAPFROG[] = get(g, :leapfrog_retries, 0)
    return g
end

# The single vote of the star: accept the move with min(1, exp ΔS), ΔS = Σ_c ΔS_c over the
# particle and its bonds, all or nothing.
function ask_star!(m, Sc, e, V, a, st::Star, δ, eos, rng, Snew)
    n = length(st.nb)
    δa = -sum(@view δ[1:n])
    ma′ = m[a] + δa
    Sa = vote_entropy(e[a], ma′, V[a], eos; guess=vg(a))
    if !isfinite(Sa)
        Threads.atomic_add!(GUARD_REJECTED, 1)
        return false
    end
    ΔStot = Sa - Sc[a]
    for k in 1:n
        b = st.nb[k]
        Snew[k] = vote_entropy(e[b], m[b] + δ[k], V[b], eos; guess=vg(b))
        if !isfinite(Snew[k])
            Threads.atomic_add!(GUARD_REJECTED, 1)
            return false
        end
        ΔStot += Snew[k] - Sc[b]
    end
    logP = min(0.0, ΔStot)
    if logP >= 0 || log(rand(rng)) < logP
        for k in 1:n
            b = st.nb[k]
            m[b] += δ[k]
            Sc[b] = Snew[k]
        end
        m[a] = ma′
        Sc[a] = Sa
        return true
    end
    return false
end

# The change of the Helfand moment G^ij = Σ_c x^i_c m^j_c by an accepted move of star a: b_k
# gains δ_k, a loses Σ_k δ_k, so ΔG = Σ_k r_k ⊗ δ_k with r_k = x_{b_k} − x_a the minimum image
# (st.r), the flux of the move (docs/kernel_dynamics.tex, sec:aniso).  (xx, xy, yx, yy).
function helfand_move(st, δ, n)
    g = zero(SVector{4,Float64})
    for k in 1:n
        r = st.r[k]
        y = δ[k]
        g += SVector(r[1] * y[1], r[1] * y[2], r[2] * y[1], r[2] * y[2])
    end
    return g
end

# One checkerboard sweep of the given kind (:stress or :resid).
#
# Returns the number accepted, and the change of the Helfand moment (helfand_move).
function color_sweep!(m, Sc, e, V, stars, groups, cells, kind, dt, eos, rngs, rng)
    nacc = Threads.Atomic{Int}(0)
    hg = zeros(4)
    hlock = ReentrantLock()
    for g in shuffle(rng, collect(eachindex(groups)))
        cg = groups[g]
        order = [shuffle(rng, cells[ix, iy]) for (ix, iy) in cg]
        Threads.@threads for ci in eachindex(cg)
            δ = sizehint!(SVector{2,Float64}[], 128)
            Snew = sizehint!(Float64[], 128)
            gt = zero(SVector{4,Float64})
            for a in order[ci]
                st = stars[a]
                n = length(st.nb)
                n == 0 && continue
                resize!(δ, n)
                resize!(Snew, n)
                if kind === :stress
                    propose_stress!(δ, st, dt, rngs[a])
                else
                    propose_resid!(δ, st, dt, rngs[a])
                end
                ok = ask_star!(m, Sc, e, V, a, st, δ, eos, rngs[a], Snew)
                ok && Threads.atomic_add!(nacc, 1)
                ok && (gt += helfand_move(st, δ, n))
            end
            lock(hlock) do
                hg .+= gt
            end
        end
    end
    return nacc[], hg
end

# ── The Hastings correction (SPH_HASTINGS=1; inverse_moment.tex, stage 2) ──────────────
# The coefficients of star a are computed from the present state (e_a, m_a, V_a) of
# particle a, at each proposal and again at the proposed state.
#
# They are those build_stars takes from the particle fields after solve_eos! (the
# particle's own state; ẋ_a = v_a).
#
# The geometry of the star (bonds, w_ab, faces) stays that of build_stars.
struct StarCoef
    T::Float64                                    # T_rel,a
    κs::Float64                                    # η_a
    κb::Float64                                    # ζ_eff,a
    ℓ::SMatrix{2,2,Float64,4}
    ℓh::SMatrix{2,2,Float64,4}
    ℓi::SMatrix{2,2,Float64,4}
    B::NTuple{3,SMatrix{2,2,Float64,4}}
end

# nothing for a state no fluid can have
function star_coef(e, m, V, eos, d; guess=nothing)
    SSCHEME && return sscheme_star_coef(e, m, V, eos, d)
    s, vi, Ti = particle_inverse(e, m, V, eos; guess)
    isfinite(s) || return nothing
    S_in = s / V
    M = m / V
    # the state at (s, m, V)
    st = particle_forward(s, S_in, M, e / V, eos; M_mag=norm(M), guess=(Ti, vi))
    return star_coef_at(st.e, st.v, st.T * st.γ, eos, d)
end

# The coefficients at the rest-frame energy density ε, the velocity v and the T_rel of the
# star's particle.
@inline function star_coef_at(ε, v, Ta, eos, d)
    sr = srel(eos, ε)
    ℓ, ℓi, P, Pℓ = comoving_structures(v, cs2(eos), 2)
    κs = eta_by_s(eos) * sr
    κb = zeta_eff_by_s(eos, d) * sr   # ζ_eff with the floor ε η
    ℓh = sqrt_comoving(v)

    e1 = SMatrix{2,2,Float64}(1, 0, 0, -1) / sqrt(2)
    e2 = SMatrix{2,2,Float64}(0, 1, 1, 0) / sqrt(2)
    function E(ek)
        X = ℓh * ek * ℓh
        return X - (sum(P .* X) / Pℓ) * ℓ
    end
    B = (sqrt(2κs) * E(e1), sqrt(2κs) * E(e2), sqrt(κb) * ℓ / Pℓ)
    return StarCoef(Ta, κs, κb, ℓ, ℓh, ℓi, B)
end

# SPH_RENORM=sscheme: the coefficients at the target state of (e, m, V), as build_stars
# (sscheme_plan.tex, item C: the target's ε, v and T_rel).
function sscheme_star_coef(e, m, V, eos, d)
    c = SSchemeConsts(eos)
    mm = norm(m)
    Tr, uγ = sscheme_target_energy(e, mm, V, c)
    st = isfinite(Tr) ? sscheme_state(Tr, uγ, V, c) : SS_NOSTATE
    st.ok || return nothing
    v = mm > 0 ? (st.v / mm) * m : zero(m)
    return star_coef_at(st.erest, v, st.Trel, eos, d)
end

symvec(X) = SVector(X[1, 1], X[1, 2], X[2, 2])

function stress_J(c::StarCoef, V, dt)
    amp = sqrt(2dt * c.T / V)
    return hcat(symvec(amp * c.B[1]), symvec(amp * c.B[2]), symvec(amp * c.B[3]))
end

function resid_c(c::StarCoef, st::Star, k, V, params)
    return 2c.κs * c.T * V * st.w[k] * resid_factor(params, c.ℓ, st.r[k])
end

# The stress move: δ[k] = ξ A_ab with ξ = Σ_k z_k J_k.
# Returns ln q(m′→m)/q(m→m′) (inverse_moment.tex, eq. qstress2).
#
# zout: a Ref that receives z (the channel counters of color_sweep_hastings!).
function propose_stress_hastings!(δ, st::Star, c::StarCoef, e, ma, V, dt, eos, d, rng;
                                  guess=nothing, zout=nothing)
    z = SVector(randn(rng), randn(rng), randn(rng))
    zout === nothing || (zout[] = z)
    J = stress_J(c, V, dt)
    xv = J * z
    ξ = SMatrix{2,2,Float64}(xv[1], xv[2], xv[2], xv[3])
    for k in eachindex(st.nb)
        δ[k] = ξ * st.A[k]
    end

    ma′ = ma - sum(@view δ[1:length(st.nb)])
    c′ = star_coef(e, ma′, V, eos, d; guess)
    c′ === nothing && return -Inf
    J′ = stress_J(c′, V, dt)
    z′ = J′ \ (-xv)
    return -0.5 * dot(z′, z′) + 0.5 * dot(z, z) + log(abs(det(J))) - log(abs(det(J′)))
end

# The residual move, conditioned on zero virial with the coefficients of the present state.
# Returns the log ratio (inverse_moment.tex, eq. qresid).
function propose_resid_hastings!(δ, st::Star, c::StarCoef, e, ma, V, dt, eos, d, params,
                                 rng; guess=nothing)
    n = length(st.nb)
    Y = zero(SMatrix{2,2,Float64})
    R = zero(SMatrix{2,2,Float64})
    for k in 1:n
        ck = resid_c(c, st, k, V, params)
        y = sqrt(2dt * ck) * (c.ℓh * SVector(randn(rng), randn(rng)))
        δ[k] = y
        Y += y * st.r[k]'
        R += ck * (st.r[k] * st.r[k]')
    end
    Ri = inv(R)
    for k in 1:n
        δ[k] -= resid_c(c, st, k, V, params) * (Y * (Ri * st.r[k]))
    end

    ma′ = ma - sum(@view δ[1:n])
    c′ = star_coef(e, ma′, V, eos, d; guess)
    c′ === nothing && return -Inf

    R′ = zero(SMatrix{2,2,Float64})
    lq = 0.0
    quad = 0.0
    for k in 1:n
        ck = resid_c(c, st, k, V, params)
        ck′ = resid_c(c′, st, k, V, params)
        R′ += ck′ * (st.r[k] * st.r[k]')
        lq += log(ck / ck′)
        quad += dot(δ[k], (c′.ℓi / ck′ - c.ℓi / ck) * δ[k])
    end
    return lq + (n / 2 - 1) * log(det(c.ℓ) / det(c′.ℓ)) + log(det(R′) / det(R)) -
           quad / (4dt)
end

# The single vote with the Hastings factor: accept with min(1, e^{ΔS + lq}).
function ask_star_hastings!(m, Sc, e, V, a, st::Star, δ, lq, eos, rng, Snew)
    n = length(st.nb)
    if !isfinite(lq)
        Threads.atomic_add!(GUARD_REJECTED, 1)
        return false
    end
    ma′ = m[a] - sum(@view δ[1:n])
    Sa = vote_entropy(e[a], ma′, V[a], eos; guess=vg(a))
    if !isfinite(Sa)
        Threads.atomic_add!(GUARD_REJECTED, 1)
        return false
    end
    ΔStot = Sa - Sc[a]
    for k in 1:n
        b = st.nb[k]
        Snew[k] = vote_entropy(e[b], m[b] + δ[k], V[b], eos; guess=vg(b))
        if !isfinite(Snew[k])
            Threads.atomic_add!(GUARD_REJECTED, 1)
            return false
        end
        ΔStot += Snew[k] - Sc[b]
    end
    logP = min(0.0, ΔStot + lq)
    if logP >= 0 || log(rand(rng)) < logP
        for k in 1:n
            b = st.nb[k]
            m[b] += δ[k]
            Sc[b] = Snew[k]
        end
        m[a] = ma′
        Sc[a] = Sa
        return true
    end
    return false
end

# One checkerboard sweep with the Hastings correction (as color_sweep!).
#
# The channel counters (docs/kernel_dynamics.tex, sec:aniso), proposed in 1:4 and accepted in
# 5:8 (the same sums over the accepted moves):
#   stress   z_1², z_2², z_3² of ξ = Σ_k z_k J_k, the channels of B (star_coef_at): the even
#            and the odd bulk-free tensor of the particle's own frame, and the bulk; 4 unused;
#   resid    Σ_k δ_kx², Σ_k δ_ky² (the momentum moved along x, the flow, and along y), and
#            Σ_k |δ_k|² r̂_kx², Σ_k |δ_k|² r̂_ky² (by the direction of the bond).
# Counters only: no random numbers, the moves unchanged.
function color_sweep_hastings!(m, Sc, e, V, stars, groups, cells, kind, dt, eos, rngs, rng,
                               params)
    nacc = Threads.Atomic{Int}(0)
    chan = zeros(8)
    hg = zeros(4)
    chlock = ReentrantLock()
    d = params.phys_dim
    lsum = Threads.Atomic{Float64}(0.0)
    lsq = Threads.Atomic{Float64}(0.0)
    lnum = Threads.Atomic{Int}(0)   # ln q′/q stats
    for g in shuffle(rng, collect(eachindex(groups)))
        cg = groups[g]
        order = [shuffle(rng, cells[ix, iy]) for (ix, iy) in cg]
        Threads.@threads for ci in eachindex(cg)
            δ = sizehint!(SVector{2,Float64}[], 128)
            Snew = sizehint!(Float64[], 128)
            zr = Ref(zero(SVector{3,Float64}))
            ch = zeros(8)
            gt = zero(SVector{4,Float64})
            for a in order[ci]
                st = stars[a]
                n = length(st.nb)
                n == 0 && continue
                resize!(δ, n)
                resize!(Snew, n)
                c = star_coef(e[a], m[a], V[a], eos, d; guess=vg(a))
                c === nothing && continue
                if kind === :stress
                    lq = propose_stress_hastings!(δ, st, c, e[a], m[a], V[a], dt, eos, d,
                                                  rngs[a]; guess=vg(a), zout=zr)
                    q = (zr[][1]^2, zr[][2]^2, zr[][3]^2, 0.0)
                else
                    lq = propose_resid_hastings!(δ, st, c, e[a], m[a], V[a], dt, eos, d,
                                                 params, rngs[a]; guess=vg(a))
                    qx = qy = bx = by = 0.0
                    for k in 1:n
                        y = δ[k]
                        y2 = dot(y, y)
                        r = st.r[k]
                        r2 = dot(r, r)
                        qx += y[1]^2
                        qy += y[2]^2
                        bx += y2 * r[1]^2 / r2
                        by += y2 * r[2]^2 / r2
                    end
                    q = (qx, qy, bx, by)
                end
                if isfinite(lq)
                    Threads.atomic_add!(lsum, lq)
                    Threads.atomic_add!(lsq, lq^2)
                    Threads.atomic_add!(lnum, 1)
                end
                ok = ask_star_hastings!(m, Sc, e, V, a, st, δ, lq, eos, rngs[a], Snew)
                ok && Threads.atomic_add!(nacc, 1)
                ok && (gt += helfand_move(st, δ, n))
                for j in 1:4
                    ch[j] += q[j]
                    ok && (ch[4+j] += q[j])
                end
            end
            lock(chlock) do
                chan .+= ch
                hg .+= gt
            end
        end
    end
    return nacc[], lsum[], lsq[], lnum[], chan, hg
end

# ── The step ─────────────────────────────────────────────────────────────────
# Frozen data of a step: particle volumes, particle energies, stars.
function stochastic_frozen(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                           eos::AbstractEOS; cache=nothing)
    particle_volumes!(particles, params, cl)
    update_thermodynamics!(particles, eos)
    N = length(particles)
    V = Vector{Float64}(undef, N)
    e = Vector{Float64}(undef, N)
    Threads.@threads for a in 1:N
        pa = particles[a]
        V[a] = pa.V
        e[a] = particle_energy(pa, eos)
    end
    return (V=V, e=e, stars=build_stars(particles, params, cl, eos, V; cache))
end

# The settings of the stochastic step:
#   hastings  the Hastings correction (inverse_moment.tex, stage 2): the coefficients of
#             each star from the present state of its particle at every proposal, and the
#             ratio of the reverse and forward proposal densities in the vote.
#             Default from SPH_HASTINGS (on); SPH_HASTINGS=0 turns it off.
#
# Choices fixed for a run: built once (a driver's new run) and kept in RunState, so that a
# resumed run continues with the method it started with.
#
# Adding an option is one field and one setting.
# hastings: the Hastings correction of each move.
# nresid: the number of residual sweeps per step (SR_RESID_SWEEPS, docs/residual_plan.tex).
# reta: the factor on the proposal variance of the residual (SR_RESID_ETA): the residual
#   proposals are drawn, and their Hastings ratio taken, with the step reta*dt.
# nener: the number of energy residual sweeps per step (SR_ERES_SWEEPS, default 0;
#   energy_residual.jl, docs/residual_moves.tex sec:energy), with the rate γE
#   (SR_ERES_GAMMA), the kernel length heh = h_e/h (SR_ERES_HE) and the state at which
#   C T² of κ is taken, ekappa (SR_ERES_KAPPA): :star (default), the mean state of the star,
#   which its own move leaves unchanged (no Hastings factor), or :state, the centre's own
#   state (with the Hastings factor; docs/energy_residual.tex, E3).
struct StochOptions
    hastings::Bool
    nresid::Int
    reta::Float64
    nener::Int
    γE::Float64
    heh::Float64
    ekappa::Symbol
    diss::Symbol          # SR_DISSIPATION: :stars, :quads (quads.jl) or :sstar (sstar.jl)
    qmoves::Symbol        # SR_QUAD_MOVES: :both, :visc, :bath or :tri
    qorient::Symbol       # SR_QUAD_ORIENT: :random (an angle per anchor and step) or :fixed
    qbathp::Float64       # SR_QUAD_BATH_P: the probability of the heat-bath sweep in a step
    qbathn::Int           # SR_QUAD_BATH_N: the heat-bath sweep only every n-th step
end
function StochOptions(; hastings::Bool=setting("SPH_HASTINGS", true),
                      nresid::Int=setting("SR_RESID_SWEEPS", 1),
                      reta::Float64=setting("SR_RESID_ETA", 1.0),
                      nener::Int=setting("SR_ERES_SWEEPS", 0),
                      γE::Float64=setting("SR_ERES_GAMMA", 0.0),
                      heh::Float64=setting("SR_ERES_HE", 1.0),
                      ekappa::Symbol=Symbol(setting("SR_ERES_KAPPA", "star")),
                      diss::Symbol=setting("SR_DISSIPATION", :stars),
                      qmoves::Symbol=setting("SR_QUAD_MOVES", :both),
                      qorient::Symbol=setting("SR_QUAD_ORIENT", :random),
                      qbathp::Float64=setting("SR_QUAD_BATH_P", 1.0),
                      qbathn::Int=setting("SR_QUAD_BATH_N", 1))
    nresid >= 1 || error("SR_RESID_SWEEPS = $nresid: at least one residual sweep")
    reta > 0 || error("SR_RESID_ETA = $reta: must be positive")
    nener >= 0 || error("SR_ERES_SWEEPS = $nener: must be ≥ 0")
    if nener > 0
        γE > 0 || error("SR_ERES_SWEEPS = $nener needs SR_ERES_GAMMA > 0")
        0 < heh <= 1 || error("SR_ERES_HE = $heh: must be in (0, 1]")
    end
    ekappa in (:state, :star) || error("SR_ERES_KAPPA = $ekappa: state or star")
    if diss in (:quads, :sstar) && nener > 0
        error("SR_DISSIPATION = $diss with SR_ERES_SWEEPS = $nener: not supported")
    end
    0 < qbathp <= 1 || error("SR_QUAD_BATH_P = $qbathp: must be in (0, 1]")
    qbathn >= 1 || error("SR_QUAD_BATH_N = $qbathn: must be ≥ 1")
    return StochOptions(hastings, nresid, reta, nener, γE, heh, ekappa, diss, qmoves,
                        qorient, qbathp, qbathn)
end

# The step with the settings as keywords (tests, examples): builds the StochOptions.
function stochastic_step!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                          dt::Float64, eos::AbstractEOS; kw...)
    return stochastic_step!(particles, params, cl, dt, eos, StochOptions(); kw...)
end

# One stochastic viscous step at fixed positions: a stress sweep and opts.nresid residual
# sweeps, the block of residual sweeps after the stress sweep or (with `flip`) before it;
# each move is accepted by the single vote of its star.
#
# The checkerboard grid is shifted at random for each sweep.
#
# Pass `frozen = stochastic_frozen(...)` to keep V_a, e_a and the stars fixed across steps
# (a frozen lattice); otherwise they are recomputed from the current state.
#
# Pass the same `cache = StochCache()` to every step of a simulation to reuse its arrays
# (faster, same results).
#
# Returns the acceptance fractions and the guard and Hastings statistics (below).
function stochastic_step!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                          dt::Float64, eos::AbstractEOS, opts::StochOptions;
                          flip::Bool=false, rng::AbstractRNG, rngs::Vector{Xoshiro},
                          groups=color_groups(cl),
                          frozen=nothing, cache=nothing, step::Int=0)
    if opts.diss === :quads
        frozen === nothing || error("SR_DISSIPATION = quads on a frozen lattice: not supported")
        return quad_stochastic_step!(particles, params, cl, dt, eos, opts; flip, rng, rngs,
                                     groups, step)
    end
    if opts.diss === :sstar
        frozen === nothing || error("SR_DISSIPATION = sstar on a frozen lattice: not supported")
        return sstar_stochastic_step!(particles, params, cl, dt, eos; rng, rngs, groups)
    end
    (; hastings, nresid, reta, nener) = opts
    @assert length(rngs) == length(particles) "rngs: one stream per particle (rng_streams, src/rng.jl)"
    check_stochastic_dims(params)
    if nener > 0 && frozen !== nothing
        error("energy residual sweeps on a frozen lattice: not supported")
    end
    fz = frozen === nothing ? stochastic_frozen(particles, params, cl, eos; cache) : frozen
    V, e, stars = fz.V, fz.e, fz.stars
    N = length(particles)
    m = [pa.m for pa in particles]

    # Sc holds the vote entropy (S_a − ln T_a at the tree level) during the sweeps;
    # the particle entropies are the true S_a, recomputed at the end.
    #
    # SPH_RENORM=split: the guess is the label and the target's rest-frame energy density
    # (renorm_split.jl).
    if SPLIT
        resize!(VOTE_GUESS, N)
        for a in 1:N
            pa = particles[a]
            VOTE_GUESS[a] = (pa.s, SVector(pa.e, 0.0))
        end
    end
    Sc = Vector{Float64}(undef, N)
    Threads.@threads for a in 1:N
        Sc[a] = vote_entropy(e[a], m[a], V[a], eos; guess=vg(a))
    end

    resids = fill(:resid, nresid)
    kinds = flip ? [resids; :stress] : [:stress; resids]

    # the energy residual sweeps (energy_residual.jl): a block after the residual sweeps
    # (before them with flip), on stars of reach 2h_e cut from the momentum stars
    if nener > 0
        eners = fill(:ener, nener)
        kinds = flip ? [eners; kinds] : [kinds; eners]
        egeom = eres_geometry(stars, V, params, opts.heh * params.h)
        e0sum = sum(e)
        estat = zeros(6)
    end
    # the number of sweeps of each kind
    nsw = Dict(:stress => 1, :resid => nresid)

    # Summed over the sweeps of each kind, then divided by their number below:
    # the accepted moves, the proposals rejected by the guard (a fraction of N per sweep),
    # with hastings the sum, sum of squares and count of ln q′/q.
    nacc = Dict(:stress => 0, :resid => 0)
    grj = Dict(:stress => 0.0, :resid => 0.0)
    lqsum = Dict(:stress => (0.0, 0.0, 0), :resid => (0.0, 0.0, 0))
    # with hastings: the channel counters of each kind, summed (color_sweep_hastings!)
    chs = Dict(:stress => zeros(8), :resid => zeros(8))
    # the change of the Helfand moment (helfand_move) of each kind
    hgk = Dict(:stress => zeros(4), :resid => zeros(4))
    for kind in kinds
        # random shift of the grid for each sweep
        u = SVector(rand(rng) * cl.cell_size[1], rand(rng) * cl.cell_size[2])
        cells = shifted_cells(particles, cl, u)
        g0 = GUARD_REJECTED[]
        # the residual proposals with the step reta*dt (reta = 1: bit-identical)
        dtk = kind === :resid && reta != 1.0 ? reta * dt : dt
        if kind === :ener
            es = eres_sweep!(e, Sc, m, V, egeom, groups, cells, dt, opts.γE, eos, rngs,
                             rng; ekappa=opts.ekappa)
            estat[1:5] .+= es[1:5]
            estat[2] += GUARD_REJECTED[] - g0
            estat[6] = max(estat[6], es[6])
            continue
        end
        if hastings
            nh, ls, lq2, ln, ch, g = color_sweep_hastings!(m, Sc, e, V, stars, groups,
                                                           cells, kind, dtk, eos, rngs, rng,
                                                           params)
            chs[kind] .+= ch
            hgk[kind] .+= g
            nacc[kind] += nh
            s1, s2, c = lqsum[kind]
            lqsum[kind] = (s1 + ls, s2 + lq2, c + ln)
        else
            na, g = color_sweep!(m, Sc, e, V, stars, groups, cells, kind, dtk, eos, rngs, rng)
            nacc[kind] += na
            hgk[kind] .+= g
        end
        grj[kind] += GUARD_REJECTED[] - g0
    end

    # per sweep: the acceptance, the fraction rejected by the guard, the log ratios
    acc = Dict(k => nacc[k] / (N * nsw[k]) for k in (:stress, :resid))
    grj = Dict(k => grj[k] / (N * nsw[k]) for k in (:stress, :resid))
    lqs = Dict(:stress => (NaN, NaN), :resid => (NaN, NaN))
    for k in (:stress, :resid)
        s1, s2, c = lqsum[k]
        c > 0 && (lqs[k] = (s1 / c, sqrt(s2 / c)))
    end
    hg = hgk[:stress] .+ hgk[:resid]

    # the energy sweeps: acceptance, guard fraction, ln q′/q (mean, rms), the largest flux
    # |Σ_b 𝓔_ab r_ab| of an accepted move over Σ_b |𝓔_ab| |r_ab|, the change of Σ_c e_c
    # over Σ_c e_c, and the energy moved, Σ 𝓔² over the accepted moves, per particle and sweep
    ener = (acc=NaN, guard=NaN, lq=(NaN, NaN), flux=NaN, dE=NaN, moved=NaN)
    if nener > 0
        nl = estat[3]
        lqm = nl > 0 ? estat[4] / nl : NaN
        lqr = nl > 0 ? sqrt(estat[5] / nl) : NaN
        ener = (acc=estat[1] / (N * nener), guard=estat[2] / (N * nener), lq=(lqm, lqr),
                flux=estat[6], dE=(sum(e) - e0sum) / e0sum,
                moved=EMOVED[] / (N * nener))
        EMOVED[] = 0.0
    end

    for (a, pa) in enumerate(particles)
        pa.m = m[a]
        pa.s = particle_entropy(e[a], m[a], V[a], eos; guess=vg(a))
    end

    # For the stress and the residual sweeps (the mean over the residual sweeps): the
    # acceptances, and the fractions of proposals rejected by the guard (a state no fluid can have; for the conformal EOS exactly
    # |v| ≥ 1).
    #
    # With hastings also the mean and rms of the log ratio ln q′/q of the proposals of each
    # sweep (NaN without).
    #
    # With hastings also the channel counters of the two kinds, summed over the sweeps
    # (color_sweep_hastings!).
    #
    # hg the change of the Helfand moment, hg_stress and hg_resid its two parts (hg_resid is
    # zero to roundoff: the residual moves carry no flux).
    return (stress=acc[:stress], resid=acc[:resid], gstress=grj[:stress],
            gresid=grj[:resid], lq_stress=lqs[:stress], lq_resid=lqs[:resid],
            chan_stress=chs[:stress], chan_resid=chs[:resid], hg,
            hg_stress=hgk[:stress], hg_resid=hgk[:resid], ener)
end

# ── The energy residual sweep (docs/residual_moves.tex, sec:energy) ──────────
# The geometry of the energy stars: the members of the momentum star within 2h_e, their bond
# vectors and the weights w_ab = V_b ψ(r_ab; h_e) / Σ_c V_c ψ(r_ac; h_e).
struct EnergyGeom
    b::Vector{Int}
    r::Vector{SVector{2,Float64}}
    w::Vector{Float64}
end

function eres_geometry(stars, V, params::SimParams, he)
    he <= params.h ||
        error("energy residual: h_e = $he > h = $(params.h); the stars reach 2h")
    ψfun = eres_bond_weight(params, he)
    geo = Vector{EnergyGeom}(undef, length(stars))
    Threads.@threads for a in eachindex(stars)
        st = stars[a]
        bs = Int[]
        rs = SVector{2,Float64}[]
        ws = Float64[]
        for k in eachindex(st.nb)
            r = st.r[k]
            rr = norm(r)
            rr < 2he || continue
            push!(bs, st.nb[k])
            push!(rs, r)
            push!(ws, V[st.nb[k]] * ψfun(rr))
        end
        tot = sum(ws; init=0.0)
        tot > 0 && (ws ./= tot)
        geo[a] = EnergyGeom(bs, rs, ws)
    end
    return geo
end

# Σ 𝓔² of the accepted energy moves (a diagnostic, reset by stochastic_step!)
const EMOVED = Ref(0.0)

# One energy move of the star of a (eq. emove, the vote eq. evote, the Hastings factor
# eq. elnq).  κ_ab = γE C_a T_a² w_ab depends only on the state of the centre, so
# κ′/κ = ρ on every bond and ln q′/q = −(1/ρ − 1) Σ 𝓔²/κ / 4Δt − (n/2 − 1) ln ρ.
#
# With ekappa = :star, C T² is taken at the mean state of the star (the centre and its
# members: the means of E, m and V), which the move leaves unchanged since it conserves the
# energy of the star; then κ′ = κ and ln q′/q = 0.
#
# Returns (accepted, ln q′/q, the flux ratio, Σ 𝓔²).
function eres_move!(e, Sc, m, V, a, g::EnergyGeom, dt, γE, eos, rng, 𝓔, Snew;
                    ekappa::Symbol=:state)
    n = length(g.b)
    n >= 3 || return (false, NaN, 0.0, 0.0)
    if ekappa === :star
        ct2 = eres_star_curvature(e, m, V, a, g, eos)
    else
        ct2 = eres_curvature(e[a], m[a], V[a], eos)
    end
    (isfinite(ct2) && ct2 > 0) || return (false, NaN, 0.0, 0.0)

    # the draws, and their first moment removed with the weights κ
    R = zero(SMatrix{2,2,Float64})
    s = zero(SVector{2,Float64})
    for k in 1:n
        κk = γE * ct2 * g.w[k]
        𝔢 = sqrt(2dt * κk) * randn(rng)
        𝓔[k] = 𝔢
        R += κk * (g.r[k] * g.r[k]')
        s += 𝔢 * g.r[k]
    end
    u = R \ s
    tot = 0.0
    Q = 0.0
    E2 = 0.0
    for k in 1:n
        κk = γE * ct2 * g.w[k]
        𝓔[k] -= κk * dot(u, g.r[k])
        tot += 𝓔[k]
        Q += 𝓔[k]^2 / κk
        E2 += 𝓔[k]^2
    end

    # the new state of the centre, and the reverse proposal's coefficients
    ea′ = e[a] - tot
    if ekappa === :star
        lq = 0.0
    else
        ct2′ = eres_curvature(ea′, m[a], V[a], eos)
        if !(isfinite(ct2′) && ct2′ > 0)
            Threads.atomic_add!(GUARD_REJECTED, 1)
            return (false, NaN, 0.0, 0.0)
        end
        ρ = ct2′ / ct2
        lq = -(1 / ρ - 1) * Q / (4dt) - (n / 2 - 1) * log(ρ)
    end

    # the vote of the star
    Sa = vote_entropy(ea′, m[a], V[a], eos; guess=vg(a))
    if !isfinite(Sa)
        Threads.atomic_add!(GUARD_REJECTED, 1)
        return (false, lq, 0.0, 0.0)
    end
    ΔS = Sa - Sc[a]
    for k in 1:n
        b = g.b[k]
        Snew[k] = vote_entropy(e[b] + 𝓔[k], m[b], V[b], eos; guess=vg(b))
        if !isfinite(Snew[k])
            Threads.atomic_add!(GUARD_REJECTED, 1)
            return (false, lq, 0.0, 0.0)
        end
        ΔS += Snew[k] - Sc[b]
    end
    logP = min(0.0, ΔS + lq)
    accept = logP >= 0 || log(rand(rng)) < logP
    accept || return (false, lq, 0.0, 0.0)

    # the flux of the move, which the conditioning makes zero
    fl = zero(SVector{2,Float64})
    fn = 0.0
    for k in 1:n
        b = g.b[k]
        e[b] += 𝓔[k]
        Sc[b] = Snew[k]
        fl += 𝓔[k] * g.r[k]
        fn += abs(𝓔[k]) * norm(g.r[k])
    end
    e[a] = ea′
    Sc[a] = Sa
    return (true, lq, norm(fl) / fn, E2)
end

# C T² at the mean state of the star of a: the means of E, m and V over a and its members.
function eres_star_curvature(e, m, V, a, g::EnergyGeom, eos)
    Es = e[a]
    ms = m[a]
    Vs = V[a]
    for b in g.b
        Es += e[b]
        ms += m[b]
        Vs += V[b]
    end
    k = length(g.b) + 1
    return eres_curvature(Es / k, ms / k, Vs / k, eos)
end

# One checkerboard sweep of energy moves (as color_sweep!).  Returns (accepted, rejected by
# the guard, the number, sum and sum of squares of ln q′/q, the largest flux ratio).
function eres_sweep!(e, Sc, m, V, geo, groups, cells, dt, γE, eos, rngs, rng;
                     ekappa::Symbol=:state)
    out = zeros(6)
    lk = ReentrantLock()
    for gi in shuffle(rng, collect(eachindex(groups)))
        cg = groups[gi]
        order = [shuffle(rng, cells[ix, iy]) for (ix, iy) in cg]
        Threads.@threads for ci in eachindex(cg)
            𝓔 = sizehint!(Float64[], 64)
            Snew = sizehint!(Float64[], 64)
            loc = zeros(6)
            moved = 0.0
            for a in order[ci]
                g = geo[a]
                resize!(𝓔, length(g.b))
                resize!(Snew, length(g.b))
                ok, lq, fr, E2 = eres_move!(e, Sc, m, V, a, g, dt, γE, eos, rngs[a], 𝓔,
                                            Snew; ekappa)
                ok && (loc[1] += 1)
                if isfinite(lq)
                    loc[3] += 1
                    loc[4] += lq
                    loc[5] += lq^2
                end
                loc[6] = max(loc[6], fr)
                moved += E2
            end
            lock(lk) do
                out[1] += loc[1]
                out[3:5] .+= loc[3:5]
                out[6] = max(out[6], loc[6])
                EMOVED[] += moved
            end
        end
    end
    return out
end

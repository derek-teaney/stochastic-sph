# quads.jl — the stochastic step on sets of four particles (docs/four_particle.tex),
# SR_DISSIPATION=quads.
#
# A set is an anchor and its nearest neighbour in each of three sectors of 120°.  Two moves
# act on it at fixed positions, volumes and conserved totals:
#   the viscous move   δm_c = ξ A_c, δE_c = 0, ξ a symmetric stress times Δt
#                      (the faces A_c: Σ_c A_c = 0, Σ_c d_c ⊗ A_c = V_q 𝟙);
#   the heat bath      y_c = (E_c, m_c) → y_c + a_c (u′ − u), u′ a fresh Gaussian draw of
#                      the second difference u = (1/A) Σ_c a_c y_c / V_c.
# Both conserve the energy, the momentum, the energy dipole and Σ_c r_c ⊗ m_c up to its
# symmetric part (the viscous move changes only that, the heat bath not even that).
#
# The coefficients of a set come from its mean state (the totals over the four), which
# neither move changes: no Hastings factor.  The votes use vote_entropy (stochastic.jl).
#
# The deterministic counterparts: quad_viscous_step! (the mean of the viscous move) and
# quad_filter_step! (the bath as a rate 1/τ_b).
#
# The triangles (SR_QUAD_MOVES=tri): the same sets with the anchor dropped, the three partners
# alone; the viscous move only (three particles have no second difference, so no bath), with
# the same formulas over three terms.
#
# Loaded by load.jl after stochastic.jl.

# ── The sets ─────────────────────────────────────────────────────────────────
# K = 4: the anchor and its three partners; K = 3: the triangle of the partners alone.
struct Quad{K}
    p::NTuple{K,Int}                     # the anchor, then the partners of sectors 1-3
    r::NTuple{K,SVector{2,Float64}}      # positions relative to the anchor (minimum image)
    a::SVector{K,Float64}                # the pattern: Σ a_c = 0, Σ a_c r_c = 0 (K = 3: zero)
    A::Float64                           # Σ_c a_c² / V_c (K = 3: zero)
    F::NTuple{K,SVector{2,Float64}}      # the faces A_c
    Vq::Float64                          # Σ_c V_c
    Veff::Float64                        # Σ_c V_c / m_c, m_c the sets containing c
end

# The direction from which the sectors are measured: SR_QUAD_ANGLE0 (degrees, default 10:
# no sector boundary along a direction of the hexagonal lattice, multiples of 60°), fixed
# for the deterministic step and for the stochastic step with SR_QUAD_ORIENT=fixed.
quad_angle0() = deg2rad(setting("SR_QUAD_ANGLE0"))

# twice the signed area of the triangle (x, y, z)
@inline tri(x, y, z) = (y[1] - x[1]) * (z[2] - x[2]) - (y[2] - x[2]) * (z[1] - x[1])

# The partners of anchor a (docs/four_particle_results.tex, "The rule for the sets": the note's
# nearest particle in each sector fails on a near-perfect lattice).
#
# The candidates are the six nearest particles within 2h, passing over any closer than rmin.
# Of the triangles of three candidates with the anchor well inside (every barycentric weight
# > wmin), the one whose vertices lie closest to the centres of the sectors, at θ0 + 60° +
# 120° k, is taken: the score is the sum over the vertices of the distance of the angle from
# the nearest centre.  Ties go to the smaller sum of the distances to the anchor, then to the
# smaller indices.
#
# With fluid = true (SR_QUAD_FRAME=fluid) the distances and angles are those of the frame of
# the anchor's fluid: the separation along its velocity is stretched by γ, r̃ = r + (γ − 1)
# (v̂·r) v̂.  The barycentric weights are the same in both frames.  With vframe given
# (SR_QUAD_FRAME=cell: the velocity of the anchor's cell, cell_velocity) that velocity is used
# instead, and the candidates are those within the lab distance rmax of the anchor (the cell;
# docs/cell_frame.tex).
#
# rule = :sectors (SR_QUAD_RULE): the rule of docs/cell_frame.tex instead, sector_partners.
#
# Returns nothing when no triangle qualifies.
function quad_partners(a, particles, nl, L, h, θ0, rmin; wmin=0.1, ncand=6,
                       fluid::Bool=false, vframe=nothing, rmax=2h, rule::Symbol=:nearest6)
    xa = particles[a].x
    vf = vframe === nothing ? particles[a].v : vframe
    vv = norm(vf)
    stretch = (fluid || vframe !== nothing) && vv > 0
    v̂ = stretch ? vf / vv : zero(vf)
    γm1 = stretch ? 1 / sqrt(1 - vv^2) - 1 : 0.0
    cand = Tuple{Float64,Int,SVector{2,Float64},SVector{2,Float64}}[]
    for b in neighbors(nl, a)
        b == a && continue
        r = minimum_image(particles[b].x - xa, L)
        norm(r) >= rmax && continue
        r̃ = r + (γm1 * dot(v̂, r)) * v̂
        d = norm(r̃)
        (d < rmin || d >= 2h) && continue
        push!(cand, (d, b, r, r̃))
    end
    length(cand) < 3 && return nothing
    sort!(cand)
    rule === :sectors && return sector_partners(cand, θ0, wmin)
    nc = min(ncand, length(cand))

    # the distance of an angle from the nearest centre of a sector
    w = 2π / 3
    off(r) = (φ = mod(atan(r[2], r[1]) - θ0 - π / 3, w); min(φ, w - φ))

    best = nothing
    bscore = (Inf, Inf, 0)
    o = zero(SVector{2,Float64})
    for i in 1:nc, j in (i + 1):nc, k in (j + 1):nc
        r1, r2, r3 = cand[i][3], cand[j][3], cand[k][3]
        q1, q2, q3 = cand[i][4], cand[j][4], cand[k][4]
        T = tri(r1, r2, r3)
        T == 0 && continue
        λ = (tri(o, r2, r3) / T, tri(r1, o, r3) / T, tri(r1, r2, o) / T)
        all(>(wmin), λ) || continue
        sc = (off(q1) + off(q2) + off(q3), cand[i][1] + cand[j][1] + cand[k][1],
              cand[i][2] + cand[j][2] + cand[k][2])
        if isless(sc[1] + 1e-12, bscore[1]) ||
           (abs(sc[1] - bscore[1]) <= 1e-12 && isless(sc[2:3], bscore[2:3]))
            bscore = sc
            best = (i, j, k)
        end
    end
    best === nothing && return nothing
    i, j, k = best
    return (cand[i][2], cand[j][2], cand[k][2]), (cand[i][3], cand[j][3], cand[k][3])
end

# The rule of docs/cell_frame.tex (SR_QUAD_RULE=sectors), on the candidates sorted by the
# distance d of the frame, each (d, b, r, r̃): the directions of r̃ in three sectors of 120°
# from θ0, in each the nearest candidate.  The anchor must lie inside the triangle with every
# barycentric weight > wmin (the weights are the same in the lab and in the frame).  If the
# smallest weight, that of vertex i, is too small, the anchor lies near the edge opposite i,
# and one of the two partners of that edge is replaced by the next nearest of its sector:
# of the two replacements the one with the larger smallest weight (the note leaves which one
# open: four_particle_results.tex, sec:cell).  Repeated until the test passes or a sector
# runs out.
#
# Returns ((b1, b2, b3), (r1, r2, r3)) in the order of the sectors, or nothing.
function sector_partners(cand, θ0, wmin)
    w = 2π / 3
    sect(r̃) = min(floor(Int, mod(atan(r̃[2], r̃[1]) - θ0, 2π) / w), 2) + 1
    lists = [Int[] for _ in 1:3]
    for (i, c) in enumerate(cand)
        push!(lists[sect(c[4])], i)
    end
    any(isempty, lists) && return nothing
    pos = [1, 1, 1]
    o = zero(SVector{2,Float64})
    function weights(pos)
        r1, r2, r3 = (cand[lists[k][pos[k]]][3] for k in 1:3)
        T = tri(r1, r2, r3)
        T == 0 && return (-Inf, -Inf, -Inf)
        return (tri(o, r2, r3) / T, tri(r1, o, r3) / T, tri(r1, r2, o) / T)
    end
    λ = weights(pos)
    while minimum(λ) <= wmin
        i = argmin(collect(λ))
        best = nothing
        for k in 1:3
            k == i && continue
            pos[k] < length(lists[k]) || continue
            trial = copy(pos)
            trial[k] += 1
            mt = minimum(weights(trial))
            if best === nothing || mt > best[1]
                best = (mt, trial)
            end
        end
        best === nothing && return nothing
        pos = best[2]
        λ = weights(pos)
    end
    ids = ntuple(k -> cand[lists[k][pos[k]]][2], 3)
    rs = ntuple(k -> cand[lists[k][pos[k]]][3], 3)
    return ids, rs
end

# The velocity of the cell of anchor a (docs/cell_frame.tex, eq. vcell): the uniform fluid with
# the plain totals of E, m and V over the particles within the lab distance R of a, the anchor
# included, by the inversion of a set (quad_coef).  Zero for a state no fluid can have.
function cell_velocity(a, particles, nl, L, R, e, m, V, eos, d)
    xa = particles[a].x
    E = 0.0
    M = zero(SVector{2,Float64})
    Vt = 0.0
    n = 0
    for b in neighbors(nl, a)
        r = minimum_image(particles[b].x - xa, L)
        norm(r) < R || continue
        E += e[b]
        M += m[b]
        Vt += V[b]
        n += 1
    end
    c = quad_coef(E / n, M / n, Vt / n, eos, d)
    return c === nothing ? zero(SVector{2,Float64}) : c.v
end

# The selection settings of the sets, read once (SR_QUAD_RULE, SR_QUAD_FRAME, SR_QUAD_CELL_R,
# SR_QUAD_WHEN; docs/cell_frame.tex).
function quad_select_opts(h)
    return (rule=setting("SR_QUAD_RULE"), frame=setting("SR_QUAD_FRAME"),
            R=setting("SR_QUAD_CELL_R") * h, when=setting("SR_QUAD_WHEN"))
end

# The partners of anchor a with the selection settings so, from the present (e, m) for the
# frame of the cell.
function select_partners(a, particles, nl, params, θ, so, e, m, V, eos, d)
    h = params.h
    rmin = params.a / 3
    if so.frame === :cell
        vC = cell_velocity(a, particles, nl, params.L, so.R, e, m, V, eos, d)
        return quad_partners(a, particles, nl, params.L, h, θ, rmin; vframe=vC, rmax=so.R,
                             rule=so.rule)
    end
    return quad_partners(a, particles, nl, params.L, h, θ, rmin; fluid=(so.frame === :fluid),
                         rule=so.rule)
end

# The geometry of one set: the pattern, A, the faces, V_q (V_eff filled in later).
function quad_geometry(p::NTuple{K,Int}, r::NTuple{K,SVector{2,Float64}}, V) where {K}
    Vc = SVector{K,Float64}(ntuple(c -> V[p[c]], K))
    if K == 4
        r1, r2, r3, r4 = r
        a = SVector{K,Float64}(tri(r2, r3, r4), -tri(r1, r3, r4), tri(r1, r2, r4),
                               -tri(r1, r2, r3))
        A = sum(a .^ 2 ./ Vc)
    else
        a = zero(SVector{K,Float64})
        A = 0.0
    end

    # the faces A_c = V_q V_c 𝓜⁻¹ d_c, d_c from the volume-weighted centre
    Vq = sum(Vc)
    rbar = sum(Vc[c] * r[c] for c in 1:K) / Vq
    d = ntuple(c -> r[c] - rbar, K)
    M = sum(Vc[c] * (d[c] * d[c]') for c in 1:K)
    Mi = inv(M)
    F = ntuple(c -> Vq * Vc[c] * (Mi * d[c]), K)
    return Quad{K}(p, r, a, A, F, Vq, 0.0)
end

# The sets of a step (docs/four_particle.tex, sec:sets), at the orientation θ0, or with
# `rngs` at an angle drawn for each anchor a from its stream rngs[a] (the stochastic step,
# SR_QUAD_ORIENT=random: the draws are independent of the threads).
#
# Returns the sets, qidx (the set of each anchor, 0 for a skipped anchor) and the counts m_c.
# The particle volumes must be current (V).  With tri = true the sets are the triangles of
# the partners, the anchor dropped (the selection unchanged).
# With SR_QUAD_FRAME=cell the energies and momenta em = (e, m) give the velocities of the cells
# (from the particles when not given; eos is then needed).
function build_quads(particles::Vector{Particle}, params::SimParams, cl::CellList2D, V,
                     θ0::Float64; rngs=nothing, tri::Bool=false, em=nothing, eos=nothing)
    K = tri ? 3 : 4
    return build_quads(particles, params, cl, V, θ0, Val(K); rngs, em, eos)
end

function build_quads(particles::Vector{Particle}, params::SimParams, cl::CellList2D, V,
                     θ0::Float64, ::Val{K}; rngs=nothing, em=nothing, eos=nothing) where {K}
    N = length(particles)
    h = params.h
    nl = neighbor_list!(cl, particles, h)
    so = quad_select_opts(h)
    if so.frame === :cell && em === nothing
        em = ([particle_energy(pa, eos) for pa in particles], [pa.m for pa in particles])
    end
    e, m = em === nothing ? (nothing, nothing) : em
    found = Vector{Union{Nothing,Quad{K}}}(undef, N)
    Threads.@threads for a in 1:N
        θa = rngs === nothing ? θ0 : 2π * rand(rngs[a])
        pr = select_partners(a, particles, nl, params, θa, so, e, m, V, eos,
                             params.phys_dim)
        if pr === nothing
            found[a] = nothing
        elseif K == 4
            (b1, b2, b3), (r1, r2, r3) = pr
            found[a] = quad_geometry((a, b1, b2, b3), (zero(r1), r1, r2, r3), V)
        else
            found[a] = quad_geometry(pr[1], pr[2], V)
        end
    end

    # the counts m_c, then V_eff = Σ_c V_c / m_c
    cnt = zeros(Int, N)
    for q in found
        q === nothing && continue
        for c in q.p
            cnt[c] += 1
        end
    end
    quads = Quad{K}[]
    qidx = zeros(Int, N)
    for (a, q) in enumerate(found)
        q === nothing && continue
        Veff = sum(V[c] / cnt[c] for c in q.p)
        push!(quads, Quad{K}(q.p, q.r, q.a, q.A, q.F, q.Vq, Veff))
        qidx[a] = length(quads)
    end
    return quads, qidx, cnt
end

# ── The mean state of a set ──────────────────────────────────────────────────
# The coefficients at the mean particle (E, m, V) = the totals over the K: T_rel, η, ζ_eff
# (without the floor of the star moves: ζ + 2η(1/2 − 1/d)), the comoving ℓ, P, ⟨Pℓ⟩, and the
# stress basis B (ξ = amp Σ_k z_k B_k, as star_coef_at).
#
# nothing for a state no fluid can have.
function quad_coef(E, m, V, eos, d)
    if SSCHEME
        c = SSchemeConsts(eos)
        mm = norm(m)
        Tr, uγ = sscheme_target_energy(E, mm, V, c)
        st = isfinite(Tr) ? sscheme_state(Tr, uγ, V, c) : SS_NOSTATE
        st.ok || return nothing
        v = mm > 0 ? (st.v / mm) * m : zero(m)
        ε = st.erest
        Ta = st.Trel
    else
        s, vi, Ti = particle_inverse(E, m, V, eos)
        isfinite(s) || return nothing
        M = m / V
        fw = particle_forward(s, s / V, M, E / V, eos; M_mag=norm(M), guess=(Ti, vi))
        ε = fw.e
        v = fw.v
        Ta = fw.T * fw.γ
    end
    sr = srel(eos, ε)
    ℓ, ℓi, P, Pℓ = comoving_structures(v, cs2(eos), 2)
    η = eta_by_s(eos) * sr
    ζ = zeta_by_s(eos) * sr + 2η * (1 / 2 - 1 / d)
    ℓh = sqrt_comoving(v)

    e1 = SMatrix{2,2,Float64}(1, 0, 0, -1) / sqrt(2)
    e2 = SMatrix{2,2,Float64}(0, 1, 1, 0) / sqrt(2)
    function Ek(ek)
        X = ℓh * ek * ℓh
        return X - (sum(P .* X) / Pℓ) * ℓ
    end
    B = (sqrt(2η) * Ek(e1), sqrt(2η) * Ek(e2), sqrt(max(ζ, 0.0)) * ℓ / Pℓ)
    return (T=Ta, η=η, ζ=ζ, v=v, ℓ=ℓ, P=P, Pℓ=Pℓ, B=B)
end

# The thermal covariance χ of (E, m) per unit volume at the mean particle: χ = C / V̄ with
# C = (−∂²S)⁻¹ the covariance of one particle of the weight of the votes, by central
# differences of step δ (as particle_moments, start.jl).
#
# Returns (L, Ci): the Cholesky factor of χ and χ⁻¹; nothing if −∂²S is not positive.
function quad_chi(E, m, V, T, eos)
    δ = 0.02 * sqrt(E * T)
    f(x) = vote_entropy(E + x[1], m + SVector(x[2], x[3]), V, eos)
    u(i) = SVector{3,Float64}(i == 1, i == 2, i == 3) * δ
    fc = f(zero(SVector{3,Float64}))
    H = zeros(3, 3)
    for i in 1:3, j in i:3
        if i == j
            Hij = (f(u(i)) - 2 * fc + f(-u(i))) / δ^2
        else
            Hij = (f(u(i) + u(j)) - f(u(i) - u(j)) - f(-u(i) + u(j)) + f(-u(i) - u(j))) /
                  (4δ^2)
        end
        H[i, j] = H[j, i] = Hij
    end
    all(isfinite, H) || return nothing
    Hn = Symmetric(-H)
    isposdef(Hn) || return nothing
    Ci = SMatrix{3,3,Float64}(V * Hn)                 # χ⁻¹ = V̄ (−∂²S)
    L = SMatrix{3,3,Float64}(cholesky(Symmetric(inv(Matrix(Hn)) / V)).L)
    return (L=L, Ci=Ci)
end

# The mean state of set q from the present (e, m): the coefficients, and with bath = true χ.
function quad_state(q::Quad{K}, e, m, V, eos, d; bath::Bool=true) where {K}
    Et = sum(e[c] for c in q.p)
    mt = sum(m[c] for c in q.p)
    Vbar = q.Vq / K
    c = quad_coef(Et / K, mt / K, Vbar, eos, d)
    c === nothing && return nothing
    χ = bath ? quad_chi(Et / K, mt / K, Vbar, c.T, eos) : nothing
    bath && χ === nothing && return nothing
    return (coef=c, χ=χ)
end

# ── The moves ────────────────────────────────────────────────────────────────
# The vote of a set: the new states of its K, accepted with min(1, exp(ΔS + extra)).
#
# A state no fluid can have is rejected (counted by the guard).  Returns accepted.
function quad_vote!(e, m, Sc, V, q::Quad{K}, enew, mnew, extra, eos, rng) where {K}
    Snew = MVector{K,Float64}(undef)
    ΔS = extra
    for k in 1:K
        c = q.p[k]
        Snew[k] = vote_entropy(enew[k], mnew[k], V[c], eos; guess=vg(c))
        if !isfinite(Snew[k])
            Threads.atomic_add!(GUARD_REJECTED, 1)
            return false
        end
        ΔS += Snew[k] - Sc[c]
    end
    lp = min(0.0, ΔS)
    (lp >= 0 || log(rand(rng)) < lp) || return false
    for k in 1:K
        c = q.p[k]
        e[c] = enew[k]
        m[c] = mnew[k]
        Sc[c] = Snew[k]
    end
    return true
end

# The viscous move: ξ = amp Σ_k z_k B_k, amp² = 2Δt T_rel V_eff / V_q², δm_c = ξ A_c.
#
# Returns (accepted, the change of the Helfand moment Σ_c r_c ⊗ δm_c as (xx, xy, yx, yy), and
# the change the proposal would make, accepted or not).
function quad_visc_move!(e, m, Sc, V, q::Quad{K}, qs, dt, eos, rng) where {K}
    c = qs.coef
    amp = sqrt(2dt * c.T * q.Veff) / q.Vq
    ξ = amp * (randn(rng) * c.B[1] + randn(rng) * c.B[2] + randn(rng) * c.B[3])
    enew = ntuple(k -> e[q.p[k]], K)
    δ = ntuple(k -> ξ * q.F[k], K)
    mnew = ntuple(k -> m[q.p[k]] + δ[k], K)
    ok = quad_vote!(e, m, Sc, V, q, enew, mnew, 0.0, eos, rng)
    gp = zero(SVector{4,Float64})
    for k in 1:K
        r = q.r[k]
        y = δ[k]
        gp += SVector(r[1] * y[1], r[1] * y[2], r[2] * y[1], r[2] * y[2])
    end
    g = ok ? gp : zero(SVector{4,Float64})
    return ok, g, gp
end

# The channel counters of the viscous move (SR_RECORD_CHAN): of the change of the Helfand
# moment that each move proposes, g, in the two shear channels gxy = (g^xy + g^yx)/2 and
# gnd = (g^xx − g^yy)/2,
#   (Σ gxy² proposed, Σ gxy² accepted, Σ gnd² proposed, Σ gnd² accepted, moves, accepted, 0, 0).
# The zero-lag term of the moves is Σ gxy² accepted / (2Δt A T_rel η_0).
function visc_chan(gp, ok)
    gxy2 = ((gp[2] + gp[3]) / 2)^2
    gnd2 = ((gp[1] - gp[4]) / 2)^2
    acc = ok ? 1.0 : 0.0
    return SVector(gxy2, acc * gxy2, gnd2, acc * gnd2, 1.0, acc, 0.0, 0.0)
end

# The heat bath: u′ drawn from N(0, χ/A), y_c → y_c + a_c (u′ − u), with the weight of the
# Gaussian in the vote, (A/2)(u′·χ⁻¹u′ − u·χ⁻¹u).
function quad_bath_move!(e, m, Sc, V, q::Quad{4}, qs, eos, rng)
    χ = qs.χ
    u = zero(SVector{3,Float64})
    for k in 1:4
        c = q.p[k]
        u += (q.a[k] / V[c]) * SVector(e[c], m[c][1], m[c][2])
    end
    u = u / q.A
    u′ = (χ.L * SVector(randn(rng), randn(rng), randn(rng))) / sqrt(q.A)
    Δu = u′ - u
    enew = ntuple(k -> e[q.p[k]] + q.a[k] * Δu[1], 4)
    mnew = ntuple(k -> m[q.p[k]] + q.a[k] * SVector(Δu[2], Δu[3]), 4)
    extra = 0.5 * q.A * (dot(u′, χ.Ci * u′) - dot(u, χ.Ci * u))
    return quad_vote!(e, m, Sc, V, q, enew, mnew, extra, eos, rng)
end

# One checkerboard sweep of one kind (:visc or :bath) over the sets, grouped by the cell of
# their anchor (cells of a color touch disjoint particles, as for the stars).
#
# The mean state of a set is taken at its move, from the present totals of its four: the
# sets share particles, so the totals at the start of the step are not those of the move, and
# coefficients frozen there would depend on the moves of the neighbouring sets (no detailed
# balance for the sweep).  Its own move leaves them unchanged.
#
# With turn (SR_QUAD_WHEN=turn; docs/cell_frame.tex) the set of each anchor is chosen at its
# turn from the present (e, m), with V_eff = V_q/K, and quads, qidx are not used.  An anchor
# reads its cell (within R ≤ h) and writes to its set (inside the cell); cells of one colour
# are at least 4h apart, so no anchor writes into the cell another of its colour reads.
#
# Returns the number accepted, the change of the Helfand moment, the channel counters of the
# viscous move (visc_chan) and the number of sets moved.
function quad_sweep!(e, m, Sc, V, quads, qidx, d, groups, cells, kind, dt, eos, rngs, rng;
                     turn=nothing)
    nacc = Threads.Atomic{Int}(0)
    nset = Threads.Atomic{Int}(0)
    hg = zeros(4)
    ch = zeros(8)
    hlock = ReentrantLock()
    for g in shuffle(rng, collect(eachindex(groups)))
        cg = groups[g]
        order = [shuffle(rng, cells[ix, iy]) for (ix, iy) in cg]
        Threads.@threads for ci in eachindex(cg)
            gt = zero(SVector{4,Float64})
            ct = zero(SVector{8,Float64})
            for a in order[ci]
                if turn === nothing
                    j = qidx[a]
                    j == 0 && continue
                    q = quads[j]
                else
                    q = turn_quad(a, turn, e, m, V, rngs[a])
                    q === nothing && continue
                end
                qs = quad_state(q, e, m, V, eos, d; bath=(kind === :bath))
                qs === nothing && continue
                Threads.atomic_add!(nset, 1)
                if kind === :visc
                    ok, dg, gp = quad_visc_move!(e, m, Sc, V, q, qs, dt, eos, rngs[a])
                    ok && (gt += dg)
                    ct += visc_chan(gp, ok)
                else
                    ok = quad_bath_move!(e, m, Sc, V, q, qs, eos, rngs[a])
                end
                ok && Threads.atomic_add!(nacc, 1)
            end
            lock(hlock) do
                hg .+= gt
                ch .+= ct
            end
        end
    end
    return nacc[], hg, ch, nset[]
end

# The set of anchor a at its turn (SR_QUAD_WHEN=turn): the partners from the present state, at
# the angle drawn from the anchor's stream (or the fixed one), V_eff = V_q/K.
function turn_quad(a, tu, e, m, V, rng)
    θ = tu.θfix === nothing ? 2π * rand(rng) : tu.θfix
    pr = select_partners(a, tu.particles, tu.nl, tu.params, θ, tu.so, e, m, V, tu.eos, tu.d)
    pr === nothing && return nothing
    (b1, b2, b3), (r1, r2, r3) = pr
    if tu.K == 4
        q = quad_geometry((a, b1, b2, b3), (zero(r1), r1, r2, r3), V)
    else
        q = quad_geometry((b1, b2, b3), (r1, r2, r3), V)
    end
    return typeof(q)(q.p, q.r, q.a, q.A, q.F, q.Vq, q.Vq / tu.K)
end

# The stochastic step on the sets: a viscous sweep and a heat-bath sweep (in the other order
# with flip), on the sets of this step; moves = :both, :visc or :bath.
#
# Returns the fields of stochastic_step!: stress the acceptance of the viscous move, resid
# that of the heat bath, each per set; hg_stress the Helfand moment of the viscous moves
# (hg_resid zero: the bath carries no flux); quads the number of sets and the fraction of
# anchors skipped.
function quad_stochastic_step!(particles::Vector{Particle}, params::SimParams,
                               cl::CellList2D, dt::Float64, eos::AbstractEOS, opts;
                               flip::Bool, rng::AbstractRNG, rngs::Vector{Xoshiro},
                               groups=color_groups(cl), step::Int=0)
    N = length(particles)
    d = params.phys_dim
    particle_volumes!(particles, params, cl)
    update_thermodynamics!(particles, eos)
    V = [pa.V for pa in particles]
    e = Vector{Float64}(undef, N)
    Threads.@threads for a in 1:N
        e[a] = particle_energy(particles[a], eos)
    end
    m = [pa.m for pa in particles]
    if SPLIT
        resize!(VOTE_GUESS, N)
        for a in 1:N
            VOTE_GUESS[a] = (particles[a].s, SVector(particles[a].e, 0.0))
        end
    end
    Sc = Vector{Float64}(undef, N)
    Threads.@threads for a in 1:N
        Sc[a] = vote_entropy(e[a], m[a], V[a], eos; guess=vg(a))
    end

    # the sets (from the positions alone); the triangles with SR_QUAD_MOVES=tri
    tri = opts.qmoves === :tri
    if opts.qorient === :random
        quads, qidx, cnt = build_quads(particles, params, cl, V, 0.0; rngs, tri, em=(e, m),
                                       eos)
    else
        quads, qidx, cnt = build_quads(particles, params, cl, V, quad_angle0(); tri,
                                       em=(e, m), eos)
    end
    nq = length(quads)

    # SR_QUAD_WHEN=turn: each set chosen again at the turn of its anchor (quad_sweep!); the
    # sets above serve only the statistics of the record
    so = quad_select_opts(params.h)
    turn = nothing
    if so.when === :turn
        nl = neighbor_list!(cl, particles, params.h)
        θfix = opts.qorient === :random ? nothing : quad_angle0()
        turn = (; particles, nl, params, so, eos, d, K=(tri ? 3 : 4), θfix)
    end

    # the heat bath in a fraction qbathp of the steps, drawn per step (SR_QUAD_BATH_P;
    # each sweep keeps the equilibrium, so any mixture does); no draw at qbathp = 1
    bathnow = opts.qbathp >= 1 || rand(rng) < opts.qbathp
    #
    # and only every qbathn-th step (SR_QUAD_BATH_N; the step number from the run)
    bathnow = bathnow && (opts.qbathn == 1 || mod(step, opts.qbathn) == 0)

    if opts.qmoves === :both
        kinds = bathnow ? [:visc, :bath] : [:visc]
    elseif opts.qmoves === :bath && !bathnow
        kinds = Symbol[]
    elseif tri
        kinds = [:visc]
    else
        kinds = [opts.qmoves]
    end
    flip && reverse!(kinds)
    nacc = Dict(:visc => 0, :bath => 0)
    hgv = zeros(4)
    grj = Dict(:visc => 0, :bath => 0)
    chv = zeros(8)
    nmoved = Dict(:visc => 0, :bath => 0)
    for kind in kinds
        u = SVector(rand(rng) * cl.cell_size[1], rand(rng) * cl.cell_size[2])
        cells = shifted_cells(particles, cl, u)
        g0 = GUARD_REJECTED[]
        na, g, ch, ns = quad_sweep!(e, m, Sc, V, quads, qidx, d, groups, cells, kind, dt,
                                    eos, rngs, rng; turn)
        nacc[kind] += na
        nmoved[kind] += ns
        if kind === :visc
            hgv .+= g
            chv .+= ch
        end
        grj[kind] += GUARD_REJECTED[] - g0
    end

    for (a, pa) in enumerate(particles)
        pa.m = m[a]
        pa.s = particle_entropy(e[a], m[a], V[a], eos; guess=vg(a))
    end

    # the acceptance per set (with turn, per set moved in the sweep)
    nqs = max(nq, 1)
    nv = turn === nothing ? nqs : max(nmoved[:visc], 1)
    nb = turn === nothing ? nqs : max(nmoved[:bath], 1)
    accv = :visc in kinds ? nacc[:visc] / nv : NaN
    accb = :bath in kinds ? nacc[:bath] / nb : NaN
    ener = (acc=NaN, guard=NaN, lq=(NaN, NaN), flux=NaN, dE=NaN, moved=NaN)
    return (stress=accv, resid=accb, gstress=grj[:visc] / nqs, gresid=grj[:bath] / nqs,
            lq_stress=(NaN, NaN), lq_resid=(NaN, NaN), chan_stress=chv,
            chan_resid=zeros(8), hg=copy(hgv), hg_stress=hgv, hg_resid=zeros(4), ener,
            quads=(nsets=nq, skipped=1 - nq / N, mcount=sum(cnt) / N))
end

# ── The deterministic counterparts (docs/four_particle.tex, sec:det) ─────────
# The gradient of β across the set, G[i, j] = ∂_j β_i = (1/V_q) Σ_c β_c,i A_c^j, the
# dissipation K_q = V_eff T [η tr(ℓYℓY) + ½ ζ θ²], Y = sym G − θ P, θ = ℓ:G/⟨Pℓ⟩, and the
# stress E_q = ∂K_q/∂G, so ∂K/∂β_c = E_q A_c / V_q (the form of the star step, viscous.jl).
function quad_stress(q::Quad{n}, c, β) where {n}
    G = sum(β[q.p[k]] * q.F[k]' for k in 1:n) / q.Vq
    ℓ = c.ℓ
    P = c.P
    θ = sum(ℓ .* G) / c.Pℓ
    Y = (G + G') / 2 - θ * P
    K = q.Veff * c.T * (c.η * tr(ℓ * Y * ℓ * Y) + 0.5 * c.ζ * θ^2)
    LYL = ℓ * Y * ℓ
    E = 2 * q.Veff * c.T * c.η * (LYL - (sum(P .* LYL) / c.Pℓ) * ℓ) +
        (q.Veff * c.T * c.ζ * θ / c.Pℓ) * ℓ
    return K, E
end

# The deterministic viscous step on the sets: Δm_c = −Δt ∂K/∂β_c, Δs_c = −β_c·Δm_c
# (as viscous_step_energy!), and with τ_b > 0 the filter after it.
#
# Returns (K, ΣΔs) of the viscous part.
function quad_viscous_step!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                            dt::Float64, eos::AbstractEOS; τb::Float64=0.0)
    N = length(particles)
    d = params.phys_dim
    particle_volumes!(particles, params, cl)
    update_thermodynamics!(particles, eos)
    V = [pa.V for pa in particles]
    e = [particle_energy(pa, eos) for pa in particles]
    m = [pa.m for pa in particles]
    β = [pa.v / pa.T for pa in particles]
    tri = setting("SR_QUAD_MOVES") === :tri
    tri && τb > 0 && error("SR_QUAD_TAUB > 0 needs the sets of four (no filter on triangles)")
    quads, _, _ = build_quads(particles, params, cl, V, quad_angle0(); tri, em=(e, m), eos)

    g = zeros(SVector{2,Float64}, N)
    K = 0.0
    nofluid = eta_by_s(eos) == 0.0 && zeta_by_s(eos) == 0.0
    for q in quads
        nofluid && break
        n = length(q.p)
        Et = sum(e[c] for c in q.p)
        mt = sum(m[c] for c in q.p)
        c = quad_coef(Et / n, mt / n, q.Vq / n, eos, d)
        c === nothing && continue
        Kq, E = quad_stress(q, c, β)
        K += Kq
        for k in 1:n
            g[q.p[k]] += E * q.F[k] / q.Vq
        end
    end

    ΣΔs = 0.0
    for a in 1:N
        Δm = -dt * g[a]
        Δs = -dot(β[a], Δm)
        particles[a].m += Δm
        particles[a].s += Δs
        ΣΔs += Δs
    end

    τb > 0 && quad_filter!(particles, quads, dt / τb, eos)
    return K, ΣΔs
end

# The filter: δy_c = −(Δt/τ_b) a_c u on each set of the step, in sequence; the new labels
# from the new (E, m) exactly (particle_inverse), as energy_residual_step!.
#
# rate = Δt/τ_b ≤ 1 (1 sets u to zero on each set in turn).
function quad_filter!(particles, quads, rate, eos)
    rate <= 1 || error("quad filter: Δt/τ_b = $rate > 1")
    update_thermodynamics!(particles, eos)
    N = length(particles)
    e = [particle_energy(pa, eos) for pa in particles]
    m = [pa.m for pa in particles]
    V = [pa.V for pa in particles]
    for q in quads
        u = zero(SVector{3,Float64})
        for k in 1:4
            c = q.p[k]
            u += (q.a[k] / V[c]) * SVector(e[c], m[c][1], m[c][2])
        end
        u = u / q.A
        for k in 1:4
            c = q.p[k]
            e[c] -= rate * q.a[k] * u[1]
            m[c] -= rate * q.a[k] * SVector(u[2], u[3])
        end
    end
    for a in 1:N
        pa = particles[a]
        pa.m = m[a]
        pa.s = particle_inverse(e[a], m[a], V[a], eos)[1]
    end
end

# The GENERIC step with the sets (generic_step!, SR_DISSIPATION=quads): Strang splitting
# D(Δt/2) · H(Δt) · D(Δt/2), D the viscous step on the sets and, with SR_QUAD_TAUB > 0, the
# filter after it, τ_b = SR_QUAD_TAUB · Δt (each half step relaxes u by (Δt/2)/τ_b).
function quad_generic_step!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                            dt::Float64, eos::AbstractEOS, dotm::Vector{SVector{2,Float64}})
    τb = setting("SR_QUAD_TAUB") * dt
    quad_viscous_step!(particles, params, cl, dt / 2, eos; τb)
    leapfrog_step!(particles, params, cl, dt, eos, dotm)
    quad_viscous_step!(particles, params, cl, dt / 2, eos; τb)
end

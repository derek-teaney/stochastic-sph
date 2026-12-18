# The short star (docs/short_star.tex; SR_DISSIPATION=sstar).
#
# Every particle is the anchor of a small star: itself and every particle within the lab
# distance R_s (SR_SSTAR_R, in units of a), with smooth weights and no selection.  The star
# makes two moves at its anchor's turn:
#   the stress move: the stress draw of the stars, with the state of the star (the plain
#   totals of its members) in place of the anchor's; a plain Metropolis vote;
#   the redraw: the members' (E, m) less their linear fit, drawn afresh from the thermal
#   covariance; 3n − 9 numbers (n the members), the nine moments of the fit unchanged.
#
# Both moves conserve the totals of the star, so its state is the same before and after a
# move: no Hastings factor, and no floor on ζ_eff.

# ── The geometry of a star (positions and volumes only) ──────────────────────
struct ShortStar
    p::Vector{Int}                   # the members, the anchor first
    r::Vector{SVector{2,Float64}}    # r_ac = x_c − x_a (minimum image); r[1] = 0
    w::Vector{Float64}               # w_ab of the neighbours (w[1] = 0); tr 𝓜_a = 2
    A::Vector{SVector{2,Float64}}    # faces A_ab = V_a w_ab 𝓜_a⁻¹ r_ab (A[1] = 0)
    Gi::Union{Nothing,SMatrix{3,3,Float64,9}}   # G⁻¹, G = Σ_c V_c g_c g_cᵀ; nothing: no redraw
end

# The settings of the short star, read once.
function sstar_opts(params::SimParams)
    Rs = setting("SR_SSTAR_R") * params.a
    Rs < 2params.h || error("SR_SSTAR_R: R_s = $(Rs / params.a) a must be below 2h")
    nrd = setting("SR_SSTAR_NRD")
    nrd >= 1 || error("SR_SSTAR_NRD = $nrd: at least 1")
    return (Rs=Rs, weight=setting("SR_SSTAR_WEIGHT"), moves=setting("SR_SSTAR_MOVES"),
            redraw=setting("SR_SSTAR_REDRAW"), nrd=nrd)
end

# The weight of a bond at the lab distance r (without the volume V_b):
#   kernel: the bond weight of the stars, −W′(r)/r, of the kernel with support R_s;
#   flat:   (1 − r²/R_s²)².
function sstar_psi(r, Rs, weight, params::SimParams)
    if weight === :kernel
        hs = Rs / 2
        return -kernel_gradW(SVector(r, 0.0), r, hs, params.kernel)[1] / r
    end
    x = 1 - r^2 / Rs^2
    return x^2
end

# G⁻¹ of the linear fit over the members, or nothing for fewer than four members or a
# singular G (the redraw is then skipped).
function sstar_Gi(r, V, p)
    length(p) < 4 && return nothing
    G = zero(SMatrix{3,3,Float64})
    for k in eachindex(p)
        g = SVector(1.0, r[k][1], r[k][2])
        G += V[p[k]] * (g * g')
    end
    cond(Matrix(G)) < 1e10 || return nothing
    return inv(G)
end

# The stars of all anchors, from the positions and the volumes V.
function build_sstars(particles::Vector{Particle}, params::SimParams, cl::CellList2D, V)
    N = length(particles)
    so = sstar_opts(params)
    L = params.L
    nl = neighbor_list!(cl, particles, params.h)
    stars = Vector{ShortStar}(undef, N)
    threaded_chunks(N) do range
        for a in range
            xa = particles[a].x
            p = [a]
            r = [zero(SVector{2,Float64})]
            w = [0.0]
            for b in neighbors(nl, a)
                b == a && continue
                rab = minimum_image(particles[b].x - xa, L)
                rr = norm(rab)
                rr < so.Rs || continue
                ψ = sstar_psi(rr, so.Rs, so.weight, params)
                ψ > 0 || continue
                push!(p, b)
                push!(r, rab)
                push!(w, V[b] * ψ)
            end

            # normalize tr 𝓜_a = 2, then the faces A_ab = V_a w_ab 𝓜_a⁻¹ r_ab
            tr2 = sum(w[k] * dot(r[k], r[k]) for k in eachindex(p))
            A = fill(zero(SVector{2,Float64}), length(p))
            if length(p) >= 3 && tr2 > 0
                w ./= tr2 / 2
                Mm = sum(w[k] * (r[k] * r[k]') for k in eachindex(p))
                if cond(Matrix(Mm)) < 1e10
                    Mi = inv(Mm)
                    for k in 2:length(p)
                        A[k] = V[a] * w[k] * (Mi * r[k])
                    end
                end
            end
            stars[a] = ShortStar(p, r, w, A, sstar_Gi(r, V, p))
        end
    end
    return stars
end

# ── The state of a star ──────────────────────────────────────────────────────
# The coefficients of the uniform fluid with the plain totals of the members (quad_coef at
# the mean member), and with bath = true the thermal covariance χ (quad_chi).
function sstar_state(st::ShortStar, e, m, V, eos, d; bath::Bool)
    n = length(st.p)
    Et = sum(e[c] for c in st.p)
    mt = sum(m[c] for c in st.p)
    Vt = sum(V[c] for c in st.p)
    c = quad_coef(Et / n, mt / n, Vt / n, eos, d)
    c === nothing && return nothing
    χ = bath ? quad_chi(Et / n, mt / n, Vt / n, c.T, eos) : nothing
    bath && χ === nothing && return nothing
    return (coef=c, χ=χ)
end

# ── The vote ─────────────────────────────────────────────────────────────────
# The members' new states, accepted with min(1, exp(ΔS + extra)), all or nothing.  A state
# no fluid can have is rejected (counted by the guard).  Snew is scratch of length n.
function sstar_vote!(e, m, Sc, V, st::ShortStar, enew, mnew, extra, eos, rng, Snew)
    ΔS = extra
    for k in eachindex(st.p)
        c = st.p[k]
        Snew[k] = vote_entropy(enew[k], mnew[k], V[c], eos; guess=vg(c))
        if !isfinite(Snew[k])
            Threads.atomic_add!(GUARD_REJECTED, 1)
            return false
        end
        ΔS += Snew[k] - Sc[c]
    end
    lp = min(0.0, ΔS)
    (lp >= 0 || log(rand(rng)) < lp) || return false
    for k in eachindex(st.p)
        c = st.p[k]
        e[c] = enew[k]
        m[c] = mnew[k]
        Sc[c] = Snew[k]
    end
    return true
end

# ── The moves ────────────────────────────────────────────────────────────────
# The stress move: ξ = √(2Δt T_rel,S / V_a) Σ_k z_k B_k, the neighbour b gets ξ A_ab and the
# anchor gives up their sum; the energies are unchanged.
#
# Returns (accepted, the change of the Helfand moment as (xx, xy, yx, yy), the change
# proposed).
function sstar_stress_move!(e, m, Sc, V, st::ShortStar, qs, dt, eos, rng, buf)
    c = qs.coef
    a = st.p[1]
    amp = sqrt(2dt * c.T / V[a])
    ξ = amp * (randn(rng) * c.B[1] + randn(rng) * c.B[2] + randn(rng) * c.B[3])
    n = length(st.p)
    enew = resize!(buf.e, n)
    mnew = resize!(buf.m, n)
    gp = zero(SVector{4,Float64})
    give = zero(SVector{2,Float64})
    for k in 2:n
        b = st.p[k]
        δ = ξ * st.A[k]
        enew[k] = e[b]
        mnew[k] = m[b] + δ
        give += δ
        r = st.r[k]
        gp += SVector(r[1] * δ[1], r[1] * δ[2], r[2] * δ[1], r[2] * δ[2])
    end
    enew[1] = e[a]
    mnew[1] = m[a] - give
    ok = sstar_vote!(e, m, Sc, V, st, enew, mnew, 0.0, eos, rng, resize!(buf.S, n))
    return ok, ok ? gp : zero(SVector{4,Float64}), gp
end

# The fit of the members' u_c = (E_c, m_c) by V_c Θ G⁻¹ g_c, g_c = (1, r_ac): Θ = Σ_c u_c g_cᵀ.
function sstar_theta(st::ShortStar, u)
    Θ = zero(SMatrix{3,3,Float64})
    for k in eachindex(st.p)
        g = SVector(1.0, st.r[k][1], st.r[k][2])
        Θ += u[k] * g'
    end
    return Θ
end

# The redraw: the residual ρ_c = u_c − V_c Θ G⁻¹ g_c replaced by ρ′_c, the residual of
# z_c ~ N(0, V_c χ); the weight of the Gaussian in the vote,
#   ½ Σ_c (ρ′_c·χ⁻¹ρ′_c − ρ_c·χ⁻¹ρ_c) / V_c.
function sstar_redraw_move!(e, m, Sc, V, st::ShortStar, qs, eos, rng, buf)
    Gi = st.Gi
    n = length(st.p)
    χ = qs.χ
    u = resize!(buf.u, n)
    z = resize!(buf.z, n)
    for k in 1:n
        c = st.p[k]
        u[k] = SVector(e[c], m[c][1], m[c][2])
        z[k] = sqrt(V[c]) * (χ.L * SVector(randn(rng), randn(rng), randn(rng)))
    end
    ΘGi = sstar_theta(st, u) * Gi
    ZGi = sstar_theta(st, z) * Gi

    enew = resize!(buf.e, n)
    mnew = resize!(buf.m, n)
    extra = 0.0
    for k in 1:n
        c = st.p[k]
        g = SVector(1.0, st.r[k][1], st.r[k][2])
        fit = V[c] * (ΘGi * g)
        ρ = u[k] - fit
        ρ′ = z[k] - V[c] * (ZGi * g)
        unew = fit + ρ′
        enew[k] = unew[1]
        mnew[k] = SVector(unew[2], unew[3])
        extra += 0.5 * (dot(ρ′, χ.Ci * ρ′) - dot(ρ, χ.Ci * ρ)) / V[c]
    end
    return sstar_vote!(e, m, Sc, V, st, enew, mnew, extra, eos, rng, resize!(buf.S, n))
end

# The redraw on four members of the star drawn at random (SR_SSTAR_REDRAW=quads): the same
# move on the sub-star of the four, with the χ of the star.  The four conserve their totals and
# first moments, so the star's state, and χ, are unchanged.  Returns nothing for a four whose
# G is singular (no move), else whether it was accepted.
function sstar_quad_redraw!(e, m, Sc, V, st::ShortStar, qs, eos, rng, buf)
    n = length(st.p)
    k4 = randperm(rng, n)[1:4]
    p4 = st.p[k4]
    r4 = st.r[k4]
    Gi = sstar_Gi(r4, V, p4)
    Gi === nothing && return nothing
    sub = ShortStar(p4, r4, st.w[k4], st.A[k4], Gi)
    return sstar_redraw_move!(e, m, Sc, V, sub, qs, eos, rng, buf)
end

# ── The sweep ────────────────────────────────────────────────────────────────
# One checkerboard sweep: each anchor at its turn forms the state of its star from the
# present (e, m), makes the stress move and then the redraw with the same state.  Stars of
# one colour share no particle (anchors ≥ 4h apart, R_s < 2h).
#
# Returns the accepted stress moves, the accepted redraws, the redraws attempted, the change of
# the Helfand moment and the channel counters of the stress move (visc_chan).
function sstar_sweep!(e, m, Sc, V, stars, d, groups, cells, so, dt, eos, rngs, rng)
    moves = so.moves
    nst = Threads.Atomic{Int}(0)
    nrd = Threads.Atomic{Int}(0)
    ntry = Threads.Atomic{Int}(0)
    hg = zeros(4)
    ch = zeros(8)
    hlock = ReentrantLock()
    dostress = moves in (:both, :stress)
    doredraw = moves in (:both, :redraw)
    for g in shuffle(rng, collect(eachindex(groups)))
        cg = groups[g]
        order = [shuffle(rng, cells[ix, iy]) for (ix, iy) in cg]
        Threads.@threads for ci in eachindex(cg)
            buf = (e=Float64[], m=SVector{2,Float64}[], S=Float64[],
                   u=SVector{3,Float64}[], z=SVector{3,Float64}[])
            gt = zero(SVector{4,Float64})
            ct = zero(SVector{8,Float64})
            for a in order[ci]
                st = stars[a]
                length(st.p) < 3 && continue
                redraw = doredraw && (so.redraw === :quads ? length(st.p) >= 4 :
                                      st.Gi !== nothing)
                qs = sstar_state(st, e, m, V, eos, d; bath=redraw)
                qs === nothing && continue
                if dostress
                    ok, dg, gp = sstar_stress_move!(e, m, Sc, V, st, qs, dt, eos, rngs[a], buf)
                    ok && Threads.atomic_add!(nst, 1)
                    gt += dg
                    ct += visc_chan(gp, ok)
                end
                redraw || continue
                for _ in 1:so.nrd
                    if so.redraw === :quads
                        ok = sstar_quad_redraw!(e, m, Sc, V, st, qs, eos, rngs[a], buf)
                        ok === nothing && continue
                    else
                        ok = sstar_redraw_move!(e, m, Sc, V, st, qs, eos, rngs[a], buf)
                    end
                    Threads.atomic_add!(ntry, 1)
                    ok && Threads.atomic_add!(nrd, 1)
                end
            end
            lock(hlock) do
                hg .+= gt
                ch .+= ct
            end
        end
    end
    return nst[], nrd[], ntry[], hg, ch
end

# The stochastic step with the short star: one sweep, each anchor once (stress move, then the
# redraw).  Returns the fields of stochastic_step!: stress the acceptance of the stress move
# per anchor, resid that of the redraw per redraw attempted.
function sstar_stochastic_step!(particles::Vector{Particle}, params::SimParams,
                                cl::CellList2D, dt::Float64, eos::AbstractEOS;
                                rng::AbstractRNG, rngs::Vector{Xoshiro},
                                groups=color_groups(cl))
    check_stochastic_dims(params)
    N = length(particles)
    d = params.phys_dim
    so = sstar_opts(params)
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

    stars = build_sstars(particles, params, cl, V)
    u = SVector(rand(rng) * cl.cell_size[1], rand(rng) * cl.cell_size[2])
    cells = shifted_cells(particles, cl, u)
    g0 = GUARD_REJECTED[]
    nst, nrd, ntry, hg, ch = sstar_sweep!(e, m, Sc, V, stars, d, groups, cells, so, dt, eos,
                                         rngs, rng)
    grj = GUARD_REJECTED[] - g0

    for (a, pa) in enumerate(particles)
        pa.m = m[a]
        pa.s = particle_entropy(e[a], m[a], V[a], eos; guess=vg(a))
    end

    nmem = sum(length(st.p) for st in stars) / N
    accs = so.moves === :redraw ? NaN : nst / N
    accr = ntry > 0 ? nrd / ntry : NaN
    ener = (acc=NaN, guard=NaN, lq=(NaN, NaN), flux=NaN, dE=NaN, moved=NaN)
    return (stress=accs, resid=accr, gstress=grj / N, gresid=0.0, lq_stress=(NaN, NaN),
            lq_resid=(NaN, NaN), chan_stress=ch, chan_resid=zeros(8), hg=copy(hg),
            hg_stress=hg, hg_resid=zeros(4), ener,
            sstar=(members=nmem, redraw_per_anchor=ntry / N, redraw_acc_per_anchor=nrd / N))
end

# ── The deterministic step ───────────────────────────────────────────────────
# The mean of the stress move from the state at the start of the step: for each anchor the
# fitted gradient G = (1/V_a) Σ_b (β_b − β_a) A_abᵀ, the dissipation
# K_a = V_a T [η tr(ℓYℓY) + ½ ζ θ²] at the state of the star, and its stress E_a; then
# Δm_c = −Δt ∂K/∂β_c, Δs_c = −β_c·Δm_c (as quad_viscous_step!).  With τ_b > 0 the filter
# after it, the mean of the redraw.
#
# Returns (K, ΣΔs).
function sstar_viscous_step!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                             dt::Float64, eos::AbstractEOS; τb::Float64=0.0)
    N = length(particles)
    d = params.phys_dim
    particle_volumes!(particles, params, cl)
    update_thermodynamics!(particles, eos)
    V = [pa.V for pa in particles]
    e = [particle_energy(pa, eos) for pa in particles]
    m = [pa.m for pa in particles]
    β = [pa.v / pa.T for pa in particles]
    stars = build_sstars(particles, params, cl, V)

    g = zeros(SVector{2,Float64}, N)
    K = 0.0
    nofluid = eta_by_s(eos) == 0.0 && zeta_by_s(eos) == 0.0
    for st in stars
        nofluid && break
        length(st.p) < 3 && continue
        qs = sstar_state(st, e, m, V, eos, d; bath=false)
        qs === nothing && continue
        a = st.p[1]

        # the faces of the members: A_ab for the neighbours, −Σ_b A_ab for the anchor
        Fa = -sum(st.A)
        G = β[a] * Fa'
        for k in 2:length(st.p)
            G += β[st.p[k]] * st.A[k]'
        end
        G = G / V[a]

        c = qs.coef
        ℓ = c.ℓ
        θ = sum(ℓ .* G) / c.Pℓ
        Y = (G + G') / 2 - θ * c.P
        LYL = ℓ * Y * ℓ
        K += V[a] * c.T * (c.η * tr(ℓ * Y * ℓ * Y) + 0.5 * c.ζ * θ^2)
        E = 2 * V[a] * c.T * c.η * (LYL - (sum(c.P .* LYL) / c.Pℓ) * ℓ) +
            (V[a] * c.T * c.ζ * θ / c.Pℓ) * ℓ

        g[a] += E * Fa / V[a]
        for k in 2:length(st.p)
            g[st.p[k]] += E * st.A[k] / V[a]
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

    τb > 0 && sstar_filter!(particles, stars, dt / τb, eos)
    return K, ΣΔs
end

# The filter: on each star in turn, u_c → u_c − rate (u_c − fit_c), the mean of the redraw;
# the new labels from the new (E, m) exactly.  rate = Δt/τ_b ≤ 1.
function sstar_filter!(particles, stars, rate, eos)
    rate <= 1 || error("short-star filter: Δt/τ_b = $rate > 1")
    update_thermodynamics!(particles, eos)
    N = length(particles)
    e = [particle_energy(pa, eos) for pa in particles]
    m = [pa.m for pa in particles]
    V = [pa.V for pa in particles]
    u = SVector{3,Float64}[]
    for st in stars
        st.Gi === nothing && continue
        n = length(st.p)
        resize!(u, n)
        for k in 1:n
            c = st.p[k]
            u[k] = SVector(e[c], m[c][1], m[c][2])
        end
        ΘGi = sstar_theta(st, u) * st.Gi
        for k in 1:n
            c = st.p[k]
            gk = SVector(1.0, st.r[k][1], st.r[k][2])
            ρ = u[k] - V[c] * (ΘGi * gk)
            e[c] -= rate * ρ[1]
            m[c] -= rate * SVector(ρ[2], ρ[3])
        end
    end
    for a in 1:N
        pa = particles[a]
        pa.m = m[a]
        pa.s = particle_inverse(e[a], m[a], V[a], eos)[1]
    end
end

# The GENERIC step with the short star: D(Δt/2) · H(Δt) · D(Δt/2), with the filter at
# τ_b = SR_SSTAR_TAUB · Δt (0: off).
function sstar_generic_step!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                             dt::Float64, eos::AbstractEOS, dotm::Vector{SVector{2,Float64}})
    τb = setting("SR_SSTAR_TAUB") * dt
    sstar_viscous_step!(particles, params, cl, dt / 2, eos; τb)
    leapfrog_step!(particles, params, cl, dt, eos, dotm)
    sstar_viscous_step!(particles, params, cl, dt / 2, eos; τb)
end

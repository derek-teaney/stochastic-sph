# start.jl — the start of a run (docs/focus_plan.tex Q9; docs/module_plan.tex, "The starts
# in src/start.jl"): the target state, the equilibrium draw of the particle energies and
# momenta (docs/eqstart.tex), and the three starts, cold and hot (demonstrations) and hmc
# (production), chosen by start_run!, the only place that reads the start type.
#
# Other starts: tag pre-prune.

# ── Equilibrium initial state ────────────────────────────────────────────────

# The state a run is at (docs/focus_plan.tex, Q9), from the equation of state alone:
# the rest-frame entropy density s_rel,0, moving at speed v along x.
#
# Every part of the start reads it: the set-up (S, M0), the draw and hybrid Monte Carlo
# (the multipliers β⁰ = γ/T_rel,0, β = γv/T_rel,0), the normalization of KE and the record.
function target_state(srel0::Float64, v::Float64, eos::AbstractEOS)
    γ = 1 / sqrt(1 - v^2)
    e0 = e_of_srel(eos, srel0)
    Trel0 = trel_of_srel(eos, srel0)
    w0 = e0 + pressure(eos, e0)
    β0 = γ / Trel0
    β = SVector(γ * v / Trel0, 0.0)
    return (srel0=srel0, Trel0=Trel0, v=v, γ=γ, e0=e0, w0=w0, S=γ * srel0,
            M0=SVector(w0 * γ^2 * v, 0.0),
            β0=β0, β=β)
end

# ── Equilibrium start with energy fluctuations (docs/eqstart.tex) ────────────
# At fixed positions and particle volumes V_a, the entropy Σ_a S_a(e_a, m_a) is
# maximized at fixed totals E = Σ e_a, M = Σ m_a by a common β^μ:
#     ∂S_a/∂e_a = β⁰ = 1/T,   ∂S_a/∂m_a = −β = −v/T     (T = T_rel/γ, the bare temperature).
#
# Each particle is then distributed as  p_a(e, m) ∝ exp[S_a(e, m) − β⁰ e + β·m]; the
# draws are made exact in E and M afterwards.

# Hessian of S_a(e, m) in (e, m_x, m_y) by central differences with step δ.
function entropy_hessian(e, m, V, eos, δ)
    f(x) = particle_entropy(e + x[1], m + SVector(x[2], x[3]), V, eos)
    H = zeros(3, 3)
    u(i) = SVector{3,Float64}(i == 1, i == 2, i == 3) * δ
    for i in 1:3, j in i:3
        if i == j
            Hij = (f(u(i)) - 2f(zero(SVector{3,Float64})) + f(-u(i))) / δ^2
        else
            Hij = (f(u(i) + u(j)) - f(u(i) - u(j)) - f(-u(i) + u(j)) +
                   f(-u(i) - u(j))) / (4δ^2)
        end
        H[i, j] = H[j, i] = Hij
    end
    return H
end

# One exact draw (δe, δm) around the most probable state (ē, m̄) of a particle of volume V:
# an independence Metropolis chain of nmh steps whose proposal is the Gaussian with the
# covariance widen·C, C = (−∂²S_a)⁻¹.
#
# Widened so that its tails cover the skewed target (exact as nmh → ∞).
#
# L = cholesky(C).L, Hn = −∂²S_a.  Returns (x, accepted moves).
function draw_particle(ē, m̄, V, β0, β, eos, L, Hn, rng; nmh=30, widen=2.0)
    logp(x) = vote_entropy(ē + x[1], m̄ + SVector(x[2], x[3]), V, eos) - β0 * x[1] +
              dot(β, SVector(x[2], x[3]))
    logq(x) = -0.5 * dot(x, Hn * x) / widen
    Lw = sqrt(widen) * L

    x = Lw * SVector(randn(rng), randn(rng), randn(rng))
    wx = logp(x) - logq(x)
    nacc = 0

    # A start beyond the light cone (|v| ≥ 1: weight 0) is drawn again: at low s_a in a fast
    # flow the widened Gaussian reaches it often enough that all nmh proposals can miss.
    #
    # No extra draws when the first start is physical (bit-identical otherwise).
    tries = 0
    while !isfinite(wx) && tries < 10_000
        x = Lw * SVector(randn(rng), randn(rng), randn(rng))
        wx = logp(x) - logq(x)
        tries += 1
    end

    for _ in 1:nmh
        y = Lw * SVector(randn(rng), randn(rng), randn(rng))
        wy = logp(y) - logq(y)
        if log(rand(rng)) < wy - wx
            x, wx = y, wy
            nacc += 1
        end
    end
    return x, nacc
end

# Most probable state of a particle at given multipliers: T = 1/β⁰ (bare), v = β/β⁰.
#
# Returns the energy and momentum densities (ε, M) of that state.
function state_from_beta(β0, β::SVector{2,Float64}, eos::AbstractEOS)
    T = 1 / β0
    v = β / β0
    γ = 1 / sqrt(1 - dot(v, v))
    Tr = γ * T

    lo, hi = 0.0, 1.0
    while Trel(eos, hi) < Tr
        hi *= 2
    end
    for _ in 1:200                                          # T_rel(e) is monotonic
        mid = (lo + hi) / 2
        if Trel(eos, mid) < Tr
            lo = mid
        else
            hi = mid
        end
        hi - lo <= 1e-15 * hi && break
    end

    e = (lo + hi) / 2
    w = e + pressure(eos, e)
    return (ε=w * γ^2 - pressure(eos, e), M=w * γ^2 * v)
end

# Exact single-particle averages at (β⁰, β) for volume V by quadrature of
# exp[S_a(e, m) − β⁰ e + β·m] on a grid around the most probable state (skewed range in e).
#
# Returns the most probable (ē, m̄), the mean ⟨(e, m)⟩, the covariance, and the Gaussian
# pieces (L, Hn) for the sampler.
#
# The weight is that of the votes (the Liouville measure) unless another is given.
function particle_moments(V, β0, β::SVector{2,Float64}, eos::AbstractEOS; nq::Int=41,
                          weight::F=vote_entropy) where {F}
    st = state_from_beta(β0, β, eos)
    ē = V * st.ε
    m̄ = V * st.M

    H = entropy_hessian(ē, m̄, V, eos, 0.02 * sqrt(ē / β0))
    Hn = SMatrix{3,3,Float64}(-H)
    C = inv(Matrix(Hn))
    L = SMatrix{3,3,Float64}(cholesky(Symmetric(C)).L)

    sd = sqrt.(diag(C))
    x1 = range(-6sd[1], 10sd[1]; length=nq)
    x2 = range(-9sd[2], 9sd[2]; length=nq)
    x3 = range(-9sd[3], 9sd[3]; length=nq)
    lw = [weight(ē + a, m̄ + SVector(b, c), V, eos) - β0 * a + β[1] * b + β[2] * c
          for a in x1, b in x2, c in x3]

    w = exp.(lw .- maximum(filter(isfinite, lw)))
    w[.!isfinite.(w)] .= 0
    Z = sum(w)
    X = [SVector(a, b, c) for a in x1, b in x2, c in x3]
    μ = sum(w .* X) / Z
    Cq = sum(w .* [(x - μ) * (x - μ)' for x in X]) / Z
    return (ē=ē, m̄=m̄, mean=SVector(ē + μ[1], m̄[1] + μ[2], m̄[2] + μ[3]),
            cov=SMatrix{3,3,Float64}(Cq), L=L, Hn=Hn)
end

# Single-particle moments for every volume in V, as a function V_a -> moments.
#
# Particles of equal volume share them (a lattice: one quadrature).
#
# When there are many distinct volumes (jittered or random positions), the quadrature is
# done at nnode volumes spanning [min V, max V] and, per particle:
#   ē = V ε̄, m̄ = V M̄ (extensive, exact);
#   the offsets ⟨x⟩ − x̄ and Cov(x), which are smooth in V (≈ const and ∝ V), are
#   interpolated linearly;
#   the sampler's Gaussian is rescaled from the nearest node (Hn ∝ 1/V, L ∝ √V).
#
# The draws stay exact (the Metropolis target is the particle's own S_a); the interpolation
# only enters the averages used for β.
function moments_table(V::Vector{Float64}, β0, β::SVector{2,Float64}, eos::AbstractEOS;
                       nq::Int=41, nnode::Int=9, maxgroups::Int=32)
    vs = unique(V)
    if length(vs) <= maxgroups
        d = Dict(v => particle_moments(v, β0, β, eos; nq) for v in vs)
        return v -> d[v]
    end

    st = state_from_beta(β0, β, eos)
    nodes = collect(range(minimum(V), maximum(V); length=nnode))
    P = [particle_moments(v, β0, β, eos; nq) for v in nodes]
    off = [p.mean - SVector(p.ē, p.m̄[1], p.m̄[2]) for p in P]
    return function (v)
        j = clamp(searchsortedlast(nodes, v), 1, nnode - 1)
        f = (v - nodes[j]) / (nodes[j+1] - nodes[j])
        n = f < 0.5 ? j : j + 1
        r = v / nodes[n]
        ē = v * st.ε
        m̄ = v * st.M
        mean_v = SVector(ē, m̄[1], m̄[2]) + (1 - f) * off[j] + f * off[j+1]
        cov_v = (1 - f) * P[j].cov + f * P[j+1].cov
        return (ē=ē, m̄=m̄, mean=mean_v, cov=cov_v, L=sqrt(r) * P[n].L, Hn=P[n].Hn / r)
    end
end

# Draw (e_a, m_a) for all particles at the multipliers (β⁰, β) (moments mom(V_a) from
# moments_table): independent draws from the canonical ensemble, so the totals fluctuate
# about their averages (E, M).
#
# With exact_totals = true the difference between the drawn totals and (E, M) is then
# removed uniformly, i.e. in proportion to the volumes (an equal share per particle on an
# equal-volume lattice), so that a run starts at exactly the target energy and momentum.
function draw_configuration(V::Vector{Float64}, β0, β, mom, eos, rng; nmh::Int=30,
                            exact_totals::Bool=false, E=nothing, M=nothing)
    N = length(V)
    X = Vector{SVector{3,Float64}}(undef, N)
    nacc = 0
    for a in 1:N
        p = mom(V[a])
        x, na = draw_particle(p.ē, p.m̄, V[a], β0, β, eos, p.L, p.Hn, rng; nmh)
        X[a] = SVector(p.ē + x[1], p.m̄[1] + x[2], p.m̄[2] + x[3])
        nacc += na
    end

    if exact_totals
        # The shift to the exact totals can push a particle across the light cone (low s_a
        # in a fast flow): such particles are drawn again and the shift is redone.
        #
        # When none is pushed this is the plain shift (bit-identical).
        X0 = copy(X)
        Vtot = sum(V)
        for attempt in 1:1000
            d = sum(X0) - SVector(E, M[1], M[2])
            X .= [X0[a] - (V[a] / Vtot) * d for a in 1:N]

            physical(a) = isfinite(particle_entropy(X[a][1], SVector(X[a][2], X[a][3]),
                                                    V[a], eos))
            bad = [a for a in 1:N if !physical(a)]
            isempty(bad) && break
            if attempt == 1000
                error("draw_configuration: cannot reach the exact totals with physical states")
            end

            for a in bad
                p = mom(V[a])
                x, na = draw_particle(p.ē, p.m̄, V[a], β0, β, eos, p.L, p.Hn, rng; nmh)
                X0[a] = SVector(p.ē + x[1], p.m̄[1] + x[2], p.m̄[2] + x[3])
                nacc += na
            end
        end
    end
    return X, nacc / (N * nmh)
end

# Equilibrium draw: the particle energies and momenta at the multipliers β⁰, β (required;
# those of target_state(...)), from the stream rng, keeping the positions and the volumes
# V_a.
#
# Sets m_a and s_a = S_a(e_a, m_a), then re-smooths.
#
# exact_totals = true shifts the draw to the totals (E, M) exactly (draw_configuration;
# default: the totals of the current state).
function equilibrium_init!(particles::Vector{Particle}, params::SimParams, cl::CellList2D,
                           eos::AbstractEOS; β0::Real, β::AbstractVector, rng::AbstractRNG,
                           E=nothing, M=nothing, nmh::Int=30, exact_totals::Bool=false)
    update_state!(particles, params, cl, eos)
    V = [pa.V for pa in particles]
    Etot = E === nothing ? sum(particle_energy(pa, eos) for pa in particles) : Float64(E)
    Mtot = M === nothing ? sum(pa.m for pa in particles) : SVector{2,Float64}(M)

    # the draw weights a state by S_a − ln T_a (the Liouville measure, sph.jl)
    β0 = Float64(β0)
    β = SVector{2,Float64}(β)
    mom = moments_table(V, β0, β, eos)
    X, acc = draw_configuration(V, β0, β, mom, eos, rng; nmh, exact_totals, E=Etot, M=Mtot)

    e = [x[1] for x in X]
    for (a, pa) in enumerate(particles)
        pa.m = SVector(X[a][2], X[a][3])
        pa.s = particle_entropy(e[a], pa.m, V[a], eos)
        isfinite(pa.s) || error("equilibrium_init!: unphysical draw for particle $a")
    end
    update_state!(particles, params, cl, eos)
    return (β0=β0, β=β, T=1 / β0, v=β / β0, e=e, V=V, acc=acc, E=Etot, M=Mtot)
end

# The totals of the state as set up (the lattice, before any draw): the cold start's (E, P).
#
# The hot start is shifted to them (hot_start!, run.jl).
function cold_totals(particles, params, cl, eos)
    update_state!(particles, params, cl, eos)
    E = sum(particle_energy(pa, eos) for pa in particles)
    P = sum(pa.m for pa in particles)
    return (E=E, P=P)
end

# ── The start ────────────────────────────────────────────────────────────────
# SR_START (docs/focus_plan.tex Q9): three starts at the target state tgt (target_state,
# measure.jl), each with its own random stream of the realization's seed (rng.jl).
#
# Each returns the description of the start, for the run record.
#
# cold: the lattice as set up, no fluctuations; the run thermalizes.  For demonstrations.
function cold_start!(ps, params, cl, eos)
    update_state!(ps, params, cl, eos)
    return (type="cold",
            what="the state as set up (uniform, at rest), no fluctuations; the run thermalizes")
end

# hot: (e_a, m_a) drawn at the target's β^μ (stream :hot), then shifted so that the totals
# are the cold ones (E, P): cold and hot are on the same shell and must reach the same
# equilibrium.
#
# For demonstrations.
function hot_start!(ps, params, cl, eos, tgt, cold; rng)
    r = equilibrium_init!(ps, params, cl, eos; rng, exact_totals=true, β0=tgt.β0, β=tgt.β,
                          E=cold.E, M=cold.P)
    acc = r.acc isa AbstractArray ? sum(r.acc) / length(r.acc) : r.acc
    return (type="hot",
            what="equilibrium draw of (e_a, m_a) at the requested beta^mu, totals shifted to the cold ones exactly",
            T0=r.T, v0=collect(r.v), E_total=r.E, M_total=collect(r.M), exact_totals=true,
            nmh=30, mh_acceptance=acc)
end

# hmc: the draw at the target's β^μ (stream :hmc_draw), then hybrid Monte Carlo
# (hmc_equilibrate!, hmc.jl; stream :hmc_chain) with the settings
# hmc = (n, tau, dtfac, taujit); tau = 0 is the crossing time L/c_s.
#
# For production.
function hmc_start!(ps, params, cl, eos, tgt; seed, L, hmc, label="")
    equilibrium_init!(ps, params, cl, eos; rng=rng_stream(seed, :hmc_draw), β0=tgt.β0,
                      β=tgt.β)

    tg = HMCTarget(tgt.β0, tgt.β, params.vol, eos)
    dtH = hmc.dtfac * compute_dt(ps, params, eos; mode=:ideal)
    tauH = hmc.tau > 0 ? hmc.tau : L / sqrt(cs2(eos))
    nH = max(1, round(Int, tauH / dtH))

    th = time()
    acch = hmc_equilibrate!(ps, params, cl, eos, tg, rng_stream(seed, :hmc_chain);
                            nupdates=hmc.n, nsteps=nH, dt=dtH, taujit=hmc.taujit)
    @printf("%s: hybrid Monte Carlo, %d updates of %d steps (τ = %.3g), acceptance %.2f, %.0f s\n",
            label, hmc.n, nH, nH * dtH, acch, time() - th)
    return (type="hmc",
            what="equilibrium draw, then hybrid Monte Carlo at the requested beta^mu",
            hmc_updates=hmc.n, hmc_steps=nH, hmc_taujit=hmc.taujit, hmc_dt=dtH,
            hmc_tau=nH * dtH, hmc_acceptance=acch)
end

# The start a run asks for (cold: the lattice totals of setup_fluid; L and hmc: the hmc
# start only).
#
# The retired names eq and thermal stop with a message.
function start_run!(ps, params, cl, eos, tgt, cold, start::Symbol; seed, L=nothing,
                    hmc=nothing, label="")
    if start === :cold
        return cold_start!(ps, params, cl, eos)
    elseif start === :hot
        return hot_start!(ps, params, cl, eos, tgt, cold; rng=rng_stream(seed, :hot))
    elseif start === :hmc
        return hmc_start!(ps, params, cl, eos, tgt; seed, L, hmc, label)
    elseif start in (:eq, :thermal)
        error("SR_START=$start was removed on 2026-11-27 (docs/focus_plan.tex, Q9): use cold, hot or hmc " *
              "(hot is the former eq at the requested state; tag pre-prune)")
    else
        error("unknown start $start (use cold, hot or hmc)")
    end
end

# The streams a start uses, after those of every run (the record lists them: the seed of
# each).
function start_streams(start::Symbol)
    if start === :hot
        own = (:hot,)
    elseif start === :hmc
        own = (:hmc_draw, :hmc_chain)
    else
        own = ()
    end
    return (:particles, :sweeps, :lattice, own...)
end

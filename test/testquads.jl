# testquads.jl — the moves on sets of four (src/quads.jl; docs/four_particle.tex, stage F0),
# at the tree level, on a hexagonal lattice (perfect or jittered) whose (E_a, m_a) are drawn
# from the single-particle weight at the target state (hmc_heatbath!):
#   1. the identities of the pattern and the faces on random sets;
#   2. the sets of a step: their number, the anchors skipped, the counts m_c, the lever arms;
#   3. each move conserves what it should, on the actual moves (accepted ones), to roundoff;
#      the viscous move leaves u unchanged;
#   4. on one fixed set, the distribution of u under repeated heat-bath draws against that
#      under many small Metropolis steps on the same four;
#   5. the acceptance of the two moves at s_a ≈ 60 and 15.
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testquads.jl — the moves on sets of four (F0)")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

const NBIG = parse(Int, get(ENV, "QUADS_NBIG", "200000"))   # draws of item 4

# A lattice at entropy density sd (s_a = sd V), moving with momentum density Mx along x,
# with (E_a, m_a) drawn from the single-particle weight (40 Metropolis steps each).
# the temperature of the target of the last config (that of the lattice before the draw)
const CONFIG_T = Ref(NaN)

function config(sd, Mx; jitter=0.0, seed=1, ηs=0.125)
    eos = conformal_eos(2; η_by_s=ηs)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> sd, (x, y) -> SVector(Mx, 0.0);
                                   L=45.0, lattice=:hex, phys_dim=2, jitter, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    T = ps[1].T
    CONFIG_T[] = T
    β = ps[1].v / T
    tg = S.HMCTarget(1 / T, β, params.vol, eos)
    S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(seed); nmh=40)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return params, ps, cl, eos
end

function arrays(ps, eos)
    V = [pa.V for pa in ps]
    e = [S.particle_energy(pa, eos) for pa in ps]
    m = [pa.m for pa in ps]
    Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in eachindex(ps)]
    return V, e, m, Sc
end

# the quantities of a set: E, m, Σ r E, Σ r ⊗ m (2×2), u
function setsums(q, e, m, V)
    E = sum(e[c] for c in q.p)
    M = sum(m[c] for c in q.p)
    D = sum(q.r[k] * e[q.p[k]] for k in 1:4)
    R = sum(q.r[k] * m[q.p[k]]' for k in 1:4)
    u = sum((q.a[k] / V[q.p[k]]) * SVector(e[q.p[k]], m[q.p[k]][1], m[q.p[k]][2])
            for k in 1:4) / q.A
    return (; E, M, D, R, u)
end

# ── 1. the pattern and the faces on random sets ──────────────────────────────
println("\n── 1. the pattern and the faces ──")
let rng = Xoshiro(3), worst = zeros(4), n = 0
    while n < 1000
        r = ntuple(_ -> SVector(randn(rng), randn(rng)), 4)
        V = 1 .+ rand(rng, 4)
        q = S.quad_geometry((1, 2, 3, 4), r, V)
        sc = maximum(norm.(r))
        worst[1] = max(worst[1], abs(sum(q.a)) / maximum(abs.(q.a)))
        worst[2] = max(worst[2], norm(sum(q.a[c] * r[c] for c in 1:4)) /
                                 (maximum(abs.(q.a)) * sc))
        worst[3] = max(worst[3], norm(sum(q.F)) / maximum(norm.(q.F)))
        rbar = sum(V[c] * r[c] for c in 1:4) / q.Vq
        DA = sum((r[c] - rbar) * q.F[c]' for c in 1:4)
        worst[4] = max(worst[4], norm(DA / q.Vq - I) )
        n += 1
    end
    check("Σ a_c = 0", worst[1] < 1e-12, @sprintf("worst %.1e", worst[1]))
    check("Σ a_c r_c = 0", worst[2] < 1e-12, @sprintf("worst %.1e", worst[2]))
    check("Σ A_c = 0", worst[3] < 1e-12, @sprintf("worst %.1e", worst[3]))
    check("Σ d_c ⊗ A_c = V_q 𝟙", worst[4] < 1e-10, @sprintf("worst %.1e", worst[4]))
end

# ── 2. the sets of a step ────────────────────────────────────────────────────
println("\n── 2. the sets ──")
for (jit, lab) in ((0.0, "perfect lattice"), (0.3, "jitter 0.3a"))
    params, ps, cl, eos = config(25.0, 0.0; jitter=jit, seed=5)
    V, e, m, Sc = arrays(ps, eos)
    N = params.N
    for θ in (10.0, 50.0, 90.0)
        quads, qidx, cnt = S.build_quads(ps, params, cl, V, deg2rad(θ))
        arms = [norm(q.r[k]) / params.a for q in quads for k in 2:4]
        @printf("  %s, θ0 = %2.0f°: %d sets of %d anchors (%.3f skipped); m_c mean %.2f, range %d-%d; lever arms/a %.3f-%.3f (mean %.3f); A V/a⁴ %.3g\n",
                lab, θ, length(quads), N, 1 - length(quads) / N, mean(cnt), minimum(cnt),
                maximum(cnt), minimum(arms), maximum(arms), mean(arms),
                mean(q.A * params.vol / params.a^4 for q in quads))
        sVeff = sum(q.Veff for q in quads)
        sV = sum(V[c] for c in 1:N if cnt[c] > 0)
        check("Σ_q V_eff = Σ_c V_c ($lab, $(Int(θ))°)", abs(sVeff - sV) < 1e-10 * sV,
              @sprintf("%.12g vs %.12g", sVeff, sV))
        if jit == 0
            check("perfect lattice: every anchor kept ($(Int(θ))°)", length(quads) == N,
                  "$(length(quads)) of $N")
        end
    end
end

# ── 3. conservation on the actual moves ──────────────────────────────────────
println("\n── 3. conservation ──")
for (Mx, lab) in ((0.0, "at rest"), (12.0, "moving"))
    params, ps, cl, eos = config(25.0, Mx; jitter=0.3, seed=7)
    V, e, m, Sc = arrays(ps, eos)
    quads, qidx, cnt = S.build_quads(ps, params, cl, V, deg2rad(10.0))
    d = params.phys_dim
    rng = Xoshiro(9)
    worst = zeros(8)
    nv = nb = 0
    @printf("  %s: |v| = %.3f\n", lab, norm(ps[1].v))
    for q in quads[1:min(end, 400)]
        qs = S.quad_state(q, e, m, V, eos, d)
        qs === nothing && continue
        Esc = abs(sum(e[c] for c in q.p))
        Msc = sum(abs(m[c][1]) + abs(m[c][2]) for c in q.p) + 1e-300
        b0 = setsums(q, e, m, V)
        e0 = [e[c] for c in q.p]
        ok, _ = S.quad_visc_move!(e, m, Sc, V, q, qs, 0.5, eos, rng)
        if ok
            nv += 1
            b1 = setsums(q, e, m, V)
            worst[1] = max(worst[1], maximum(abs.([e[c] for c in q.p] .- e0)) / Esc)
            worst[2] = max(worst[2], norm(b1.M - b0.M) / Msc)
            ΔR = b1.R - b0.R
            worst[3] = max(worst[3], abs(ΔR[1, 2] - ΔR[2, 1]) / (Msc * params.a))
            worst[4] = max(worst[4], norm(b1.u[2:3] - b0.u[2:3]) * q.A /
                                     (Msc / minimum(V[c] for c in q.p) * maximum(abs.(q.a))))
        end
        b0 = setsums(q, e, m, V)
        if S.quad_bath_move!(e, m, Sc, V, q, qs, eos, rng)
            nb += 1
            b1 = setsums(q, e, m, V)
            worst[5] = max(worst[5], abs(b1.E - b0.E) / Esc)
            worst[6] = max(worst[6], norm(b1.M - b0.M) / Msc)
            worst[7] = max(worst[7], norm(b1.D - b0.D) / (Esc * params.a))
            worst[8] = max(worst[8], norm(b1.R - b0.R) / (Msc * params.a))
        end
    end
    @printf("  %d viscous and %d heat-bath moves accepted\n", nv, nb)
    check("viscous: energies unchanged ($lab)", worst[1] == 0, @sprintf("%.1e", worst[1]))
    check("viscous: Σ m ($lab)", worst[2] < 1e-13, @sprintf("%.1e", worst[2]))
    check("viscous: no torque ($lab)", worst[3] < 1e-13, @sprintf("%.1e", worst[3]))
    check("viscous: u unchanged ($lab)", worst[4] < 1e-12, @sprintf("%.1e", worst[4]))
    check("bath: Σ E ($lab)", worst[5] < 1e-13, @sprintf("%.1e", worst[5]))
    check("bath: Σ m ($lab)", worst[6] < 1e-13, @sprintf("%.1e", worst[6]))
    check("bath: Σ r E ($lab)", worst[7] < 1e-13, @sprintf("%.1e", worst[7]))
    check("bath: Σ r ⊗ m ($lab)", worst[8] < 1e-13, @sprintf("%.1e", worst[8]))
end

# ── 4. the bath against small Metropolis steps on one set ────────────────────
println("\n── 4. the distribution of u on one set ──")
for (sd, Mx, lab) in ((25.0, 0.0, "s_a ≈ 60, at rest"), (6.25, 0.0, "s_a ≈ 15, at rest"),
                      (25.0, 12.0, "s_a ≈ 60, moving"))
    params, ps, cl, eos = config(sd, Mx; jitter=0.3, seed=11)
    V, e, m, Sc = arrays(ps, eos)
    quads, _, _ = S.build_quads(ps, params, cl, V, deg2rad(10.0))
    q = quads[1]
    qs = S.quad_state(q, e, m, V, eos, params.phys_dim)
    χ = qs.χ
    e0 = copy(e)
    m0 = copy(m)
    Sc0 = copy(Sc)
    rng = Xoshiro(13)

    # (a) heat-bath draws
    ub = Vector{SVector{3,Float64}}(undef, NBIG)
    nacc = 0
    for i in 1:NBIG
        nacc += S.quad_bath_move!(e, m, Sc, V, q, qs, eos, rng)
        ub[i] = setsums(q, e, m, V).u
    end
    accb = nacc / NBIG

    # (b) small Metropolis steps y_c → y_c + a_c ξ, ξ ~ N(0, ε² χ/A), min(1, e^{ΔS})
    copyto!(e, e0)
    copyto!(m, m0)
    copyto!(Sc, Sc0)
    ε = 0.3
    nsmall = 20 * NBIG
    um = Vector{SVector{3,Float64}}(undef, NBIG)
    nacc = 0
    j = 0
    for i in 1:nsmall
        ξ = ε * (χ.L * SVector(randn(rng), randn(rng), randn(rng))) / sqrt(q.A)
        enew = ntuple(k -> e[q.p[k]] + q.a[k] * ξ[1], 4)
        mnew = ntuple(k -> m[q.p[k]] + q.a[k] * SVector(ξ[2], ξ[3]), 4)
        nacc += S.quad_vote!(e, m, Sc, V, q, enew, mnew, 0.0, eos, rng)
        if i % 20 == 0
            j += 1
            um[j] = setsums(q, e, m, V).u
        end
    end
    accm = nacc / nsmall

    # the means and the covariances, with errors from 20 blocks
    function blockstats(x)
        nb = 20
        L = length(x) ÷ nb
        μs = [mean(x[(i - 1) * L + 1:i * L]) for i in 1:nb]
        cs = [cov(reduce(hcat, x[(i - 1) * L + 1:i * L])') for i in 1:nb]
        return mean(μs), std(μs) / sqrt(nb), mean(cs), std(cs) / sqrt(nb)
    end
    μb, sμb, cb, scb = blockstats(ub)
    μm, sμm, cm, scm = blockstats(um)
    sd0 = sqrt.(diag(Matrix(χ.L * χ.L')) / q.A)        # the Gaussian's widths
    @printf("  %s: bath acceptance %.3f, small steps %.3f\n", lab, accb, accm)
    zmax = 0.0
    for i in 1:3
        z = (μb[i] - μm[i]) / hypot(sμb[i], sμm[i])
        zmax = max(zmax, abs(z))
        @printf("    u_%d: mean/σ_G  bath %+.4f(%.4f)  small %+.4f(%.4f)  [%+.1fσ]\n", i,
                μb[i] / sd0[i], sμb[i] / sd0[i], μm[i] / sd0[i], sμm[i] / sd0[i], z)
    end
    for i in 1:3, k in i:3
        z = (cb[i, k] - cm[i, k]) / hypot(scb[i, k], scm[i, k])
        zmax = max(zmax, abs(z))
        @printf("    cov[%d,%d]/(σ_G σ_G)  bath %.4f(%.4f)  small %.4f(%.4f)  Gaussian %.4f  [%+.1fσ]\n",
                i, k, cb[i, k] / (sd0[i] * sd0[k]), scb[i, k] / (sd0[i] * sd0[k]),
                cm[i, k] / (sd0[i] * sd0[k]), scm[i, k] / (sd0[i] * sd0[k]),
                (χ.L * χ.L')[i, k] / q.A / (sd0[i] * sd0[k]), z)
    end
    check("u: bath = small steps ($lab)", zmax < 4, @sprintf("largest pull %.1fσ", zmax))
end

# ── 5. the acceptance of the two moves ───────────────────────────────────────
println("\n── 5. the acceptance ──")
for (sd, lab) in ((25.0, "s_a ≈ 60"), (6.25, "s_a ≈ 15"))
    params, ps, cl, eos = config(sd, 0.0; jitter=0.3, seed=17)
    N = params.N
    rngs = [Xoshiro(1000 + a) for a in 1:N]
    rng = Xoshiro(19)
    opts = StochOptions(; diss=:quads, qmoves=:both)
    dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    av = ab = 0.0
    nst = 10
    for n in 1:nst
        r = stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs, flip=isodd(n))
        av += r.stress / nst
        ab += r.resid / nst
    end
    sa = ps[1].s
    @printf("  %s (s_a = %.1f, ℓ/h = %.3g, Δt/h = %.3g): viscous %.3f, bath %.3f\n", lab,
            sum(pa.s for pa in ps) / N,
            0.125 / (Trel(eos, ps[1].e) * params.h), dt / params.h, av, ab)
    check("acceptances in (0, 1] ($lab)", 0 < av <= 1 && 0 < ab <= 1, "")
end

# ── 6. stationarity: both moves at fixed positions ───────────────────────────
# On the perfect lattice (equal volumes) the stationary state is the product of the
# single-particle weights at fixed totals: the spread of (E_a, m_a) over the particles is
# that of the weight (particle_moments), times (N−1)/N.
println("\n── 6. stationarity of the two moves ──")
const NST = parse(Int, get(ENV, "QUADS_NST", "300"))
for (sd, lab) in ((25.0, "s_a ≈ 60"), (6.25, "s_a ≈ 15"))
    params, ps, cl, eos = config(sd, 0.0; seed=23)
    N = params.N

    # the reference: the moves conserve the totals, so the stationary state is that of the
    # actual mean energy per particle (the draw leaves it off the target by ~1/√N); β0 by
    # the secant method from the target's
    Ebar = sum(S.particle_energy(pa, eos) for pa in ps) / N
    V1 = ps[1].V
    mean_E(β0) = S.particle_moments(V1, β0, SVector(0.0, 0.0), eos).mean[1]
    b0 = 1 / CONFIG_T[]
    b1 = b0 * 1.001
    for _ in 1:8
        f0 = mean_E(b0) - Ebar
        f1 = mean_E(b1) - Ebar
        b0, b1 = b1, b1 - f1 * (b1 - b0) / (f1 - f0)
        abs(b1 - b0) < 1e-10 * b1 && break
    end
    pm = S.particle_moments(V1, b1, SVector(0.0, 0.0), eos)
    @printf("  %s: T of the actual mean energy / target T %.5f\n", lab, CONFIG_T[] * b1)
    rngs = [Xoshiro(2000 + a) for a in 1:N]
    rng = Xoshiro(29)
    opts = StochOptions(; diss=:quads, qmoves=:both)
    dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    rows = Vector{Float64}[]
    for n in 1:NST
        stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs, flip=isodd(n))
        n <= NST ÷ 5 && continue
        particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
        e = [S.particle_energy(pa, eos) for pa in ps]
        E̅ = sum(e) / N
        vE = sum(abs2, e .- E̅) / N
        vx = sum(pa.m[1]^2 for pa in ps) / N
        vy = sum(pa.m[2]^2 for pa in ps) / N
        push!(rows, [vE, vx, vy])
    end
    # the mean over the steps, with its error from 8 blocks (the snapshots are correlated)
    ex = diag(pm.cov) .* (N - 1) / N
    nb = 8
    bl = length(rows) ÷ nb
    bmeans = [sum(rows[((b - 1) * bl + 1):(b * bl)]) / bl ./ ex for b in 1:nb]
    r = sum(bmeans) / nb
    se = sqrt.(sum(x -> (x .- r) .^ 2, bmeans) / (nb - 1) / nb)
    @printf("  %s: error of the mean (8 blocks) %.4f %.4f %.4f\n", lab, se...)
    @printf("  %s: var E / exact %.4f, var m_x / exact %.4f, var m_y / exact %.4f\n", lab, r...)
    check("stationary spreads within 3σ ($lab)", all(abs.(r .- 1) .< 3 .* se),
          @sprintf("%.4f %.4f %.4f", r...))
end

# ── 7. the triangles (SR_QUAD_MOVES=tri) ─────────────────────────────────────
# The sets of a step with the anchor dropped: the faces of the three partners, the fitted
# gradient of a linear field, and the conservation of the viscous move.
println("\n── 7. the triangles ──")
for (Mx, lab) in ((0.0, "at rest"), (12.0, "moving"))
    params, ps, cl, eos = config(25.0, Mx; jitter=0.3, seed=7)
    V, e, m, Sc = arrays(ps, eos)
    tris, tidx, tcnt = S.build_quads(ps, params, cl, V, deg2rad(10.0); tri=true)
    d = params.phys_dim
    N = params.N
    sV = sum(V[c] for c in 1:N if tcnt[c] > 0)
    check("triangles: Σ_q V_eff = Σ_c V_c ($lab)", abs(sum(q.Veff for q in tris) - sV) < 1e-10 * sV, "")

    # the faces, and the gradient of β(r) = β0 + G r fitted on each triangle
    G0 = SMatrix{2,2,Float64}(0.3, -0.7, 1.1, 0.2)
    β0 = SVector(0.4, -0.9)
    worst = zeros(3)
    for q in tris
        ΣA = sum(q.F)
        R = sum(q.r[k] * q.F[k]' for k in 1:3) / q.Vq
        Gfit = sum((β0 + G0 * q.r[k]) * q.F[k]' for k in 1:3) / q.Vq
        scale = maximum(norm.(q.F))
        worst[1] = max(worst[1], norm(ΣA) / scale)
        worst[2] = max(worst[2], norm(R - I))
        worst[3] = max(worst[3], norm(Gfit - G0) / norm(G0))
    end
    check("triangles: Σ A_c = 0 ($lab)", worst[1] < 1e-12, @sprintf("worst %.1e", worst[1]))
    check("triangles: Σ d_c ⊗ A_c = V_q 𝟙 ($lab)", worst[2] < 1e-10, @sprintf("worst %.1e", worst[2]))
    check("triangles: linear field fitted exactly ($lab)", worst[3] < 1e-10,
          @sprintf("worst %.1e", worst[3]))

    # the moves: energies, Σ m, torque, and the Helfand moment Σ d ⊗ δm = V_q ξ (symmetric)
    rng = Xoshiro(9)
    worst = zeros(4)
    nv = 0
    for q in tris[1:min(end, 400)]
        qs = S.quad_state(q, e, m, V, eos, d; bath=false)
        qs === nothing && continue
        Esc = abs(sum(e[c] for c in q.p))
        Msc = sum(abs(m[c][1]) + abs(m[c][2]) for c in q.p) + 1e-300
        e0 = [e[c] for c in q.p]
        m0 = [m[c] for c in q.p]
        ok, g = S.quad_visc_move!(e, m, Sc, V, q, qs, 0.5, eos, rng)
        ok || continue
        nv += 1
        δ = [m[q.p[k]] - m0[k] for k in 1:3]
        worst[1] = max(worst[1], maximum(abs.([e[c] for c in q.p] .- e0)) / Esc)
        worst[2] = max(worst[2], norm(sum(δ)) / Msc)
        torque = sum(q.r[k][1] * δ[k][2] - q.r[k][2] * δ[k][1] for k in 1:3)
        worst[3] = max(worst[3], abs(torque) / (Msc * params.a))
        worst[4] = max(worst[4], abs(g[2] - g[3]) / (Msc * params.a))
    end
    @printf("  %s: %d triangles, %d viscous moves accepted\n", lab, length(tris), nv)
    check("triangles: energies unchanged ($lab)", worst[1] == 0, @sprintf("%.1e", worst[1]))
    check("triangles: Σ m ($lab)", worst[2] < 1e-13, @sprintf("%.1e", worst[2]))
    check("triangles: no torque ($lab)", worst[3] < 1e-13, @sprintf("%.1e", worst[3]))
    check("triangles: Helfand moment symmetric ($lab)", worst[4] < 1e-13, @sprintf("%.1e", worst[4]))
end

# ── 8. the heat bath in a fraction of the steps (SR_QUAD_BATH_P) ──────────────
# The bath sweep runs in about a fraction p of the steps (resid is NaN in the others); the
# viscous sweep in every step; total energy and momentum conserved.
println("\n── 8. the heat bath in a fraction p of the steps ──")
let
    params, ps, cl, eos = config(25.0, 0.0; jitter=0.3, seed=11)
    N = length(ps)
    rngs = [Xoshiro(3000 + a) for a in 1:N]
    rng = Xoshiro(31)
    opts = StochOptions(; diss=:quads, qmoves=:both, qbathp=0.25)
    dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    E0 = sum(S.particle_energy(pa, eos) for pa in ps)
    m0 = sum(pa.m for pa in ps)
    nst = 200
    nb = 0
    nv = 0
    for n in 1:nst
        a = stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs, flip=isodd(n))
        isnan(a.resid) || (nb += 1)
        isnan(a.stress) || (nv += 1)
    end
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    E1 = sum(S.particle_energy(pa, eos) for pa in ps)
    m1 = sum(pa.m for pa in ps)
    f = nb / nst
    @printf("  p = 0.25: the bath in %d of %d steps (%.3f), the viscous sweep in %d\n", nb, nst, f, nv)
    check("bath fraction within 3σ of p = 0.25", abs(f - 0.25) < 3 * sqrt(0.25 * 0.75 / nst),
          @sprintf("%.3f", f))
    check("viscous sweep every step", nv == nst, "$nv")
    check("energy and momentum conserved", abs(E1 - E0) < 1e-9 * abs(E0) && norm(m1 - m0) < 1e-9 * abs(E0),
          @sprintf("%.1e %.1e", (E1 - E0) / E0, norm(m1 - m0) / E0))
    # the interval: the bath exactly in the steps n with n mod 4 = 0
    opts4 = StochOptions(; diss=:quads, qmoves=:both, qbathn=4)
    hits = Int[]
    for n in 1:16
        a = stochastic_step!(ps, params, cl, dt, eos, opts4; rng, rngs, flip=isodd(n), step=n)
        isnan(a.resid) || push!(hits, n)
    end
    check("SR_QUAD_BATH_N = 4: the bath in steps 4, 8, 12, 16", hits == [4, 8, 12, 16], "$hits")
    check("SR_QUAD_BATH_P outside (0, 1] stops", try
              StochOptions(; diss=:quads, qbathp=0.0)
              false
          catch
              true
          end, "")
end

println()
@printf("%d passed, %d failed\n", npass, nfail)
nfail == 0 || exit(1)

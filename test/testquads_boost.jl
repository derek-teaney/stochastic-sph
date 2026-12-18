# testquads_boost.jl — stage B0 of docs/four_particle_boost.tex: the moves on the sets of four
# and on the triangles in a fluid moving at v = 0.8 along x, at the tree level, on a hexagonal
# lattice in the lab whose (E_a, m_a) are drawn at the boosted β^μ (equilibrium_init! and
# hmc_heatbath!):
#   1. the covariance of the stress draw of a set, ⟨ξ^ij ξ^lm⟩ = amp² Σ_k B_k^ij B_k^lm with
#      amp² = 2Δt T_rel V_eff/V_q², against the present stress move at the same state
#      (star_coef_at, amp² = 2Δt T_rel/V), and against the dissipation of the deterministic
#      step, ½ Σ_k (B_k:G)² = η tr(ℓYℓY) + ½ ζ θ² (quad_stress);
#   2. the faces and the fitted gradient of a linear β_i, and the conservation laws of each
#      move to roundoff, for the sets of four and the triangles;
#   3. stationarity at fixed positions: the spreads of E_a, m_x, m_y and the covariance of E_a
#      with m_x under the heat bath alone, the viscous move alone, both, and the triangles;
#   4. the acceptances and the rate of the guard at s_a ≈ 60 and 15 (rest values).
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testquads_boost.jl — the sets of four and the triangles at v = 0.8 (B0)")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

const VB = parse(Float64, get(ENV, "QB_V", "0.8"))
const NST = parse(Int, get(ENV, "QUADS_NST", "300"))

# A lattice in the lab with the fluid at rest-frame entropy density s0 moving at v along x:
# the lab density γ s0, (E_a, m_a) drawn at the boosted β^μ of target_state.
function config(s0, v; jitter=0.0, seed=1, ηs=0.125)
    eos = conformal_eos(2; η_by_s=ηs)
    tg0 = S.target_state(s0, v, eos)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> tg0.γ * s0,
                                   (x, y) -> tg0.M0; L=45.0, lattice=:hex, phys_dim=2,
                                   jitter, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(seed + 100))
    tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
    S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(seed); nmh=40)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return params, ps, cl, eos, tg0
end

function arrays(ps, eos)
    V = [pa.V for pa in ps]
    e = [S.particle_energy(pa, eos) for pa in ps]
    m = [pa.m for pa in ps]
    Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in eachindex(ps)]
    return V, e, m, Sc
end

vec3(X) = SVector(X[1, 1], X[1, 2], X[2, 2])
covB(B) = sum(vec3(b) * vec3(b)' for b in B)

# ── 1. the covariance of the stress draw ─────────────────────────────────────
println("\n── 1. the covariance of the stress draw ──")
for v in (0.0, VB)
    params, ps, cl, eos, tg0 = config(25.0, v; jitter=0.3, seed=3)
    V, e, m, Sc = arrays(ps, eos)
    quads, _, _ = S.build_quads(ps, params, cl, V, deg2rad(10.0); eos)
    d = params.phys_dim
    worst = zeros(3)
    ratio = Float64[]
    vmean = 0.0
    for q in quads[1:min(end, 200)]
        Et = sum(e[c] for c in q.p)
        mt = sum(m[c] for c in q.p)
        c = S.quad_coef(Et / 4, mt / 4, q.Vq / 4, eos, d)
        c === nothing && continue
        vmean += norm(c.v) / 200
        # the star coefficients at the same rest-frame state (ε, v, T_rel)
        sr = c.η / S.eta_by_s(eos)
        cs = S.star_coef_at(S.e_of_srel(eos, sr), c.v, c.T, eos, d)
        Cq = covB(c.B[1:2])
        Cs = covB(cs.B[1:2])
        worst[1] = max(worst[1], norm(Cq - Cs) / norm(Cs))
        # the dissipation of the deterministic step against the covariance, random G
        rng = Xoshiro(5)
        for _ in 1:5
            G = SMatrix{2,2,Float64}(randn(rng, 4))
            θ = sum(c.ℓ .* G) / c.Pℓ
            Y = (G + G') / 2 - θ * c.P
            K = c.η * tr(c.ℓ * Y * c.ℓ * Y) + 0.5 * c.ζ * θ^2
            Kb = 0.5 * sum(sum(b .* G)^2 for b in c.B)
            worst[2] = max(worst[2], abs(K - Kb) / abs(K))
        end
        # the stress of the draw is that of the density frame: B_k : u-projected
        # (ℓ-traceless for the shear channels, as the stars)
        worst[3] = max(worst[3], maximum(abs(sum(c.P .* b)) for b in c.B[1:2]) /
                                 maximum(norm(b) for b in c.B[1:2]))
        # the amplitude relative to the stars at the same state
        push!(ratio, q.Veff * (q.Vq / 4) / q.Vq^2)
    end
    @printf("  v = %.1f: mean |v| of the sets %.3f\n", v, vmean)
    check("shear covariance Σ B⊗B = that of the stars (v = $v)", worst[1] < 1e-12,
          @sprintf("worst %.1e", worst[1]))
    check("½ Σ (B:G)² = η tr(ℓYℓY) + ½ζθ² (v = $v)", worst[2] < 1e-12,
          @sprintf("worst %.1e", worst[2]))
    check("shear channels P-traceless (v = $v)", worst[3] < 1e-12, @sprintf("worst %.1e", worst[3]))
    @printf("  v = %.1f: amp²(set)/amp²(star at V̄) = V_eff V̄/V_q², mean %.4f (range %.4f–%.4f)\n",
            v, mean(ratio), extrema(ratio)...)
end

# ── 2. faces, gradient, conservation at v = 0.8 ──────────────────────────────
println("\n── 2. faces, gradient and conservation at v = $VB ──")
for tri in (false, true)
    lab = tri ? "triangles" : "sets of four"
    K = tri ? 3 : 4
    params, ps, cl, eos, tg0 = config(25.0, VB; jitter=0.3, seed=7)
    V, e, m, Sc = arrays(ps, eos)
    quads, _, _ = S.build_quads(ps, params, cl, V, deg2rad(10.0); tri, eos)
    d = params.phys_dim
    @printf("  %s: |v| of particle 1 %.3f, %d sets\n", lab, norm(ps[1].v), length(quads))
    G0 = SMatrix{2,2,Float64}(0.3, -0.7, 1.1, 0.2)
    b0 = SVector(0.4, -0.9)
    wg = zeros(3)
    for q in quads
        scale = maximum(norm.(q.F))
        R = sum(q.r[k] * q.F[k]' for k in 1:K) / q.Vq
        Gfit = sum((b0 + G0 * q.r[k]) * q.F[k]' for k in 1:K) / q.Vq
        wg[1] = max(wg[1], norm(sum(q.F)) / scale)
        wg[2] = max(wg[2], norm(R - I))
        wg[3] = max(wg[3], norm(Gfit - G0) / norm(G0))
    end
    check("$lab: Σ A_c = 0", wg[1] < 1e-12, @sprintf("%.1e", wg[1]))
    check("$lab: Σ d_c ⊗ A_c = V_q 𝟙", wg[2] < 1e-10, @sprintf("%.1e", wg[2]))
    check("$lab: linear β fitted exactly", wg[3] < 1e-10, @sprintf("%.1e", wg[3]))

    rng = Xoshiro(9)
    w = zeros(8)
    nv = nb = 0
    for q in quads[1:min(end, 400)]
        qs = S.quad_state(q, e, m, V, eos, d; bath=!tri)
        qs === nothing && continue
        Esc = abs(sum(e[c] for c in q.p))
        Msc = sum(abs(m[c][1]) + abs(m[c][2]) for c in q.p) + 1e-300
        e0 = [e[c] for c in q.p]
        m0 = [m[c] for c in q.p]
        ok, g = S.quad_visc_move!(e, m, Sc, V, q, qs, 0.5, eos, rng)
        if ok
            nv += 1
            δ = [m[q.p[k]] - m0[k] for k in 1:K]
            w[1] = max(w[1], maximum(abs.([e[c] for c in q.p] .- e0)) / Esc)
            w[2] = max(w[2], norm(sum(δ)) / Msc)
            w[3] = max(w[3], abs(sum(q.r[k][1] * δ[k][2] - q.r[k][2] * δ[k][1] for k in 1:K)) /
                             (Msc * params.a))
            w[4] = max(w[4], abs(g[2] - g[3]) / (Msc * params.a))
        end
        tri && continue
        E0 = sum(e[c] for c in q.p)
        M0 = sum(m[c] for c in q.p)
        D0 = sum(q.r[k] * e[q.p[k]] for k in 1:4)
        R0 = sum(q.r[k] * m[q.p[k]]' for k in 1:4)
        if S.quad_bath_move!(e, m, Sc, V, q, qs, eos, rng)
            nb += 1
            w[5] = max(w[5], abs(sum(e[c] for c in q.p) - E0) / Esc)
            w[6] = max(w[6], norm(sum(m[c] for c in q.p) - M0) / Msc)
            w[7] = max(w[7], norm(sum(q.r[k] * e[q.p[k]] for k in 1:4) - D0) / (Esc * params.a))
            w[8] = max(w[8], norm(sum(q.r[k] * m[q.p[k]]' for k in 1:4) - R0) / (Msc * params.a))
        end
    end
    @printf("  %s: %d viscous and %d heat-bath moves accepted (of ≤ 400)\n", lab, nv, nb)
    check("$lab viscous: energies unchanged", w[1] == 0, @sprintf("%.1e", w[1]))
    check("$lab viscous: Σ m", w[2] < 1e-13, @sprintf("%.1e", w[2]))
    check("$lab viscous: no torque", w[3] < 1e-13, @sprintf("%.1e", w[3]))
    check("$lab viscous: Helfand moment symmetric", w[4] < 1e-13, @sprintf("%.1e", w[4]))
    if !tri
        check("bath: Σ E", w[5] < 1e-13, @sprintf("%.1e", w[5]))
        check("bath: Σ m", w[6] < 1e-13, @sprintf("%.1e", w[6]))
        check("bath: Σ r E", w[7] < 1e-13, @sprintf("%.1e", w[7]))
        check("bath: Σ r ⊗ m", w[8] < 1e-13, @sprintf("%.1e", w[8]))
    end
end

# ── 3. stationarity at v = 0.8 ───────────────────────────────────────────────
# On the perfect lattice the stationary state is the product of the single-particle weights
# at the β^μ of the actual totals (the moves conserve E and M): (β0, β_x) by Newton from the
# target's, the moments by particle_moments; the spreads over the particles times (N−1)/N.
println("\n── 3. stationarity at v = $VB ──")
# The moments of exp[S_vote(E, m) − β0 E + β·m] by quadrature in the coordinates whitened by
# the Hessian, x = x̄ + L z (particle_moments uses a grid along the axes, which does not
# resolve the ridge of E and m_x at v = 0.8, where their correlation is 0.99).
function moments_white(V, β0, β, eos; nq=41)
    pm = S.particle_moments(V, β0, β, eos; nq=5)
    x̄ = SVector(pm.ē, pm.m̄[1], pm.m̄[2])
    L = pm.L
    zs = range(-8.0, 8.0; length=nq)
    X = SVector{3,Float64}[]
    lw = Float64[]
    for a in zs, b in zs, c in zs
        x = x̄ + L * SVector(a, b, c)
        push!(X, x)
        push!(lw, S.vote_entropy(x[1], SVector(x[2], x[3]), V, eos) - β0 * x[1] +
                  β[1] * x[2] + β[2] * x[3])
    end
    w = exp.(lw .- maximum(filter(isfinite, lw)))
    w[.!isfinite.(w)] .= 0
    Z = sum(w)
    μ = sum(w .* X) / Z
    C = sum(w .* [(x - μ) * (x - μ)' for x in X]) / Z
    return (mean=μ, cov=C)
end

function reference(V1, Ebar, Mbar, eos, tg0)
    f(x) = (pm = moments_white(V1, x[1], SVector(x[2], 0.0), eos);
            SVector(pm.mean[1] - Ebar, pm.mean[2] - Mbar))
    x = SVector(tg0.β0, tg0.β[1])
    for _ in 1:10
        f0 = f(x)
        h1 = 1e-5 * x[1]
        J = hcat((f(x + SVector(h1, 0.0)) - f0) / h1, (f(x + SVector(0.0, h1)) - f0) / h1)
        dx = J \ f0
        x = x - dx
        norm(dx) < 1e-11 * x[1] && break
    end
    return x, moments_white(V1, x[1], SVector(x[2], 0.0), eos)
end

for (s0, slab) in ((25.0, "s_a ≈ 60"), (6.25, "s_a ≈ 15"))
    for (kind, lab) in ((:bath, "bath alone"), (:visc, "viscous alone"), (:both, "both"),
                        (:tri, "triangles"))
        params, ps, cl, eos, tg0 = config(s0, VB; seed=parse(Int, get(ENV, "QB_SEED", "23")))
        N = params.N
        Ebar = sum(S.particle_energy(pa, eos) for pa in ps) / N
        Mbar = sum(pa.m[1] for pa in ps) / N
        x, pm = reference(ps[1].V, Ebar, Mbar, eos, tg0)
        rngs = [Xoshiro(2000 + a) for a in 1:N]
        rng = Xoshiro(29)
        opts = StochOptions(; diss=:quads, qmoves=kind)
        dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
        rows = Vector{Float64}[]
        acc = zeros(2)
        grd = zeros(2)
        for n in 1:NST
            r = stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs, flip=isodd(n))
            acc .+= (isnan(r.stress) ? 0.0 : r.stress, isnan(r.resid) ? 0.0 : r.resid) ./ NST
            grd .+= (r.gstress, r.gresid) ./ NST
            n <= NST ÷ 5 && continue
            particle_volumes!(ps, params, cl)
            update_thermodynamics!(ps, eos)
            e = [S.particle_energy(pa, eos) for pa in ps]
            mx = [pa.m[1] for pa in ps]
            my = [pa.m[2] for pa in ps]
            δe = e .- mean(e)
            δx = mx .- mean(mx)
            push!(rows, [sum(abs2, δe) / N, sum(abs2, δx) / N, sum(abs2, my) / N,
                         sum(δe .* δx) / N])
        end
        C = pm.cov .* (N - 1) / N
        ex = [C[1, 1], C[2, 2], C[3, 3], C[1, 2]]
        nb = 8
        bl = length(rows) ÷ nb
        bm = [sum(rows[((b - 1) * bl + 1):(b * bl)]) / bl ./ ex for b in 1:nb]
        r = sum(bm) / nb
        se = sqrt.(sum(y -> (y .- r) .^ 2, bm) / (nb - 1) / nb)
        ρ = C[1, 2] / sqrt(C[1, 1] * C[2, 2])
        @printf("  %s, %-13s: var E %.4f(%.0f) var m_x %.4f(%.0f) var m_y %.4f(%.0f) cov(E,m_x) %.4f(%.0f) /exact;  ρ_exact %.3f\n",
                slab, lab, r[1], 1e4se[1], r[2], 1e4se[2], r[3], 1e4se[3], r[4], 1e4se[4], ρ)
        @printf("  %s, %-13s: acceptance viscous %.3f bath %.3f; guard per set viscous %.4f bath %.4f\n",
                slab, lab, acc..., grd...)
        # the viscous move alone keeps every E_a: the spreads stay those of the one start
        # draw, whose own error (√(2/N) on a variance) enters the tolerance
        fixedE = kind in (:visc, :tri)
        tol = fixedE ? 3 .* sqrt.(se .^ 2 .+ 2 / N) : 3 .* se .+ 0.01
        check("stationary at v = $VB ($slab, $lab)", all(abs.(r .- 1) .< tol),
              @sprintf("%.4f %.4f %.4f %.4f", r...))
    end
end

println()
@printf("%d passed, %d failed\n", npass, nfail)
nfail == 0 || exit(1)

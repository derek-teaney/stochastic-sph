# testenergyresidual.jl — the energy residual on single stars of a jittered, moving lattice
# with random states (src/energy_residual.jl; docs/residual_moves.tex sec:energy, sec:edet;
# docs/energy_residual.tex, stage E0):
#   1. the conditioned transfers have Σ_b 𝓔_ab r_ab = 0 to roundoff, and their covariance is
#      the conditional covariance 2Δt (K − K X R⁻¹ Xᵀ K);
#   2. the Hastings log ratio of eq. elnq equals the log ratio of the conditioned proposal
#      densities, evaluated on a basis of the allowed subspace;
#   3. ∂K_E/∂β⁰ (eq. estep) equals a central difference of K_E at frozen κ;
#   4. a linear β⁰ field gives K_E = 0 and no transfers; Σ_b κ δ r = 0 on every star;
#   5. the step: ΣE and Σ x E conserved, m and x untouched, ΣΔs ≥ 0.
using StaticArrays, LinearAlgebra, Random, Printf
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
using .StochSPH: minimum_image

println("=" ^ 60)
println("testenergyresidual.jl — the energy residual (E0)")
println("=" ^ 60)

# a jittered lattice with random entropy and a moving, varying momentum
function random_state(; seed=3, uniform=false, jitter=0.3)
    rng = Xoshiro(seed)
    eos = conformal_eos(2; η_by_s=0.5)
    sf = uniform ? (x, y) -> 1.0 : (x, y) -> 1.0 + 0.3 * sin(0.7x) * cos(0.4y)
    Mf = uniform ? (x, y) -> SVector(0.2, 0.1) :
         (x, y) -> SVector(0.2 + 0.1 * sin(0.3y), 0.1 * cos(0.5x))
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, sf, Mf; L=90.0, lattice=:hex,
                                   phys_dim=2, jitter)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return params, ps, cl, eos, rng
end

const γE = 2.0
const dt = 0.002
params, ps, cl, eos, rng = random_state()
N = params.N
he = params.h
stars = StochSPH.eres_stars(ps, params, cl, eos, γE, he)
println("  N = $N, mean star size = ",
        round(sum(length(s.b) for s in stars) / N; digits=1))

# ── 1. conditioning ──────────────────────────────────────────────────────────
println("\nTest 1: Σ 𝓔 r = 0 and the conditional covariance")
let
    st = stars[17]
    n = length(st.b)
    X = hcat([collect(r) for r in st.r]...)'           # n × 2
    Kd = Diagonal(st.κ)
    R = X' * Kd * X
    Cth = 2dt * (Kd - Kd * X * inv(R) * X' * Kd)

    worst = 0.0
    ns = 200_000
    C = zeros(n, n)
    for _ in 1:ns
        𝔢 = sqrt.(2dt .* st.κ) .* randn(rng, n)
        𝓔 = StochSPH.eres_condition(𝔢, st.r, st.κ)
        m1 = sum(𝓔[k] * st.r[k] for k in 1:n)
        worst = max(worst, norm(m1) / (sqrt(2dt * maximum(st.κ)) * params.h))
        C .+= 𝓔 * 𝓔'
    end
    C ./= ns
    cerr = maximum(abs.(C - Cth)) / maximum(abs.(Cth))
    @printf("  star of %d: max |Σ 𝓔 r| / (σ h) = %.1e;  max |C − C_th| / max C_th = %.3f (%d draws)\n",
            n, worst, cerr, ns)
    @assert worst < 1e-12 "conditioned transfers carry an energy flux"
    @assert cerr < 0.02 "covariance differs from the conditional covariance"
    println("  ✓")
end

# ── 2. Hastings ratio ────────────────────────────────────────────────────────
# The density of the conditioned Gaussian on the subspace Xᵀ𝓔 = 0: coordinates z = Qᵀ𝓔 on an
# orthonormal basis Q of the subspace, z ~ N(0, Qᵀ C Q).  The reverse proposes −𝓔 with κ′.
function lndens(𝓔, κ, X, dt)
    Kd = Diagonal(κ)
    R = X' * Kd * X
    C = 2dt * (Kd - Kd * X * inv(R) * X' * Kd)
    Q = nullspace(Matrix(X'))
    Cz = Symmetric(Q' * C * Q)
    z = Q' * 𝓔
    return -0.5 * dot(z, Cz \ z) - 0.5 * logdet(Cz) - 0.5 * length(z) * log(2π)
end

println("\nTest 2: eq. elnq against the ratio of the proposal densities")
# Two cases.  (a) The stars of the state, with κ′ of the new energy of the centre (κ′/κ the
# same on every bond); their κ span ~10 decades (ψ → 0 at the edge), which limits the
# direct evaluation to ~1e-6.  (b) The bond vectors of a star with κ and κ′ drawn
# independently on each bond in [0.5, 2] × mean, the general case of the formula.
let
    worst = Dict("state" => 0.0, "general" => 0.0)
    for (case, a) in (("state", 17), ("state", 230), ("general", 17), ("general", 401))
        st = stars[a]
        n = length(st.b)
        X = hcat([collect(r) for r in st.r]...)'
        κm = sum(st.κ) / n
        for trial in 1:5
            if case == "state"
                κ = st.κ
            else
                κ = κm .* (0.5 .+ 1.5 .* rand(rng, n))
            end
            𝔢 = sqrt.(2dt .* κ) .* randn(rng, n)
            𝓔 = StochSPH.eres_condition(𝔢, st.r, κ)
            if case == "state"
                pa = ps[a]
                Ea = pa.H - sum(𝓔)
                ct = StochSPH.eres_curvature(pa.H, pa.m, pa.V, eos)
                ct′ = StochSPH.eres_curvature(Ea, pa.m, pa.V, eos)
                κ′ = κ .* (ct′ / ct)
            else
                κ′ = κm .* (0.5 .+ 1.5 .* rand(rng, n))
            end
            lq = StochSPH.eres_lnq(𝓔, st.r, κ, κ′, dt)
            direct = lndens(-𝓔, κ′, X, dt) - lndens(𝓔, κ, X, dt)
            worst[case] = max(worst[case], abs(lq - direct) / max(1.0, abs(direct)))
            trial == 1 && @printf("  %-8s star %4d: eq. elnq %+.10f  direct %+.10f\n",
                                  case, a, lq, direct)
        end
    end
    @printf("  max |difference|: stars of the state %.1e, general κ, κ′ %.1e\n",
            worst["state"], worst["general"])
    @assert worst["state"] < 1e-6 "eq. elnq does not match the proposal densities (state)"
    @assert worst["general"] < 1e-9 "eq. elnq does not match the proposal densities (general)"
    println("  ✓")
end

# ── 3. the derivative ────────────────────────────────────────────────────────
println("\nTest 3: ∂K_E/∂β⁰ against a central difference at frozen κ")
let
    β = [1 / p.T for p in ps] .* (1 .+ 0.01 .* randn(rng, N))
    g = StochSPH.eres_grad(stars, β, N)
    worst = 0.0
    for c in (1, 77, N ÷ 2, N - 3)
        ε = 1e-4 * β[c]
        bp = copy(β)
        bp[c] += ε
        bm = copy(β)
        bm[c] -= ε
        fd = (StochSPH.eres_K(stars, bp) - StochSPH.eres_K(stars, bm)) / (2ε)
        worst = max(worst, abs(fd - g[c]) / abs(g[c]))
        @printf("  c = %4d: ∂K/∂β %+.10e  FD %+.10e\n", c, g[c], fd)
    end
    @assert worst < 1e-7 "eq. estep is not the derivative of K_E"
    println("  ✓")
end

# ── 4. linear fields, the moments ────────────────────────────────────────────
println("\nTest 4: a linear β⁰ gives K_E = 0; Σ_b κ δ r = 0 on every star")
let
    xc = params.L / 2
    gβ = SVector(0.013, -0.021)
    β = [1.0 + dot(gβ, minimum_image(p.x - xc, params.L)) for p in ps]
    inner = [s for s in stars
             if norm(minimum_image(ps[s.a].x - xc, params.L)) < minimum(params.L) / 2 - 3params.h]
    Klin = StochSPH.eres_K(inner, β)
    βr = randn(rng, N)
    worst = 0.0
    for st in stars
        Y, _ = StochSPH.eres_fit(st, βr)
        mom = sum(st.κ[k] * ((βr[st.b[k]] - βr[st.a]) - dot(Y, st.r[k])) * st.r[k]
                  for k in eachindex(st.b))
        worst = max(worst, norm(mom) / (sum(st.κ) * params.h))
    end
    @printf("  K_E of a linear field (interior stars) = %.1e;  max |Σ κ δ r| / (Σκ h) = %.1e\n",
            Klin, worst)
    @assert Klin < 1e-20 "a linear field is dissipated"
    @assert worst < 1e-12 "the transfers carry an energy flux"
    println("  ✓")
end

# ── 5. the step ──────────────────────────────────────────────────────────────
println("\nTest 5: one step — ΣE, Σ x E conserved, m and x untouched, ΣΔs ≥ 0")
let
    # a uniform moving state on the perfect lattice (periodic), with noise on the entropies away from the seam
    params, ps, cl, eos, rng = random_state(; seed=5, uniform=true, jitter=0.0)
    xc = params.L / 2
    for p in ps
        u = minimum_image(p.x - xc, params.L)
        inside = maximum(abs.(u)) < minimum(params.L) / 2 - 5params.h
        inside && (p.s *= 1 + 0.05 * randn(rng))
    end
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    x0 = [p.x for p in ps]
    m0 = [p.m for p in ps]
    E0 = [p.H for p in ps]
    K, ΣΔs, st = energy_residual_step!(ps, params, cl, dt, eos; γE, he=params.h)
    E1 = [p.H for p in ps]
    dip = sum((E1[c] - E0[c]) * minimum_image(x0[c] - xc, params.L) for c in eachindex(ps))
    dE = sum(E1) - sum(E0)
    moved = sum(abs, E1 - E0)
    @printf("  Σ|δE| = %.3e;  ΣδE = %.1e;  |Σ x δE| = %.1e;  ΣΔs = %.6e,  2K_E Δt = %.6e\n",
            moved, dE, norm(dip), ΣΔs, 2K * dt)
    @assert abs(dE) < 1e-12 * sum(E0) "energy not conserved"
    @assert norm(dip) < 1e-10 * moved * params.L[1] "Σ x E not conserved"
    @assert all(ps[c].x == x0[c] && ps[c].m == m0[c] for c in eachindex(ps)) "x or m changed"
    @assert ΣΔs > 0 "entropy decreased"
    @assert abs(ΣΔs - 2K * dt) < 0.02 * 2K * dt "ΣΔs ≠ 2K_E Δt to first order"
    println("  ✓")
end
println("\ntestenergyresidual.jl: all passed")

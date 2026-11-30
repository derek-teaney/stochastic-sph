# testdissipative.jl — the deterministic viscous step, the inverse-moment bond dissipation
# (src/viscous.jl, docs/inverse_moment.tex), on the energy Hamiltonian:
#   1. zero viscosity: the step changes nothing;
#   2. entropy production ≥ 0 for every particle (a shear wave);
#   3. momentum conservation, Σ_a F_a = 0;
#   5. jittered lattice at rest: −Σ b·f = 2K, f = −∂K/∂b by finite differences, and a rigid
#      rotation and a uniform dilation give no force on an unjittered lattice;
#   6. moving backgrounds: a linear b-field gives each particle exactly its continuum
#      K_a = V T [η tr(ℓYℓY) + ½ ζ_eff θ²], and f = −∂K/∂b at v ≠ 0;
#   7. a jittered, moving background: the same for a linear field, K blind to an added rigid
#      rotation, f = −∂K/∂b.
#
# (Until 2026-11-27 the tests ran for the two-level form and the bond form, and test 4
# checked the κ tensor of src/legacy/; those went with the other dissipations:
# docs/focus_plan.tex, Q5.)
using StaticArrays, LinearAlgebra, Random, Printf
# tree level (split, the default, is tested in testsplit.jl): set before src/load.jl
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

# ── Shared resolution ─────────────────────────────────────────────────────────
const h_test = 0.05
const ha_test = 8.0
const L_test = 1.0
const s0 = 1.0     # entropy density (per unit area)

# The fluids (docs/units_plan.tex, "The tests"): the shear-wave checks (tests 1–3) on pure
# glue in 3D, s = (32π²/45) T³; the jittered lattice (test 5) on the 2D conformal fluid of
# production, s = T².
glue_eos(η_by_s) = conformal_eos(3; σ=32π^2 / 45, η_by_s)
conformal2d_eos(η_by_s) = conformal_eos(2; η_by_s)

# the present state: smoothed densities, thermodynamics and velocities
function current!(ps, params, cl, eos)
    particle_volumes!(ps, params, cl)
    return update_thermodynamics!(ps, eos)
end

# Build a shear-wave IC (k=4π/L) with given M_amp for a dissipative test (setup_shear_wave's,
# with the jitter of setup_ic).  The fluid: pure glue in 3D unless `eos` is given.
function make_test_ic(M_amp; η_by_s=0.0, jitter=0.0, eos=glue_eos(η_by_s))
    k = 4π / L_test
    params, particles, cl, eos = setup_ic(h_test, ha_test, eos, (x, y) -> s0,
                                          (x, y) -> SVector(0.0, M_amp * sin(k * x));
                                          L=L_test, jitter, lattice=:hex, phys_dim=eos.d)
    current!(particles, params, cl, eos)
    return params, particles, cl, eos
end

# The continuum dissipation of a linear field with gradient Gc (Gc[i,j] = ∂_j b_i) at
# particle p: V T [η tr(ℓYℓY) + ½ ζ_eff θ²]
function K_target(p, Gc, eos, d)
    ℓ, ℓi, P, Pℓ = StochSPH.comoving_structures(p.v, cs2(eos), 2)
    Ta = StochSPH.target_trel(p, eos)
    sr = srel(eos, p.e)
    η = eta_by_s(eos) * sr
    ζ = zeta_by_s(eos) * sr
    ζeff = ζ + 2η * (1 / 2 - 1 / d)
    θ = sum(ℓ .* Gc) / Pℓ
    Y = (Gc + Gc') / 2 - θ * P
    return p.V * Ta * (η * tr(ℓ * Y * ℓ * Y) + 0.5 * ζeff * θ^2)
end

println("=" ^ 60)
println("testdissipative.jl — the deterministic viscous step (inverse moment)")
println("=" ^ 60)

# ── Test 1: Zero viscosity → no force, entropy conserved ─────────────────────
# (The force itself is not defined at η = 0: the residual's fit has R_a = Σ_b c_ab r rᵀ = 0.
# viscous_step! returns first.)
println("\nTest 1: zero viscosity (η=ζ=0) → the step changes nothing")
let
    params, particles, cl, eos = make_test_ic(0.1; η_by_s=0.0)
    m_before = [pa.m for pa in particles]
    s_before = sum(pa.s for pa in particles)
    viscous_step!(particles, params, cl, 0.01, 0.0, eos)
    s_after = sum(pa.s for pa in particles)
    Δs = s_after - s_before
    @assert abs(Δs) < 1e-14 "entropy changed by $Δs with zero viscosity"
    @assert all(particles[a].m == m_before[a] for a in eachindex(particles)) "momenta changed with zero viscosity"
    println("  momenta unchanged  ✓")
    println("  Δs_total  = $Δs  ✓")
end

# ── Test 2: Entropy production ≥ 0 for every particle ────────────────────────
println("\nTest 2: entropy production ≥ 0 for all particles (nonzero η, v≠0)")
let
    η_by_s = 0.3
    params, particles, cl, eos = make_test_ic(0.2; η_by_s)
    N = params.N
    dotm = zeros(SVector{2,Float64}, N)
    StochSPH.bond_dissipative_force!(dotm, particles, params, cl, eos, 0.0)

    dt = 0.001
    neg_count = 0
    for a in eachindex(particles)
        Δm = dt .* dotm[a]
        Δs_a = -dot(particles[a].v / particles[a].T, Δm)
        Δs_a < -1e-14 && (neg_count += 1)
    end
    @assert neg_count == 0 "$neg_count particles with Δs < 0"
    println("  neg-entropy particles = $neg_count / $N  ✓")
end

# ── Test 3: Momentum conservation (Newton's 3rd law) ─────────────────────────
println("\nTest 3: total momentum conserved (Σ dotm = 0)")
let
    η_by_s = 0.2
    params, particles, cl, eos = make_test_ic(0.15; η_by_s)
    N = params.N
    dotm = zeros(SVector{2,Float64}, N)
    StochSPH.bond_dissipative_force!(dotm, particles, params, cl, eos, 0.0)

    total = sum(dotm)
    err = sqrt(total[1]^2 + total[2]^2)
    sum_norms = sum(norm(f) for f in dotm)
    rel_err = err / sum_norms
    @assert rel_err < 1e-14 "total viscous force rel. error = $rel_err (should be < 1e-14)"
    println("  |Σ dotm|        = $err")
    println("  Σ |dotm|        = $sum_norms")
    println("  rel. error           = $rel_err  ✓")
end

# ── Test 5: f = −∂K/∂b, 2K identity, rotation/dilation ───────────────────────
println("\nTest 5: f = −∂K/∂b, −Σb·f = 2K, rotation & dilation give no force")
let
    η_by_s = 0.2
    params, particles, cl, eos = make_test_ic(0.15; jitter=0.3, eos=conformal2d_eos(η_by_s))
    N = params.N
    rng = Xoshiro(5)
    bv = [SVector(randn(rng), randn(rng)) for _ in 1:N]
    f = zeros(SVector{2,Float64}, N)
    K0 = StochSPH.bond_dissipative_force!(f, particles, params, cl, eos, 0.0, bv)

    # (a) entropy production identity for a quadratic K
    ent = -sum(dot(bv[i], f[i]) for i in 1:N)
    @assert K0 > 0 "K = $K0 not positive"
    @assert abs(ent - 2K0) / (2K0) < 1e-12 "−Σ b·f = $ent ≠ 2K = $(2K0)"
    @printf("  K = %.6e   −Σ b·f = %.6e   2K = %.6e  ✓\n", K0, ent, 2K0)

    # (b) finite differences of K vs −f
    maxerr = 0.0
    for (i, c) in ((1, 1), (17, 2), (N ÷ 3, 1), (N ÷ 2, 2), (N - 5, 1))
        δ = 0.1    # K is exactly quadratic in b ⇒ central differences are exact for any δ;
        # a large δ keeps round-off in the ~10⁶-term sum K out of the check
        e = c == 1 ? SVector(δ, 0.0) : SVector(0.0, δ)
        bp = copy(bv)
        bp[i] += e
        bm = copy(bv)
        bm[i] -= e
        fd = (StochSPH.bond_dissipation(particles, params, cl, eos, 0.0, bp) -
              StochSPH.bond_dissipation(particles, params, cl, eos, 0.0, bm)) / (2δ)
        maxerr = max(maxerr, abs(fd + f[i][c]) / max(abs(fd), 1e-300))
    end
    @assert maxerr < 1e-5 "finite-difference mismatch $maxerr"
    @printf("  finite differences: max rel. error = %.1e  ✓\n", maxerr)

    # (c) rigid rotation and uniform dilation give no force (unjittered lattice:
    #     the SPH gradient is exact there for linear fields); a shear does not vanish.
    params, particles, cl, eos = make_test_ic(0.0; eos=conformal2d_eos(η_by_s))
    N = params.N
    f = zeros(SVector{2,Float64}, N)
    xc = params.L / 2
    inner = [i
             for i in 1:N
             if norm(minimum_image(particles[i].x - xc, params.L)) <
                minimum(params.L) / 2 - 4params.h]
    function fmax(Gm)
        bvl = [Gm * minimum_image(p.x - xc, params.L) for p in particles]
        StochSPH.bond_dissipative_force!(f, particles, params, cl, eos, 0.0, bvl)
        return maximum(norm(f[i]) for i in inner)
    end
    # a non-linear (sinusoidal) shear sets the scale of a genuine force
    bsin = [SVector(0.0, 1e-3 * sin(2π * p.x[1] / params.L[1])) for p in particles]
    StochSPH.bond_dissipative_force!(f, particles, params, cl, eos, 0.0, bsin)
    scale = maximum(norm, f)
    rot = fmax(SMatrix{2,2}(0.0, 1e-3, -1e-3, 0.0))
    dil = fmax(SMatrix{2,2}(1e-3, 0.0, 0.0, 1e-3))
    @printf("  %d interior particles:  max|f| rotation %.1e  dilation %.1e   (sinusoidal shear: %.1e)\n",
            length(inner), rot, dil, scale)
    @assert rot < 1e-10 * scale "rigid rotation produces a force"
    @assert dil < 1e-10 * scale "uniform dilation produces a force"
    println("  rotation and dilation are force-free  ✓")
end

# ── Test 6: moving backgrounds reproduce the continuum K ─────────────────────
# Uniform background velocity v, linear b-field b = Gᵀx with random G.  For each interior
# particle its share of K must equal the continuum V T [η tr(ℓYℓY) + ½ ζ_eff θ²] of the
# gradient.
#
# Then f = −∂K/∂b by finite differences at v ≠ 0.
println("\nTest 6: moving backgrounds — K_a = V T [η tr(ℓYℓY) + ½ ζ_eff θ²] of a linear field, f = −∂K/∂b")
let
    # the fits are exact for linear fields ⇒ reproduced to round-off.  The conformal fluids:
    # d = 2, s = T²; d = 3, pure glue, s = (32π²/45) T³.
    for (db, ζb, M0, tol) in ((2, 0.0, SVector(0.40, 0.23), 1e-12),
                              (2, 0.0, SVector(0.52, 0.30), 1e-12),
                              (3, 0.0, SVector(0.40, 0.23), 1e-12),
                              (3, 0.5, SVector(0.52, 0.30), 1e-12))
        σb = db == 3 ? 32π^2 / 45 : 1.0
        eosb = conformal_eos(db; σ=σb, η_by_s=1.0, ζ_by_s=ζb)
        cs2b = cs2(eosb)
        pb, ps, clb, eosb = setup_ic(15.0, 2.55, eosb, (x, y) -> 1.0, (x, y) -> M0;
                                     L=150.0, lattice=:hex, phys_dim=db)
        current!(ps, pb, clb, eosb)
        Nb = pb.N
        xc = pb.L / 2
        vb = ps[1].v
        @assert maximum(norm(p.v - vb) for p in ps) < 1e-10 "background not uniform"
        inner = [i
                 for i in 1:Nb
                 if norm(minimum_image(ps[i].x - xc, pb.L)) < minimum(pb.L) / 2 - 4pb.h]
        rng = Xoshiro(11)
        worst = 0.0
        Kv = zeros(Nb)
        for trial in 1:4
            G = @SMatrix randn(rng, 2, 2)                     # G[p,q] = ∂_p b_q
            bv = [G' * minimum_image(p.x - xc, pb.L) for p in ps]
            StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bv; Kvec=Kv)
            for i in inner
                Ke = K_target(ps[i], G', eosb, db)
                worst = max(worst, abs(Kv[i] - Ke) / Ke)
            end
        end
        # finite differences at v ≠ 0 (random b; K is quadratic ⇒ central differences exact)
        bv = [SVector(randn(rng), randn(rng)) for _ in 1:Nb]
        f = zeros(SVector{2,Float64}, Nb)
        StochSPH.bond_dissipative_force!(f, ps, pb, clb, eosb, 0.0, bv)
        fderr = 0.0
        for (i, c) in ((3, 1), (Nb ÷ 2, 2), (Nb - 7, 1))
            e = c == 1 ? SVector(0.1, 0.0) : SVector(0.0, 0.1)
            bp = copy(bv)
            bp[i] += e
            bm = copy(bv)
            bm[i] -= e
            fd = (StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bp) -
                  StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bm)) / 0.2
            fderr = max(fderr, abs(fd + f[i][c]) / abs(fd))
        end
        @printf("  d=%d cs²=%.3g ζ/s=%.1f |v|=%.3f:  max rel. error of K vs the continuum = %.1e   FD error = %.1e\n",
                db, cs2b, ζb, norm(vb), worst, fderr)
        @assert worst < tol "K does not reproduce the continuum: $worst"
        @assert fderr < 1e-6 "finite-difference mismatch at v≠0: $fderr"
    end
    println("  the continuum K reproduced on moving backgrounds  ✓")
end

# ── Test 7: exact-fit properties on a JITTERED, MOVING background ────────────
# On any arrangement and at any velocity:
#  (a) a linear b-field gives each particle exactly its continuum K_a;
#  (b) K is blind to an added rigid rotation for an ARBITRARY b-field (angular momentum);
#  (c) f = −∂K/∂b by finite differences.
println("\nTest 7: jittered + moving — exact fit: linear fields, rotation blindness, FD")
let
    # the 2D conformal fluid of production, s = T²
    eosb = conformal_eos(2; η_by_s=1.0, ζ_by_s=0.3)
    pb, ps, clb, eosb = setup_ic(5.0, 2.55, eosb, (x, y) -> 1.0,
                                 (x, y) -> SVector(0.40, 0.23);
                                 L=150.0, lattice=:hex, phys_dim=2, jitter=0.3)
    current!(ps, pb, clb, eosb)
    Nb = pb.N
    xc = pb.L / 2
    inner = [i
             for i in 1:Nb
             if norm(minimum_image(ps[i].x - xc, pb.L)) < minimum(pb.L) / 2 - 4pb.h]
    rng = Xoshiro(21)
    Kv = zeros(Nb)
    Kw = zeros(Nb)
    vmin, vmax = extrema(norm(p.v) for p in ps)

    # (a) linear field
    G = @SMatrix randn(rng, 2, 2)
    bv = [G' * minimum_image(p.x - xc, pb.L) for p in ps]
    StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bv; Kvec=Kv)
    errs = [abs(Kv[i] - K_target(ps[i], G', eosb, 2)) / K_target(ps[i], G', eosb, 2)
            for i in inner]
    @printf("  |v| in [%.3f, %.3f], jitter 0.3a:  linear field  K_a = continuum to %.1e (%d particles)\n",
            vmin, vmax, maximum(errs), length(errs))
    @assert maximum(errs) < 1e-10 "particles miss the continuum K: $(maximum(errs))"

    # (b) rotation blindness for an arbitrary field
    br = [SVector(randn(rng), randn(rng)) for _ in 1:Nb]
    Ω = SMatrix{2,2}(0.0, -0.7, 0.7, 0.0)
    bR = [br[i] + Ω * minimum_image(ps[i].x - xc, pb.L) for i in 1:Nb]
    StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, br; Kvec=Kv)
    StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bR; Kvec=Kw)
    rot = maximum(abs(Kw[i] - Kv[i]) / Kv[i] for i in inner)
    @printf("  arbitrary b + rigid rotation:  max rel. change of K_a = %.1e\n", rot)
    @assert rot < 1e-10 "K not blind to a rigid rotation: $rot"

    # (c) finite differences
    f = zeros(SVector{2,Float64}, Nb)
    StochSPH.bond_dissipative_force!(f, ps, pb, clb, eosb, 0.0, br)
    fderr = 0.0
    for (i, c) in ((5, 1), (Nb ÷ 3, 2), (Nb - 11, 1))
        e = c == 1 ? SVector(0.1, 0.0) : SVector(0.0, 0.1)
        bp = copy(br)
        bp[i] += e
        bm = copy(br)
        bm[i] -= e
        fd = (StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bp) -
              StochSPH.bond_dissipation(ps, pb, clb, eosb, 0.0, bm)) / 0.2
        fderr = max(fderr, abs(fd + f[i][c]) / abs(fd))
    end
    @printf("  finite differences: max rel. error = %.1e\n", fderr)
    @assert fderr < 1e-6 "finite-difference mismatch: $fderr"
    println("  exact-fit properties hold  ✓")
end

println("\n" * "=" ^ 60)
println("All testdissipative.jl tests passed.")
println("=" ^ 60)

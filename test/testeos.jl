# testeos.jl — the EOS solver (solve_eos!) and the constant-cs² equation of state, for
# three fluids in d = 2 (docs/units_plan.tex, "The tests", C1):
#   cs² = 1/2   conformal_eos(2), the production fluid;
#   cs² = 1/3   not conformal in 2D, at a scale s_Λ;
#   cs² = 0.2   the odd case, σ ≠ 1 and an arbitrary s_Λ: it catches a misplaced scale.
#
# The expected values are built from the definition s = σ T^d (T/Λ)^x, x = 1/cs² − d,
# Λ = (s_Λ/σ)^(1/d), not from the constants the constructor derives (A, T_scale).

# tree level (sscheme, the default since 2026-12-07, and split are tested in their own tests): set before src/load.jl
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
using LinearAlgebra, StaticArrays     # (no longer reached through the library: docs/module_plan.tex)

# ── The fluids ─────────────────────────────────────────────────────────────────
#
# Λ = 1 for the conformal fluid: x = 0, the scale drops out.

const d = 2
const fluids = [
    (name="cs² = 1/2, conformal_eos(2)", eos=conformal_eos(d), cs2=1 / 2, σ=1.0, Λ=1.0),
    (name="cs² = 1/3, s_Λ = 2.5", eos=constant_cs2_eos(; d, cs2=1 / 3, s_Λ=2.5),
     cs2=1 / 3, σ=1.0, Λ=sqrt(2.5)),
    (name="cs² = 0.2, σ = 1.7, s_Λ = 0.43",
     eos=constant_cs2_eos(; d, cs2=0.2, σ=1.7, s_Λ=0.43),
     cs2=0.2, σ=1.7, Λ=sqrt(0.43 / 1.7)),
]

# ── Helpers ────────────────────────────────────────────────────────────────────

# The fluid by its definition: s(T) = σ T^d (T/Λ)^x, p(T) = ∫ s dT = σ T^n/(n Λ^x),
# n = 1 + 1/cs² = d + x + 1, e = T s − p = p/cs².
function s_of_T(f, T)
    x = 1 / f.cs2 - d
    return f.σ * T^d * (T / f.Λ)^x
end

function p_of_T(f, T)
    x = 1 / f.cs2 - d
    n = 1 + 1 / f.cs2
    return f.σ * T^n / (n * f.Λ^x)
end

# The inverses: T at the energy density e, and at the rest-frame entropy density s.
function T_of_e(f, e)
    x = 1 / f.cs2 - d
    n = 1 + 1 / f.cs2
    return (n * f.cs2 * f.Λ^x * e / f.σ)^(1 / n)
end

function T_of_s(f, s)
    x = 1 / f.cs2 - d
    return (s * f.Λ^x / f.σ)^f.cs2
end

function make_particle(; S_smooth, Mx_smooth=0.0, My_smooth=0.0)
    pa = Particle(SVector(0.0, 0.0), 1.0)
    pa.S = S_smooth
    pa.M = SVector(Mx_smooth, My_smooth)
    return pa
end

# Residual S(e, M) − S_in, with the density-frame momentum M = T^{0i} = (e+p)γ² v = w γ u.
function residual(pa::Particle, eos::AbstractEOS)
    e = pa.e
    w = e + pressure(eos, e)
    M = sqrt(pa.M[1]^2 + pa.M[2]^2)
    G, _ = StochSPH.eos_wgamma(w, M)                 # G = w γ
    return G / Trel(eos, e) - pa.S
end

# The momentum density of a fluid moving at speed v.
#
# Test states are specified physically: entropy density S and speed v (0 ≤ v < 1).  The
# rest-frame e solves S = s_rel(e) γ (bisection), and M = (e+p) γ² v.  (A root of
# solve_eos! exists for every M with this momentum; the earlier "causality bound" came
# from taking u = M/w.)
function momentum_at(eos, S::Float64, v::Float64, θ::Float64)
    γ = 1 / sqrt(1 - v^2)
    lo, hi = 1e-12, 1.0
    while srel(eos, hi) * γ < S
        hi *= 2
    end
    for _ in 1:200
        mid = (lo + hi) / 2
        if srel(eos, mid) * γ < S
            lo = mid
        else
            hi = mid
        end
    end
    e = (lo + hi) / 2
    m = (e + pressure(eos, e)) * γ^2 * v
    return m * cos(θ), m * sin(θ)
end

header(s) = println("\n", "=" ^ 55, "\n", s, "\n", "=" ^ 55)

for f in fluids
    eos = f.eos
    c2 = f.cs2
    θ34 = atan(3.0, 4.0)

    println("\n", "#" ^ 65, "\n# ", f.name, "\n", "#" ^ 65)

    # ── Test 1: the interface against the definition ──────────────────────────
    header("Test 1: pressure, Trel, srel, cs2 against s = σ T^d (T/Λ)^x")
    for e_test in [0.1, 1.0, 5.0, 100.0]
        p_val = pressure(eos, e_test)
        T_val = Trel(eos, e_test)
        s_val = srel(eos, e_test)
        c2_val = cs2(eos, e_test)
        T_def = T_of_e(f, e_test)
        @assert p_val ≈ c2 * e_test "pressure wrong at e=$e_test"
        @assert T_val ≈ T_def "Trel wrong at e=$e_test: $T_val vs $T_def"
        @assert s_val ≈ s_of_T(f, T_def) "srel wrong at e=$e_test"
        @assert p_val ≈ p_of_T(f, T_def) "p(T) wrong at e=$e_test"
        @assert c2_val ≈ c2 "cs2 wrong at e=$e_test"
        @assert cs2(eos) == c2 "one-argument cs2 wrong"
        println("  e=$e_test  p=$(round(p_val,digits=4))  Trel=$(round(T_val,digits=4))" *
                "  srel=$(round(s_val,digits=4))  cs2=$c2_val")
    end
    println("PASS")

    # ── Test 2: thermodynamic identity  dTrel/de = cs2 Trel/(e+p) ─────────────
    header("Test 2: dTrel/de thermodynamic identity (finite diff)")
    let δ = 1e-7
        for e_test in [0.5, 1.0, 4.0]
            dT_fd = (Trel(eos, e_test + δ) - Trel(eos, e_test - δ)) / (2δ)
            dT_ana = cs2(eos, e_test) * Trel(eos, e_test) / (e_test + pressure(eos, e_test))
            err = abs(dT_fd - dT_ana) / abs(dT_ana)
            println("  e=$e_test  fd=$(round(dT_fd,sigdigits=6))  ana=$(round(dT_ana,sigdigits=6))" *
                    "  rel_err=$(round(err,sigdigits=2))")
            @assert err < 1e-6 "thermodynamic identity violated at e=$e_test, rel_err=$err"
        end
    end
    println("PASS")

    # ── Test 3: solve_eos! at rest — exact answer ─────────────────────────────
    #
    # At rest (M = 0, γ = 1) S = s(T): T = (S Λ^x/σ)^cs², p = p(T), e = p/cs².
    header("Test 3: solve_eos! at rest  (M=0, analytic answer)")
    for S_in in [0.5, 1.0, 2.0, 10.0]
        pa = make_particle(; S_smooth=S_in)
        StochSPH.solve_eos!(pa, eos)
        T_exact = T_of_s(f, S_in)
        p_exact = p_of_T(f, T_exact)
        e_exact = p_exact / c2
        e_err = abs(pa.e - e_exact) / e_exact
        p_err = abs(pa.p - p_exact) / p_exact
        T_err = abs(pa.T - T_exact) / T_exact
        res = abs(residual(pa, eos)) / S_in
        println("  S=$S_in  e=$(round(pa.e,sigdigits=6)) (exact $(round(e_exact,sigdigits=6)))" *
                "  T=$(round(pa.T,sigdigits=5))  res=$(round(res,sigdigits=2))")
        @assert e_err < 1e-10 "e wrong at S=$S_in, rel_err=$e_err"
        @assert p_err < 1e-10 "p wrong at S=$S_in"
        @assert T_err < 1e-10 "T wrong at S=$S_in"
        @assert res < 1e-11 "residual too large at S=$S_in"
    end
    println("PASS")

    # ── Test 4: solve_eos! residual — relativistic (M ≠ 0) ────────────────────
    #
    # States at given entropy density and speed (momentum_at; speeds 0.33–0.66, well into
    # the relativistic regime), and states with M given directly (f(e) = wγ/T_rel − S
    # rises from 0 to ∞: a root for every M).
    header("Test 4: solve_eos! residual — relativistic M≠0")
    let
        Mx1, My1 = momentum_at(eos, 1.0, 0.35, 0.0)
        Mx2, My2 = momentum_at(eos, 1.0, 0.66, θ34)
        Mx3, My3 = momentum_at(eos, 2.0, 0.55, θ34)
        Mx4, My4 = momentum_at(eos, 0.5, 0.33, θ34)
        test_cases = [(S_smooth=1.0, Mx=Mx1, My=My1),
                      (S_smooth=1.0, Mx=Mx2, My=My2),
                      (S_smooth=2.0, Mx=Mx3, My=My3),
                      (S_smooth=0.5, Mx=Mx4, My=My4),
                      (S_smooth=1.0, Mx=0.3, My=0.0),
                      (S_smooth=1.0, Mx=0.4, My=0.3),
                      (S_smooth=2.0, Mx=0.8, My=0.6),
                      (S_smooth=0.5, Mx=0.05, My=0.08)]
        for tc in test_cases
            pa = make_particle(; S_smooth=tc.S_smooth, Mx_smooth=tc.Mx, My_smooth=tc.My)
            StochSPH.solve_eos!(pa, eos)
            res = abs(residual(pa, eos)) / tc.S_smooth
            M = sqrt(tc.Mx^2 + tc.My^2)
            v2 = sum(abs2, pa.v)
            println("  S=$(tc.S_smooth)  |M|=$(round(M,sigdigits=3))  e=$(round(pa.e,sigdigits=5))" *
                    "  v²=$(round(v2,sigdigits=4))  res=$(round(res,sigdigits=2))")
            @assert res < 1e-11 "residual too large: S=$(tc.S_smooth), M=($(tc.Mx),$(tc.My))"
            @assert v2 < 1.0 "superluminal: v²=$v2"
            @assert pa.p > 0.0 "negative pressure"
            @assert pa.T > 0.0 "negative temperature"
        end
    end
    println("PASS")

    # ── Test 5: post-convergence expressions ──────────────────────────────────
    header("Test 5: post-convergence  F/S and H/S")
    let
        Mx5, My5 = momentum_at(eos, 1.5, 0.4, θ34)
        pa = make_particle(; S_smooth=1.5, Mx_smooth=Mx5, My_smooth=My5)
        StochSPH.solve_eos!(pa, eos)
        S = pa.S
        M = pa.M
        w = pa.e + pa.p
        G, _ = StochSPH.eos_wgamma(w, sqrt(M[1]^2 + M[2]^2))    # G = w γ, with M = w γ² v
        γ = G / w
        v = M * (w / G^2)

        # the forward map: H/S, F/S (no longer fields)
        fw = StochSPH.particle_forward(pa.s, S, M, pa.e, eos; γ0=pa.γ)
        F_over_S_check = dot(v, M / S) / S - pa.p / S^2
        H_over_S_check = (w * γ^2 - pa.p) / S
        T_check = w / S
        @assert abs(fw.FS - F_over_S_check) < 1e-14 "F/S mismatch"
        @assert abs(fw.HS - H_over_S_check) < 1e-14 "H/S mismatch"
        @assert abs(pa.T - T_check) < 1e-14 "T mismatch"
        println("  F/S = $(round(fw.FS, sigdigits=6))  ✓")
        println("  H/S = $(round(fw.HS, sigdigits=6))  ✓")
        println("  T   = $(round(pa.T,  sigdigits=6))  ✓")
    end
    println("PASS")

    # ── Test 6: warm start with 10% perturbation ──────────────────────────────
    header("Test 6: warm start — perturb e by 10%, verify same result")
    let
        Mx6, My6 = momentum_at(eos, 1.0, 0.66, θ34)
        pa = make_particle(; S_smooth=1.0, Mx_smooth=Mx6, My_smooth=My6)
        StochSPH.solve_eos!(pa, eos)
        e1, p1, T1 = pa.e, pa.p, pa.T
        println("  first call:   e = $(round(e1, sigdigits=10))")

        pa.e *= 1.10                                  # perturb the warm start by +10%
        StochSPH.solve_eos!(pa, eos; verbose=true)    # should re-converge to the same answer
        e2, p2, T2 = pa.e, pa.p, pa.T
        println("  second call:  e = $(round(e2, sigdigits=10))")

        @assert abs(e1 - e2) / e1 < 1e-10 "perturbed warm start gave different e: $e1 vs $e2"
        @assert abs(p1 - p2) / p1 < 1e-10 "perturbed warm start gave different p"
        @assert abs(T1 - T2) / T1 < 1e-10 "perturbed warm start gave different T"
    end
    println("PASS")

    # ── Test 7: Newton convergence history ────────────────────────────────────
    header("Test 7: Newton convergence history  (verbose, cold start)")
    let
        Mx7, My7 = momentum_at(eos, 1.0, 0.66, θ34)
        pa = make_particle(; S_smooth=1.0, Mx_smooth=Mx7, My_smooth=My7)
        StochSPH.solve_eos!(pa, eos; verbose=true)
    end
    println("PASS")

    # ── Test 8: dsrel/de = srel/(e+p)  (thermodynamic identity) ───────────────
    #
    # From srel = (e+p)/Trel and dTrel/de = cs2·Trel/(e+p):
    #   dsrel/de = (1+cs2)/Trel − cs2/Trel = 1/Trel = srel/(e+p).
    header("Test 8: dsrel/de = srel/(e+p)  (finite-difference check)")
    let δ = 1e-7
        for e_test in [0.1, 1.0, 3.0, 10.0]
            ds_fd = (srel(eos, e_test + δ) - srel(eos, e_test - δ)) / (2δ)
            ds_ana = srel(eos, e_test) / (e_test + pressure(eos, e_test))
            err = abs(ds_fd - ds_ana) / abs(ds_ana)
            println("  e=$e_test  fd=$(round(ds_fd,sigdigits=6))  ana=$(round(ds_ana,sigdigits=6))" *
                    "  rel_err=$(round(err,sigdigits=2))")
            @assert err < 1e-6 "dsrel/de identity violated at e=$e_test, rel_err=$err"
        end
    end
    println("PASS")
end

println("\nAll EOS tests passed (cs² = 1/2, 1/3, 0.2).")

# testsscheme_measure.jl — the measure form of the S-scheme, SPH_SSCHEME_FORM=measure
# (docs/sscheme_plan.tex, "Level 1, amended", N3; src/sscheme.jl): s = S_t − Δ^H, measure
# ρ(s) = e^s s^(−b_ρ)(1 − b_ρ/s) on s > b_ρ, b_ρ = D/2 + 1.
#   1. ∂H/∂s = T_a, ∂H/∂m = v_a, ∂H/∂V = −P_a by central differences of H(s, m, V), to
#      1e-9;
#   2. the map from the energy inverts the map from the label, and the reverse;
#   3. reference values of s, H, T_a, v_a, P_a and the weight ln ρ(s) − ln T_a from state_m
#      of examples/sscheme_ref.py (mpmath, F = 1, at the A and the reference of the fluids
#      below), to 1e-12 relative;
#   4. s − (S_t − Δ_χ − Δ_ℓ + b_ρ ln S_t) is one constant for every state;
#   5. (N3 i) on a grid of (|m|, V): the label increases with S_t on the domain, the domain
#      is one interval, and the label b_ρ + 1e-6 (just above the wall) has a state;
#   6. the weight is −Inf at and below the wall, and a label below it has no state.
ENV["SPH_SSCHEME_FORM"] = "measure"
haskey(ENV, "SPH_SSCHEME_BRHO") && delete!(ENV, "SPH_SSCHEME_BRHO")
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
# the bare scheme (ω: testpositional*.jl); the maps are called without SimParams
haskey(ENV, "SPH_POSITIONAL") || (ENV["SPH_POSITIONAL"] = "0")
using StaticArrays, LinearAlgebra, Printf
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
ok = true
function check(c, msg)
    println(c ? "  ✓ " : "  ✗ FAIL: ", msg)
    global ok &= c
end
rel(a, b) = b == 0 ? abs(a) : abs(a / b - 1)

# The fluids, built as a run builds them (docs/units_plan.tex, "The tests", C3):
# c_s² = 1/2 conformal (A = 1/3), 1/4 at the scale s_Λ = 16, near the states' rest-frame
# entropy densities (A = 1/80).
fluid(c2) = c2 == 0.5 ? conformal_eos(2) : constant_cs2_eos(; d=2, cs2=c2, s_Λ=16.0)

# The constants of the maps, with the reference of the measure form as sscheme_labels! sets
# it: s̄_rel = s_Λ, V̄ = 1/s_Λ; a conformal fluid 1, 1 (it does not enter).
function consts(c2)
    eos = fluid(c2)
    if isfinite(eos.sΛ)
        StochSPH.sscheme_reference!(eos.sΛ, 1 / eos.sΛ)
    else
        StochSPH.sscheme_reference!(1.0, 1.0)
    end
    return StochSPH.SSchemeConsts(eos)
end

function state_St(St, m, V, c)
    r = StochSPH.sscheme_target_entropy(St, m, V, c)
    return StochSPH.sscheme_state(r[1], r[2], V, c)
end
Hof(s, m, V, c, St0) = StochSPH.sscheme_from_label(s, m, V, c, St0).H
d4(f, x, h) = (-f(x + 2h) + 8f(x + h) - 8f(x - h) + f(x - 2h)) / (12h)
println("b_ρ = ", StochSPH.SS_BRHO)

println("1. the derivatives of H(s, m, V)")
for c2 in (0.5, 0.25),
    (St, m, V) in
    ((16.0, 0.0, 1.0), (16.0, 9.0, 1.3), (54.0, 40.0, 0.8), (541.0, 900.0, 1.1),
     (54.0, 300.0, 0.8), (4.0, 2.0, 1.0))

    c = consts(c2)
    st = state_St(St, m, V, c)
    s = st.s
    mv = SVector(m, 0.0)
    eT = abs(d4(x -> Hof(x, mv, V, c, St), s, 1e-3) / st.Ta - 1)
    vx = d4(x -> Hof(s, SVector(x, 0.0), V, c, St), m, 1e-3 * (1 + m))
    vy = d4(x -> Hof(s, SVector(m, x), V, c, St), 0.0, 1e-3 * (1 + m))
    ev = max(abs(vx - st.va), abs(vy))
    eP = abs(-d4(x -> Hof(s, mv, x, c, St), V, 1e-4 * V) / st.Pa - 1)
    check(max(eT, ev, eP) < 1e-9,
          @sprintf("c_s² = %.2f, S_t = %3.0f, |m| = %5.1f (v = %.3f, v_a = %.3f): ∂H/∂s/T_a − 1 %.0e, |∂H/∂m − v_a| %.0e, −∂H/∂V/P_a − 1 %.0e",
                   c2, St, m, st.v, st.va, eT, ev, eP))
end

println("2. the two maps invert each other")
for c2 in (0.5, 0.25),
    (St, m, V) in
    ((16.0, 9.0, 1.3), (54.0, 40.0, 0.8), (541.0, 900.0, 1.1), (54.0, 300.0, 0.8),
     (4.0, 2.0, 1.0))

    c = consts(c2)
    st = state_St(St, m, V, c)
    mv = SVector(m, 0.0)
    back = StochSPH.sscheme_from_energy(st.H, mv, V, c)
    fwd = StochSPH.sscheme_from_label(st.s, mv, V, c, 1.3St)
    check(rel(back.s, st.s) < 1e-13 && rel(fwd.St, St) < 1e-13 && rel(fwd.H, st.H) < 1e-13,
          @sprintf("c_s² = %.2f, S_t = %3.0f, |m| = %5.1f: label from the energy %.0e, S_t from the label (start 1.3 S_t) %.0e, H %.0e",
                   c2, St, m, rel(back.s, st.s), rel(fwd.St, St), rel(fwd.H, st.H)))
end

println("3. reference values (examples/sscheme_ref.py, state_m)")
# (c_s², S_t, |m|, V, s, H, T_a, v_a, P_a, weight), made at A = 1/3 (c_s² = 1/2, s̄_rel = 1)
# and A = 1/80 (c_s² = 1/4, s̄_rel = s_Λ = 16) by
#   SR_CS2=0.5,0.25 SR_A=1/3,1/80 SR_SRELBAR=1,16 python3 examples/sscheme_ref.py ref
ref = [(0.5, 16, 0, 1.0, 16.0, 42.666666666666664, 4.0, 0.0, 21.333333333333332, 7.512334796485259),
       (0.5, 16, 9, 1.3, 16.00638552204022, 38.140345812868084, 3.4453377418344844, 0.15445295184817562, 14.134718940859424, 7.667069077233601),
       (0.5, 54, 40, 0.8, 54.002028075096305, 297.57155188836816, 8.166820220536847, 0.0891505987260421, 183.75345496207905, 41.88199402105065),
       (0.5, 541, 900, 1.1, 541.0014047982562, 8032.227954565437, 22.083748957493302, 0.0748398117365037, 3620.3964200011746, 522.1683763425416),
       (0.5, 30, 200, 0.7, 30.18932682402801, 220.85958217752705, 3.14201633563273, 0.7900962773243622, 44.885947651896146, 20.4392995515973),
       (0.5, 4, 2, 1.0, 4.015378436492163, 5.581390498172762, 1.930331704014426, 0.2169196437338125, 2.573775605352568, -1.0921088133640764),
       (0.25, 16, 0, 1.0, 16.0, 51.2, 3.878787878787879, 0.0, 10.860606060606061, 7.543106455152013),
       (0.25, 16, 9, 1.3, 15.865991777634855, 48.62237726376483, 3.5804530475594976, 0.15115522621994065, 7.711745025512764, 7.508593211304175),
       (0.25, 54, 40, 0.8, 54.717678157053456, 250.2270049878438, 5.620802907853517, 0.12899995513576176, 73.07043780209573, 42.9389707929964),
       (0.25, 541, 900, 1.1, 542.7088459560586, 4155.3438307091565, 9.229314814240345, 0.17467183686693216, 904.4728517955538, 524.7404115285725),
       (0.25, 30, 200, 0.7, 30.290820304805173, 225.20354094904783, 2.360238546989162, 0.8380686020125614, 18.881908375913294, 20.818806900630445),
       (0.25, 4, 2, 1.0, 3.302932053185807, 9.2267170494613, 2.4605246582730147, 0.18441413983922325, 0.9842098633092059, -1.9987647469024004)]
let A = (fluid(0.5).A, fluid(0.25).A)
    check(rel(A[1], 1 / 3) < 1e-15 && rel(A[2], 1 / 80) < 1e-15,
          @sprintf("the fluids' A = %.17g, %.17g, those of the reference values", A...))
end
for (c2, St, m, V, s, H, Ta, va, Pa, wt) in ref
    c = consts(c2)
    st = state_St(float(St), float(m), float(V), c)
    err = maximum((abs(st.s - s) / max(1, abs(s)), rel(st.H, H), rel(st.Ta, Ta),
                   abs(st.va - va), rel(st.Pa, Pa), abs(st.weight - wt) / max(1, abs(wt))))
    check(err < 1e-12,
          @sprintf("c_s² = %.2f, S_t = %3d, |m| = %3d, V = %.1f: largest relative difference %.0e",
                   c2, St, m, V, err))
end

println("4. the relation to the full form: s − (S_t − Δ_χ − Δ_ℓ + b_ρ ln S_t) is a constant")
for c2 in (0.5, 0.25)
    c = consts(c2)
    vals = Float64[]
    for (St, m, V) in
        ((16.0, 9.0, 1.3), (54.0, 40.0, 0.8), (541.0, 900.0, 1.1), (30.0, 200.0, 0.7),
         (4.0, 2.0, 1.0))
        st = state_St(St, m, V, c)
        γ = st.γ
        v = st.v
        Tr = st.Trel
        w = c.n * c.A * Tr^c.n
        full = St - (1.5 * log(2π * V * γ * w * Tr) + 0.5 * log(c.q - v^2)) -
               (1 + log(V) + log(γ) - log(Tr))
        push!(vals, st.s - full - c.bᵨ * log(St))
    end
    check(maximum(vals) - minimum(vals) < 1e-11,
          @sprintf("c_s² = %.2f: the constant %.12f, spread %.0e", c2, vals[1],
                   maximum(vals) - minimum(vals)))
end

println("5. (N3 i) the label increases with S_t, and every label above the wall has a state")
for c2 in (0.5, 0.25)
    c = consts(c2)
    nonmono = 0
    nogap = 0
    noroot = 0
    ncase = 0
    Dmin = Inf
    for mm in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0), V in (0.25, 0.5, 1.0, 2.0, 4.0)
        ncase += 1
        Sts = exp.(range(log(0.3), log(2000.0); length=4000))
        sts = [state_St(St, mm, V, c) for St in Sts]
        oks = [st.ok for st in sts]
        i0 = findfirst(oks)
        if i0 === nothing
            noroot += 1
            continue
        end
        all(oks[i0:end]) || (nogap += 1)                  # the domain is one interval [S*, ∞)
        ss = [st.s for st in sts[i0:end] if st.ok]
        all(diff(ss) .> 0) || (nonmono += 1)
        Dmin = min(Dmin, minimum(st.D for st in sts[i0:end] if st.ok))
        # just above the wall
        r = StochSPH.sscheme_from_label(c.bᵨ + 1e-6, SVector(mm, 0.0), V, c, 10.0)
        r.ok || (noroot += 1)
    end
    check(nonmono == 0 && nogap == 0 && noroot == 0,
          @sprintf("c_s² = %.2f, %d cases (|m| ≤ 100, 1/4 ≤ V ≤ 4): not increasing %d, domain not one interval %d, label b_ρ + 1e-6 without a state %d; smallest 𝒟 on the domain %.3f",
                   c2, ncase, nonmono, nogap, noroot, Dmin))
end

println("6. the wall")
let c = consts(0.25)
    fl = StochSPH.sscheme_from_label(c.bᵨ - 1e-3, SVector(1.0, 0.0), 1.0, c, 10.0)
    check(StochSPH.ss_lnrho(c.bᵨ, c) == -Inf && StochSPH.ss_lnrho(c.bᵨ - 0.1, c) == -Inf &&
              isfinite(StochSPH.ss_lnrho(c.bᵨ + 1e-9, c)) && !fl.ok && fl.weight == -Inf,
          @sprintf("ln ρ(b_ρ) = %s, ln ρ(b_ρ + 1e-9) = %.3f; the label b_ρ − 1e-3: ok = %s",
                   StochSPH.ss_lnrho(c.bᵨ, c), StochSPH.ss_lnrho(c.bᵨ + 1e-9, c), fl.ok))
    n = sscheme_counts()
    println(@sprintf("  counters: %d solves, %.1f Newton steps per solve, %d fallbacks, %d without a state",
                     n.solves, n.iters / max(n.solves, 1), n.fallbacks, n.nostate))
end

ok || error("testsscheme_measure: failures")
println("testsscheme_measure: all passed")

# testpositional.jl — the positional counterterm ω (src/positional.jl; docs/sscheme_plan.tex,
# "Level 2", items H, I), SPH_POSITIONAL=1, a₂ = 0.3.
#
# The kernel from SPH_KERNEL: wc4 (default since 2026-12-07), wc2 or wc6 (each its own table of I₀
# and a₁).
#
# Run once per scheme: SPH_RENORM=sscheme (default here; ω in the label) or
# SPH_RENORM=split (ω in the energy):
#   julia --project=. test/testpositional.jl            (sscheme)      SPH_RENORM=split julia --project=. test/testpositional.jl
#
#   0. the table: I₀ at the reference values of item H; the interpolant's derivative against
#      a central difference;
#   1. ∂H/∂(label) = T_a, ∂H/∂m = v_a, −∂H/∂V = P_a by central differences of H with ω on,
#      c_s² = 1/2, 1/4, S_t = 4 to 541, in motion;
#   2. the inverse (from the energy) of the map from the label, with ω on;
#   3. (sscheme) N3 (i) with ω: the label increases with S_t on the domain, and the label
#      b_ρ + 1e-6 has a state.
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "sscheme")
ENV["SPH_POSITIONAL"] = "1"
ENV["SPH_POSITIONAL_A2"] = "0.3"
using StaticArrays, LinearAlgebra, Printf, Random
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
# the exact form is tabulated for c_s² = 1/2 only
const CS2S = (StochSPH.SSCHEME && StochSPH.SS_FORM === :exact) ? (0.5,) : (0.5, 0.25)
ok = true
function check(c, msg)
    println(c ? "  ✓ " : "  ✗ FAIL: ", msg)
    global ok &= c
end
rel(a, b) = b == 0 ? abs(a) : abs(a / b - 1)
d4(f, x, h) = (-f(x + 2h) + 8f(x + h) - 8f(x - h) + f(x - 2h)) / (12h)
# V/h² = 1/4 at V = 1, as in the runs (V/h² = 1/N_h = 0.22 at h/a = 2)
StochSPH.POS_H[] = 2.0
const KERNEL = get(ENV, "SPH_KERNEL", "wc2")
StochSPH.positional_kernel!(KERNEL == "wc4" ? StochSPH.WendlandC4_2D() :
                            KERNEL == "wc6" ? StochSPH.WendlandC6_2D() :
                            StochSPH.WendlandC2_2D())
println("scheme: ", StochSPH.SSCHEME ? "sscheme (form $(StochSPH.SS_FORM))" : "split",
        ";  kernel ", KERNEL, ", a₁ = ", round(StochSPH.POS_A1[]; digits=6),
        ", a₂ = ", StochSPH.POS_A2, ", h = ", StochSPH.POS_H[])

println("0. the table of I₀")
# the reference values of examples/i0_table.py (direct quadrature)
let ref = KERNEL == "wc4" ?
          [(3.89, -1.1865), (16.4, -4.2748), (18.0, -4.5261), (60.0, -8.4818),
           (179.0, -13.5046)] :
          KERNEL == "wc6" ?
          [(3.89, -1.4506), (16.4, -5.1674), (18.0, -5.4642), (60.0, -10.0077),
           (179.0, -15.4440)] :
          [(3.89, -0.9791), (16.4, -3.6480), (18.0, -3.8777), (60.0, -7.7547),
           (179.0, -13.3240)]
    e = maximum(abs(StochSPH.i0_eval(s)[1] - r) for (s, r) in ref)
    ed = maximum(abs(d4(x -> StochSPH.i0_eval(exp(x))[1], log(s), 1e-4) -
                     StochSPH.i0_eval(s)[2]) for s in (0.05, 0.7, 3.3, 47.0, 2e4))
    check(e < 2e-4 && ed < 1e-9,
          @sprintf("I₀ at the reference values (examples/i0_table.py) to %.0e; dI₀/dln σ of the interpolant to %.0e",
                   e, ed))
end

if StochSPH.SSCHEME
    # the fluids, built as a run builds them: c_s² = 1/2 conformal, 1/4 at the scale
    # s_Λ = 16 (the states' entropy densities); the reference of the measure form as
    # sscheme_labels! sets it, s̄_rel = s_Λ, V̄ = 1/s_Λ (a conformal fluid: 1, 1)
    function consts(c2)
        if c2 == 0.5
            eos = conformal_eos(2)
            StochSPH.sscheme_reference!(1.0, 1.0)
        else
            eos = constant_cs2_eos(; d=2, cs2=c2, s_Λ=16.0)
            StochSPH.sscheme_reference!(eos.sΛ, 1 / eos.sΛ)
        end
        return StochSPH.SSchemeConsts(eos)
    end
    function state_St(St, m, V, c)
        r = StochSPH.sscheme_target_entropy(St, m, V, c)
        return StochSPH.sscheme_state(r[1], r[2], V, c)
    end
    Hof(s, m, V, c, St0) = StochSPH.sscheme_from_label(s, m, V, c, St0).H
    println("1. the derivatives of H(s, m, V) with ω")
    for c2 in CS2S,
        (St, m, V) in
        ((16.0, 0.0, 1.0), (16.0, 9.0, 1.3), (54.0, 40.0, 0.8), (541.0, 900.0, 1.1),
         (54.0, 300.0, 0.8), (4.0, 2.0, 1.0))

        c = consts(c2)
        st = state_St(St, m, V, c)
        s = st.s
        mv = SVector(m, 0.0)
        if !st.ok
            println(@sprintf("  (c_s² = %.2f, S_t = %.0f: no state, the label is at or below the wall)",
                             c2, St))
            continue
        end
        eT = abs(d4(x -> Hof(x, mv, V, c, St), s, 1e-3) / st.Ta - 1)
        vx = d4(x -> Hof(s, SVector(x, 0.0), V, c, St), m, 1e-3 * (1 + m))
        vy = d4(x -> Hof(s, SVector(m, x), V, c, St), 0.0, 1e-3 * (1 + m))
        eP = abs(-d4(x -> Hof(s, mv, x, c, St), V, 1e-4 * V) / st.Pa - 1)
        o = StochSPH.positional_omega(St / c.n, V)
        check(max(eT, abs(vx - st.va), abs(vy), eP) < 1e-8,
              @sprintf("c_s² = %.2f, S_t = %3.0f, |m| = %5.1f (ω = %+.3f, ν_* = %.3f): T_a %.0e, v_a %.0e, P_a %.0e",
                       c2, St, m, o.ω, o.ν, eT, max(abs(vx - st.va), abs(vy)), eP))
    end
    println("2. the inverse")
    for c2 in CS2S,
        (St, m, V) in
        ((16.0, 9.0, 1.3), (54.0, 40.0, 0.8), (541.0, 900.0, 1.1), (4.0, 2.0, 1.0))

        c = consts(c2)
        st = state_St(St, m, V, c)
        mv = SVector(m, 0.0)
        st.ok || continue
        back = StochSPH.sscheme_from_energy(st.H, mv, V, c)
        fl = StochSPH.sscheme_from_label(st.s, mv, V, c, 1.3St)
        check(abs(back.s - st.s) < 1e-12 * max(1, abs(st.s)) && rel(fl.St, St) < 1e-12,
              @sprintf("c_s² = %.2f, S_t = %3.0f: label %.0e, S_t %.0e", c2, St,
                       abs(back.s - st.s), rel(fl.St, St)))
    end
    println("3. (N3 i) with ω: the label increases with S_t, and every label above the wall has a state")
    for c2 in CS2S
        c = consts(c2)
        bad = 0
        Dmin = Inf
        n = 0
        for mm in (0.0, 1.0, 10.0, 100.0), V in (0.25, 1.0, 4.0)
            n += 1
            sts = [state_St(St, mm, V, c)
                   for St in exp.(range(log(0.5), log(2000.0); length=3000))]
            i0 = findfirst(st -> st.ok, sts)
            if i0 === nothing
                bad += 1
                continue
            end
            ss = [st.s for st in sts[i0:end] if st.ok]
            (all(st -> st.ok, sts[i0:end]) && all(diff(ss) .> 0)) || (bad += 1)
            Dmin = min(Dmin, minimum(st.D for st in sts[i0:end] if st.ok))
            if StochSPH.SS_MEASURE
                StochSPH.sscheme_from_label(c.bᵨ + 1e-6, SVector(mm, 0.0), V, c, 10.0).ok ||
                    (bad += 1)
            end
        end
        check(bad == 0,
              @sprintf("c_s² = %.2f: %d cases, %d failing; smallest 𝒟 %.3f", c2, n, bad,
                       Dmin))
    end
else
    # the fluids, built as a run builds them: c_s² = 1/2 conformal, 1/4 at the scale
    # s_Λ = 2 (T = Λ = √2 among the states' temperatures); split's V̄ = 1/s_Λ
    fluid(c2) = c2 == 0.5 ? conformal_eos(2) : constant_cs2_eos(; d=2, cs2=c2, s_Λ=2.0)
    fwd(u, m, V, eos) = StochSPH.split_forward(u, u / V, m / V, 1.0, eos)
    Hof(u, m, V, eos) = u * fwd(u, m, V, eos).HS
    function target_um(T, v, V, eos)
        c = StochSPH.SplitConsts(eos)
        γ = 1 / sqrt(1 - v^2)
        return c.n * c.A * V * γ^c.n * T^(c.n - 1), c.n * c.A * V * γ^(c.n + 2) * T^c.n * v
    end
    println("1. the fields of the forward map with ω (central differences of H)")
    for c2 in CS2S,
        (T, v, V) in ((3.0, 0.0, 4.0), (3.0, 0.8, 4.0), (1.7, 0.95, 0.5), (2.0, 0.5, 1.3),
                      (0.75, 0.3, 1.0))

        eos = fluid(c2)
        u, mm = target_um(T, v, V, eos)
        m = SVector(mm * 0.6, mm * 0.8)
        st = fwd(u, m, V, eos)
        hu = 1e-5 * u
        hm = 1e-5 * (norm(m) + u * T * 1e-2)
        hV = 1e-5 * V
        dHu = (Hof(u + hu, m, V, eos) - Hof(u - hu, m, V, eos)) / (2hu)
        dHm = SVector((Hof(u, m + SVector(hm, 0.0), V, eos) -
                       Hof(u, m - SVector(hm, 0.0), V, eos)) / (2hm),
                      (Hof(u, m + SVector(0.0, hm), V, eos) -
                       Hof(u, m - SVector(0.0, hm), V, eos)) / (2hm))
        dHV = (Hof(u, m, V + hV, eos) - Hof(u, m, V - hV, eos)) / (2hV)
        eT = rel(st.T, dHu)
        ex = norm(st.v - dHm) / max(norm(dHm), 1e-3)
        eP = abs(st.p + dHV) / abs(dHV)
        o = StochSPH.positional_omega(u / (1 + 1 / c2), V)
        check(max(eT, ex, eP) < 1e-7,
              @sprintf("c_s² = %.2f, u = %6.1f, v = %.2f (ω = %+.3f, ν_* = %.3f): ∂H/∂u = T to %.1e, ∂H/∂m = ẋ to %.1e, −∂H/∂V = P to %.1e",
                       c2, u, v, o.ω, o.ν, eT, ex, eP))
    end
    println("2. the inverse of the forward map with ω")
    for c2 in CS2S
        eos = fluid(c2)
        worst = 0.0
        nst = 0
        rng = Xoshiro(3)
        for sa in (8.0, 16.0, 54.0, 541.0), γ in (1.0, 1.5, 4.0)
            v = sqrt(1 - 1 / γ^2)
            c = StochSPH.SplitConsts(eos)
            # the label sa at V = 1 (V/h² = 1/4, as in the runs), whatever A
            V = 1.0
            T = (sa / (c.n * c.A * γ^c.n * V))^(1 / (c.n - 1))
            u, mm = target_um(T, v, V, eos)
            ϕ = 2π * rand(rng)
            m = mm * SVector(cos(ϕ), sin(ϕ))
            st = fwd(u, m, V, eos)
            isfinite(st.T) || continue
            ui, xd, TH = StochSPH.split_inverse(u * st.HS, m, V, eos)
            worst = max(worst, abs(ui - u) / u)
            nst += 1
        end
        check(worst < 1e-10,
              @sprintf("c_s² = %.2f: %d states, max |u(H)/u − 1| = %.1e", c2, nst, worst))
    end
end
ok || error("testpositional: failures")
println("testpositional: all passed")

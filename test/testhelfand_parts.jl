# testhelfand_parts.jl — the parts of the Helfand moment (SR_RECORD_PARTS; hmc.jl,
# ideal_parts, HP_ROWS; docs/helfand_moments.tex, sec:parts).
#
#   1. the balance: over steps of the ideal step and the stochastic step, the accumulated
#      moment (rows 1:4) equals kinetic + arrangement + pressure fluctuations + moves;
#   2. the part "other": the force of the step is of the pair form (eq. eom), to roundoff;
#   3. the energy transfers ε_{a←b} (eq. epspair): the change of each particle's energy in
#      one step against δt Σ_b ε_{a←b} at the two kicks, with an error falling as δt²;
#   4. eq. hdVdh: tr M_a − 2V_a = −h ∂V_a/∂h, against a central difference in h.
#
# Run: julia --project=. test/testhelfand_parts.jl
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testhelfand_parts.jl — the parts of the Helfand moment")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

# A jittered lattice at h/a = 3 with thermal momenta (the heat bath of the HMC start)
function config(; seed=1, h_a=3.0, L=45.0)
    eos = conformal_eos(2; η_by_s=0.2)
    params, ps, cl, eos = setup_ic(5.0, h_a, eos, (x, y) -> 4.0, (x, y) -> SVector(0.0, 0.0);
                                   L, lattice=:hex, phys_dim=2, jitter=0.3, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    T = ps[1].T
    tg = S.HMCTarget(1 / T, ps[1].v / T, params.vol, eos)
    S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(seed); nmh=40)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return params, ps, cl, eos
end

println("\n── 1, 2. the balance, and the part other ──")
let (params, ps, cl, eos) = config()
    N = length(ps)
    dt = 0.1 * params.h / sqrt(0.5)
    dotm = zeros(SVector{2,Float64}, N)
    G = zeros(4)
    hp = zeros(S.HP_ROWS)
    opts = StochOptions(; diss=:quads, qmoves=:tri)
    rngs = [Xoshiro(1000 + a) for a in 1:N]
    rng = Xoshiro(7)
    for n in 1:20
        S.leapfrog_step!(ps, params, cl, dt, eos, dotm; hg=G, hp)
        a = stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs, flip=isodd(n), step=n)
        G .+= a.hg
        hp[17:20] .+= a.hg
    end
    parts = hp[1:4] + hp[5:8] + hp[9:12] + hp[17:20]
    scale = maximum(abs, hp[5:8])
    e = maximum(abs, G - parts) / scale
    check("balance: total = kinetic + arrangement + fluctuations + moves", e < 1e-10,
          @sprintf("%.1e of the arrangement part (20 steps, triangles)", e))
    eo = maximum(abs, hp[13:16]) / scale
    check("other: the force is of the pair form", eo < 1e-10, @sprintf("%.1e", eo))
    @printf("  parts (xy): kinetic %+.4e  arrangement %+.4e  fluctuations %+.4e  moves %+.4e\n",
            hp[2], hp[6], hp[10], hp[18])
end

println("\n── 3. the energy transfers ──")
# ε_{a←b} per particle at the present state, with the velocities v
function eps_sum(ps, params, cl, v)
    nl = S.neighbor_list!(cl, ps, params.h)
    out = zeros(length(ps))
    for a in eachindex(ps)
        pSa = ps[a].p * ps[a].V^2
        for b in S.neighbors(nl, a)
            b == a && continue
            r = S.minimum_image(ps[a].x - ps[b].x, params.L)
            rm = norm(r)
            rm >= 2params.h && continue
            g = S.kernel_gradW(r, rm, params.h, params.kernel)
            out[a] -= dot(g, ps[b].p * ps[b].V^2 * v[a] + pSa * v[b])
        end
    end
    return out
end
let (params, ps, cl, eos) = config(; seed=3)
    N = length(ps)
    x0 = [q.x for q in ps]
    m0 = [q.m for q in ps]
    E0 = [q.H for q in ps]
    errs = Float64[]
    for f in (0.02, 0.01)
        dt = f * params.h / sqrt(0.5)
        S.setm!(ps, m0)
        S.setx!(ps, params, cl, x0)
        S.particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
        v = [q.v for q in ps]
        ε0 = eps_sum(ps, params, cl, v)
        S.leapfrog_step!(ps, params, cl, dt, eos, zeros(SVector{2,Float64}, N))
        S.particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
        v1 = [q.v for q in ps]
        ε1 = eps_sum(ps, params, cl, v1)
        dE = [q.H for q in ps] - E0
        pred = dt * (ε0 + ε1) / 2
        push!(errs, maximum(abs, dE - pred) / maximum(abs, dE))
    end
    r = errs[1] / errs[2]
    check("ΔE_a in a step against δt Σ_b ε_{a←b} (trapezoid), error ∝ δt²",
          errs[2] < 1e-3 && 3.0 < r < 5.0,
          @sprintf("relative error %.2e at δt, %.2e at δt/2 (ratio %.2f)", errs..., r))
end

println("\n── 4. tr M_a − 2V_a = −h ∂V_a/∂h ──")
# by brute force over the pairs (the identity is a property of the kernel functions)
function volumes(ps, L, h, K)
    n = zeros(length(ps))
    trM = zeros(length(ps))
    for a in eachindex(ps), b in eachindex(ps)
        r = S.minimum_image(ps[a].x - ps[b].x, L)
        rm = norm(r)
        rm >= 2h && continue
        n[a] += S.kernel_W(rm, h, K)
        b == a && continue
        trM[a] -= dot(r, S.kernel_gradW(r, rm, h, K))
    end
    V = 1 ./ n
    return V, V .^ 2 .* trM
end
for kern in ("wc4", "wc6")
    let (params, ps, cl, eos) = config(; seed=5)
        K = kern == "wc4" ? S.WendlandC4_2D() : S.WendlandC6_2D()
        h = params.h
        V0, trM = volumes(ps, params.L, h, K)
        δ = 1e-5
        Vp, _ = volumes(ps, params.L, h * (1 + δ), K)
        Vm, _ = volumes(ps, params.L, h * (1 - δ), K)
        hdV = (Vp - Vm) / (2δ)
        e = maximum(abs, trM - 2V0 + hdV) / maximum(abs, hdV)
        check("eq. hdVdh, $kern", e < 1e-6,
              @sprintf("max |tr M − 2V + h∂V/∂h| / max |h∂V/∂h| = %.1e (spread of Δ^ii: %.2e)",
                       e, std(trM ./ V0 .- 2)))
    end
end

println("\n$npass passed, $nfail failed")
nfail == 0 || exit(1)

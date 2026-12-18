# testcellframe.jl — the choice of the sets in the frame of a cell (docs/cell_frame.tex, C0).
#
#   1. the rule sectors: on the hexagonal lattice at rest every anchor has a set, its partners
#      in three different sectors, the anchor inside with every weight > 0.1;
#   2. the velocity of a cell: on a uniform lattice at v = 0.8 it is the fluid's, and for the
#      conformal fluid it is (3 − √(9 − 8x²))/2x, x = |M_C|/E_C;
#   3. an accepted move of a set leaves the totals of its cell unchanged to roundoff, and the
#      selection run again gives the same partners (both moves, the sets of four and the
#      triangles, at rest and at v = 0.8, on a jittered lattice at the heat-bath state);
#   4. the frame stretches: at v = 0.8 the sets of the cell frame have extents a/√γ along the
#      flow and a√γ transverse in the lab (ratio 1/γ), those of the lab frame are round.
#
# Run: julia --project=. -t 4 test/testcellframe.jl
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testcellframe.jl — the sets in the frame of a cell (C0)")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

function config(s0, v; jitter=0.0, seed=1, ηs=0.2)
    eos = conformal_eos(2; η_by_s=ηs)
    tg0 = S.target_state(s0, v, eos)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> tg0.γ * s0,
                                   (x, y) -> tg0.M0; L=45.0, lattice=:hex, phys_dim=2,
                                   jitter, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    if jitter > 0
        S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(seed + 100))
        tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
        S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(seed); nmh=40)
        particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
    end
    V = [pa.V for pa in ps]
    e = [S.particle_energy(pa, eos) for pa in ps]
    m = [pa.m for pa in ps]
    Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in eachindex(ps)]
    return params, ps, cl, eos, V, e, m, Sc
end

so_of(rule, frame) = (rule=rule, frame=frame, R=5.0, when=:turn)        # R = h (h = 5)

println("\n── 1. the rule sectors on the lattice ──")
let (params, ps, cl, eos, V, e, m, Sc) = config(4.0, 0.0)
    nl = S.neighbor_list!(cl, ps, params.h)
    so = so_of(:sectors, :lab)
    nset = 0
    bad = 0
    for a in eachindex(ps)
        pr = S.select_partners(a, ps, nl, params, deg2rad(10.0), so, e, m, V, eos, 2)
        pr === nothing && continue
        nset += 1
        r1, r2, r3 = pr[2]
        T = S.tri(r1, r2, r3)
        o = zero(r1)
        λ = (S.tri(o, r2, r3) / T, S.tri(r1, o, r3) / T, S.tri(r1, r2, o) / T)
        sec = [min(floor(Int, mod(atan(r[2], r[1]) - deg2rad(10.0), 2π) / (2π / 3)), 2)
               for r in pr[2]]
        (minimum(λ) > 0.1 && sort(sec) == [0, 1, 2]) || (bad += 1)
    end
    check("every anchor has a set, one partner per sector, weights > 0.1",
          nset == length(ps) && bad == 0, "$nset of $(length(ps)) anchors, $bad bad")
end

println("\n── 2. the velocity of a cell ──")
let (params, ps, cl, eos, V, e, m, Sc) = config(4.0, 0.8)
    nl = S.neighbor_list!(cl, ps, params.h)
    vC = S.cell_velocity(1, ps, nl, params.L, params.h, e, m, V, eos, 2)
    check("uniform lattice at v = 0.8: the cell moves with its particles",
          norm(vC - ps[1].v) < 1e-10,
          @sprintf("|v_C| = %.12f, |v_a| = %.12f", norm(vC), norm(ps[1].v)))
    # the conformal check on the totals of a jittered, heat-bathed cell
    params, ps, cl, eos, V, e, m, Sc = config(4.0, 0.8; jitter=0.3, seed=3)
    nl = S.neighbor_list!(cl, ps, params.h)
    errs = Float64[]
    for a in 1:37:length(ps)
        vC = S.cell_velocity(a, ps, nl, params.L, params.h, e, m, V, eos, 2)
        E = 0.0
        M = zero(SVector{2,Float64})
        for b in S.neighbors(nl, a)
            norm(S.minimum_image(ps[b].x - ps[a].x, params.L)) < params.h || continue
            E += e[b]
            M += m[b]
        end
        x = norm(M) / E
        push!(errs, abs(norm(vC) - (3 - sqrt(9 - 8x^2)) / (2x)))
    end
    check("conformal: |v_C| = (3 − √(9 − 8x²))/2x", maximum(errs) < 1e-9,
          @sprintf("max error %.1e over %d cells", maximum(errs), length(errs)))
end

println("\n── 3. a move leaves the cell and the choice unchanged ──")
for v in (0.0, 0.8), K in (4, 3)
    params, ps, cl, eos, V, e, m, Sc = config(4.0, v; jitter=0.3, seed=11)
    nl = S.neighbor_list!(cl, ps, params.h)
    so = so_of(:sectors, :cell)
    tu = (; particles=ps, nl, params, so, eos, d=2, K, θfix=deg2rad(10.0))
    rng = Xoshiro(5)
    dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    kinds = K == 4 ? (:visc, :bath) : (:visc,)
    for kind in kinds
        worst = 0.0
        same = 0
        nmoved = 0
        for a in 1:23:length(ps)
            q = S.turn_quad(a, tu, e, m, V, rng)
            q === nothing && continue
            vC0 = S.cell_velocity(a, ps, nl, params.L, so.R, e, m, V, eos, 2)
            cells = [b for b in S.neighbors(nl, a)
                     if norm(S.minimum_image(ps[b].x - ps[a].x, params.L)) < so.R]
            E0 = sum(e[cells])
            M0 = sum(m[cells])
            all(c -> c in cells, q.p) || error("a partner outside the cell")
            ok = false
            for _ in 1:50
                qs = S.quad_state(q, e, m, V, eos, 2; bath=(kind === :bath))
                qs === nothing && break
                if kind === :visc
                    ok, _, _ = S.quad_visc_move!(e, m, Sc, V, q, qs, dt, eos, rng)
                else
                    ok = S.quad_bath_move!(e, m, Sc, V, q, qs, eos, rng)
                end
                ok && break
            end
            ok || continue
            nmoved += 1
            dE = abs(sum(e[cells]) - E0) / E0
            dM = norm(sum(m[cells]) - M0) / E0
            vC1 = S.cell_velocity(a, ps, nl, params.L, so.R, e, m, V, eos, 2)
            worst = max(worst, dE, dM, norm(vC1 - vC0))
            q2 = S.turn_quad(a, (; tu..., θfix=deg2rad(10.0)), e, m, V, rng)
            (q2 !== nothing && q2.p == q.p) && (same += 1)
        end
        check(@sprintf("v = %.1f, K = %d, %s: cell totals and v_C unchanged, the same partners",
                       v, K, kind), worst < 1e-12 && same == nmoved,
              @sprintf("%d moves, worst change %.1e, same partners %d", nmoved, worst, same))
    end
end

println("\n── 4. the frame stretches ──")
# the principal extents of a set (the second moment of its vertices about their centre),
# along and transverse to the flow (x)
function extents(q)
    rs = q.r
    c = sum(rs) / length(rs)
    sxx = sum((r[1] - c[1])^2 for r in rs)
    syy = sum((r[2] - c[2])^2 for r in rs)
    return sqrt(sxx / syy)
end
let (params, ps, cl, eos, V, e, m, Sc) = config(4.0, 0.8; jitter=0.3, seed=7)
    nl = S.neighbor_list!(cl, ps, params.h)
    γ = 1 / sqrt(1 - 0.8^2)
    ratio = Dict{Symbol,Float64}()
    for frame in (:lab, :cell)
        so = so_of(:sectors, frame)
        tu = (; particles=ps, nl, params, so, eos, d=2, K=3, θfix=nothing)
        rng = Xoshiro(9)
        rs = Float64[]
        for a in eachindex(ps)
            q = S.turn_quad(a, tu, e, m, V, rng)
            q === nothing || push!(rs, extents(q))
        end
        ratio[frame] = exp(mean(log.(rs)))
    end
    @printf("  extent along/transverse in the lab: lab frame %.3f, cell frame %.3f (1/γ = %.3f)\n",
            ratio[:lab], ratio[:cell], 1 / γ)
    check("cell frame: extent ratio along/transverse in the lab ≈ 1/γ (the note: a/√γ by a√γ)",
          abs(ratio[:cell] - 1 / γ) < 0.06 && abs(ratio[:lab] - 1) < 0.06,
          @sprintf("cell %.3f, lab %.3f", ratio[:cell], ratio[:lab]))
end

println("\n$npass passed, $nfail failed")
nfail == 0 || exit(1)

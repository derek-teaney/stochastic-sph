# testsstar.jl — the short star (docs/short_star.tex, S0).
#
#   1. the faces: Σ_b A_ab r_abᵀ = V_a 𝟙 for every star, both weights;
#   2. an accepted stress move or redraw leaves the totals of its star unchanged to roundoff,
#      so the state of the star formed again is the same (at rest and at v = 0.8);
#   3. an accepted redraw leaves the nine moments Θ = Σ_c u_c g_cᵀ unchanged;
#   4. on a star of four the redraw is the heat bath of the sets of four (quad_bath_move!):
#      the new residual is a_c u′, its weight ½A(u′·χ⁻¹u′ − u·χ⁻¹u), and u′ ~ N(0, χ/A);
#   5. the redraw of four members drawn from the star keeps the star's totals and nine moments
#      (its acceptance at s_a ≈ 60 and 15).
#
# Run: julia --project=. -t 4 test/testsstar.jl
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testsstar.jl — the short star (S0)")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

# a configuration at the heat-bath state (draw, then hybrid Monte Carlo), as testcellframe.jl
function config(s0, v; seed=1, ηs=0.2)
    eos = conformal_eos(2; η_by_s=ηs)
    tg0 = S.target_state(s0, v, eos)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> tg0.γ * s0,
                                   (x, y) -> tg0.M0; L=45.0, lattice=:hex, phys_dim=2,
                                   jitter=0.3, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(seed + 100))
    tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
    S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(seed); nmh=40)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    V = [pa.V for pa in ps]
    e = [S.particle_energy(pa, eos) for pa in ps]
    m = [pa.m for pa in ps]
    Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in eachindex(ps)]
    return params, ps, cl, eos, V, e, m, Sc
end

newbuf() = (e=Float64[], m=SVector{2,Float64}[], S=Float64[], u=SVector{3,Float64}[],
            z=SVector{3,Float64}[])
totals(st, e, m) = (sum(e[c] for c in st.p), sum(m[c] for c in st.p))
uvec(st, e, m) = [SVector(e[c], m[c][1], m[c][2]) for c in st.p]

println("\n── 1. the faces ──")
for (Rs, wt) in ((2.0, :kernel), (1.5, :flat), (2.5, :kernel))
    ENV["SR_SSTAR_R"] = string(Rs)
    ENV["SR_SSTAR_WEIGHT"] = string(wt)
    params, ps, cl, eos, V, e, m, Sc = config(4.0, 0.0)
    stars = S.build_sstars(ps, params, cl, V)
    err = 0.0
    for st in stars
        a = st.p[1]
        X = sum(st.A[k] * st.r[k]' for k in eachindex(st.p))
        err = max(err, maximum(abs.(X - V[a] * I)) / V[a])
        trM = sum(st.w[k] * dot(st.r[k], st.r[k]) for k in eachindex(st.p))
        err = max(err, abs(trM - 2))
    end
    nmem = mean(length(st.p) for st in stars)
    check("R_s = $Rs a, $wt: Σ_b A_ab r_abᵀ = V_a 𝟙 and tr 𝓜 = 2", err < 1e-12,
          @sprintf("max error %.1e, mean members %.2f", err, nmem))
end

println("\n── 2, 3. the moves conserve the totals and the moments ──")
ENV["SR_SSTAR_R"] = "2.0"
ENV["SR_SSTAR_WEIGHT"] = "kernel"
for v in (0.0, 0.8)
    params, ps, cl, eos, V, e, m, Sc = config(25.0, v)      # s_a ≈ 60
    stars = S.build_sstars(ps, params, cl, V)
    rng = Xoshiro(5)
    buf = newbuf()
    for kind in (:stress, :redraw)
        dtot = 0.0
        dstate = 0.0
        dΘ = 0.0
        nacc = 0
        ntry = 0
        for a in 1:200
            st = stars[a]
            st.Gi === nothing && continue
            qs = S.sstar_state(st, e, m, V, eos, 2; bath=true)
            qs === nothing && continue
            E0, M0 = totals(st, e, m)
            Θ0 = S.sstar_theta(st, uvec(st, e, m))
            ntry += 1
            if kind === :stress
                ok, _, _ = S.sstar_stress_move!(e, m, Sc, V, st, qs, 0.02, eos, rng, buf)
            else
                ok = S.sstar_redraw_move!(e, m, Sc, V, st, qs, eos, rng, buf)
            end
            ok || continue
            nacc += 1
            E1, M1 = totals(st, e, m)
            dtot = max(dtot, abs(E1 - E0) / E0, norm(M1 - M0) / E0)
            qs2 = S.sstar_state(st, e, m, V, eos, 2; bath=true)
            dstate = max(dstate, abs(qs2.coef.T - qs.coef.T) / qs.coef.T,
                         norm(qs2.coef.v - qs.coef.v))
            if kind === :redraw
                Θ1 = S.sstar_theta(st, uvec(st, e, m))
                dΘ = max(dΘ, maximum(abs.(Θ1 - Θ0)) / E0)
            end
        end
        check("v = $v, $kind: totals of the star unchanged", nacc > 20 && dtot < 1e-13,
              @sprintf("%d of %d accepted, max change %.1e", nacc, ntry, dtot))
        check("v = $v, $kind: the state formed again is the same", dstate < 1e-10,
              @sprintf("max change of T_rel, v %.1e", dstate))
        kind === :redraw && check("v = $v, redraw: the nine moments unchanged", dΘ < 1e-13,
                                  @sprintf("max change %.1e (over E)", dΘ))
    end
end

println("\n── 4. on a star of four the redraw is the heat bath ──")
let (params, ps, cl, eos, V, e, m, Sc) = config(25.0, 0.8)
    stars = S.build_sstars(ps, params, cl, V)

    # the first star whose first four members make a star with a state and a regular G
    st = nothing
    qs = nothing
    for st0 in stars
        p4 = st0.p[1:4]
        r4 = st0.r[1:4]
        Gi = S.sstar_Gi(r4, V, p4)
        Gi === nothing && continue
        st = S.ShortStar(p4, r4, st0.w[1:4], st0.A[1:4], Gi)
        qs = S.sstar_state(st, e, m, V, eos, 2; bath=true)
        qs === nothing || break
    end
    p4 = st.p
    r4 = st.r
    q = S.quad_geometry(Tuple(p4), Tuple(r4), V)
    χ = qs.χ

    # the present residual and the heat bath's u = Σ (a_c/V_c) u_c / A
    u = uvec(st, e, m)
    ΘGi = S.sstar_theta(st, u) * st.Gi
    ρ = [u[k] - V[p4[k]] * (ΘGi * SVector(1.0, r4[k]...)) for k in 1:4]
    ub = sum((q.a[k] / V[p4[k]]) * u[k] for k in 1:4) / q.A
    err = maximum(norm(ρ[k] - q.a[k] * ub) for k in 1:4) / norm(ub)
    check("the residual of the fit is a_c u (quad_bath_move!)", err < 1e-10,
          @sprintf("max relative difference %.1e", err))

    # the fresh residuals: ρ′_c = a_c u′, u′ ~ N(0, χ/A), the weight ½A(u′χ⁻¹u′ − uχ⁻¹u)
    rng = Xoshiro(11)
    nd = 40000
    U = zeros(3, nd)
    errdir = 0.0
    errw = 0.0
    for j in 1:nd
        z = [sqrt(V[c]) * (χ.L * SVector(randn(rng), randn(rng), randn(rng))) for c in p4]
        ZGi = S.sstar_theta(st, z) * st.Gi
        ρ′ = [z[k] - V[p4[k]] * (ZGi * SVector(1.0, r4[k]...)) for k in 1:4]
        u′ = sum((q.a[k] / V[p4[k]]) * ρ′[k] for k in 1:4) / q.A
        U[:, j] = u′
        errdir = max(errdir, maximum(norm(ρ′[k] - q.a[k] * u′) for k in 1:4) / norm(u′))
        w1 = 0.5 * sum((dot(ρ′[k], χ.Ci * ρ′[k]) - dot(ρ[k], χ.Ci * ρ[k])) / V[p4[k]] for k in 1:4)
        w2 = 0.5 * q.A * (dot(u′, χ.Ci * u′) - dot(ub, χ.Ci * ub))
        errw = max(errw, abs(w1 - w2) / (abs(w2) + 1))
    end
    check("the new residual is a_c u′", errdir < 1e-10, @sprintf("max %.1e", errdir))
    check("the weight is that of the heat bath", errw < 1e-10, @sprintf("max %.1e", errw))
    C = cov(U; dims=2) * q.A
    χm = χ.L * χ.L'
    rel = maximum(abs.(C - χm) ./ sqrt.(diag(χm) * diag(χm)'))
    check("u′ ~ N(0, χ/A)", rel < 0.03, @sprintf("max deviation %.3f of the covariance", rel))
end

println("\n── 5. the redraw of four members (SR_SSTAR_REDRAW=quads) ──")
for (s0, slab) in ((25.0, "s_a ≈ 60"), (6.25, "s_a ≈ 15")), v in (0.0, 0.8)
    params, ps, cl, eos, V, e, m, Sc = config(s0, v)
    stars = S.build_sstars(ps, params, cl, V)
    rng = Xoshiro(17)
    buf = newbuf()
    dtot = 0.0
    dΘ = 0.0
    nacc = 0
    ntry = 0
    for a in 1:200, _ in 1:10
        st = stars[a]
        length(st.p) >= 4 || continue
        qs = S.sstar_state(st, e, m, V, eos, 2; bath=true)
        qs === nothing && continue
        E0, M0 = totals(st, e, m)
        Θ0 = S.sstar_theta(st, uvec(st, e, m))
        ok = S.sstar_quad_redraw!(e, m, Sc, V, st, qs, eos, rng, buf)
        ok === nothing && continue
        ntry += 1
        ok || continue
        nacc += 1
        E1, M1 = totals(st, e, m)
        dtot = max(dtot, abs(E1 - E0) / E0, norm(M1 - M0) / E0)
        dΘ = max(dΘ, maximum(abs.(S.sstar_theta(st, uvec(st, e, m)) - Θ0)) / E0)
    end
    check("$slab, v = $v: four-member redraw keeps the star's totals and nine moments",
          nacc > 20 && dtot < 1e-13 && dΘ < 1e-12,
          @sprintf("%d of %d accepted (%.2f), max change %.1e, %.1e", nacc, ntry, nacc / ntry,
                   dtot, dΘ))
end

println("\n$npass passed, $nfail failed")
nfail == 0 || exit(1)

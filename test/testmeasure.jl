# testmeasure.jl — the integration measure, Liouville (docs/equilibrium_positions.tex,
# Appendix A):
#   1. the vote entropy is S_a − ln T_a, T_a = ∂e_a/∂s_a the bare temperature (finite
#      differences);
#   4. a stochastic step runs and leaves the true entropies S_a(e_a, m_a) in the particles.
#
# (Test 3 compared the Einstein and the Liouville starts, test 2 the defaults of the measure
# and the ideal step: both options were removed on 2026-11-27, docs/focus_plan.tex Q2, Q6.)
using StaticArrays, LinearAlgebra, Printf, Random, Statistics
# tree level (sscheme, the default since 2026-12-07, and split are tested in their own tests): set before src/load.jl
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
quiet(f) = redirect_stdout(f, devnull)
ok = true
function check(c, msg)
    println(c ? "  ✓ " : "  ✗ FAIL: ", msg)
    global ok &= c
end
eos = conformal_eos(2; η_by_s=0.2)

println("1. vote entropy")
e, m, V = 2.0, SVector(0.3, -0.1), 0.7
S = particle_entropy(e, m, V, eos)
δ = 1e-6
# ∂e/∂s at fixed m, V
T = 2δ / (particle_entropy(e + δ, m, V, eos) - particle_entropy(e - δ, m, V, eos))
check(abs(StochSPH.vote_entropy(e, m, V, eos) - (S - log(T))) < 1e-8,
      @sprintf("S − ln T: %.10f vs %.10f", StochSPH.vote_entropy(e, m, V, eos), S - log(T)))

println("4. a stochastic step")
let
    params, ps, cl, _ = quiet(() -> setup_ic(0.05, 2.0, eos, (x, y) -> 3e4,
                                             (x, y) -> SVector(0.0, 0.0); L=0.6,
                                             lattice=:hex))
    quiet(() -> equilibrium_init!(ps, params, cl, eos; rng=Xoshiro(4),
                                  β0=target_state(3e4, 0.0, eos).β0,
                                  β=target_state(3e4, 0.0, eos).β))
    rngs = make_phys_rng(params.N, 5)
    dt = 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    a = stochastic_step!(ps, params, cl, dt, eos, StochOptions(); rng=Xoshiro(6), rngs)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    V = [q.s / q.S for q in ps]
    e = [particle_energy(q, eos) for q in ps]
    err = maximum(abs(ps[i].s - particle_entropy(e[i], ps[i].m, V[i], eos)) / ps[i].s
                  for i in eachindex(ps))
    check(a.stress > 0.5 && a.resid > 0.3,
          @sprintf("acceptances %.3f, %.3f", a.stress, a.resid))
    check(err < 1e-10,
          @sprintf("particle entropies are S_a(e_a, m_a): max relative difference %.1e",
                   err))
end

println(ok ? "testmeasure: PASS" : "testmeasure: FAIL")
ok || exit(1)

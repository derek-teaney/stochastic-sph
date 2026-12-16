# quads_sets.jl — stage F0 of docs/four_particle.tex on equilibrium configurations: the sets
# of four (src/quads.jl) on the positions of a hybrid Monte Carlo start, and the acceptance
# of the two moves there.
#
# Run:  julia --project=nersc examples/quads_sets.jl L h/a seed tag
#   the fluid from the settings, as examples/equilibrium.jl (SR_TRELH, SR_ETABYS,
#   SR_EOS_SIGMA, SPH_KERNEL, ...); the HMC start of the driver (SR_HMC_*).
#
# Writes in SR_OUTDIR (default: the current directory):
#   <tag>_sets.txt   per orientation (fixed 10°, and random per anchor): the number of sets,
#                    the anchors skipped, the counts m_c; the samples of the lever arms
#                    |r_c|/a, the smallest barycentric weight, A V̄/a⁴
#   <tag>_acc.txt    the acceptance of the viscous move and the heat bath per step
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH
using .StochSPH: run_fluid, target_state, setup_fluid, start_run!, rng_stream, rng_streams,
                 build_quads, tri, default_phys_dim
using StaticArrays, LinearAlgebra, Printf, Random, Statistics

L = parse(Float64, ARGS[1])
ha = parse(Float64, ARGS[2])
seed = parse(Int, ARGS[3])
tag = ARGS[4]
out = abspath(setting("SR_OUTDIR", pwd()))
mkpath(out)

fl = run_fluid(; d=default_phys_dim(), h=setting("SR_H"), η_by_s=setting("SR_ETABYS", 0.125),
               ζ_by_s=setting("SR_ZETABYS"))
eos = fl.eos
tgt = target_state(fl.srel0, 0.0, eos)
params, ps, cl, cold = setup_fluid(tgt, eos; h=setting("SR_H"), ha, L, seed)
hmc = (n=setting("SR_HMC_N"), tau=setting("SR_HMC_TAU"),
       dtfac=setting("SR_HMC_DTFAC", 0.35), taujit=setting("SR_HMC_TAUJIT", 0.5))
start_run!(ps, params, cl, eos, tgt, cold, :hmc; seed, L, hmc, label=tag)
particle_volumes!(ps, params, cl)
update_thermodynamics!(ps, eos)
N = params.N
a = params.a
V = [pa.V for pa in ps]
@printf("%s: N = %d, s_a = %.2f, h/a = %.1f\n", tag, N, fl.srel0 * params.vol, ha)

# ── the sets ─────────────────────────────────────────────────────────────────
open(joinpath(out, "$(tag)_sets.txt"), "w") do io
    rngs = rng_streams(seed + 1_000_000, :particles, N)   # the orientations of "random"
    for (lab, kw) in (("fixed10", (θ=deg2rad(10.0), rngs=nothing)),
                      ("random", (θ=0.0, rngs=rngs)))
        for rep in 1:(lab == "random" ? 5 : 1)
            quads, qidx, cnt = build_quads(ps, params, cl, V, kw.θ; rngs=kw.rngs)
            arms = [norm(q.r[k]) / a for q in quads for k in 2:4]
            o = zero(SVector{2,Float64})
            wmin = map(quads) do q
                r1, r2, r3 = q.r[2], q.r[3], q.r[4]
                T = tri(r1, r2, r3)
                minimum((tri(o, r2, r3) / T, tri(r1, o, r3) / T, tri(r1, r2, o) / T))
            end
            AV = [q.A * (q.Vq / 4) / a^4 for q in quads]
            @printf(io, "# %s %d: sets %d of %d (skipped %.4f); m_c mean %.3f sd %.3f, zero %.4f; arms/a mean %.4f; wmin mean %.4f; A Vbar/a^4 mean %.4f\n",
                    lab, rep, length(quads), N, 1 - length(quads) / N, mean(cnt), std(cnt),
                    count(==(0), cnt) / N, mean(arms), mean(wmin), mean(AV))
            println(io, "mc ", join(cnt, " "))
            println(io, "arms ", join(round.(arms; digits=5), " "))
            println(io, "wmin ", join(round.(wmin; digits=5), " "))
            println(io, "AV ", join(round.(AV; digits=5), " "))
            @printf("  %s %d: sets %d of %d, skipped %.4f, m_c %.2f±%.2f (zero %.4f), arms/a %.3f, wmin %.3f\n",
                    lab, rep, length(quads), N, 1 - length(quads) / N, mean(cnt), std(cnt),
                    count(==(0), cnt) / N, mean(arms), mean(wmin))
        end
    end
end

# ── the acceptance of the moves, at the step of the driver ───────────────────
dt = setting("SR_DTFAC") * 0.5 * compute_dt(ps, params, eos; mode=:viscous)
rngs = rng_streams(seed, :particles, N)
rng = rng_stream(seed, :sweeps)
opts = StochOptions(; diss=:quads, qmoves=:both)
dotm = zeros(SVector{2,Float64}, N)
open(joinpath(out, "$(tag)_acc.txt"), "w") do io
    println(io, "# step  acc_visc  acc_bath  guard_visc  guard_bath  (dt = $dt, dt/h = $(dt / params.h))")
    for n in 1:40
        leapfrog_step!(ps, params, cl, dt, eos, dotm)
        r = stochastic_step!(ps, params, cl, dt, eos, opts; rng, rngs, flip=isodd(n))
        @printf(io, "%d %.5f %.5f %.5f %.5f\n", n, r.stress, r.resid, r.gstress, r.gresid)
    end
end
println("wrote ", joinpath(out, "$(tag)_sets.txt"), " and _acc.txt")

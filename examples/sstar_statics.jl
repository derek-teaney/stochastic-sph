# sstar_statics.jl — S1 of docs/short_star.tex: the statics of the short star.
#
# For each candidate (weight, R_s) the distribution over the anchors of: the members n, the
# effective neighbours (Σ_b w_ab)²/Σ_b w_ab², the smaller eigenvalue of 𝓜_a (tr 𝓜_a = 2), the
# condition number of G = Σ_c V_c g_c g_cᵀ (g_c = (1, r_ac/a), lengths in a), and the first
# bond moment |Σ_b w_ab r_ab|/R_s; on the lattice and on configurations equilibrated by hybrid
# Monte Carlo (the draw, then SS_NUPD updates with trajectories of a sound crossing, which move
# the positions) at rest and at v = 0.8.
#
# Writes sstar_statics.txt (quantiles) and sstar_statics.png (histograms) to SR_FIGDIR.
# Run (a compute node): julia --project=. -t 8 examples/sstar_statics.jl
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
using PyPlot
const S = StochSPH

const CANDS = [(:kernel, 2.0), (:flat, 1.5), (:kernel, 2.5), (:flat, 2.5)]
const NUPD = parse(Int, get(ENV, "SS_NUPD", "40"))       # HMC updates

function config(s0, v; equil=true, seed=1)
    eos = conformal_eos(2; η_by_s=0.2)
    tg0 = S.target_state(s0, v, eos)
    params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> tg0.γ * s0,
                                   (x, y) -> tg0.M0; L=45.0, lattice=:hex, phys_dim=2,
                                   jitter=equil ? 0.3 : 0.0, seed)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    if equil
        S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(seed + 100))
        tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
        # hybrid Monte Carlo with trajectories of a sound crossing: the positions move
        dtH = 0.35 * compute_dt(ps, params, eos; mode=:ideal)
        nH = round(Int, params.L[1] / sqrt(cs2(eos)) / dtH)
        S.hmc_equilibrate!(ps, params, cl, eos, tg, Xoshiro(seed); nupdates=NUPD, nsteps=nH,
                           dt=dtH, taujit=0.5)
        particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
    end
    return params, ps, cl
end

# the five statistics of each star
function statics(stars, V, a, Rs)
    out = Dict(k => Float64[] for k in (:n, :neff, :λmin, :condG, :bond))
    for st in stars
        w = st.w[2:end]
        push!(out[:n], length(st.p))
        push!(out[:neff], sum(w)^2 / sum(abs2, w))
        Mm = sum(st.w[k] * (st.r[k] * st.r[k]') for k in eachindex(st.p))
        push!(out[:λmin], minimum(eigvals(Symmetric(Matrix(Mm)))))      # 1 on the lattice
        G = zero(SMatrix{3,3,Float64})
        for k in eachindex(st.p)
            g = SVector(1.0, st.r[k][1] / a, st.r[k][2] / a)
            G += V[st.p[k]] * (g * g')
        end
        push!(out[:condG], cond(Matrix(G)))
        push!(out[:bond], norm(sum(st.w[k] * st.r[k] for k in eachindex(st.p))) / Rs)
    end
    return out
end

figdir = get(ENV, "SR_FIGDIR", pwd())
io = open(joinpath(figdir, "sstar_statics.txt"), "w")
cases = [("lattice", 25.0, 0.0, false), ("HMC, rest", 25.0, 0.0, true),
         ("HMC, v = 0.8", 25.0, 0.8, true)]
res = Dict{Tuple{String,Symbol,Float64},Any}()
for (lab, s0, v, equil) in cases
    params, ps, cl = config(s0, v; equil)
    V = [pa.V for pa in ps]
    for (wt, R) in CANDS
        ENV["SR_SSTAR_WEIGHT"] = string(wt)
        ENV["SR_SSTAR_R"] = string(R)
        stars = S.build_sstars(ps, params, cl, V)
        st = statics(stars, V, params.a, R * params.a)
        res[(lab, wt, R)] = st
        q(x) = join([@sprintf("%.3g", quantile(x, p)) for p in (0.01, 0.5, 0.99)], " / ")
        line = @sprintf("%-13s %-6s R_s=%.1fa | members %s | n_eff %s | λmin(𝓜) %s | cond G %s | bond moment %s",
                        lab, wt, R, q(st[:n]), q(st[:neff]), q(st[:λmin]), q(st[:condG]),
                        q(st[:bond]))
        println(line)
        println(io, line)
        flush(stdout)
    end
end
close(io)

# histograms over the anchors, HMC at rest (solid) and at v = 0.8 (dashed)
keys5 = [(:n, "members n"), (:neff, raw"effective neighbours $(\sum w)^2/\sum w^2$"),
         (:λmin, raw"smaller eigenvalue of $\mathcal{M}_a$ (1 on the lattice)"),
         (:condG, raw"condition number of $G$"), (:bond, raw"first bond moment $|\sum w\,r|/R_s$")]
fig, axs = subplots(1, 5; figsize=(17, 3.6))
for (i, (k, xl)) in enumerate(keys5)
    ax = axs[i]
    for (j, (wt, R)) in enumerate(CANDS)
        for (lab, ls) in (("HMC, rest", "-"), ("HMC, v = 0.8", "--"))
            x = res[(lab, wt, R)][k]
            k === :condG && (x = log10.(x))
            ax.hist(x; bins=40, histtype="step", color="C$(j-1)", ls=ls, density=true,
                    label=(ls == "-" ? "$wt, R_s = $(R)a" : nothing))
        end
    end
    ax.set_xlabel(k === :condG ? raw"$\log_{10}$ condition number of $G$" : xl; fontsize=10)
    ax.tick_params(labelsize=9)
end
axs[1].set_ylabel("density over the anchors"; fontsize=10)
axs[end].legend(fontsize=9; loc="upper left", bbox_to_anchor=(1.02, 1))
fig.suptitle("S1: the statics of the short star (solid: positions from hybrid Monte Carlo at rest; dashed: at v = 0.8)";
             fontsize=11)
fig.tight_layout()
savefig(joinpath(figdir, "sstar_statics.png"); dpi=200, bbox_inches="tight")
println("wrote ", joinpath(figdir, "sstar_statics.png"))

# cell_sets.jl — docs/cell_frame.tex, C0: the sets chosen in the frame of the cell against those of the lab,
# on a configuration at v = 0.8 (hexagonal lattice, jitter 0.3 a, heat-bath state as test/testcellframe.jl).
#
# For each choice (SR_QUAD_RULE=nearest6 in the lab; sectors in the lab; sectors in the cell frame) the
# triangles (K = 3) of every anchor:
#   the extent ratio along/transverse of each set (rms of the vertices about their centre), in the lab
#   and in the fluid's frame (x stretched by γ); the fraction of anchors without a set.
#
# Writes cell_sets.png in SR_FIGDIR: row 1, six sets of each choice drawn in the lab (units of a);
# row 2, the distributions of the extent ratio in the lab and in the fluid frame.
#
# Run:  julia --project=. examples/cell_sets.jl
using StaticArrays, LinearAlgebra, Random, Printf, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH
const S = StochSPH
include(joinpath(@__DIR__, "plotsetup.jl"))

const v = 0.8
const γ = 1 / sqrt(1 - v^2)
eos = conformal_eos(2; η_by_s=0.2)
tg0 = S.target_state(4.0, v, eos)
params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> tg0.γ * 4.0, (x, y) -> tg0.M0;
                               L=45.0, lattice=:hex, phys_dim=2, jitter=0.3, seed=7)
particle_volumes!(ps, params, cl)
update_thermodynamics!(ps, eos)
S.equilibrium_init!(ps, params, cl, eos; β0=tg0.β0, β=tg0.β, rng=Xoshiro(107))
tg = S.HMCTarget(tg0.β0, tg0.β, params.vol, eos)
S.hmc_heatbath!(ps, params, cl, eos, tg, Xoshiro(7); nmh=40)
particle_volumes!(ps, params, cl)
update_thermodynamics!(ps, eos)
V = [pa.V for pa in ps]
e = [S.particle_energy(pa, eos) for pa in ps]
m = [pa.m for pa in ps]
nl = S.neighbor_list!(cl, ps, params.h)
const a = params.a

# the extent ratio along/transverse of the vertices rs, with x scaled by sx
function ratio(rs, sx)
    c = sum(rs) / length(rs)
    sxx = sum((sx * (r[1] - c[1]))^2 for r in rs)
    syy = sum((r[2] - c[2])^2 for r in rs)
    return sqrt(sxx / syy)
end

choices = [("nearest6, lab", (rule=:nearest6, frame=:lab, R=2params.h, when=:turn)),
           ("sectors, lab", (rule=:sectors, frame=:lab, R=params.h, when=:turn)),
           ("sectors, cell", (rule=:sectors, frame=:cell, R=params.h, when=:turn))]
res = Dict{String,Any}()
for (lab, so) in choices
    tu = (; particles=ps, nl, params, so, eos, d=2, K=3, θfix=nothing)
    rng = Xoshiro(9)
    qs = []
    none = 0
    for i in eachindex(ps)
        q = S.turn_quad(i, tu, e, m, V, rng)
        q === nothing ? (none += 1) : push!(qs, (i, q))
    end
    rl = [ratio(collect(q.r), 1.0) for (_, q) in qs]
    rf = [ratio(collect(q.r), γ) for (_, q) in qs]
    res[lab] = (qs=qs, rl=rl, rf=rf, none=none)
    @printf("%-15s sets %d, no set %.4f; extent ratio along/transverse: lab %.3f, fluid frame %.3f (geometric means)\n",
            lab, length(qs), none / length(ps), exp(mean(log.(rl))), exp(mean(log.(rf))))
end
@printf("v = %.1f, γ = %.4f: a set round in the fluid frame has the lab ratio 1/γ = %.3f\n", v, γ, 1 / γ)

fig, axs = subplots(2, 3; figsize=(10, 6.6))
for (j, (lab, _)) in enumerate(choices)
    ax = axs[1, j]
    r = res[lab]
    for (k, (i, q)) in enumerate(r.qs[1:150:min(end, 900)])
        o = SVector(3.2 * ((k - 1) % 3), -3.2 * ((k - 1) ÷ 3))
        for b in S.neighbors(nl, i)
            d = S.minimum_image(ps[b].x - ps[i].x, params.L) / a
            norm(d) < 1.6 && ax.plot(o[1] + d[1], o[2] + d[2], "o"; color="0.8", ms=3)
        end
        xs = [q.r[c][1] / a + o[1] for c in [1, 2, 3, 1]]
        ys = [q.r[c][2] / a + o[2] for c in [1, 2, 3, 1]]
        ax.plot(xs, ys, "-o"; color="C0", ms=4)
        ax.plot(o[1], o[2], "o"; color="C3", ms=4)
    end
    ax.set_aspect("equal")
    ax.set_title("$lab"; fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
end
bins = range(0.2, 2.5; length=47)
for (j, (key, ttl)) in enumerate(((:rl, "in the lab"), (:rf, "in the fluid frame")))
    ax = axs[2, j]
    for (c, (lab, _)) in enumerate(choices)
        ax.hist(getfield(res[lab], key); bins, histtype="step", color="C$(c - 1)", label=lab, density=true)
    end
    ax.axvline(key === :rl ? 1 / γ : 1.0; color="k", ls=":", lw=1)
    ax.set_xlabel("along / transverse, $ttl")
    ax.set_ylabel("density")
end
axs[2, 1].legend(; fontsize=9, loc="upper right")
axs[2, 3].axis("off")
axs[2, 3].text(0.0, 0.5, @sprintf("v = 0.8, gamma = %.3f\nh/a = 3, jitter 0.3 a\ndotted: 1/gamma (lab),\n1 (fluid frame)\nrow 1: six sets, lab, units of a\nred: anchor; grey: other particles", γ);
               fontsize=10, va="center")
fig.tight_layout()
out = figpath("cell_sets.png")
fig.savefig(out; dpi=200)
println("wrote ", out)

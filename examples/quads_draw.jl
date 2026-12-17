# quads_draw.jl — a picture of the sets of four that src/quads.jl selects (build_quads, the rule
# of docs/four_particle_results.tex) on an equilibrium configuration, to look at them.
#
# Run:  julia --project=. examples/quads_draw.jl L h/a seed tag [random|fixed]
#   the fluid and the hybrid Monte Carlo start exactly as examples/quads_sets.jl (SR_TRELH,
#   SR_ETABYS, SR_EOS_SIGMA, SPH_KERNEL, ..., SR_HMC_*).  The orientation of the sectors is
#   random for each anchor (default, as in the stochastic step) or fixed at SR_QUAD_ANGLE0.
#
# Writes <tag>_quads_draw.png in SR_FIGDIR: three rows of four panels, each the neighbourhood of
# one anchor in units of the spacing a.
#   row 1: four sets taken at random;
#   row 2: four anchors that have no set (skipped), with their candidates;
#   row 3: the four thinnest sets (smallest roundness q).
# In a panel: the anchor (red), its partners and their triangle (blue), the other particles
# (grey), the six candidates of the rule (rings), and a circle of radius a.
#
# Prints the number of sets, the fraction of anchors skipped, the counts m_c, and for the sets
# the mean rms radius R/a and the fraction with roundness q < 0.3.  With μ1 ≥ μ2 the principal
# values of Σ_c V_c d_c d_cᵀ / V_q (d_c from the volume-weighted centre of the four),
# R² = μ1 + μ2 and q = 2 √(μ1 μ2) / (μ1 + μ2): q = 1 for a round set, 0 for four on a line.
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH
using .StochSPH: run_fluid, target_state, setup_fluid, start_run!, rng_streams, build_quads,
                 tri, quad_angle0, default_phys_dim
using StaticArrays, LinearAlgebra, Printf, Random, Statistics
include(joinpath(@__DIR__, "plotsetup.jl"))

L = parse(Float64, ARGS[1])
ha = parse(Float64, ARGS[2])
seed = parse(Int, ARGS[3])
tag = ARGS[4]
orient = length(ARGS) >= 5 ? ARGS[5] : "random"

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
const N = params.N
const a = params.a
const h = params.h
const V = [pa.V for pa in ps]

# ── the sets of the code ─────────────────────────────────────────────────────
rngs = orient == "random" ? rng_streams(seed + 1_000_000, :particles, N) : nothing
quads, qidx, cnt = build_quads(ps, params, cl, V, quad_angle0(); rngs)

# the rms radius and the roundness of a set
function shape(q)
    Vc = [V[c] for c in q.p]
    Vq = sum(Vc)
    rb = sum(Vc[k] * q.r[k] for k in 1:4) / Vq
    mxx = myy = mxy = 0.0
    for k in 1:4
        d = q.r[k] - rb
        mxx += Vc[k] * d[1]^2 / Vq
        myy += Vc[k] * d[2]^2 / Vq
        mxy += Vc[k] * d[1] * d[2] / Vq
    end
    t = (mxx + myy) / 2
    s = sqrt(max(t^2 - (mxx * myy - mxy^2), 0.0))
    μ1 = t + s
    μ2 = max(t - s, 0.0)
    return sqrt(μ1 + μ2) / a, 2 * sqrt(μ1 * μ2) / (μ1 + μ2)
end

# the smallest barycentric weight of the anchor in the triangle of its partners
function wmin(q)
    o = zero(SVector{2,Float64})
    r1, r2, r3 = q.r[2], q.r[3], q.r[4]
    T = tri(r1, r2, r3)
    return minimum((tri(o, r2, r3) / T, tri(r1, o, r3) / T, tri(r1, r2, o) / T))
end

# the candidates of the rule for anchor i: the six nearest within 2h, none closer than a/3
function candidates(i)
    c = Tuple{Float64,SVector{2,Float64}}[]
    for b in 1:N
        b == i && continue
        r = minimum_image(ps[b].x - ps[i].x, params.L)
        d = norm(r)
        (d < a / 3 || d >= 2h) && continue
        push!(c, (d, r))
    end
    sort!(c; by=first)
    return [x[2] for x in c[1:min(6, length(c))]]
end

sh = [shape(q) for q in quads]
R = [s[1] for s in sh]
Q = [s[2] for s in sh]
@printf("%s (%s orientation): N = %d, s_a = %.2f, h/a = %.1f\n", tag, orient, N,
        fl.srel0 * params.vol, ha)
@printf("  sets %d of %d, skipped %.4f; m_c %.2f ± %.2f (in none %.4f)\n", length(quads), N,
        1 - length(quads) / N, mean(cnt), std(cnt), count(==(0), cnt) / N)
@printf("  R/a mean %.3f; roundness q mean %.3f, q < 0.3: %.4f, q < 0.5: %.4f\n", mean(R),
        mean(Q), count(<(0.3), Q) / length(Q), count(<(0.5), Q) / length(Q))

# ── the picture ──────────────────────────────────────────────────────────────
function panel(ax, i, q, ttl)
    w = 2.7
    xs = Float64[]
    ys = Float64[]
    for b in 1:N
        b == i && continue
        r = minimum_image(ps[b].x - ps[i].x, params.L) / a
        if abs(r[1]) < w + 0.3 && abs(r[2]) < w + 0.3
            push!(xs, r[1])
            push!(ys, r[2])
        end
    end
    ax.scatter(xs, ys; s=38, color="0.72", zorder=2)
    cs = candidates(i)
    ax.scatter([r[1] / a for r in cs], [r[2] / a for r in cs]; s=130, facecolors="none",
               edgecolors="0.4", linewidths=0.8, zorder=2)
    if q !== nothing
        px = [q.r[k][1] / a for k in 2:4]
        py = [q.r[k][2] / a for k in 2:4]
        ax.fill(px, py; color="C0", alpha=0.18, zorder=1)
        ax.plot(vcat(px, px[1]), vcat(py, py[1]); color="C0", lw=1.8, zorder=3)
        for k in 1:3
            ax.plot([0.0, px[k]], [0.0, py[k]]; color="C0", lw=0.8, zorder=3)
        end
        ax.scatter(px, py; s=70, color="C0", zorder=4)
    end
    ax.scatter([0.0], [0.0]; s=110, color="C3", zorder=6)
    t = collect(range(0, 2π; length=100))
    ax.plot(cos.(t), sin.(t); color="0.8", lw=0.6, ls=":", zorder=0)
    ax.set_title(ttl; fontsize=10)
    ax.set_xlim(-w, w)
    ax.set_ylim(-w, w)
    ax.set_aspect("equal")
end

settitle(k) = @sprintf("\$R/a\$ = %.2f, \$q\$ = %.2f, \$w_{\\min}\$ = %.2f", R[k], Q[k],
                       wmin(quads[k]))

rng = MersenneTwister(seed)
hasset = falses(N)
for q in quads
    hasset[q.p[1]] = true
end
typical = randperm(rng, length(quads))[1:min(4, length(quads))]
skipped = [i for i in randperm(rng, N) if !hasset[i]]
skipped = skipped[1:min(4, length(skipped))]
thin = sortperm(Q)[1:min(4, length(Q))]

fig, axs = subplots(3, 4; figsize=(15, 11.6))
for (j, k) in enumerate(typical)
    panel(axs[1, j], quads[k].p[1], quads[k], settitle(k))
end
for (j, i) in enumerate(skipped)
    panel(axs[2, j], i, nothing, "skipped")
end
for (j, k) in enumerate(thin)
    panel(axs[3, j], quads[k].p[1], quads[k], settitle(k))
end
axs[1, 1].set_ylabel("sets taken at random\n\$y/a\$")
axs[2, 1].set_ylabel("anchors with no set\n\$y/a\$")
axs[3, 1].set_ylabel("the four thinnest sets\n\$y/a\$")
for j in 1:4
    axs[3, j].set_xlabel("\$x/a\$")
end
fig.suptitle(@sprintf("%s: the sets of four of src/quads.jl (%s orientation), %d of %d anchors; skipped %.1f%%",
                      tag, orient, length(quads), N, 100 * (1 - length(quads) / N)); fontsize=12)
fig.tight_layout()
fig.savefig(figpath("$(tag)_quads_draw.png"); dpi=200)
println("wrote ", figpath("$(tag)_quads_draw.png"))

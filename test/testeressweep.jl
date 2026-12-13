# testeressweep.jl — the stochastic energy residual sweep (src/stochastic.jl, eres_sweep!;
# docs/residual_moves.tex sec:energy; docs/energy_residual.tex, stage E2), at the tree level
# on a perfect lattice at rest, with only the energy sweeps (positions and momenta fixed):
#   1. ΣE conserved to roundoff, and the flux Σ_b 𝓔_ab r_ab of every accepted move zero;
#   2. the short form of ln q′/q used by the sweep equals eq. elnq (eres_lnq);
#   3. the stationary distribution: from energies drawn from the single-particle weight
#      e^{S_a(E) − ln T_a(E) − β̄E} (the vote entropy of the momentum moves, the Liouville
#      measure), the spread of E_a over the particles stays that of the weight;
#      at rest and in a fluid moving with v ≈ 0.5 along x, with κ at the centre's state and
#      at the mean state of the star (SR_ERES_KAPPA = star).
using StaticArrays, LinearAlgebra, Random, Printf
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH

println("=" ^ 60)
println("testeressweep.jl — the stochastic energy residual sweep (E2)")
println("=" ^ 60)

const S = StochSPH
npass = 0
nfail = 0
function check(name, ok, msg)
    global npass, nfail
    ok ? (npass += 1) : (nfail += 1)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", name, "  ", msg)
end

function sweep_case(Mx, heh, label; ekappa=:state)
println("\n── ", label, " ──")
eos = conformal_eos(2; η_by_s=0.5)
params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> 25.0, (x, y) -> SVector(Mx, 0.0);
                               L=45.0, lattice=:hex, phys_dim=2, jitter=0.0)
N = params.N
fz = S.stochastic_frozen(ps, params, cl, eos)
V, e, stars = fz.V, copy(fz.e), fz.stars
m = [pa.m for pa in ps]
Sc = [S.vote_entropy(e[a], m[a], V[a], eos) for a in 1:N]
he = heh * params.h
geo = S.eres_geometry(stars, V, params, he)
groups = S.color_groups(cl)
ct2 = S.eres_curvature(e[1], m[1], V[1], eos)
γE = 1.0
dt = 0.1 / γE
rng = Xoshiro(11)
rngs = [Xoshiro(100 + a) for a in 1:N]
@printf("  N = %d, |v| = %.3f, E_a = %.4g, C T² = %.4g (rel. spread %.3g), star %.1f members\n",
        N, norm(ps[1].v), e[1], ct2, sqrt(ct2) / e[1], sum(length(g.b) for g in geo) / N)

# the single-particle weight, its mean fixed at the mean energy by β̄
Ē = sum(e) / N
Es = range(Ē - 12sqrt(ct2), Ē + 12sqrt(ct2); length=4001)
lw = [S.vote_entropy(E, m[1], V[1], eos) for E in Es]
function moments(β)
    l = lw .- β .* Es
    w = exp.(l .- maximum(l))
    μ = sum(w .* Es) / sum(w)
    return μ, sum(w .* (Es .- μ) .^ 2) / sum(w), w
end
β = 1 / S.eres_T(Ē, m[1], V[1], eos)
for _ in 1:50
    μ, v, _ = moments(β)
    β += (μ - Ē) / v
end
_, vth, wq = moments(β)
vth *= (N - 1) / N                           # ΣE fixed

# the start: E_a drawn from the weight, shifted to the mean Ē
cdf = cumsum(wq) ./ sum(wq)
for a in 1:N
    e[a] = Es[min(searchsortedfirst(cdf, rand(rng)), length(Es))]
end
e .+= Ē - sum(e) / N
for a in 1:N
    Sc[a] = S.vote_entropy(e[a], m[a], V[a], eos)
end

# ── 1, 3. sweeps from equal energies ─────────────────────────────────────────
E0 = sum(e)
vstart = sum(abs2, e .- E0 / N) / N
nsw = 300
vars = Float64[]
acc = 0.0
flux = 0.0
local vars
for n in 1:nsw
    u = SVector(rand(rng) * cl.cell_size[1], rand(rng) * cl.cell_size[2])
    cells = S.shifted_cells(ps, cl, u)
    out = S.eres_sweep!(e, Sc, m, V, geo, groups, cells, dt, γE, eos, rngs, rng; ekappa)
    acc += out[1] / N / nsw
    flux = max(flux, out[6])
    push!(vars, sum(abs2, e .- E0 / N) / N)
end
dE = abs(sum(e) - E0) / E0
println("\nTest 1: conservation")
check("ΣE conserved", dE < 1e-13, @sprintf("|ΔΣE/ΣE| = %.2e after %d sweeps", dE, nsw))
check("no flux", flux < 1e-12, @sprintf("max |Σ𝓔r|/Σ|𝓔||r| = %.2e", flux))
@printf("  acceptance %.3f at γ_E Δt = %.2f, h_e/h = %.2f\n", acc, γE * dt, heh)

# ── 2. the short form of ln q′/q ─────────────────────────────────────────────
println("\nTest 2: ln q′/q, the short form against eq. elnq")
let
    g = geo[5]
    n = length(g.b)
    κ = γE * ct2 .* g.w
    worst = 0.0
    for _ in 1:100
        ρ = exp(0.2 * randn(rng))
        𝔢 = sqrt.(2dt .* κ) .* randn(rng, n)
        𝓔 = S.eres_condition(𝔢, g.r, κ)
        Q = sum(𝓔 .^ 2 ./ κ)
        short = -(1 / ρ - 1) * Q / (4dt) - (n / 2 - 1) * log(ρ)
        full = S.eres_lnq(𝓔, g.r, κ, ρ .* κ, dt)
        worst = max(worst, abs(short - full))
    end
    check("short form", worst < 1e-10, @sprintf("max |Δ ln q| = %.2e over 100 draws", worst))
end

# ── 3. the stationary spread ─────────────────────────────────────────────────
println("\nTest 3: the spread of E_a against the single-particle weight")
vrun = sum(vars) / length(vars)
@printf("  var E_a: start %.5g, runs %.5g, weight %.5g, ratio %.4f;  C T² = %.5g\n",
        vstart, vrun, vth, vrun / vth, ct2)
@printf("  var / weight at sweeps 1 2 5 10 20 50 100 300: %s\n",
        join([@sprintf("%.3f", vars[q] / vth) for q in (1, 2, 5, 10, 20, 50, 100, 300)], " "))
check("stationary spread", abs(vrun / vth - 1) < 0.03,
      @sprintf("ratio %.4f (tolerance 0.03)", vrun / vth))
end

sweep_case(0.0, 1.0, "at rest, h_e = h")
sweep_case(0.0, 0.5, "at rest, h_e = h/2")
sweep_case(80.0, 0.5, "moving along x, h_e = h/2")
sweep_case(0.0, 1.0, "at rest, h_e = h, κ at the star mean"; ekappa=:star)
sweep_case(80.0, 0.5, "moving along x, h_e = h/2, κ at the star mean"; ekappa=:star)

println("\n", "=" ^ 60)
println("testeressweep.jl: $npass passed, $nfail FAILED")
